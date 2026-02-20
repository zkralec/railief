import os
import json
import hmac
import asyncio
import logging
import hashlib
import contextlib
from datetime import datetime
from dataclasses import dataclass
from collections import Counter, defaultdict, deque
from logging.handlers import RotatingFileHandler
from typing import Any, Dict, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, status
from fastapi.responses import JSONResponse
from openai import AsyncOpenAI
try:
    from pythonjsonlogger import jsonlogger
except Exception:  # pragma: no cover
    jsonlogger = None  # type: ignore[assignment]

from app.config import settings, load_client_bundle, SUPPORTED_CATEGORIES
from app.gmail_client import (
    get_gmail_service,
    ensure_label,
    search_unread_threads,
    get_thread,
    get_clean_body,
    create_draft_reply,
    modify_labels,
)
from app.llm import call_openai_with_retries, extract_customer_name
from app.processing_store import ProcessingStore
from app.schemas import LLMReply

# Prefer the project's rules module; if not found, fall back to local rules.py
try:
    from app.rules import looks_like_auto_responder, detect_sensitive_reason
except Exception:  # pragma: no cover
    import rules  # type: ignore

    looks_like_auto_responder = rules.looks_like_auto_responder  # type: ignore
    detect_sensitive_reason = rules.detect_sensitive_reason  # type: ignore


# ---------------------------
# Logging (console + rotating)
# ---------------------------
def _configure_logging() -> None:
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    # Avoid duplicate handlers on hot reload.
    if any(getattr(h, "_railief_handler", False) for h in root_logger.handlers):
        return

    if jsonlogger:
        formatter = jsonlogger.JsonFormatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    else:
        formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    console._railief_handler = True  # type: ignore[attr-defined]
    root_logger.addHandler(console)

    os.makedirs("logs", exist_ok=True)
    file_handler = RotatingFileHandler("logs/app.log", maxBytes=5_000_000, backupCount=5)
    file_handler.setFormatter(formatter)
    file_handler._railief_handler = True  # type: ignore[attr-defined]
    root_logger.addHandler(file_handler)


_configure_logging()
logger = logging.getLogger(__name__)


# ---------------------------
# App + OpenAI client
# ---------------------------
app = FastAPI(title="Railief")
classifier_client = AsyncOpenAI(
    api_key=settings.openai_api_key,
    timeout=settings.openai_timeout_seconds,
)


@app.get("/")
def root():
    return {
        "service": "Railief",
        "endpoints": [
            "/health",
            "/stats",
            "/metrics",
            "/queue/needs_review",
            "/queue/auto_processed",
            "/docs",
        ],
    }


ALLOWED_CATEGORIES = set(SUPPORTED_CATEGORIES)
CATEGORY_PRIORITY = ["REFUND", "PAYMENT", "ORDER_STATUS", "GENERAL_QUESTION", "GENERAL"]

SUPPORT_LABEL_NAME = settings.support_label

# ---------------------------
# Metrics + event stream
# ---------------------------
EVENTS_PATH = os.environ.get("EVENTS_PATH", "./data/events.jsonl")


def _hash_identifier(value: str) -> str:
    if not value:
        return ""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


def _sanitize_event(event: Dict[str, Any]) -> Dict[str, Any]:
    payload: Dict[str, Any] = {}
    for key, value in event.items():
        if key in {"thread_id", "message_id"}:
            payload[f"{key}_hash"] = _hash_identifier(str(value or ""))
            continue
        if key in {"subject", "from", "customer_name", "reply_preview", "body"}:
            continue
        payload[key] = value
    return payload


def append_event(event: Dict[str, Any]) -> None:
    events_dir = os.path.dirname(EVENTS_PATH)
    if events_dir:
        os.makedirs(events_dir, exist_ok=True)

    payload = {
        "ts": datetime.utcnow().isoformat() + "Z",
        **_sanitize_event(event),
    }
    with open(EVENTS_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload) + "\n")


@dataclass
class Metrics:
    processed_total: int = 0
    skipped_autoresponder: int = 0
    needs_review_total: int = 0
    auto_processed_total: int = 0
    category_counts: Dict[str, int] = None
    confidence_last_n: deque = None

    def __post_init__(self):
        self.category_counts = defaultdict(int)
        self.confidence_last_n = deque(maxlen=200)


def require_ops_auth(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")) -> None:
    if not settings.require_api_auth:
        return

    expected = (settings.service_api_key or "").strip()
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="SERVICE_API_KEY is required when REQUIRE_API_AUTH=true",
        )

    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Unauthorized")


@app.on_event("startup")
async def startup_client_config():
    if settings.require_api_auth and not (settings.service_api_key or "").strip():
        raise RuntimeError("REQUIRE_API_AUTH=true but SERVICE_API_KEY is not set")

    app.state.metrics = Metrics()
    app.state.processing_store = ProcessingStore(settings.processing_db_path)

    bundle = load_client_bundle()
    app.state.client_bundle = bundle
    app.state.category_thresholds = bundle.thresholds
    app.state.append_event = append_event


@app.get("/stats")
def stats(_auth: None = Depends(require_ops_auth)):
    m = app.state.metrics
    avg = (sum(m.confidence_last_n) / len(m.confidence_last_n)) if m.confidence_last_n else 0.0
    return {
        "processed_total": m.processed_total,
        "skipped_autoresponder": m.skipped_autoresponder,
        "auto_processed_total": m.auto_processed_total,
        "needs_review_total": m.needs_review_total,
        "category_counts": dict(m.category_counts),
        "confidence_rolling_avg": round(avg, 3),
        "window_size": m.confidence_last_n.maxlen,
    }


def list_message_stubs_by_label_id(service, user: str, label_id: str, max_results: int = 25):
    resp = service.users().messages().list(userId=user, labelIds=[label_id], maxResults=max_results).execute()
    out = []
    for m in resp.get("messages", []) or []:
        full = (
            service.users()
            .messages()
            .get(
                userId=user,
                id=m["id"],
                format="metadata",
                metadataHeaders=["Subject", "From", "Date"],
            )
            .execute()
        )
        headers = {h["name"]: h.get("value", "") for h in full.get("payload", {}).get("headers", [])}
        out.append(
            {
                "message_id": full.get("id"),
                "thread_id": full.get("threadId"),
                "subject": headers.get("Subject", ""),
                "from": headers.get("From", ""),
                "date": headers.get("Date", ""),
            }
        )
    return out


@app.get("/queue/needs_review")
async def queue_needs_review(
    limit: int = Query(25, ge=1, le=100),
    _auth: None = Depends(require_ops_auth),
):
    svc = app.state._gmail_service
    items = await asyncio.to_thread(
        list_message_stubs_by_label_id,
        svc,
        settings.gmail_user,
        app.state.needs_review_label_id,
        limit,
    )
    return {"items": items}


@app.get("/queue/auto_processed")
async def queue_auto_processed(
    limit: int = Query(25, ge=1, le=100),
    _auth: None = Depends(require_ops_auth),
):
    svc = app.state._gmail_service
    items = await asyncio.to_thread(
        list_message_stubs_by_label_id,
        svc,
        settings.gmail_user,
        app.state.processed_label_id,
        limit,
    )
    return {"items": items}


# ---------------------------
# Startup: ensure labels & start poller
# ---------------------------
@app.on_event("startup")
async def startup_gmail():
    service = await asyncio.to_thread(get_gmail_service)
    app.state._gmail_service = service

    # ---------------------------
    # Label structure (nested)
    # ---------------------------
    support_root = SUPPORT_LABEL_NAME
    railief_root = f"{support_root}/Railief"
    categories_root = f"{support_root}/Categories"

    app.state.support_label_name = support_root
    app.state.support_label_id = await asyncio.to_thread(ensure_label, service, settings.gmail_user, support_root)

    app.state.railief_label_name = railief_root
    app.state.railief_label_id = await asyncio.to_thread(ensure_label, service, settings.gmail_user, railief_root)

    app.state.categories_label_name = categories_root
    app.state.categories_label_id = await asyncio.to_thread(ensure_label, service, settings.gmail_user, categories_root)

    # Workflow labels under Support/Railief/*
    app.state.processing_label_name = f"{railief_root}/PROCESSING"
    app.state.processing_error_label_name = f"{railief_root}/PROCESSING_ERROR"
    app.state.processed_label_name = f"{railief_root}/AUTO_PROCESSED"
    app.state.needs_review_label_name = f"{railief_root}/NEEDS_REVIEW"
    app.state.skipped_label_name = f"{railief_root}/AUTO_REPLY_SKIPPED"
    app.state.follow_up_label_name = f"{railief_root}/FOLLOW_UP"

    app.state.processing_label_id = await asyncio.to_thread(
        ensure_label, service, settings.gmail_user, app.state.processing_label_name
    )
    app.state.processing_error_label_id = await asyncio.to_thread(
        ensure_label, service, settings.gmail_user, app.state.processing_error_label_name
    )
    app.state.processed_label_id = await asyncio.to_thread(
        ensure_label, service, settings.gmail_user, app.state.processed_label_name
    )
    app.state.needs_review_label_id = await asyncio.to_thread(
        ensure_label, service, settings.gmail_user, app.state.needs_review_label_name
    )
    app.state.skipped_label_id = await asyncio.to_thread(
        ensure_label, service, settings.gmail_user, app.state.skipped_label_name
    )
    app.state.follow_up_label_id = await asyncio.to_thread(
        ensure_label, service, settings.gmail_user, app.state.follow_up_label_name
    )

    # Category labels under Support/Categories/*
    app.state.category_label_ids = {}
    for cat in sorted(ALLOWED_CATEGORIES):
        label_name = f"{categories_root}/{cat}"
        app.state.category_label_ids[cat] = await asyncio.to_thread(
            ensure_label, service, settings.gmail_user, label_name
        )

    if settings.enable_poller:
        app.state.poll_task = asyncio.create_task(poller())
        logger.info("Poller enabled", extra={"intake_mode": settings.support_intake_mode})
    else:
        logger.info("Poller disabled by ENABLE_POLLER=false")


@app.on_event("shutdown")
async def shutdown_event():
    task = getattr(app.state, "poll_task", None)
    if task:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


# ---------------------------
# Health
# ---------------------------
@app.get("/health")
async def health():
    return JSONResponse({"status": "ok"})


def _normalize_headers(hdrs: Dict[str, str]) -> Dict[str, str]:
    """Make headers case-insensitive for reliable matching."""
    return {(k or "").lower(): (v or "") for k, v in (hdrs or {}).items()}


# ---------------------------
# GPT classification (strict mapping)
# ---------------------------
def _strict_map_category(raw: str) -> str:
    if not raw:
        return "GENERAL"
    token = raw.strip().upper()
    if token in ALLOWED_CATEGORIES:
        return token

    import re

    mapping = [
        (r"refund|return|exchange|rma", "REFUND"),
        (r"payment|billing|invoice|charge|credit\s*card|declined", "PAYMENT"),
        (r"order\s*status|tracking|where'?s\s+my|ship(?:ping)?\s*status|delivery", "ORDER_STATUS"),
        (r"(product|item)\s*(question|info|availability|compatibility)", "GENERAL_QUESTION"),
    ]
    for pat, mapped in mapping:
        if re.search(pat, token, flags=re.IGNORECASE):
            return mapped
    return "GENERAL"


async def categorize_email_gpt(text: str) -> str:
    """
    Ask GPT to choose EXACTLY ONE category token; fall back to regex map if needed.
    """
    try:
        resp = await classifier_client.chat.completions.create(
            model=settings.openai_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Classify the user's email into EXACTLY ONE of these categories:\n"
                        "REFUND, ORDER_STATUS, GENERAL_QUESTION, PAYMENT, GENERAL.\n"
                        "Rules:\n"
                        "1) Return ONLY the category token (no punctuation).\n"
                        "2) If multiple intents, pick the primary by this priority:\n"
                        f"   {' > '.join(CATEGORY_PRIORITY)}"
                    ),
                },
                {"role": "user", "content": text},
            ],
            temperature=0,
            max_tokens=5,
        )
        raw = (resp.choices[0].message.content or "").strip()
    except Exception:
        logger.exception("Failed to categorize email with GPT")
        return "GENERAL"
    return _strict_map_category(raw)


async def _apply_labels(
    service,
    message_id: str,
    add_labels: Optional[list[str]] = None,
    remove_labels: Optional[list[str]] = None,
) -> None:
    await asyncio.to_thread(
        modify_labels,
        service,
        settings.gmail_user,
        message_id,
        add_labels=add_labels,
        remove_labels=remove_labels,
    )


async def _mark_processing_error(service, message_id: str, thread_id: str, reason: str) -> None:
    try:
        await _apply_labels(
            service,
            message_id,
            add_labels=[
                app.state.support_label_id,
                app.state.railief_label_id,
                app.state.needs_review_label_id,
                app.state.processing_error_label_id,
            ],
            remove_labels=["UNREAD", app.state.processing_label_id],
        )
    except Exception:
        logger.exception("Failed to apply PROCESSING_ERROR labels")

    await asyncio.to_thread(
        app.state.processing_store.mark_status,
        message_id,
        "processing_error",
        reason[:300],
    )

    app.state.append_event(
        {
            "event": "processing_error",
            "thread_id": thread_id,
            "message_id": message_id,
            "reason": reason[:120],
        }
    )


# ---------------------------
# Poller
# ---------------------------
async def poller():
    service = app.state._gmail_service
    footer = (
        "—\n\n"
        "This draft was prepared by an AI-assisted support tool. "
        "If you need further assistance or would like to speak with a human support agent, "
        "simply reply to this email and our team will follow up as soon as possible."
    )
    poll_seconds = settings.poll_seconds
    poll_max_results = max(1, min(int(settings.poll_max_results), 100))

    while True:
        try:
            unread_threads = await asyncio.to_thread(
                search_unread_threads,
                service,
                settings.gmail_user,
                poll_max_results,
                settings.support_label if settings.support_intake_mode == "support_labeled" else None,
            )
            logger.info("Found unread threads", extra={"count": len(unread_threads)})

            if not unread_threads:
                await asyncio.sleep(poll_seconds)
                continue

            for thread_stub in unread_threads:
                thread_id = (thread_stub or {}).get("id")
                if not thread_id:
                    continue

                claimed_message_id: Optional[str] = None

                try:
                    thread_ctx = await asyncio.to_thread(
                        get_thread,
                        service,
                        settings.gmail_user,
                        thread_id,
                        None,
                    )

                    if not getattr(thread_ctx, "messages", None):
                        logger.warning("Thread had no messages", extra={"thread_hash": _hash_identifier(thread_id)})
                        continue

                    last_msg = thread_ctx.messages[-1]
                    message_id = last_msg.message_id
                    label_ids = getattr(last_msg, "label_ids", []) or []

                    if "UNREAD" not in label_ids:
                        continue

                    claimed = await asyncio.to_thread(
                        app.state.processing_store.claim,
                        message_id,
                        settings.processing_lease_seconds,
                    )
                    if not claimed:
                        continue

                    claimed_message_id = message_id

                    await _apply_labels(
                        service,
                        message_id,
                        add_labels=[app.state.processing_label_id],
                    )

                    support_id = app.state.support_label_id
                    railief_id = app.state.railief_label_id
                    categories_id = app.state.categories_label_id

                    thread_is_support = any(
                        (support_id in (getattr(m, "label_ids", []) or []))
                        or (railief_id in (getattr(m, "label_ids", []) or []))
                        or (categories_id in (getattr(m, "label_ids", []) or []))
                        for m in thread_ctx.messages
                    )

                    if settings.support_intake_mode == "support_labeled" and not thread_is_support:
                        await asyncio.to_thread(app.state.processing_store.mark_status, message_id, "ignored")
                        await _apply_labels(
                            service,
                            message_id,
                            remove_labels=[app.state.processing_label_id],
                        )
                        continue

                    await _apply_labels(
                        service,
                        message_id,
                        add_labels=[app.state.support_label_id, app.state.railief_label_id],
                    )

                    handled_label_ids = {
                        app.state.processed_label_id,
                        app.state.needs_review_label_id,
                        app.state.skipped_label_id,
                        app.state.follow_up_label_id,
                        app.state.processing_error_label_id,
                    }

                    already_ai_handled = any(
                        set(getattr(m, "label_ids", []) or []).intersection(handled_label_ids)
                        for m in thread_ctx.messages[:-1]
                    )

                    already_human_replied = any(
                        settings.gmail_user.lower() in (getattr(m, "from_email", "") or "").lower()
                        for m in thread_ctx.messages[:-1]
                    )

                    if already_ai_handled or already_human_replied:
                        reason = "already_ai_handled" if already_ai_handled else "already_human_replied"
                        logger.info(
                            "Skipping follow-up drafting (first-response-only)",
                            extra={"thread_hash": _hash_identifier(thread_id), "reason": reason},
                        )

                        await _apply_labels(
                            service,
                            message_id,
                            add_labels=[
                                app.state.support_label_id,
                                app.state.railief_label_id,
                                app.state.follow_up_label_id,
                                app.state.needs_review_label_id,
                            ],
                            remove_labels=["UNREAD", app.state.processing_label_id],
                        )
                        await asyncio.to_thread(app.state.processing_store.mark_status, message_id, "follow_up")
                        continue

                    if settings.gmail_user.lower() in (getattr(last_msg, "from_email", "") or "").lower():
                        await _apply_labels(
                            service,
                            message_id,
                            add_labels=[
                                app.state.support_label_id,
                                app.state.railief_label_id,
                                app.state.follow_up_label_id,
                            ],
                            remove_labels=["UNREAD", app.state.processing_label_id],
                        )
                        await asyncio.to_thread(app.state.processing_store.mark_status, message_id, "follow_up")
                        continue

                    headers = _normalize_headers(getattr(last_msg, "headers", {}) or {})
                    subject = headers.get("subject", "")
                    full_body_text = await asyncio.to_thread(get_clean_body, service, settings.gmail_user, message_id)

                    combined_text = f"{subject}\n{full_body_text}".strip()
                    result, reason = detect_sensitive_reason(combined_text)

                    if result is True:
                        logger.warning(
                            "Hard-stop triggered; skipping draft",
                            extra={"thread_hash": _hash_identifier(thread_id), "reason": reason},
                        )

                        await _apply_labels(
                            service,
                            message_id,
                            add_labels=[
                                app.state.support_label_id,
                                app.state.railief_label_id,
                                app.state.needs_review_label_id,
                                app.state.skipped_label_id,
                            ],
                            remove_labels=["UNREAD", app.state.processing_label_id],
                        )
                        await asyncio.to_thread(app.state.processing_store.mark_status, message_id, "hard_stop")
                        continue

                    force_needs_review = result == "REVIEW_ONLY"

                    detected = looks_like_auto_responder(headers, subject=subject, body=full_body_text)
                    if not detected:
                        subj_lower = (subject or "").lower()
                        body_lower = (full_body_text or "").lower()

                        if any(
                            p in subj_lower
                            for p in [
                                "out of office",
                                "automatic reply",
                                "autoreply",
                                "ooo",
                                "vacation responder",
                            ]
                        ):
                            detected = True
                        elif any(
                            p in body_lower
                            for p in [
                                "this is an automated message",
                                "mailbox is not monitored",
                                "i will return on",
                            ]
                        ):
                            detected = True

                    if detected:
                        await _apply_labels(
                            service,
                            message_id,
                            add_labels=[
                                app.state.support_label_id,
                                app.state.railief_label_id,
                                app.state.skipped_label_id,
                                app.state.processed_label_id,
                            ],
                            remove_labels=["UNREAD", app.state.processing_label_id],
                        )
                        if hasattr(app.state, "metrics") and app.state.metrics:
                            app.state.metrics.skipped_autoresponder += 1
                        await asyncio.to_thread(
                            app.state.processing_store.mark_status,
                            message_id,
                            "skipped_autoresponder",
                        )
                        continue

                    category = await categorize_email_gpt(subject + "\n\n" + full_body_text)
                    if category not in ALLOWED_CATEGORIES:
                        category = "GENERAL"

                    app.state.append_event(
                        {
                            "event": "categorized",
                            "thread_id": thread_id,
                            "message_id": message_id,
                            "category": category,
                        }
                    )

                    if hasattr(app.state, "metrics") and app.state.metrics:
                        app.state.metrics.category_counts[category] += 1

                    try:
                        category_label_id = getattr(app.state, "category_label_ids", {}).get(category)
                        if category_label_id:
                            await _apply_labels(
                                service,
                                message_id,
                                add_labels=[
                                    app.state.support_label_id,
                                    app.state.categories_label_id,
                                    category_label_id,
                                ],
                            )
                    except Exception:
                        logger.exception("Failed to apply category label")

                    customer_name = extract_customer_name(subject, full_body_text) or ""

                    try:
                        reply: LLMReply = await call_openai_with_retries(
                            thread_ctx,
                            name=customer_name,
                            client_bundle=getattr(app.state, "client_bundle", None),
                            category=category,
                        )
                    except Exception as exc:
                        logger.exception(
                            "LLM failed",
                            extra={"thread_hash": _hash_identifier(thread_id)},
                        )
                        await _mark_processing_error(service, message_id, thread_id, f"llm_error:{type(exc).__name__}")
                        continue

                    app.state.append_event(
                        {
                            "event": "drafted",
                            "thread_id": thread_id,
                            "message_id": message_id,
                            "category": category,
                            "confidence": reply.confidence,
                            "ask_human": reply.ask_human,
                            "policy_keys_used": getattr(reply, "policy_keys_used", []),
                        }
                    )

                    thresholds = getattr(app.state, "category_thresholds", {}) or {}
                    required = float(thresholds.get(category, settings.confidence_threshold))
                    meets_threshold = (reply.confidence or 0.0) >= required

                    if force_needs_review or getattr(reply, "ask_human", False):
                        meets_threshold = False

                    logger.info(
                        "Routing decision",
                        extra={
                            "thread_hash": _hash_identifier(thread_id),
                            "message_hash": _hash_identifier(message_id),
                            "category": category,
                            "required_confidence": required,
                            "reply_confidence": reply.confidence,
                            "auto_processed": bool(meets_threshold),
                        },
                    )

                    try:
                        draft = await asyncio.to_thread(
                            create_draft_reply,
                            service,
                            settings.gmail_user,
                            thread_ctx,
                            reply.reply_text,
                            footer,
                        )
                    except Exception as exc:
                        logger.exception(
                            "Failed to create draft",
                            extra={"thread_hash": _hash_identifier(thread_id)},
                        )
                        await _mark_processing_error(service, message_id, thread_id, f"draft_error:{type(exc).__name__}")
                        continue

                    if meets_threshold:
                        app.state.append_event(
                            {
                                "event": "routed",
                                "thread_id": thread_id,
                                "message_id": message_id,
                                "category": category,
                                "auto_processed": True,
                                "confidence": reply.confidence,
                                "ask_human": reply.ask_human,
                            }
                        )

                        await _apply_labels(
                            service,
                            message_id,
                            add_labels=[
                                app.state.support_label_id,
                                app.state.railief_label_id,
                                app.state.processed_label_id,
                            ],
                            remove_labels=["UNREAD", app.state.processing_label_id],
                        )
                        logger.info(
                            "Draft created",
                            extra={
                                "thread_hash": _hash_identifier(thread_id),
                                "draft_id": draft.get("id"),
                                "route": "AUTO_PROCESSED",
                            },
                        )
                        if hasattr(app.state, "metrics") and app.state.metrics:
                            app.state.metrics.processed_total += 1
                            app.state.metrics.auto_processed_total += 1
                            app.state.metrics.confidence_last_n.append(float(reply.confidence or 0))
                        await asyncio.to_thread(app.state.processing_store.mark_status, message_id, "auto_processed")
                    else:
                        app.state.append_event(
                            {
                                "event": "routed",
                                "thread_id": thread_id,
                                "message_id": message_id,
                                "category": category,
                                "auto_processed": False,
                                "confidence": reply.confidence,
                                "ask_human": reply.ask_human,
                            }
                        )

                        await _apply_labels(
                            service,
                            message_id,
                            add_labels=[
                                app.state.support_label_id,
                                app.state.railief_label_id,
                                app.state.needs_review_label_id,
                            ],
                            remove_labels=["UNREAD", app.state.processing_label_id],
                        )
                        logger.info(
                            "Draft created",
                            extra={
                                "thread_hash": _hash_identifier(thread_id),
                                "draft_id": draft.get("id"),
                                "route": "NEEDS_REVIEW",
                            },
                        )
                        if hasattr(app.state, "metrics") and app.state.metrics:
                            app.state.metrics.processed_total += 1
                            app.state.metrics.needs_review_total += 1
                            app.state.metrics.confidence_last_n.append(float(reply.confidence or 0))
                        await asyncio.to_thread(app.state.processing_store.mark_status, message_id, "needs_review")

                except Exception as exc:
                    logger.exception("Thread processing error")
                    if claimed_message_id:
                        await _mark_processing_error(
                            service,
                            claimed_message_id,
                            thread_id,
                            f"unhandled:{type(exc).__name__}",
                        )

            await asyncio.sleep(poll_seconds)

        except asyncio.CancelledError:
            break
        except Exception:
            logger.exception("Poller error, sleeping before retry")
            await asyncio.sleep(10)


@app.get("/metrics")
def metrics(_auth: None = Depends(require_ops_auth)):
    if not os.path.exists(EVENTS_PATH):
        return {"events": 0, "auto_processed": 0, "needs_review": 0, "by_category": {}}

    auto_processed = 0
    needs_review = 0
    by_category = Counter()
    total = 0

    with open(EVENTS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total += 1
            try:
                evt = json.loads(line)
            except Exception:
                continue

            if evt.get("event") == "routed":
                cat = evt.get("category") or "UNKNOWN"
                by_category[cat] += 1
                if evt.get("auto_processed") is True:
                    auto_processed += 1
                else:
                    needs_review += 1

    return {
        "events": total,
        "auto_processed": auto_processed,
        "needs_review": needs_review,
        "by_category": dict(by_category),
        "events_path": EVENTS_PATH,
    }
