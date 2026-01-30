import os, json
import asyncio
import logging
import contextlib
import random
from logging.handlers import RotatingFileHandler
from typing import Dict, Any, List
from datetime import datetime

from collections import defaultdict, deque, Counter
from dataclasses import dataclass

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pythonjsonlogger import jsonlogger
from openai import OpenAI

from app.config import settings, load_client_bundle
from app.gmail_client import (
    get_gmail_service,
    ensure_label,
    search_unread_in_label,
    search_unread_all,
    get_thread,
    get_clean_body,
    create_draft_reply,
    modify_labels,
)
from app.llm import call_openai_with_retries, extract_customer_name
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
logger = logging.getLogger()
logger.setLevel(logging.INFO)
formatter = jsonlogger.JsonFormatter("%(asctime)s %(levelname)s %(name)s %(message)s")

console = logging.StreamHandler()
console.setFormatter(formatter)
logger.addHandler(console)

os.makedirs("logs", exist_ok=True)
file_handler = RotatingFileHandler("logs/app.log", maxBytes=5_000_000, backupCount=5)
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)

# ---------------------------
# App + OpenAI client
# ---------------------------
app = FastAPI(title="AISupportAgent")
client = OpenAI(api_key=settings.openai_api_key)

@app.get("/")
def root():
    return {
        "service": "AISupportAgent",
        "endpoints": [
            "/health",
            "/stats",
            "/queue/needs_review",
            "/queue/auto_processed",
            "/docs"
        ]
    }

# Confidence thresholds
CATEGORY_THRESHOLDS: Dict[str, float] = getattr(settings, "category_thresholds", {
    "REFUND": 0.90,
    "PAYMENT": 0.85,
    "ORDER_STATUS": 0.80,
    "GENERAL_QUESTION": 0.70,
    "GENERAL": 0.60,
})
GLOBAL_THRESHOLD: float = getattr(settings, "confidence_threshold", 0.80)

ALLOWED_CATEGORIES = {"REFUND", "ORDER_STATUS", "GENERAL_QUESTION", "PAYMENT", "GENERAL"}
CATEGORY_PRIORITY = ["REFUND", "PAYMENT", "ORDER_STATUS", "GENERAL_QUESTION", "GENERAL"]

SUPPORT_LABEL_NAME = getattr(settings, "support_label", "Support")

# ---------------------------
# Metrics
# ---------------------------
EVENTS_PATH = os.environ.get("EVENTS_PATH", "./data/events.jsonl")

def append_event(event: dict) -> None:
    os.makedirs(os.path.dirname(EVENTS_PATH), exist_ok=True)
    payload = {
        "ts": datetime.utcnow().isoformat() + "Z",
        **event,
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

@app.on_event("startup")
async def startup_client_config():
    app.state.metrics = Metrics()

    bundle = load_client_bundle()
    app.state.client_bundle = bundle
    app.state.category_thresholds = bundle.thresholds
    app.state.append_event = append_event

@app.get("/stats")
def stats():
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

def list_message_stubs_by_label(service, user, label_name: str, max_results: int = 25):
    q = f"label:{label_name} is:unread"
    resp = service.users().messages().list(userId=user, q=q, maxResults=max_results).execute()
    out = []
    for m in resp.get("messages", []) or []:
        full = service.users().messages().get(userId=user, id=m["id"], format="metadata",
                                              metadataHeaders=["Subject","From","Date"]).execute()
        headers = {h["name"]: h.get("value","") for h in full.get("payload",{}).get("headers",[])}
        out.append({
            "message_id": full.get("id"),
            "thread_id": full.get("threadId"),
            "subject": headers.get("Subject",""),
            "from": headers.get("From",""),
            "date": headers.get("Date",""),
        })
    return out

@app.get("/queue/needs_review")
def queue_needs_review(limit: int = 25):
    svc = app.state._gmail_service
    return {"items": list_message_stubs_by_label(svc, settings.gmail_user, app.state.needs_review_label_name, limit)}

@app.get("/queue/auto_processed")
def queue_auto_processed(limit: int = 25):
    svc = app.state._gmail_service
    return {"items": list_message_stubs_by_label(svc, settings.gmail_user, app.state.processed_label_name, limit)}

# ---------------------------
# Startup: ensure labels & start poller
# ---------------------------
@app.on_event("startup")
async def startup_gmail():
    service = get_gmail_service()
    app.state._gmail_service = service

    # ---------------------------
    # Label structure (nested)
    # ---------------------------
    support_root = SUPPORT_LABEL_NAME  # "Support"
    railief_root = f"{support_root}/Railief"
    categories_root = f"{support_root}/Categories"

    # Ensure top-level labels exist
    app.state.support_label_name = support_root
    app.state.support_label_id = ensure_label(service, settings.gmail_user, support_root)

    app.state.railief_label_name = railief_root
    app.state.railief_label_id = ensure_label(service, settings.gmail_user, railief_root)

    app.state.categories_label_name = categories_root
    app.state.categories_label_id = ensure_label(service, settings.gmail_user, categories_root)

    # Workflow labels under Support/Railief/*
    app.state.processed_label_name = f"{railief_root}/AUTO_PROCESSED"
    app.state.needs_review_label_name = f"{railief_root}/NEEDS_REVIEW"
    app.state.skipped_label_name = f"{railief_root}/AUTO_REPLY_SKIPPED"
    app.state.follow_up_label_name = f"{railief_root}/FOLLOW_UP"

    app.state.processed_label_id = ensure_label(service, settings.gmail_user, app.state.processed_label_name)
    app.state.needs_review_label_id = ensure_label(service, settings.gmail_user, app.state.needs_review_label_name)
    app.state.skipped_label_id = ensure_label(service, settings.gmail_user, app.state.skipped_label_name)
    app.state.follow_up_label_id = ensure_label(service, settings.gmail_user, app.state.follow_up_label_name)

    # Category labels under Support/Categories/*
    category_names = ["GENERAL", "GENERAL_QUESTION", "ORDER_STATUS", "PAYMENT", "REFUND"]
    app.state.category_label_ids = {}
    for cat in category_names:
        label_name = f"{categories_root}/{cat}"
        app.state.category_label_ids[cat] = ensure_label(service, settings.gmail_user, label_name)

    app.state.poll_task = asyncio.create_task(poller())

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


def _normalize_headers(hdrs: dict) -> dict:
    """Make headers case-insensitive for reliable matching."""
    return { (k or "").lower(): (v or "") for k, v in (hdrs or {}).items() }

# ---------------------------
# GPT classification (strict mapping)
# ---------------------------
def _strict_map_category(raw: str) -> str:
    if not raw:
        return "GENERAL"
    token = raw.strip().upper()
    if token in ALLOWED_CATEGORIES:
        return token

    # Regex fallback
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
        resp = client.chat.completions.create(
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
                        f"   { ' > '.join(CATEGORY_PRIORITY) }"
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
    poll_seconds = getattr(settings, "poll_seconds", 20)

    while True:
        try:
            unread_msgs = search_unread_all(service, settings.gmail_user, max_results=25)
            logger.info("Found unread messages", extra={"count": len(unread_msgs)})

            if not unread_msgs:
                await asyncio.sleep(poll_seconds)
                continue

            for msg in unread_msgs:
                message_id = msg["id"]
                thread_id = msg["threadId"]

                thread_ctx = get_thread(service, settings.gmail_user, thread_id)

                if not getattr(thread_ctx, "messages", None):
                    logger.warning("Thread %s had no messages", thread_id)
                    continue

                last_msg = thread_ctx.messages[-1]

                # ---------------------------
                # SUPPORT SCOPE CHECK
                # If this thread has ever been labeled Support/Railief/Categories,
                # treat any new unread message in it as Support (even if Gmail didn't label it).
                # ---------------------------
                support_id = app.state.support_label_id
                railief_id = app.state.railief_label_id
                categories_id = app.state.categories_label_id

                thread_is_support = any(
                    (support_id in (getattr(m, "label_ids", []) or [])) or
                    (railief_id in (getattr(m, "label_ids", []) or [])) or
                    (categories_id in (getattr(m, "label_ids", []) or []))
                    for m in thread_ctx.messages
                )

                if not thread_is_support:
                    # Not a support thread (ignore)
                    continue

                # Ensure the newest message is under Support so future searches/visibility are consistent
                if support_id not in (getattr(last_msg, "label_ids", []) or []):
                    modify_labels(
                        service,
                        settings.gmail_user,
                        last_msg.message_id,
                        add_labels=[support_id],
                    )

                # ---------------------------
                # FIRST-RESPONSE-ONLY: follow-up routing
                # If Railief already handled this thread, do NOT draft again.
                # ---------------------------
                handled_label_ids = {
                    app.state.processed_label_id,
                    app.state.needs_review_label_id,
                    app.state.skipped_label_id,
                    app.state.follow_up_label_id,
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
                        extra={"thread_id": thread_id, "reason": reason, "message_id": last_msg.message_id},
                    )

                    modify_labels(
                        service,
                        settings.gmail_user,
                        last_msg.message_id,
                        add_labels=[
                            app.state.support_label_id,
                            app.state.railief_label_id,
                            app.state.follow_up_label_id,
                            app.state.needs_review_label_id,
                        ],
                        remove_labels=["UNREAD"],
                    )
                    continue

                # Skip self sent messages
                if settings.gmail_user.lower() in (getattr(last_msg, "from_email", "") or "").lower():
                    logger.info("Skipping message from self", extra={"message_id": last_msg.message_id})
                    continue

                # --- Normalize and extract ---
                headers = _normalize_headers(getattr(last_msg, "headers", {}) or {})
                subject = headers.get("subject", "")
                full_body_text = get_clean_body(service, settings.gmail_user, message_id)

                # Hard stop guardrails
                subject_text = subject or ""
                body_text = full_body_text or ""

                combined_text = f"{subject_text}\n{body_text}".strip()
                result, reason = detect_sensitive_reason(combined_text)

                # HARD STOP: skip draft entirely
                if result is True:
                    logger.warning(
                        "Hard-stop triggered; skipping draft",
                        extra={"thread_id": thread_id, "reason": reason},
                    )

                    modify_labels(
                        service,
                        settings.gmail_user,
                        last_msg.message_id,
                        add_labels=[
                            app.state.support_label_id,
                            app.state.railief_label_id,
                            app.state.needs_review_label_id,
                            app.state.skipped_label_id,
                        ],
                        remove_labels=["UNREAD"],
                    )
                    continue

                # REVIEW ONLY: allow draft, but never auto-process
                force_needs_review = (result == "REVIEW_ONLY")

                # --- Auto-responder detection (more robust) ---
                detected = looks_like_auto_responder(headers, subject=subject, body=full_body_text)

                # Conservative extra patterns
                if not detected:
                    subj_lower = (subject or "").lower()
                    body_lower = (full_body_text or "").lower()

                    if any(p in subj_lower for p in ["out of office", "automatic reply", "autoreply", "ooo", "vacation responder"]):
                        detected = True
                    elif any(p in body_lower for p in ["this is an automated message", "mailbox is not monitored", "i will return on"]):
                        detected = True

                logger.info("Auto-responder check", extra={"detected": bool(detected), "subject": subject[:160]})

                if detected:
                    modify_labels(
                        service,
                        settings.gmail_user,
                        last_msg.message_id,
                        add_labels=[
                            app.state.support_label_id,
                            app.state.railief_label_id,
                            app.state.skipped_label_id,
                            app.state.processed_label_id,
                        ],
                        remove_labels=["UNREAD"],
                    )
                    # --- Metrics: count skipped auto-responders ---
                    if hasattr(app.state, "metrics") and app.state.metrics:
                        app.state.metrics.skipped_autoresponder += 1
                    logger.info("Skipping auto-responder", extra={"message_id": last_msg.message_id})
                    continue

                # Categorize + apply category label
                category = await categorize_email_gpt(subject + "\n\n" + full_body_text)
                if category not in ALLOWED_CATEGORIES:
                    category = "GENERAL"
                logger.info("Email categorized", extra={"category": category})

                app.state.append_event({
                    "event": "categorized",
                    "thread_id": thread_id,
                    "category": category,
                })

                # --- Metrics: per-category count ---
                if hasattr(app.state, "metrics") and app.state.metrics:
                    app.state.metrics.category_counts[category] += 1

                try:
                    category_label_id = getattr(app.state, "category_label_ids", {}).get(category)
                    if category_label_id:
                        modify_labels(
                            service,
                            settings.gmail_user,
                            last_msg.message_id,
                            add_labels=[
                                app.state.support_label_id,
                                app.state.categories_label_id,
                                category_label_id,
                            ],
                            remove_labels=["UNREAD"],
                        )
                except Exception:
                    logger.exception("Failed to apply category label")

                # Name extraction (signature/header/GPT fallback)
                customer_name = extract_customer_name(subject, full_body_text) or ""
                logger.info("Extracted name", extra={"customer_name": customer_name})

                # Generate reply draft with confidence
                try:
                    reply: LLMReply = call_openai_with_retries(
                        thread_ctx,
                        name=customer_name,
                        client_bundle=getattr(app.state, "client_bundle", None),
                        category=category,
                    )
                except Exception:
                    logger.exception("LLM failed for thread %s", thread_ctx.thread_id)
                    continue

                app.state.append_event({
                    "event": "drafted",
                    "thread_id": thread_id,
                    "category": category,
                    "confidence": reply.confidence,
                    "ask_human": reply.ask_human,
                    "policy_keys_used": getattr(reply, "policy_keys_used", []),
                })

                # Category-aware thresholding (per-client)
                thresholds = getattr(app.state, "category_thresholds", {}) or {}
                required = float(thresholds.get(category, getattr(settings, "confidence_threshold", 0.80)))
                meets_threshold = (reply.confidence or 0.0) >= required

                if force_needs_review:
                    meets_threshold = False

                # ask_human overrides thresholds (always force review)
                if getattr(reply, "ask_human", False):
                    meets_threshold = False

                decision = {
                    "thread_id": thread_id,
                    "message_id": last_msg.message_id,
                    "category": category,
                    "required_confidence": required,
                    "safe_to_draft": bool(meets_threshold),
                    "customer_name": customer_name,
                    "reply_confidence": reply.confidence,
                }
                # Include a trimmed version of the reply in logs to avoid huge payloads
                try:
                    decision["reply_preview"] = (reply.reply_text or "")[:320]
                except Exception:
                    pass

                logger.info("Decision", extra=decision)

                # Create draft and label based on confidence
                try:
                    draft = create_draft_reply(
                        service, settings.gmail_user, thread_ctx, reply.reply_text, footer
                    )
                    if meets_threshold:
                        app.state.append_event({
                            "event": "routed",
                            "thread_id": thread_id,
                            "category": category,
                            "auto_processed": True,
                            "confidence": reply.confidence,
                            "ask_human": reply.ask_human,
                        })

                        modify_labels(
                            service,
                            settings.gmail_user,
                            last_msg.message_id,
                            add_labels=[
                                app.state.support_label_id,
                                app.state.railief_label_id,
                                app.state.processed_label_id,
                            ],
                            remove_labels=["UNREAD"],
                        )
                        logger.info("Draft created", extra={"draft_id": draft.get("id"), "route": "AUTO_PROCESSED"})
                        # --- Metrics: processed / confidence / route ---
                        if hasattr(app.state, "metrics") and app.state.metrics:
                            app.state.metrics.processed_total += 1
                            app.state.metrics.auto_processed_total += 1
                            try:
                                app.state.metrics.confidence_last_n.append(float(reply.confidence or 0))
                            except Exception:
                                pass
                    else:
                        app.state.append_event({
                            "event": "routed",
                            "thread_id": thread_id,
                            "category": category,
                            "auto_processed": False,
                            "confidence": reply.confidence,
                            "ask_human": reply.ask_human,
                        })

                        modify_labels(
                            service,
                            settings.gmail_user,
                            last_msg.message_id,
                            add_labels=[
                                app.state.support_label_id,
                                app.state.railief_label_id,
                                app.state.needs_review_label_id,
                            ],
                            remove_labels=["UNREAD"],
                        )
                        logger.info("Draft created", extra={"draft_id": draft.get("id"), "route": "NEEDS_REVIEW"})
                        # --- Metrics: processed / confidence / route ---
                        if hasattr(app.state, "metrics") and app.state.metrics:
                            app.state.metrics.processed_total += 1
                            app.state.metrics.needs_review_total += 1
                            try:
                                app.state.metrics.confidence_last_n.append(float(reply.confidence or 0))
                            except Exception:
                                pass
                except Exception:
                    logger.exception("Failed to label & create draft")

            await asyncio.sleep(poll_seconds)

        except asyncio.CancelledError:
            break
        except Exception:
            logger.exception("Poller error, sleeping before retry")
            await asyncio.sleep(10)

async def retry_async(func, *args, retries=3, base=0.5, **kwargs):
    for attempt in range(retries):
        try:
            return await func(*args, **kwargs) if asyncio.iscoroutinefunction(func) else func(*args, **kwargs)
        except Exception as e:
            if attempt == retries - 1:
                raise
            sleep = base * (2 ** attempt) + random.uniform(0, 0.25)
            logger.warning("Retrying after error", extra={"error": str(e), "attempt": attempt + 1, "sleep": round(sleep,2)})
            await asyncio.sleep(sleep)

@app.get("/metrics")
def metrics():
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
