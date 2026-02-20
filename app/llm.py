import json
import logging
import re
import asyncio
from datetime import datetime
from typing import Optional, Dict, Any, List
from zoneinfo import ZoneInfo

from openai import AsyncOpenAI
from pydantic import ValidationError

from app.config import settings, ClientBundle
from app.schemas import ThreadContext, LLMReply

logger = logging.getLogger(__name__)
client = AsyncOpenAI(
    api_key=settings.openai_api_key,
    timeout=settings.openai_timeout_seconds,
)

AGENT_NAMES = {"zachary", "zach", "kralec zachary", "zachary kralec"}

_DAY_TO_INDEX = {
    "mon": 0,
    "monday": 0,
    "tue": 1,
    "tues": 1,
    "tuesday": 1,
    "wed": 2,
    "wednesday": 2,
    "thu": 3,
    "thur": 3,
    "thurs": 3,
    "thursday": 3,
    "fri": 4,
    "friday": 4,
    "sat": 5,
    "saturday": 5,
    "sun": 6,
    "sunday": 6,
}


def _strip_code_fences(s: str) -> str:
    s = (s or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\n?", "", s).strip()
        s = re.sub(r"\n?```$", "", s).strip()
    return s


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


def _to_minutes(hour: int, minute: int, ampm: str) -> int:
    hour = int(hour)
    minute = int(minute)
    ampm = (ampm or "").lower()
    if ampm == "pm" and hour != 12:
        hour += 12
    if ampm == "am" and hour == 12:
        hour = 0
    return hour * 60 + minute


def _parse_support_hours(schedule: str) -> Optional[tuple[set[int], int, int]]:
    if not schedule:
        return None

    text = schedule.strip()
    if not text:
        return None

    day_range = re.search(
        r"(?i)\b(mon(?:day)?|tue(?:s|sday)?|wed(?:nesday)?|thu(?:r|rs|rsday)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?)\b"
        r"\s*(?:-|–|to)\s*"
        r"\b(mon(?:day)?|tue(?:s|sday)?|wed(?:nesday)?|thu(?:r|rs|rsday)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?)\b",
        text,
    )
    if not day_range:
        return None

    start_day = _DAY_TO_INDEX.get(day_range.group(1).lower())
    end_day = _DAY_TO_INDEX.get(day_range.group(2).lower())
    if start_day is None or end_day is None:
        return None

    if start_day <= end_day:
        days = set(range(start_day, end_day + 1))
    else:
        days = set(list(range(start_day, 7)) + list(range(0, end_day + 1)))

    time_range = re.search(
        r"(?i)\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b\s*(?:-|–|to)\s*\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b",
        text,
    )
    if not time_range:
        return None

    start_min = _to_minutes(
        int(time_range.group(1)),
        int(time_range.group(2) or 0),
        time_range.group(3),
    )
    end_min = _to_minutes(
        int(time_range.group(4)),
        int(time_range.group(5) or 0),
        time_range.group(6),
    )
    return days, start_min, end_min


def _format_local_timestamp(dt: datetime) -> str:
    day_num = dt.day
    return dt.strftime(f"%A, %B {day_num}, %Y %I:%M %p %Z")


def get_support_time_context(
    knowledge: Dict[str, Any],
    timezone_name: str,
    now: Optional[datetime] = None,
) -> Dict[str, str]:
    support_hours = ""
    if isinstance(knowledge, dict):
        support_hours = str(knowledge.get("support_hours") or "").strip()

    try:
        tz = ZoneInfo(timezone_name or "America/New_York")
    except Exception:
        tz = ZoneInfo("America/New_York")

    local_now = now.astimezone(tz) if now else datetime.now(tz)

    within = "UNKNOWN"
    parsed = _parse_support_hours(support_hours)
    if parsed:
        valid_days, start_min, end_min = parsed
        minute_of_day = local_now.hour * 60 + local_now.minute
        day_match = local_now.weekday() in valid_days
        if day_match:
            if start_min <= end_min:
                is_within = start_min <= minute_of_day < end_min
            else:
                is_within = minute_of_day >= start_min or minute_of_day < end_min
        else:
            is_within = False
        within = "YES" if is_within else "NO"

    return {
        "now_local": _format_local_timestamp(local_now),
        "timezone": str(local_now.tzname() or timezone_name or "America/New_York"),
        "support_hours": support_hours or "(not provided)",
        "within_support_hours_now": within,
    }


def extract_customer_name(subject: Optional[str], body: Optional[str]) -> str:
    # Keep your current logic if you already have one; this is a safe fallback.
    text = f"{subject or ''}\n{body or ''}".strip()
    if not text:
        return ""

    # Look for common sign-offs
    m = re.search(r"(?:thanks|thank you|regards|sincerely|best),?\s*\n\s*([A-Z][a-z]+)", text, re.IGNORECASE)
    if m:
        name = m.group(1).strip()
        if name.lower() not in AGENT_NAMES:
            return name

    # Fallback: first capitalized word after "I'm" / "I am"
    m = re.search(r"\b(?:i am|i'm)\s+([A-Z][a-z]+)\b", text)
    if m:
        name = m.group(1).strip()
        if name.lower() not in AGENT_NAMES:
            return name

    return ""


def _build_conversation_text(thread_ctx: ThreadContext) -> str:
    # Keep it short and structured
    parts: List[str] = []
    for msg in thread_ctx.messages[-8:]:
        subj = (msg.subject or "").strip()
        frm = (msg.from_email or "").strip()
        snippet = (msg.snippet or "").strip()
        parts.append(f"FROM: {frm}\nSUBJECT: {subj}\nMESSAGE:\n{snippet}\n")
    return "\n---\n".join(parts).strip()


async def call_openai_with_retries(
    thread_ctx: ThreadContext,
    name: Optional[str] = None,
    max_retries: int = 3,
    client_bundle: Optional[ClientBundle] = None,
    category: Optional[str] = None,
) -> LLMReply:
    conversation_text = _build_conversation_text(thread_ctx)

    # Greeting is controlled by us (not the model)
    customer_name = (name or "").strip()
    greeting = "Hello,"
    if customer_name and customer_name.lower() not in AGENT_NAMES:
        greeting = f"Hi {customer_name},"
    if greeting.lower().startswith("hi") and conversation_text.lower().startswith(("hey", "hi")):
        greeting = "Hello,"


    # Client-specific knowledge + signature
    company_name = client_bundle.company_name if client_bundle else ""
    signature = client_bundle.support_signature if client_bundle else ""
    knowledge: Dict[str, Any] = client_bundle.knowledge if client_bundle else {}
    timezone_name = (client_bundle.timezone if client_bundle else "America/New_York") or "America/New_York"
    time_context = get_support_time_context(knowledge, timezone_name)

    knowledge_lines = []
    if isinstance(knowledge, dict):
        for k, v in knowledge.items():
            knowledge_lines.append(f"- {k}: {v}")
    knowledge_text = "\n".join(knowledge_lines).strip()

    signoff = ""
    if signature.strip():
        sig = signature.strip()
        if not sig.startswith("\n"):
            sig = "\n\n" + sig
        signoff = sig

    system_prompt = (
        "You are Railief, a careful customer support drafting assistant.\n"
        "Draft a reply that a human support rep will review and send.\n\n"
        "Hard rules:\n"
        "1) Do NOT invent policies, timelines, prices, or account/order details.\n"
        "2) Use ONLY the provided company knowledge when referencing policies.\n"
        "3) If you lack info needed to answer, set ask_human=true.\n"
        "4) Return ONLY valid JSON. No markdown. No extra text.\n\n"
        "5) Use the support-time context below when mentioning business hours.\n"
        "   If within_support_hours_now=YES, do NOT tell the customer to wait for business hours.\n\n"
        "Output JSON format:\n"
        "{\n"
        '  "body": string,\n'
        '  "confidence": number,\n'
        '  "ask_human": boolean,\n'
        '  "tags": [string],\n'
        '  "policy_keys_used": [string]\n'
        "}\n"
        "\nNotes:\n"
        "- body must NOT include greeting or sign-off.\n"
        "- confidence should reflect how safe/complete the reply is.\n"
        "- policy_keys_used must be a subset of the knowledge keys you used.\n"
    )

    user_prompt = (
        f"Category: {category or 'UNKNOWN'}\n"
        f"Company: {company_name or '(not provided)'}\n\n"
        "Support-time context:\n"
        f"- Local current time: {time_context['now_local']}\n"
        f"- Support timezone: {time_context['timezone']}\n"
        f"- Configured support hours: {time_context['support_hours']}\n"
        f"- Within support hours now: {time_context['within_support_hours_now']}\n\n"
        f"Allowed company knowledge:\n{knowledge_text or '(none)'}\n\n"
        "Conversation:\n"
        f"{conversation_text}\n"
    )

    last_err: Optional[Exception] = None

    for attempt in range(1, max_retries + 1):
        try:
            resp = await client.chat.completions.create(
                model=settings.openai_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.2,
            )

            raw = _strip_code_fences(resp.choices[0].message.content or "")
            data = json.loads(raw)

            body = str(data.get("body", "")).strip()
            conf = _safe_float(data.get("confidence", 0.0), default=0.0)
            conf = max(0.0, min(1.0, conf))
            ask_human = bool(data.get("ask_human", False))

            tags_raw = data.get("tags") or []
            if not isinstance(tags_raw, list):
                tags_raw = [str(tags_raw)]
            tags = [str(t) for t in tags_raw][:10]

            used_raw = data.get("policy_keys_used") or []
            if not isinstance(used_raw, list):
                used_raw = [str(used_raw)]
            policy_keys_used = [str(k) for k in used_raw][:10]

            final_text = f"{greeting}\n\n{body}{signoff}"

            reply = LLMReply(
                reply_text=final_text,
                confidence=conf,
                ask_human=ask_human,
                tags=tags,
                policy_keys_used=policy_keys_used,
            )

            logger.info(
                "LLM reply created",
                extra={
                    "category": category,
                    "confidence": reply.confidence,
                    "ask_human": reply.ask_human,
                    "tags": reply.tags,
                    "policy_keys_used": reply.policy_keys_used,
                },
            )
            return reply

        except (json.JSONDecodeError, ValidationError) as e:
            last_err = e
            logger.error(f"LLM returned invalid JSON on attempt {attempt}: {e}", exc_info=True)
        except Exception as e:
            last_err = e
            logger.error(f"OpenAI call failed on attempt {attempt}: {e}", exc_info=True)

        await asyncio.sleep(1.5 * attempt)

    raise RuntimeError(f"OpenAI API failed after {max_retries} retries. Last error: {last_err}")
