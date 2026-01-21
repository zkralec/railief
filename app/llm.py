import json
import logging
import re
import time
from typing import Optional, Dict, Any, List

from openai import OpenAI
from pydantic import ValidationError

from app.config import settings, ClientBundle
from app.schemas import ThreadContext, LLMReply

logger = logging.getLogger(__name__)
client = OpenAI(api_key=settings.openai_api_key)

AGENT_NAMES = {"zachary", "zach", "kralec zachary", "zachary kralec"}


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


def call_openai_with_retries(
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
        "You are AISupportAgent, a careful customer support drafting assistant.\n"
        "Draft a reply that a human support rep will review and send.\n\n"
        "Hard rules:\n"
        "1) Do NOT invent policies, timelines, prices, or account/order details.\n"
        "2) Use ONLY the provided company knowledge when referencing policies.\n"
        "3) If you lack info needed to answer, set ask_human=true.\n"
        "4) Return ONLY valid JSON. No markdown. No extra text.\n\n"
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
        f"Allowed company knowledge:\n{knowledge_text or '(none)'}\n\n"
        "Conversation:\n"
        f"{conversation_text}\n"
    )

    last_err: Optional[Exception] = None

    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(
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

        time.sleep(1.5 * attempt)

    raise RuntimeError(f"OpenAI API failed after {max_retries} retries. Last error: {last_err}")
