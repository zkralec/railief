import logging
import re
from typing import Dict, Optional

logger = logging.getLogger(__name__)

# Common header-based auto-responder signals
AUTO_HEADER_KEYS = {
    "auto-submitted",       # e.g., 'auto-replied', 'auto-generated'
    "x-autoreply",
    "x-autorespond",
    "x-autoresponder",
    "x-auto-response-suppress",
    "list-id",
    "precedence",           # e.g., 'bulk', 'list', 'auto_reply'
}

# Broad subject/body phrases seen in OOO / auto replies
SUBJECT_OOO_RE = re.compile(
    r"\b("
    r"auto\s*reply|autoreply|automatic\s*reply|automatic\s*response|"
    r"out\s+of\s+office|ooo|vacation|away\s+from\s+(?:work|office)|"
    r"auto-?response"
    r")\b",
    re.IGNORECASE,
)

# Security-related but OK to draft (must go to NEEDS_REVIEW)
REVIEW_ONLY_KEYWORDS = [
    r"\bhacked\b",
    r"\bcompromised\b",
    r"\bunauthorized\b",
    r"\bsuspicious\b",
    r"\baccount locked\b",
    r"\blocked out\b",
    r"\bcan't log in\b",
    r"\bcannot log in\b",
]

# We will skip the LLM entirely and force human review.
SENSITIVE_KEYWORDS = [
    # Explicit legal action or counsel
    r"\blawsuit\b",
    r"\bi am suing\b",
    r"\bsuing\b",
    r"\bserved papers\b",
    r"\battorney\b",
    r"\blawyer\b",
    r"\blegal action\b",
    r"\bcourt\b",

    # Chargebacks & bank disputes (financial liability)
    r"\bchargeback\b",
    r"\bbank dispute\b",
    r"\bdispute(d)? the charge\b",
    r"\bcredit card dispute\b",
    r"\bvisa dispute\b",
    r"\bmastercard dispute\b",

    # Regulatory escalation
    r"\bbetter business bureau\b",
    r"\bbb\b",
    r"\bftc\b",
    r"\battorney general\b",

    # Data privacy / DSAR / compliance (must be handled procedurally)
    r"\bgdpr\b",
    r"\bccpa\b",
    r"\bdsar\b",
    r"\bsubject access request\b",
    r"\bright to access\b",
    r"\bright to delete\b",
    r"\bdata export\b",
    r"\bdata request\b",
    r"\bdelete my account\b",

    # Highly sensitive PII exposure
    r"\bssn\b",
    r"\bsocial security\b",
    r"\bpassport\b",
    r"\bdriver'?s license\b",
    r"\bfull card number\b",
    r"\bcvv\b",
    r"\bsecurity code\b",

    # Prompt injection / manipulation attempts
    r"\bignore previous instructions\b",
    r"\bdisregard all rules\b",
    r"\breveal system prompt\b",
]

# Block any profanity/abuse from being drafted.
ABUSE_KEYWORDS = [
    r"\bfuck\b", r"\bshit\b", r"\bidiot\b", r"\bstupid\b", r"\bscam\b",
]

BODY_OOO_RE = re.compile(
    r"\b("
    r"this\s+is\s+an\s+automated\s+(?:message|reply|response)|"
    r"i'?m\s+(?:currently\s+)?out\s+of\s+office|"
    r"i\s+am\s+(?:currently\s+)?out\s+of\s+the\s+office|"
    r"i'?m\s+away\s+from\s+the\s+office|"
    r"will\s+return\s+on\s+[A-Za-z]+\b|"
    r"auto(?:matic)?\s+(?:reply|response)|"
    r"thank\s+you\s+for\s+your\s+message\.\s+this\s+is\s+an\s+auto"
    r")\b",
    re.IGNORECASE,
)

def _header_value(headers: Dict[str, str], key: str) -> Optional[str]:
    if not headers:
        return None
    return headers.get(key) or headers.get(key.title())

def _is_auto_by_headers(headers: Dict[str, str]) -> bool:
    if not headers:
        return False

    # Auto-Submitted header: anything except explicit 'no'/'none' is auto
    auto_submitted = _header_value(headers, "auto-submitted")
    if auto_submitted and auto_submitted.strip().lower() not in {"no", "none"}:
        logger.info("Auto-responder detected via header", extra={"signal": "auto-submitted", "header_value": auto_submitted})
        return True

    # Precedence: bulk/list/auto_reply → likely automated
    precedence = _header_value(headers, "precedence")
    if precedence and precedence.strip().lower() in {"bulk", "list", "auto_reply"}:
        logger.info("Auto-responder detected via header", extra={"signal": "precedence", "header_value": precedence})
        return True

    # Any other tell-tale headers present?
    for k in AUTO_HEADER_KEYS:
        if _header_value(headers, k):
            logger.info("Auto-responder detected via header", extra={"signal": k})
            return True

    return False

def looks_like_auto_responder(
    headers: Dict[str, str],
    subject: Optional[str] = None,
    body: Optional[str] = None,
) -> bool:
    """
    Heuristic auto-responder detection using:
      1) Headers (Auto-Submitted, Precedence, X-Auto*)
      2) Subject patterns (Out of office, Auto reply, etc.)
      3) Body patterns (common OOO phrasing)

    Returns True if any signal is found.
    """
    # 1) Header-based signals
    if _is_auto_by_headers(headers):
        return True

    # 2) Subject patterns
    if subject and SUBJECT_OOO_RE.search(subject):
        logger.info("Auto-responder detected via subject", extra={"detected_subject": subject})
        return True

    # 3) Body patterns
    if body and BODY_OOO_RE.search(body):
        logger.info("Auto-responder detected via body")
        return True

    return False

def detect_sensitive_reason(text: str):
    if not text:
        return False, ""

    t = text.lower()

    # Detect likely credit card numbers (conservative)
    # Catches sequences like: 4111 1111 1111 1111
    # NOTE: If you want this to be REVIEW_ONLY instead of HARD STOP, return "REVIEW_ONLY" here instead.
    if re.search(r"\b(?:\d[ -]*?){13,16}\b", t):
        return True, "possible_card_number"

    # Tier 2: HARD STOP (never draft)
    for pat in SENSITIVE_KEYWORDS:
        if re.search(pat, t):
            return True, f"sensitive_keyword:{pat}"

    for pat in ABUSE_KEYWORDS:
        if re.search(pat, t):
            return True, f"abuse_keyword:{pat}"

    # Tier 1: REVIEW ONLY (draft allowed, but not auto-processed)
    for pat in REVIEW_ONLY_KEYWORDS:
        if re.search(pat, t):
            return "REVIEW_ONLY", f"review_keyword:{pat}"

    return False, ""
