from __future__ import annotations
from typing import List, Optional, Dict, Any
import os
import base64
import logging
import re
from email.mime.text import MIMEText
from bs4 import BeautifulSoup
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from app.config import settings
from app.schemas import EmailMessage, ThreadContext

SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.modify",
    "https://www.googleapis.com/auth/gmail.compose",
]

logger = logging.getLogger(__name__)


def _get_creds() -> Credentials:
    creds_path = settings.google_token_path
    creds = None
    if os.path.exists(creds_path):
        creds = Credentials.from_authorized_user_file(creds_path, SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(settings.google_credentials_path, SCOPES)
            creds = flow.run_local_server(port=0)
        with open(creds_path, "w") as f:
            f.write(creds.to_json())
    return creds


def get_gmail_service():
    creds = _get_creds()
    service = build("gmail", "v1", credentials=creds, cache_discovery=False)
    return service


def ensure_label(service, user_id: str, label_name: str) -> str:
    try:
        labels = service.users().labels().list(userId=user_id).execute()
        for l in labels.get("labels", []):
            if l.get("name") == label_name:
                return l.get("id")
        label_body = {
            "name": label_name,
            "labelListVisibility": "labelShow",
            "messageListVisibility": "show",
        }
        created = service.users().labels().create(userId=user_id, body=label_body).execute()
        return created.get("id")
    except HttpError:
        logger.exception("Failed to ensure label %s", label_name)
        raise


def search_unread_in_label(service, user_id: str, label_name: str) -> List[Dict[str, str]]:
    support_label_id = ensure_label(service, user_id, label_name)
    try:
        res = service.users().messages().list(
            userId=user_id,
            labelIds=["UNREAD", support_label_id],
            q=(
                f'-from:{settings.gmail_user} '
                f'-subject:"out of office" '
                f'-from:mailer-daemon '
                f'-label:{settings.processed_label} '
                f'-label:{settings.needs_review_label}'
            ),
        ).execute()
        return res.get("messages", []) or []
    except HttpError:
        logger.exception("Error searching unread messages")
        return []


def search_unread_all(service, user_id: str, max_results: int = 25) -> List[Dict[str, str]]:
    """
    Fetch unread messages across the mailbox (not limited to Support label).
    We filter out obvious noise (mailer-daemon, etc.). Railief will decide
    if a message belongs to Support by checking the thread labels.
    """
    try:
        res = service.users().messages().list(
            userId=user_id,
            labelIds=["UNREAD"],
            maxResults=max_results,
            q=(
                f'-from:{settings.gmail_user} '
                f'-from:mailer-daemon '
                f'-subject:"out of office" '
            ),
        ).execute()
        return res.get("messages", []) or []
    except HttpError:
        logger.exception("Error searching unread messages (all)")
        return []


def get_thread(service, user_id: str, thread_id: str, last_n: int = 5) -> ThreadContext:
    try:
        thread = service.users().threads().get(userId=user_id, id=thread_id, format="full").execute()
        msgs = thread.get("messages", [])[-last_n:]
        parsed = []
        for m in msgs:
            payload = m.get("payload", {})
            headers = {h["name"].lower(): h.get("value") for h in payload.get("headers", [])}
            from_email = headers.get("from", "")
            to_email = headers.get("to", "")
            subject = headers.get("subject")
            snippet = m.get("snippet")
            label_ids = m.get("labelIds", []) or []
            parsed.append(
                EmailMessage(
                    message_id=m.get("id"),
                    thread_id=m.get("threadId"),
                    from_email=from_email,
                    to_email=[to_email] if to_email else [],
                    subject=subject,
                    date=headers.get("date"),
                    snippet=snippet,
                    headers=headers,
                    label_ids=label_ids,
                    is_internal=False,
                )
            )
        return ThreadContext(thread_id=thread_id, messages=parsed)
    except HttpError:
        logger.exception("Failed to fetch thread %s", thread_id)
        raise


def get_message(service, user_id: str, message_id: str) -> Dict[str, Any]:
    try:
        msg = service.users().messages().get(userId=user_id, id=message_id, format="full").execute()
        return msg
    except HttpError:
        logger.exception("Failed to fetch message %s", message_id)
        raise


def extract_email_body_from_parts(parts: List[Dict[str, Any]]) -> str:
    body_text = ""
    for part in parts:
        mime_type = part.get("mimeType")
        data = part.get("body", {}).get("data")
        if mime_type == "text/plain" and data:
            body_text += base64.urlsafe_b64decode(data).decode("utf-8", errors="ignore")
        elif mime_type == "text/html" and data:
            html = base64.urlsafe_b64decode(data).decode("utf-8", errors="ignore")
            soup = BeautifulSoup(html, "html.parser")
            body_text += soup.get_text(separator="\n")
        if "parts" in part:
            body_text += extract_email_body_from_parts(part["parts"])
    return body_text


def get_clean_body(service, user_id: str, message_id: str) -> str:
    """Return the cleaned full email body as text."""
    msg = get_message(service, user_id, message_id)
    payload = msg.get("payload", {})
    body = ""

    if "parts" in payload:
        body = extract_email_body_from_parts(payload["parts"])
    else:
        data = payload.get("body", {}).get("data")
        if data:
            body = base64.urlsafe_b64decode(data).decode("utf-8", errors="ignore")

    # Strip common signature delimiters and reply lines
    body = re.split(r"On .* wrote:", body)[0]
    body = re.split(r"--\s*", body)[0]
    return body.strip()


def create_draft_reply(service, user_id: str, thread: ThreadContext, reply_text: str, footer: str) -> Dict[str, Any]:
    last_msg = thread.messages[-1]
    subject = last_msg.subject or ""
    if not subject.lower().startswith("re:"):
        subject = f"Re: {subject}" if subject else "Re:"

    full_body = reply_text + "\n\n" + footer

    mime = MIMEText(full_body)
    mime["to"] = last_msg.from_email
    mime["from"] = settings.gmail_user
    mime["subject"] = subject
    in_reply_to = last_msg.headers.get("message-id") if getattr(last_msg, "headers", None) else None
    mime["In-Reply-To"] = in_reply_to or last_msg.message_id

    raw = base64.urlsafe_b64encode(mime.as_bytes()).decode()
    body = {"message": {"raw": raw, "threadId": thread.thread_id}}
    try:
        draft = service.users().drafts().create(userId=user_id, body=body).execute()
        return draft
    except HttpError:
        logger.exception("Failed to create draft for thread %s", thread.thread_id)
        raise


def modify_labels(
    service,
    user_id: str,
    message_id: str,
    add_labels: Optional[List[str]] = None,
    remove_labels: Optional[List[str]] = None,
) -> Dict[str, Any]:
    body = {}
    if add_labels:
        body["addLabelIds"] = add_labels
    if remove_labels:
        body["removeLabelIds"] = remove_labels
    try:
        res = service.users().messages().modify(userId=user_id, id=message_id, body=body).execute()
        return res
    except HttpError:
        logger.exception("Failed to modify labels for message %s", message_id)
        raise
