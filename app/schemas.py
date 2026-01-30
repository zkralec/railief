from pydantic import BaseModel, Field
from typing import List, Optional, Dict


class EmailMessage(BaseModel):
    message_id: str
    thread_id: str
    from_email: str
    to_email: List[str]
    subject: Optional[str]
    date: Optional[str]
    snippet: Optional[str]
    headers: Dict[str, str] = Field(default_factory=dict)
    label_ids: List[str] = Field(default_factory=list)
    is_internal: bool = False


class ThreadContext(BaseModel):
    thread_id: str
    messages: List[EmailMessage]


class LLMReply(BaseModel):
    reply_text: str = Field(..., max_length=1800)
    confidence: float = Field(..., ge=0.0, le=1.0)
    tags: List[str] = Field(default_factory=list)
    ask_human: bool = False
    policy_keys_used: List[str] = Field(default_factory=list)
    citations: Optional[List[str]] = None
