from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, Literal

import yaml
from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()

DEFAULT_CATEGORY_THRESHOLDS: Dict[str, float] = {
    "REFUND": 0.85,
    "PAYMENT": 0.85,
    "ORDER_STATUS": 0.70,
    "GENERAL_QUESTION": 0.65,
    "GENERAL": 0.60,
}

SUPPORTED_CATEGORIES = set(DEFAULT_CATEGORY_THRESHOLDS.keys())

@dataclass(frozen=True)
class ClientBundle:
    client_id: str
    root_dir: str
    config: Dict[str, Any]
    thresholds: Dict[str, float]
    knowledge: Dict[str, Any]

    @property
    def company_name(self) -> str:
        return str(self.config.get("company_name") or "")

    @property
    def support_signature(self) -> str:
        return str(self.config.get("support_signature") or "")

    @property
    def timezone(self) -> str:
        return str(self.config.get("timezone") or "America/New_York")


def _read_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML must be a mapping at {path}")
    return data


def _read_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"JSON must be an object at {path}")
    return data


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # OpenAI
    openai_api_key: str = Field(..., env="OPENAI_API_KEY")
    openai_model: str = Field("gpt-4.1-nano", env="OPENAI_MODEL")
    openai_timeout_seconds: int = Field(30, env="OPENAI_TIMEOUT_SECONDS")

    # Gmail / polling
    gmail_user: str = Field(..., env="GMAIL_USER")
    poll_seconds: int = Field(120, env="POLL_SECONDS")
    poll_max_results: int = Field(25, env="POLL_MAX_RESULTS")
    support_label: str = Field("Support", env="SUPPORT_LABEL")
    support_intake_mode: Literal["all_unread", "support_labeled"] = Field("all_unread", env="SUPPORT_INTAKE_MODE")
    enable_poller: bool = Field(True, env="ENABLE_POLLER")
    processing_db_path: str = Field("./data/processing.db", env="PROCESSING_DB_PATH")
    processing_lease_seconds: int = Field(300, env="PROCESSING_LEASE_SECONDS")

    # Global fallback threshold (used only if client thresholds missing)
    confidence_threshold: float = Field(0.80, env="CONFIDENCE_THRESHOLD")

    # Google OAuth credential/token paths
    google_credentials_path: str = Field("./credentials/client_secret.json", env="GOOGLE_CREDENTIALS_PATH")
    google_token_path: str = Field("./credentials/token.json", env="GOOGLE_TOKEN_PATH")

    # Client config root
    client_id: str = Field("demo_store", env="CLIENT_ID")
    clients_dir: str = Field("./clients", env="CLIENTS_DIR")

    # When True, do not attempt interactive browser OAuth (Railway/headless servers).
    # In headless mode, you must provide a valid token.json (with refresh_token) at google_token_path.
    google_oauth_headless: bool = Field(False, env="GOOGLE_OAUTH_HEADLESS")

    # API authentication for operational endpoints.
    service_api_key: Optional[str] = Field(None, env="SERVICE_API_KEY")
    require_api_auth: bool = Field(True, env="REQUIRE_API_AUTH")

settings = Settings()

_CLIENT_CACHE: Dict[str, ClientBundle] = {}

def load_client_bundle(client_id: Optional[str] = None, clients_dir: Optional[str] = None) -> ClientBundle:
    cid = (client_id or settings.client_id).strip()
    base = clients_dir or settings.clients_dir
    root = os.path.join(base, cid)

    cache_key = f"{os.path.abspath(base)}::{cid}"
    if cache_key in _CLIENT_CACHE:
        return _CLIENT_CACHE[cache_key]

    cfg_path = os.path.join(root, "config.yaml")
    thr_path = os.path.join(root, "thresholds.yaml")
    kn_path = os.path.join(root, "knowledge.json")

    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"Missing client config: {cfg_path}")
    if not os.path.exists(thr_path):
        raise FileNotFoundError(f"Missing client thresholds: {thr_path}")
    if not os.path.exists(kn_path):
        raise FileNotFoundError(f"Missing client knowledge: {kn_path}")

    cfg = _read_yaml(cfg_path)
    thresholds_raw = _read_yaml(thr_path)
    knowledge = _read_json(kn_path)

    thresholds: Dict[str, float] = {}
    for k, v in (thresholds_raw or {}).items():
        if k is None:
            continue
        key = str(k).strip().upper()
        try:
            value = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"Invalid threshold value for {key}: {v!r} (must be a number)")
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"Invalid threshold {key}={value} (must be between 0 and 1)")
        thresholds[key] = value

    unknown_keys = sorted(set(thresholds.keys()) - SUPPORTED_CATEGORIES)
    if unknown_keys:
        raise ValueError(
            "Unsupported threshold key(s): "
            f"{', '.join(unknown_keys)}. "
            f"Allowed: {', '.join(sorted(SUPPORTED_CATEGORIES))}"
        )

    merged = {**DEFAULT_CATEGORY_THRESHOLDS, **thresholds}
    bundle = ClientBundle(client_id=cid, root_dir=root, config=cfg, thresholds=merged, knowledge=knowledge)
    _CLIENT_CACHE[cache_key] = bundle
    return bundle
