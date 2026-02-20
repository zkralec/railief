# Railief

Railief is a human-in-the-loop AI inbox assistant for support email.
It watches Gmail threads, applies guardrails, drafts replies, and routes each message to `AUTO_PROCESSED` or `NEEDS_REVIEW`.

## Production Hardening Included

- Durable per-message processing claims (`SQLite` lease store)
- `PROCESSING` / `PROCESSING_ERROR` workflow labels
- API key auth for operational endpoints
- Async/non-blocking OpenAI calls
- Reduced PII in logs and event stream
- Config validation for category thresholds

## Requirements

- Python 3.10+
- Gmail API OAuth credentials
- OpenAI API key

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file and fill in these values, especially:

- `OPENAI_API_KEY`
- `GMAIL_USER`
- `SERVICE_API_KEY`

## Run

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Operational Endpoints

These endpoints require header `X-API-Key: <SERVICE_API_KEY>` when `REQUIRE_API_AUTH=true`.

- `GET /stats`
- `GET /metrics`
- `GET /queue/needs_review`
- `GET /queue/auto_processed`

`GET /health` is public.

## Poller Deployment Model

For horizontal scale, run poller separately from API-only replicas:

- Poller instance: `ENABLE_POLLER=true`
- API-only instances: `ENABLE_POLLER=false`
- Keep `PROCESSING_DB_PATH` on persistent/shared storage for durable claim tracking.

All instances can still serve API endpoints.

## Gmail Labels

Railief creates nested labels under your support root label (default `Support`):

- `Support/Railief/PROCESSING`
- `Support/Railief/PROCESSING_ERROR`
- `Support/Railief/AUTO_PROCESSED`
- `Support/Railief/NEEDS_REVIEW`
- `Support/Railief/AUTO_REPLY_SKIPPED`
- `Support/Railief/FOLLOW_UP`
- `Support/Categories/<CATEGORY>`

## Intake Modes

- `SUPPORT_INTAKE_MODE=all_unread`: process unread threads in mailbox
- `SUPPORT_INTAKE_MODE=support_labeled`: only process threads already under support labels

## Client Config

Client bundles live under `clients/<CLIENT_ID>/`:

- `config.yaml`
- `thresholds.yaml`
- `knowledge.json`

`thresholds.yaml` keys must be one of:

- `REFUND`
- `PAYMENT`
- `ORDER_STATUS`
- `GENERAL_QUESTION`
- `GENERAL`

## Safety

- Railief drafts only; it never auto-sends.
- Sensitive/legal/security content is forced to review or hard-stopped.
- Processing failures are routed to `PROCESSING_ERROR` + `NEEDS_REVIEW`.

## Tests

```bash
python -m unittest discover -s tests
```
