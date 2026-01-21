# AISupportAgent (Pilot-Ready)

AISupportAgent is a **human-in-the-loop AI customer support assistant** that monitors inboxes, categorizes incoming support emails, drafts safe and policy-aware replies, and routes them for automatic processing or human review based on confidence and guardrails.

This project is now **pilot-test ready** for small businesses.

---

## What AISupportAgent Does test

* Monitors a support inbox (currently Gmail)
* Builds full thread context for each conversation
* Detects auto-responders and skips them safely
* Classifies emails into strict categories (Refund, Order Status, Payment, etc.)
* Applies **hard-stop guardrails** for sensitive/legal/security issues
* Uses OpenAI to draft a **structured JSON response**
* Converts approved drafts into Gmail reply drafts
* Routes emails into:

  * **AUTO_PROCESSED** (high confidence)
  * **NEEDS_REVIEW** (low confidence, sensitive, or escalation)
* Applies Gmail labels for visibility and workflow
* Logs metrics and routing decisions

The assistant **never auto-sends emails**. All responses remain drafts pending review.

---

## Supported Email Providers

### Gmail (Current)

* Native integration via Gmail API
* OAuth-based authentication
* Label-based workflow

### Outlook / Microsoft 365 (Planned)

AISupportAgent **can support Outlook** using:

* Microsoft Graph API
* Azure App Registration
* Mail.Read / Mail.ReadWrite permissions

The architecture is provider-agnostic. Gmail is simply the first adapter.

---

## Architecture Overview

```
Inbox → Thread Builder → Guardrails
                    ↓
              Category Classifier
                    ↓
              LLM Draft Generator
                    ↓
         Confidence + Policy Routing
                    ↓
     AUTO_PROCESSED or NEEDS_REVIEW
```

---

## Requirements

* Python 3.10+
* Google Cloud Project (Gmail API enabled)
* OpenAI API key
* OAuth credentials for Gmail

---

## Quick Setup

### 1. Create and activate virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Environment configuration

Copy `.env.example` to `.env` and configure:

```
OPENAI_API_KEY=...
GMAIL_USER=support@yourcompany.com
POLL_SECONDS=20
CONFIDENCE_THRESHOLD=0.80
GOOGLE_CREDENTIALS_PATH=./credentials/client_secret.json
GOOGLE_TOKEN_PATH=./credentials/token.json
```

### 3. Gmail OAuth setup

1. Enable Gmail API in Google Cloud Console
2. Create OAuth Client (Desktop or Web)
3. Download credentials as:

   ```
   credentials/client_secret.json
   ```
4. First run will prompt browser auth and create:

   ```
   credentials/token.json
   ```

### 4. Run the app

```bash
uvicorn app.main:app --reload
```

---

## Gmail Labels Used

The app will automatically create labels if they do not exist:

* **Support** – inbox being monitored
* **AUTO_PROCESSED** – high-confidence drafts
* **NEEDS_REVIEW** – requires human review
* **AUTO_REPLY_SKIPPED** – auto-responders or hard-stops
* **Category labels** (REFUND, ORDER_STATUS, etc.)

---

## Safety & Guardrails

AISupportAgent **will not draft replies** when detecting:

* Legal threats or lawsuits
* Chargebacks or bank disputes
* Explicit fraud or phishing attempts
* Account takeover / hacking reports
* Requests for sensitive personal data
* Regulatory or compliance requests (GDPR, DSAR)

These emails are automatically routed to **NEEDS_REVIEW**.

---

## Metrics & Observability

Endpoints:

* `/health` – service health
* `/stats` – rolling metrics
* `/metrics` – event-based routing metrics
* `/queue/needs_review`
* `/queue/auto_processed`

Events are logged to:

```
./data/events.jsonl
```

---

## Pilot Testing Status

* ✓ Core routing logic complete
* ✓ Guardrails implemented
* ✓ Gmail integration stable 
* ✓ Draft-only (safe by default) 
* ✓ Metrics + logging enabled

This version is suitable for:

* Small ecommerce businesses
* SaaS support inboxes
* Low-volume customer support teams

---

## Next Planned Phases

**Phase 2**

* Outlook / Microsoft 365 adapter
* Multi-tenant support
* Admin dashboard
* Reply tone customization
* Auto-send for very high confidence

**Phase 3**

* Shopify / Stripe integrations
* SLA-aware routing
* Fine-tuned models
* Enterprise compliance mode

---

## Disclaimer

AISupportAgent is an assistive tool. Human review is required before sending replies. The system is designed to reduce workload, not replace human judgment.
