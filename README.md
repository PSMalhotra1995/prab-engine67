# PRAB – Predictive Referrals Analysis for Brain & Spine

CUH Neurosurgery registrar-style triage decision support for Orion referrals.

**Inputs:** anonymised referral free-text + **full** radiology report text (no imaging review).  
**Outputs:** Phase 1 structured summary + deterministic missing-info requests; Phase 2 triage status + concise plan.

> PRAB is decision-support only (SaMD). Final responsibility rests with the on-call registrar/consultant.

## Run locally

1) Create and activate a virtual environment  
2) Install deps:

```bash
pip install -r requirements.txt
```

3) Provide your OpenAI key:

- Option A: create a `.env` file from `.env.example` and set `OPENAI_API_KEY`
- Option B: run the app and paste the key into the session-only password box

4) Start Streamlit:

```bash
streamlit run streamlit_app.py
```

## Project structure

- `streamlit_app.py` – UI (non-negotiable 2-button flow)
- `prab/engine/engine.py` – deterministic triage + missing-info rules + prompting
- `prab/engine/llm.py` – OpenAI Responses API wrapper (`client.responses.create(model="gpt-5", ...)`)
- `assets/prab_logo.png` – app logo (left of title)
- `prab/config/rules.md` – rule snapshot

## Safety / data handling

- No patient identifiers (names, DOB, address, NHS number) are permitted.
- API key is never written to disk; session-only if not provided via environment.
