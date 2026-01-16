# PRAB Rules (snapshot)

This project implements PRAB – Predictive Referrals Analysis for Brain & Spine (CUH Neurosurgery).

Key behavioural constraints are enforced by:
- Deterministic missing-information gating (rule-based, context-sensitive).
- Deterministic triage overrides for clearly red/green cases.
- LLM constrained formatting (no temperature; strict prompts; no identifiers).

See `prab/engine/engine.py` for the authoritative rules implementation.
