\
import os
import streamlit as st
from dotenv import load_dotenv
from PIL import Image

from prab.engine.engine import generate_phase1_summary, generate_phase2_final, build_features, compute_missing_information


APP_TITLE = "Predictive Referrals Analysis for Brain & Spine"


def _get_api_key() -> str:
    # Load .env if present (safe: no secrets included in repo)
    load_dotenv(override=False)

    key = os.getenv("OPENAI_API_KEY", "").strip()
    if key:
        return key

    # Session-only key input (never written to disk)
    if "session_api_key" not in st.session_state:
        st.session_state["session_api_key"] = ""

    st.markdown("### OpenAI API key required")
    st.caption("Key is stored only in this browser session and is never written to disk.")
    st.session_state["session_api_key"] = st.text_input(
        "Enter OpenAI API key",
        type="password",
        value=st.session_state["session_api_key"],
        placeholder="sk-...",
    ).strip()
    return st.session_state["session_api_key"]


def _header():
    c1, c2 = st.columns([1, 8])
    with c1:
        try:
            logo = Image.open("assets/prab_logo.png")
            st.image(logo, width=72)
        except Exception:
            pass
    with c2:
        st.markdown(f"<h1 style='margin-bottom:0'>{APP_TITLE}</h1>", unsafe_allow_html=True)
        st.markdown("<div style='font-size:18px; margin-top:0'>Department of Neurosurgery</div>", unsafe_allow_html=True)
        st.markdown("<div style='font-size:18px; margin-top:0'>Cambridge University Hospitals NHS Foundation Trust</div>", unsafe_allow_html=True)


def main():
    st.set_page_config(page_title="PRAB", layout="wide")
    _header()

    st.divider()

    st.markdown("#### Paste referral text (and radiology report text) below")
    referral_text = st.text_area(
        "Referral + Radiology text (anonymised – no names/DOB/NHS numbers)",
        height=260,
        placeholder="Paste free-text referral + full radiology report here...",
    )

    api_key = _get_api_key()

    # Session state containers
    if "phase1_output" not in st.session_state:
        st.session_state["phase1_output"] = ""
    if "missing_items" not in st.session_state:
        st.session_state["missing_items"] = []
    if "last_input_text" not in st.session_state:
        st.session_state["last_input_text"] = ""
    if "missing_reply" not in st.session_state:
        st.session_state["missing_reply"] = ""
    if "combined_text" not in st.session_state:
        st.session_state["combined_text"] = ""
    if "missing_now" not in st.session_state:
        st.session_state["missing_now"] = []
    if "missing_satisfied" not in st.session_state:
        st.session_state["missing_satisfied"] = False
    if "phase2_output" not in st.session_state:
        st.session_state["phase2_output"] = ""

    # Button: Generate Summary
    colA, colB, colC = st.columns([1, 1, 6])
    with colA:
        gen_summary = st.button("Generate Summary", use_container_width=True, disabled=not bool(referral_text.strip()))
    with colB:
        clear = st.button("Clear", use_container_width=True)

    if clear:
        st.session_state["phase1_output"] = ""
        st.session_state["missing_items"] = []
        st.session_state["last_input_text"] = ""
        st.session_state["missing_reply"] = ""
        st.session_state["combined_text"] = ""
        st.session_state["missing_now"] = []
        st.session_state["missing_satisfied"] = False
        st.session_state["phase2_output"] = ""
        st.rerun()

    if gen_summary:
        try:
            st.session_state["phase2_output"] = ""
            out, missing, _features = generate_phase1_summary(referral_text, api_key=api_key)
            st.session_state["phase1_output"] = out
            st.session_state["missing_items"] = missing
            st.session_state["last_input_text"] = referral_text
            # Reset missing-info submission state for the new case
            st.session_state["missing_reply"] = ""
            st.session_state["combined_text"] = referral_text.strip()
            st.session_state["missing_now"] = missing
            st.session_state["missing_satisfied"] = (len(missing) == 0)
        except Exception as e:
            st.error(f"OpenAI / PRAB error: {e}")

    if st.session_state["phase1_output"]:
        st.markdown("#### Phase 1 Output (Summary only)")
        st.text_area("Summary output", value=st.session_state["phase1_output"], height=320)

    # If missing info required, show reply box
    if st.session_state["missing_items"]:
        st.markdown("#### Missing Info Reply")
        st.caption("Paste the referring clinician’s reply here. Keep anonymised.")
        st.session_state["missing_reply"] = st.text_area(
            "Missing info reply box",
            value=st.session_state["missing_reply"],
            height=180,
            placeholder="Paste replies to the missing-info bullets here...",
        )

        submit_missing = st.button("Submit Missing Info", use_container_width=True)
        if submit_missing:
            combined_text = referral_text.strip()
            if st.session_state.get("missing_reply", "").strip():
                combined_text += "\n\nMISSING INFO REPLY:\n" + st.session_state["missing_reply"].strip()

            st.session_state["combined_text"] = combined_text
            try:
                features_now = build_features(combined_text) if combined_text.strip() else None
                missing_now = compute_missing_information(combined_text, features_now) if features_now else []
            except Exception:
                missing_now = st.session_state.get("missing_items", [])

            st.session_state["missing_now"] = missing_now
            st.session_state["missing_satisfied"] = (len(missing_now) == 0)

    # Use submitted combined text for Phase 2 gating (prevents accidental unlocking/locking while typing)
    combined_text = st.session_state.get("combined_text") or referral_text.strip()
    missing_now = st.session_state.get("missing_now", [])
    missing_satisfied = bool(st.session_state.get("missing_satisfied", False))

    st.divider()

    st.markdown("#### Phase 2 Output (Final triage + plan)")
    gen_final = st.button(
        "Generate Final Triage + Plan",
        use_container_width=True,
        disabled=(not bool(referral_text.strip())) or (not missing_satisfied),
    )

    if st.session_state["missing_items"] and (not missing_satisfied):
        with st.expander("Why is Phase 2 still locked?", expanded=False):
            st.write("Missing items still detected:")
            st.write("\n".join([f"- {x}" for x in missing_now]))

    if gen_final:
        try:
            out2, _features, _triage_icon = generate_phase2_final(combined_text, api_key=api_key)
            st.session_state["phase2_output"] = out2
        except Exception as e:
            st.error(f"OpenAI / PRAB error: {e}")

    if st.session_state["phase2_output"]:
        st.text_area("Final output", value=st.session_state["phase2_output"], height=260)

    st.caption("PRAB is decision-support only (SaMD). Final responsibility rests with the on-call registrar/consultant.")


if __name__ == "__main__":
    main()
