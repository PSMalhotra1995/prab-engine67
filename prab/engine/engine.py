\
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict

from .llm import call_llm_text


# -----------------------------
# Deterministic parsing helpers
# -----------------------------

ANTITHROMBOTIC_TERMS = [
    "apixaban", "rivaroxaban", "dabigatran", "edoxaban", "warfarin",
    "aspirin", "clopidogrel", "ticagrelor", "prasugrel",
    "heparin", "enoxaparin", "dalteparin", "fondaparinux",
    "doac", "anticoag", "antiplatelet"
]

ANTIEPILEPTIC_TERMS = [
    "levetiracetam", "levtiracetam", "levtiracetram", "keppra", "phenytoin", "carbamazepine", "valproate", "sodium valproate",
    "lamotrigine", "topiramate", "lacosamide",
    # commonly encountered neuropathic-pain agents treated as 'antiepileptics' for neurosurgical relevance
    "pregabalin", "gabapentin"
]

STEROID_TERMS = ["dexamethasone", "prednisolone", "steroid", "hydrocortisone", "methylprednisolone"]

ONC_TX_TERMS = ["chemotherapy", "chemo", "radiotherapy", "radiation therapy"]

# Common comorbidities – used only as a weak signal that PMH is present.
PMH_SIGNAL_TERMS = [
    "htn", "hypertension", "dm", "diabetes", "ihd", "cad", "mi", "af", "atrial fibrillation",
    "copd", "ckd", "renal", "dialysis", "stroke", "tia", "dementia",
    "cancer", "malign", "metast", "frail", "parkinson", "ms ", "epilep",
    "immunosupp", "transplant"
]

NEURO_DEFICIT_TERMS = [
    "weakness", "paresis", "paraparesis", "quadriparesis", "hemiparesis",
    "numb", "paraesthesia", "sensory level", "foot drop",
    "aphasia", "dysphasia", "dysarth", "facial droop", "seizure",
    # Brainstem/cerebellar and cranial-nerve-type deficits (often present in SAH/posterior circulation pathology)
    "diplopia", "nystag", "atax", "ophthalmoplegia", "cranial nerve", "cn palsy",
    # Avoid generic words like "power" which often appear in normal exam phrases ("normal tone power and sensation").
    "reduced power", "mrc", "0/5", "1/5", "2/5", "3/5", "4/5", "5/5"
]

# Mass effect terms – avoid overcalling benign 'sulcal effacement' as a red flag.
MASS_EFFECT_TERMS = [
    "midline shift",
    "mass effect",
    "herniat",
    "uncal",
    "basal cistern effacement",
    "cistern effacement",
    "ventricular effacement",
    "compression of ventric",
    "obstructive hydrocephalus",
]

HYDRO_TERMS = ["hydrocephalus", "ventriculomegaly", "enlarged ventricles", "transependymal"]

CORD_COMP_TERMS = ["cord compression", "spinal cord compression", "canal compromise", "significant canal stenosis", "cord oedema", "cord edema", "compression of the cord"]

CES_TERMS = ["cauda equina", "ces", "saddle anaesthesia", "saddle anesthesia", "urinary retention", "incontinence", "perianal", "anal tone"]

INFECTION_TERMS = ["abscess", "empyema", "discitis", "osteomyelitis", "epidural abscess", "septic", "infect", "pus"]

POSTOP_TERMS = ["post-op", "post op", "postoperative", "craniotomy", "laminectomy", "recent surgery", "wound"]

RADIOLOGY_STRUCTURAL_MARKERS = ["impression:", "findings:", "technique:", "report:", "examination:", "conclusion:"]


@dataclass
class CaseFeatures:
    age_sex: str
    age_years: Optional[int]
    stream: str  # Paediatric / Vascular / Spine / General
    has_full_radiology_report: bool
    likely_operative_path: bool
    palliative_context: bool
    tags: List[str]
    deterministic_triage: Optional[str]  # "🔴" / "🟠" / "🟢" / None


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def extract_age_sex(text: str) -> str:
    """
    Returns e.g. '68M', '78F', or 'Age Not provided'
    """
    t = _norm(text)

    # Common patterns: "68M", "68 M", "68-year-old male", "68 yo man", "41, Male"
    m = re.search(
        r"\b(\d{1,3})\s*,?\s*(?:yo|y/o|year old|years old|yr old|yrs old)?\s*(male|female|man|woman|m|f)\b",
        t,
    )
    if m:
        age = m.group(1)
        sx = m.group(2)
        sex = "M" if sx in ["male", "man", "m"] else "F"
        return f"{age}{sex}"

    m = re.search(r"\b(\d{1,3})\s*(m|f)\b", t)
    if m:
        return f"{m.group(1)}{m.group(2).upper()}"

    # Paeds sometimes "13y boy/girl"
    m = re.search(r"\b(\d{1,3})\s*(?:y|yr|yrs|year|years)\s*(boy|girl)\b", t)
    if m:
        return f"{m.group(1)}{'M' if m.group(2)=='boy' else 'F'}"

    return "Age Not provided"


def age_years_from_age_sex(age_sex: str) -> Optional[int]:
    if not age_sex or age_sex == "Age Not provided":
        return None
    m = re.match(r"(\d{1,3})", age_sex)
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def parse_cfs(text: str) -> Optional[int]:
    tl = _norm(text)
    m = re.search(r"\bcfs\s*(\d)\b", tl)
    if m:
        return int(m.group(1))
    m = re.search(r"clinical frailty score\s*(\d)\b", tl)
    if m:
        return int(m.group(1))
    return None


def has_dnacpr(text: str) -> bool:
    tl = _norm(text)
    return any(x in tl for x in ["dnacpr", "dnar", "do not attempt resuscitation", "do not resuscitate"])


def is_palliative_context(text: str, age_years: Optional[int]) -> bool:
    """Heuristic to down-weight operative-path missing-info prompts in clearly non-escalatable contexts."""
    tl = _norm(text)
    cfs = parse_cfs(tl) if tl else None
    care_home = "care home" in tl or "nursing home" in tl or "residential home" in tl
    explicit = has_dnacpr(tl) or any(x in tl for x in ["palliative", "end of life", "eol", "not for escalation", "ward-based care", "ceiling of care"])
    very_frail = (cfs is not None and cfs >= 7)
    very_old = (age_years is not None and age_years >= 85)

    # Require either explicit ceiling-of-care language OR (very old + very frail + care home)
    if explicit:
        return True
    if very_old and very_frail and care_home:
        return True
    return False



def is_known_malignancy(text: str) -> bool:
    """Detect patient-specific known malignancy context (not family history).
    Used to decide whether to include tumour-specific pre-op adjuncts (e.g., dexamethasone) in PRAB plans.
    """
    t = _norm(text)
    # Explicit negatives / benign histology
    if re.search(r"\b(no|nil)\s+(evidence\s+of\s+)?(malignancy|cancer|metast)\b", t):
        return False
    if "benign histology" in t or "benign" in t and "histology" in t:
        return False

    # Avoid treating family history as patient's malignancy
    if "family history" in t or re.search(r"\bfh\b", t):
        # strip family history clauses for the check (simple heuristic)
        t = re.sub(r"family history[^\n\.]{0,120}", " ", t)
        t = re.sub(r"\bfh\b[^\n\.]{0,120}", " ", t)

    return bool(re.search(r"\b(malignan|cancer|carcinom|metast|\bmets\b|myeloma|lymphoma|sarcoma)\b", t))


def has_term(text: str, terms: List[str]) -> bool:
    t = _norm(text)
    return any(term in t for term in terms)



def has_negated_term(text: str, term: str) -> bool:
    """Return True if 'term' appears in a negated context (e.g. 'no ... term')."""
    t = _norm(text)
    # capture common negations within a short window
    pattern = r"(?:no|without|not|nil|denies).{0,80}" + re.escape(term)
    return re.search(pattern, t) is not None


def has_positive_term(text: str, term: str) -> bool:
    """True if term appears and is not negated nearby."""
    t = _norm(text)
    if term not in t:
        return False
    if has_negated_term(t, term):
        return False
    return True


def has_active_infection_suspicion(text: str) -> bool:
    """Only trigger infection logic when infection is suspected NOW (not historic PMH alone)."""
    t = _norm(text)
    if not has_term(t, INFECTION_TERMS):
        return False

    # If infection words only occur in clearly historic phrasing, do not trigger.
    historic = re.search(r"(previous|history of|hx of|past).{0,80}(abscess|discitis|osteomyelitis|infection|infect|septic|empyema)", t)
    # Signs/markers suggesting active infection now
    active_markers = re.search(r"(fever|pyrex|temperature|temp|crp|wcc|esr|blood culture|antibiotic|ring enhancing|empyema|epidural abscess|discitis|osteomyelitis)", t)

    if historic and not active_markers:
        # e.g. "paraplegic from previous spinal abscess" without any current infection concern
        return False

    return True


def extract_infection_bloods(text: str) -> Dict[str, str]:
    """Extract key infection markers if present (CRP/WCC/temp/ESR). Returns dict of marker->string value."""
    t = text
    out: Dict[str, str] = {}
    # CRP
    m = re.search(r"\bcrp\b\s*[:=]?\s*(\d{1,4})", t, flags=re.IGNORECASE)
    if m:
        out["CRP"] = m.group(1)
    # WCC / WBC
    m = re.search(r"\b(wcc|wbc|white cell count)\b\s*[:=]?\s*(\d{1,2}(?:\.\d)?)", t, flags=re.IGNORECASE)
    if m:
        out["WCC"] = m.group(2)
    # ESR
    m = re.search(r"\besr\b\s*[:=]?\s*(\d{1,3})", t, flags=re.IGNORECASE)
    if m:
        out["ESR"] = m.group(1)
    # Temperature
    m = re.search(r"\b(temp|temperature)\b\s*[:=]?\s*(\d{2}(?:\.\d)?)", t, flags=re.IGNORECASE)
    if m:
        out["Temp"] = m.group(2)

    return out


def extract_wound_status(text: str) -> Optional[str]:
    """Return a short wound status phrase when clearly documented."""
    t = text.lower()
    # prioritize purulence / discharge
    if "purulent" in t and "wound" in t:
        return "Purulent discharging wound."
    if ("discharg" in t or "ooz" in t) and "wound" in t:
        return "Discharging wound."
    if "wound" in t and ("erythema" in t or "red" in t or "cellulitis" in t):
        return "Wound erythema."
    if "wound" in t and ("healthy" in t or "healed" in t or "clean" in t) and "not" not in t:
        return "Wound healthy."
    return None


def _enrich_oe_section(core: str, raw_text: str, features: CaseFeatures) -> str:
    """Ensure O/e is populated; add wound status / key bloods in infection scenarios."""
    lines = core.splitlines()
    try:
        oe_i = next(i for i, ln in enumerate(lines) if ln.strip() == "O/e")
    except StopIteration:
        return core

    # find next heading
    headings = {"PMH", "MH", "Functional baseline", "O/e", "Imaging summary"}
    nxt = None
    for j in range(oe_i + 1, len(lines)):
        if lines[j].strip() in headings:
            nxt = j
            break
    if nxt is None:
        nxt = len(lines)

    oe_body = [ln for ln in lines[oe_i + 1:nxt] if ln.strip()]
    needs_fill = len(oe_body) == 0

    # build minimal items from raw_text
    items: List[str] = []
    rt = raw_text

    # Infection / post-op: include wound status + bloods if present
    if ("infection" in features.tags) or ("postop" in features.tags):
        wound = extract_wound_status(rt)
        if wound:
            items.append(wound)
        bloods = extract_infection_bloods(rt)
        if bloods:
            # Prefer CRP alone if present; add others only if also present
            parts = []
            if "CRP" in bloods:
                parts.append(f"CRP {bloods['CRP']}")
            if "WCC" in bloods:
                parts.append(f"WCC {bloods['WCC']}")
            if "Temp" in bloods:
                parts.append(f"Temp {bloods['Temp']}")
            if "ESR" in bloods:
                parts.append(f"ESR {bloods['ESR']}")
            if parts:
                items.append("Bloods: " + ", ".join(parts) + ".")

    # Cranial/non-spine: include GCS + neuro status if present (but avoid for Spine stream)
    if features.stream != "Spine":
        # GCS
        if has_gcs(rt):
            # try to extract numeric GCS
            m = re.search(r"\bgcs\b\s*[:=]?\s*(\d{1,2})\s*/\s*15", rt, flags=re.IGNORECASE)
            gcs_val = m.group(1) if m else None
            if gcs_val:
                items.append(f"GCS {gcs_val}.")
            else:
                # fallback to 'GCS 15' if present
                if re.search(r"\bgcs\b[^\n]{0,30}\b15\b", rt, flags=re.IGNORECASE):
                    items.append("GCS 15.")
        # Neuro intact cues
        if re.search(r"(normal neuro|neuro intact|no focal|cn\s*2\s*[-–]\s*12.*normal|tone power and sensation.*normal)", rt, flags=re.IGNORECASE):
            items.append("No focal neurological deficit.")

        # Focal deficit cues (capture a short clause/line if documented)
        if not any(it.startswith("No focal") for it in items):
            deficit_lines: List[str] = []
            for ln in raw_text.splitlines():
                ll = ln.strip()
                if not ll:
                    continue
                lll = ll.lower()
                # Skip obviously normal boilerplate
                if any(x in lll for x in ["normal neuro", "neuro intact", "no focal", "cn ii", "cn 2"]):
                    continue
                if any(x in lll for x in ["facial droop", "weakness", "drift", "hemip", "aphasia", "dysph", "seiz", "visual field", "hemianopia", "cerebellar"]):
                    deficit_lines.append(ll)
            if deficit_lines:
                # Prefer the first line that contains a clear deficit
                dl = deficit_lines[0]
                # Tidy common separators
                dl = re.sub(r"\s*\+\s*", ", ", dl)
                dl = re.sub(r"\s{2,}", " ", dl).strip(" .")
                items.append(f"Neuro: {dl}.")

    # If already has content, only append missing infection context (wound/bloods) when absent
    if not needs_fill:
        existing = " ".join(oe_body).lower()
        add = []
        for it in items:
            key = it.lower().split(":")[0].split(".")[0]
            if key.startswith("bloods") and "crp" not in existing and "blood" not in existing:
                add.append(it)
            elif key.startswith("purulent") or key.startswith("discharging") or key.startswith("wound"):
                if "wound" not in existing and "discharg" not in existing and "purulent" not in existing:
                    add.append(it)
            elif it.startswith("GCS") and "gcs" not in existing:
                add.append(it)
            elif it.startswith("No focal") and "focal" not in existing and "neuro" not in existing:
                add.append(it)
        if add:
            new_body = oe_body + add
            lines = lines[:oe_i + 1] + new_body + lines[nxt:]
            return "\n".join(lines).strip()
        return core

    # Fill O/e with built items; if still empty, keep minimal placeholder
    if not items:
        items = ["Neuro exam not specified."]

    lines = lines[:oe_i + 1] + items + lines[nxt:]
    return "\n".join(lines).strip()


def _sanitize_oe_section(core: str, features: CaseFeatures) -> str:
    """Strip non-neurosurgical systemic examination filler from the O/e section.

    The O/e block should only include items that influence neurosurgical triage/plan:
    - Consciousness (GCS) where relevant (non-spine)
    - Pupils
    - Focal neuro deficits / key neuro negatives
    - Wound status (post-op/infection)
    - Spine-specific CES/motor/sensory/perianal/PVR
    - Key relevant blood markers when they support the neurosurgical problem statement (e.g. CRP in infection)
    """
    lines = core.splitlines()
    try:
        oe_i = next(i for i, ln in enumerate(lines) if ln.strip() == "O/e")
    except StopIteration:
        return core

    headings = {"PMH", "MH", "Functional baseline", "O/e", "Imaging summary"}
    nxt = None
    for j in range(oe_i + 1, len(lines)):
        if lines[j].strip() in headings:
            nxt = j
            break
    if nxt is None:
        nxt = len(lines)

    body = [ln for ln in lines[oe_i + 1:nxt] if ln.strip()]
    if not body:
        return core

    keep_re = re.compile(
        r"(\bgcs\b|pupil|\bcn\b|cranial|motor|power|\bmrc\b|myotome|sensory|sensation|drift|weak|facial droop|aphasia|dysph|seiz|visual field|hemianopia|cerebellar|atax|perianal|saddle|anal tone|\bpvr\b|bladder|bowel|wound|discharg|purulent|csf leak|bloods|\bcrp\b|\bwcc\b|\besr\b|temp|\binr\b)",
        flags=re.IGNORECASE,
    )

    drop_re = re.compile(
        r"(hs\b|heart sounds|murmur|chest|lungs|air entry|crep|wheeze|\bsats\b|\brr\b|respir|abd\b|abdo|\bsoft\b|non[- ]tender|\bsnt\b|\bbowel sounds\b)",
        flags=re.IGNORECASE,
    )

    cleaned: List[str] = []
    for ln in body:
        # Always keep bullet lines in spine referrals (they are already curated elsewhere)
        if features.stream == "Spine" and ln.lstrip().startswith("-"):
            cleaned.append(ln)
            continue

        if keep_re.search(ln):
            # Sometimes a single line contains both neuro-relevant content and systemic exam filler
            # separated by semicolons/commas (e.g. "CN V intact; chest clear; abdo SNT").
            # In that case, keep only the neuro-relevant segments.
            if drop_re.search(ln):
                parts = [p.strip() for p in re.split(r"[;•]", ln) if p.strip()]
                keep_parts = [p for p in parts if keep_re.search(p) and not drop_re.search(p)]
                if keep_parts:
                    cleaned.append("; ".join(keep_parts))
                    continue
                # fall back to original line if we couldn't confidently segment it
            cleaned.append(ln)
            continue

        # Drop common systemic exam filler
        if drop_re.search(ln):
            continue

        # Otherwise drop by default to keep O/e neurosurg-focused

    if not cleaned:
        # Preserve at least a minimal statement if we stripped everything
        cleaned = ["Neuro exam not specified."]

    out_lines = lines[:oe_i + 1] + cleaned + lines[nxt:]
    return "\n".join(out_lines).strip()

def has_gcs(text: str) -> bool:
    t = _norm(text)
    # Common patterns:
    # - "GCS 15" / "GCS: 12" / "GCS=14"
    # - "GCS E3 V4 M5" (component format)
    # - "12/15" (often present alongside GCS)
    if re.search(r"\bgcs\s*(?:=|:)?\s*(\d{1,2})\b", t):
        return True
    if "gcs" in t and re.search(r"\b\d{1,2}\s*/\s*15\b", t):
        return True
    # Allow punctuation between components: "E3, V4, M5" or "E3 V4 M5"
    if re.search(r"\be\s*\d\W*v\s*\d\W*m\s*\d\b", t):
        return True
    # Sometimes written without spaces: E3V4M5
    if re.search(r"\be\d\s*v\d\s*m\d\b", t):
        return True
    return False


def has_pmh(text: str) -> bool:
    t = _norm(text)
    if "pmh" in t or "past medical" in t:
        return True
    return any(term in t for term in PMH_SIGNAL_TERMS)


def has_functional_baseline(text: str) -> bool:
    t = _norm(text)
    return any(x in t for x in ["baseline", "independent", "adls", "mobil", "walk", "care home", "eog", "wheelchair"])


def has_focal_neuro(text: str) -> bool:
    t = _norm(text)
    # Positive deficit terms OR explicit statements of no focal deficit.
    # Accept common phrasing like "no obvious focal neuro deficit".
    no_focal = (
        ("no focal" in t)
        or ("no obvious focal" in t)
        or ("no focal neuro" in t)
        or ("no focal neurological" in t)
        or ("neurologically intact" in t)
        or ("no neurological deficit" in t)
        or ("no lateralising" in t)
        or ("no lateralizing" in t)
        or (re.search(r"\bno\b[^\.\n]{0,60}\bfocal\b", t) is not None)
    )
    return has_term(t, NEURO_DEFICIT_TERMS) or no_focal



def has_motor_exam_spine(text: str) -> bool:
    t = _norm(text)
    # Look for myotomes/MRC or limb power patterns
    return ("mrc" in t) or ("myotome" in t) or bool(re.search(r"\b[clt]?\d\s*[-–]\s*[clt]?\d\b", t)) or ("0/5" in t) or ("5/5" in t)


def has_ces_screen(text: str) -> bool:
    t = _norm(text)
    # Basic presence of key items
    return any(x in t for x in ["saddle anaesthesia", "saddle anesthesia", "anal tone", "perianal", "s2", "s3", "s4", "urinary retention", "pvr", "post void"])


def has_pvr(text: str) -> bool:
    t = _norm(text)
    return ("pvr" in t) or ("post void residual" in t) or ("bladder scan" in t)


def has_labs_operational(text: str) -> Dict[str, bool]:
    t = _norm(text)
    return {
        "hb": bool(re.search(r"\bhb\b|\bhaemoglobin\b|\bhemoglobin\b", t)),
        "wcc": bool(re.search(r"\bwcc\b|\bwhite cell\b|\bleucocyt", t)),
        "platelets": "platelet" in t or "plt" in t,
        "coag": any(x in t for x in ["pt", "aptt", "inr"]),
        "ue": any(x in t for x in ["creatin", "egfr", "urea", "na", "k+", "potassium", "sodium"]),
    }


def has_antithrombotic_status(text: str) -> bool:
    t = _norm(text)
    if "no anticoagul" in t or "not anticoagul" in t or "no antiplatelet" in t:
        return True
    return has_term(t, ANTITHROMBOTIC_TERMS)


def has_antithrombotic_last_dose(text: str) -> bool:
    t = _norm(text)
    return any(x in t for x in ["last dose", "last taken", "last took", "taken at", "stopped on"]) or bool(re.search(r"\b\d{1,2}:\d{2}\b", t)) or bool(re.search(r"\b\d{1,2}\s*(?:hours|hrs|h)\b", t))


def has_infection_markers(text: str) -> bool:
    t = _norm(text)
    return any(x in t for x in ["crp", "wcc", "temperature", "temp", "pyrex", "febrile", "esr"]) or "blood culture" in t


def has_full_radiology_report(text: str) -> bool:
    t = text.strip()
    tl = t.lower()
    if any(m in tl for m in RADIOLOGY_STRUCTURAL_MARKERS):
        return True
    # Accept common referral headings even without a colon
    if "imaging report" in tl and len(t.split()) >= 40:
        return True
    if "comparison made" in tl and len(t.split()) >= 35:
        return True
    # Multiple "There is" statements is a strong signal of a pasted report.
    there_is_count = len(re.findall(r"\bthere is\b", tl))
    if there_is_count >= 2 and len(t.split()) >= 50:
        return True
    # Heuristic: radiology reports often include multiple "No evidence of..." sentences.
    no_evidence_count = len(re.findall(r"no (?:evidence|significant)", tl))
    if no_evidence_count >= 2 and len(t.split()) >= 80:
        return True
    # Heuristic: presence of scanner / sequences markers
    if any(x in tl for x in ["axial", "sagittal", "coronal", "t1", "t2", "flair", "dwi"]) and len(t.split()) >= 60:
        return True
    return False


def detect_stream(text: str, age_sex: str) -> str:
    t = _norm(text)

    # If this is clearly a cranial case (CT head / intracranial bleed terms) do not mis-route to Spine
    # just because the PMH contains words like "lumbar" or "spine".
    cranial_signals = (
        "ct head" in t
        or "cth" in t
        or "mri brain" in t
        or "intracranial" in t
        or any(x in t for x in ["subdural", "epidural", "subarachnoid", "ich", "intraparenchymal", "intracerebral", "thalamic bleed", "haemorrhage", "hemorrhage"])
    )
    spine_strong_signals = any(
        x in t for x in [
            "mri spine", "ct spine", "lumbar spine", "cervical spine", "thoracic spine",
            "back pain", "sciatica", "radiculopathy", "myelopathy", "cauda equina", "cord compression",
            "canal compromise", "saddle anaesthesia", "saddle anesthesia"
        ]
    ) or re.search(r"\b(ces|mscc)\b", t)

    # Paeds
    if age_sex != "Age Not provided":
        m = re.match(r"(\d{1,3})", age_sex)
        if m and int(m.group(1)) < 18:
            return "Paediatric"

    # Vascular (word boundaries for acronyms to avoid false positives e.g. "rectal" -> "cta")
    if (
        "subarachnoid" in t
        or "aneurysm" in t
        or "arteriovenous" in t
        or "cavernoma" in t
        or "angiogram" in t
        or "vasospasm" in t
        or re.search(r"\b(sah|avm|cta|dsa)\b", t)
    ):
        return "Vascular"

    # Spine (word boundaries for acronyms)
    # IMPORTANT: do NOT use generic terms like "fracture" here (skull fractures appear in cranial CT reports).
    if (not cranial_signals) or spine_strong_signals:
        if (
            any(x in t for x in ["spine", "spinal", "cervical", "thoracic", "lumbar", "vertebra", "vertebral", "cord", "cauda", "disc", "canal", "myelopathy", "spondy", "epidural"])
            or re.search(r"\b(ces|mscc)\b", t)
        ):
            return "Spine"

    return "General"


def detect_tags(text: str) -> List[str]:
    t = _norm(text)
    tags: List[str] = []

    # Intracranial haemorrhage (traumatic or spontaneous)
    # IMPORTANT: many radiology reports contain *negatives* (e.g. "No intracranial haemorrhage").
    # Tag only when bleeding terms are present in a *positive* (non-negated) context.
    bleed_terms = [
        "subdural",
        "epidural",
        "intracerebral",
        "intraparenchymal",
        "subarachnoid",
        "contusion",
        "haemorrhage",
        "hemorrhage",
        "bleed",
    ]
    acr_bleed = re.search(r"\b(sdh|edh|ich|sah)\b", t)
    acr_bleed_neg = re.search(r"(?:no|without|not|nil|denies).{0,40}\b(sdh|edh|ich|sah)\b", t)

    if any(has_positive_term(t, term) for term in bleed_terms) or (acr_bleed is not None and acr_bleed_neg is None):
        tags.append("intracranial_haemorrhage")

    if "chronic subdural" in t or "csh" in t or "chronic sdh" in t:
        tags.append("chronic_sdh")

    # Infection (active suspicion only — ignore historic PMH alone)
    if has_active_infection_suspicion(t):
        tags.append("infection")

    # Hydrocephalus / shunt (positive only)
    if ("shunt" in t) or any(has_positive_term(t, x) for x in HYDRO_TERMS):
        tags.append("hydro_shunt")

    # Cauda equina (avoid false positives from substrings like "abscess")
    if ("cauda equina" in t) or re.search(r"\bces\b", t) or any(x in t for x in ["saddle anaesthesia","saddle anesthesia","urinary retention","incontinence","perianal","anal tone"]):
        tags.append("ces")

    # Cord compression / MSCC
    #
    # IMPORTANT:
    # - True spinal cord compression (cervical/thoracic) is different from cauda equina.
    # - Reports may contain typos like "compression of the cord equina" which must NOT trigger MSCC prompts.
    #
    # Detect cord compression signals but explicitly     # Cord compression signals (negation-aware). Exclude "cord equina" typos.
    cord_comp = (
        any(has_positive_term(t, phrase) for phrase in [
            "cord compression",
            "spinal cord compression",
            "canal compromise",
            "significant canal stenosis",
            "cord oedema",
            "cord edema",
            "compression of the spinal cord",
        ])
        or (has_positive_term(t, "compression of the cord") and (re.search(r"\bcompression of the cord\b\s+equina", t) is None))
    )

    if cord_comp:
        tags.append("cord_compression")

    # MSCC should only trigger when explicitly stated OR when there is cord compression AND clear malignancy context.
    malignancy_ctx = (
        any(x in t for x in ["mscc", "metast", "malign", "cancer", "myeloma", "lymphoma", "neoplasm", "tumour", "tumor"])
        or any(has_positive_term(t, phrase) for phrase in [
            "epidural mass",
            "epidural tumour",
            "epidural tumor",
            "pathological fracture",
            "vertebral collapse",
            "lytic lesion",
            "sclerotic lesion",
            "destructive bony lesion",
        ])
    )

    if ("mscc" in t) or (cord_comp and malignancy_ctx):
        tags.append("mscc")


    # Tumour / mass lesion
    # Tumour / mass lesion: avoid triggering on generic phrases like "normal skull base" in CT reports.
    # Include common radiology phrasing such as 'space-occupying lesion' / 'space occupying lesion' and acronym SOL.
    if (
        any(x in t for x in ["tumour", "tumor", "metast", "mass lesion", "glioma", "meningioma", "pituitary"])
        or ("space-occupying" in t and "lesion" in t)
        or ("space occupying" in t and "lesion" in t)
        or bool(re.search(r"\bsol\b", t))
    ):
        tags.append("tumour")

    # Vascular (word boundaries for acronyms)
    if (
        "aneurysm" in t
        or "arteriovenous" in t
        or "cavernoma" in t
        or "vasospasm" in t
        or "angiogram" in t
        or "subarachnoid" in t
        or re.search(r"\b(sah|avm|cta|dsa)\b", t)
    ):
        tags.append("vascular")

    # Spinal trauma
    if any(x in t for x in ["spinal fracture", "vertebral fracture", "chance fracture", "burst fracture", "compression fracture", "fracture", "retropulsion"]) and any(
        x in t for x in ["cervical", "thoracic", "lumbar", "spine", "vertebra", "vertebral", "spinal"]
    ):
        tags.append("spinal_trauma")

    # Post-op context
    if has_term(t, POSTOP_TERMS):
        tags.append("postop")

    return sorted(set(tags))


def determine_likely_operative_path(text: str, tags: List[str]) -> bool:
    t = _norm(text)

    # CES nuance: do not auto-trigger operative-path prompts when MRI explicitly excludes critical stenosis/compression.
    if "ces" in tags:
        # Explicit negative MRI language
        if re.search(r"\b(no|without|not|nil)\b.{0,80}\b(critical|significant|severe)\b.{0,80}\b(stenosis|thecal|cauda|compression)\b", t):
            # Unless clear urinary retention / catheterisation is stated
            if ("urinary retention" not in t) and ("catheter" not in t) and (not re.search(r"\bpvr\b.{0,20}(\d{3,4})", t)):
                return False

    # broad heuristic: big bleeds/shift/herniation/hydrocephalus/cord comp/shunt fail etc.
    if any(x in tags for x in ["cord_compression", "hydro_shunt"]):
        return True

    # Positive mass effect / shift markers (avoid triggering on explicit negatives)
    if has_positive_term(t, "midline shift"):
        return True
    if has_positive_term(t, "mass effect"):
        return True
    if "herniat" in t and re.search(r"(?:no|without|not|nil|denies).{0,80}herniat", t) is None:
        return True
    # Herniation subtype markers – only if not explicitly negated (e.g. 'no uncal herniation').
    # Some reports list subtypes without repeating the word 'herniation' next to each term.
    if "herniat" in t and any(x in t for x in ["uncal", "tonsillar", "transtentorial", "subfalcine"]):
        subtypes = ["uncal", "tonsillar", "transtentorial", "subfalcine"]
        present = [s for s in subtypes if s in t]
        # Treat as positive only if none of the present subtype terms are negated nearby.
        if present and (not any(has_negated_term(t, s) for s in present)):
            return True

    # Clinical severity flags
    if "reduced gcs" in t or any(x in t for x in ["gcs 12", "gcs 11", "gcs 10", "gcs 9", "gcs 8", "intubat"]):
        return True

    if any(has_positive_term(t, x) for x in HYDRO_TERMS):
        # hydrocephalus can be operative relevant depending on context
        return True

    return False


def _extract_sdh_thickness_mm(text: str) -> Optional[float]:
    t = _norm(text)
    if "sdh" not in t and "subdural" not in t:
        return None
    # match "5 mm", "5mm" near SDH
    mm = []
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*mm", t):
        mm.append(float(m.group(1)))
    if not mm:
        return None
    # assume max mentioned thickness is most relevant
    return max(mm)


def _is_benign_small_sdh(text: str) -> bool:
    t = _norm(text)
    th = _extract_sdh_thickness_mm(t)
    if th is None:
        return False
    if th > 6.0:
        return False

    # Any positive midline shift makes this NOT ultra-benign
    if has_positive_term(t, "midline shift"):
        return False

    # Require clinical stability (GCS 15) for the green override.
    if not _has_gcs_15(t):
        return False

    # Require an explicitly benign neuro status for the green override.
    # This avoids overcalling "deficit" just because generic words appear in normal exam or PMH (e.g., "seizures").
    explicit_benign_neuro = (
        "no neurological symptoms" in t
        or "no focal" in t
        or "no lateralising" in t
        or "no lateralizing" in t
        or "cn 2-12" in t
        or "normal tone power and sensation" in t
        or "neurologically intact" in t
    )
    if not explicit_benign_neuro:
        return False

    # If clear focal deficit terms are stated (non-negated), do not classify as ultra-benign.
    deficit_terms = ["weakness", "hemiparesis", "aphasia", "dysphasia", "facial droop", "reduced power", "0/5", "1/5", "2/5", "3/5", "4/5"]
    for dt in deficit_terms:
        if dt in t and not has_negated_term(t, dt):
            return False

    return True



def _has_gcs_15(text: str) -> bool:
    t = _norm(text)
    if re.search(r"\bgcs\s*(?:=|:)?\s*15\b", t):
        return True
    if re.search(r"\b15\s*/\s*15\b", t):
        return True
    if re.search(r"\be\s*4\W*v\s*5\W*m\s*6\b", t):
        return True
    if "e4v5m6" in t:
        return True
    return False


def _is_benign_small_tSAH(text: str) -> bool:
    t = _norm(text)
    if ("subarachnoid" not in t) and ("sah" not in t):
        return False
    # must be described as small/trace/minimal
    if not any(x in t for x in ["small volume", "small", "trace", "minimal", "tiny"]):
        return False
    # trauma context
    if not any(x in t for x in ["fall", "assault", "hit", "head injury", "trauma", "bottle", "rtc"]):
        return False
    # must have explicit negatives for complications
    if has_positive_term(t, "midline shift"):
        return False
    if ("herniat" in t) and re.search(r"(?:no|without|not|nil)\W{0,40}herniat", t) is None:
        return False
    if any(has_positive_term(t, x) for x in HYDRO_TERMS):
        return False
    if "skull fracture" in t and re.search(r"(?:no|without|not|nil)\W{0,40}skull fracture", t) is None:
        return False
    # ensure no other intracranial haemorrhage described positively
    other = ["subdural", "sdh", "epidural", "edh", "intraparenchymal", "intracerebral", "ich", "intraventricular", "ivh", "cerebral contusion"]
    for o in other:
        if has_positive_term(t, o):
            return False
    # stable neuro (GCS 15)
    if not _has_gcs_15(t):
        return False
    return True






def _is_benign_isolated_tSAH(text: str) -> bool:
    """Green override for isolated traumatic SAH even when not explicitly labelled 'small'.

    Criteria (all must be met):
    - Trauma context
    - SAH present
    - Explicitly no mass effect / no midline shift / no hydrocephalus / no herniation
    - No other intracranial haemorrhage types described positively (SDH/EDH/ICH/IVH/contusion)
    - Clinically stable neuro (GCS 15) AND explicitly benign focal neuro wording (e.g., 'no focal deficit')
    """
    t = _norm(text)
    if ("subarachnoid" not in t) and (re.search(r"\bsah\b", t) is None):
        return False
    # trauma context
    if not any(x in t for x in ["fall", "assault", "hit", "head injury", "trauma", "tripped", "slipped", "bottle", "rtc", "rta", "collision", "mva"]):
        return False

    # Require explicit benign imaging statements
    if has_positive_term(t, "midline shift"):
        return False
    if has_positive_term(t, "mass effect"):
        return False
    if any(has_positive_term(t, x) for x in HYDRO_TERMS):
        return False
    if ("herniat" in t) and re.search(r"(?:no|without|not|nil|denies).{0,80}herniat", t) is None:
        return False

    # Exclude SAH described as extensive/thick/diffuse unless explicitly small
    if any(x in t for x in ["diffuse", "extensive", "thick", "large volume", "large", "fisher"]):
        if not any(x in t for x in ["small", "small volume", "trace", "minimal", "tiny"]):
            return False

    # Ensure no other intracranial haemorrhage described positively
    other = ["subdural", "sdh", "epidural", "edh", "intraparenchymal", "intracerebral", "ich", "intraventricular", "ivh", "cerebral contusion"]
    for o in other:
        if has_positive_term(t, o):
            return False

    # Require stable neuro and explicit benign focal neuro wording
    if not _has_gcs_15(t):
        return False
    explicit_benign_neuro = (
        "no focal" in t
        or "no neurological symptoms" in t
        or "no localising neurology" in t
        or "no lateralising" in t
        or "no lateralizing" in t
        or "neuro exam normal" in t
        or "normal neuro" in t
        or "neurologically intact" in t
    )
    if not explicit_benign_neuro:
        return False

    return True

def _is_benign_small_deep_ich(text: str) -> bool:
    """Green override for small deep intraparenchymal haemorrhage (non-surgical haemorrhagic stroke).

    Intended to prevent over-triaging non-operative deep ICHs (e.g., thalamic/basal ganglia) to transfer pathways
    when there is no mass effect/MLS/herniation/hydrocephalus described.
    """
    t = _norm(text)

    # Deep location terms
    deep_terms = ["thalam", "basal ganglia", "putamen", "internal capsule", "capsulogangl", "lentiform", "caudate"]
    if not any(dt in t for dt in deep_terms):
        return False

    # Must actually describe an intraparenchymal bleed
    if not any(x in t for x in ["intraparenchymal", "intracerebral", "ich", "parenchymal", "thalamic bleed", "thalamic haemorrhage", "thalamic hemorrhage", "haemorrhage", "hemorrhage", "bleed"]):
        return False

    # Size heuristic: capture smallest mm value mentioned near 'bleed/haemorrhage/ich/thalam'
    mm_vals = []
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*mm", t):
        try:
            mm_vals.append(float(m.group(1)))
        except Exception:
            pass
    if not mm_vals:
        return False
    size_mm = min(mm_vals)
    if size_mm > 10.0:
        return False

    # Must have no positive mass effect / shift / herniation / hydro / IVH
    bad_terms = [
        "midline shift", "mass effect", "herniat", "uncal", "tonsillar", "subfalc", "hydrocephalus",
        "intraventricular", "ivh", "ventricular extension", "obstructive hydrocephalus"
    ]
    for bt in bad_terms:
        if has_positive_term(t, bt):
            return False

    # If explicitly described as large/expanding/worsening or with marked oedema, don't classify as benign.
    if any(x in t for x in ["large", "significant", "expanding", "rapidly", "worsening", "progressive", "marked oedema", "marked edema"]):
        # allow "stable" wording to override 'worsening' etc
        if "stable" not in t:
            return False

    return True


def _has_trauma_context(text: str) -> bool:
    t = _norm(text)
    return any(x in t for x in ["fall", "assault", "hit", "head injury", "trauma", "tripped", "slipped", "bottle", "rtc", "rta", "collision"])
def _is_stable_vcf_green(text: str) -> bool:
    t = _norm(text)
    if "compression fracture" not in t and "vertebral compression" not in t:
        return False
    # must be described as stable with no canal compromise and neuro intact
    stable = any(x in t for x in ["stable", "minor", "mild"])
    no_canal = any(x in t for x in ["no canal compromise", "no significant canal", "no retropulsion", "intact posterior cortex"])
    neuro_intact = any(x in t for x in ["neurologically intact", "neuro intact", "no neurological deficit", "no focal neurology"])
    no_ces = "cauda" not in t and "saddle" not in t and "urinary retention" not in t
    return stable and no_canal and neuro_intact and no_ces


def determine_deterministic_triage(text: str, tags: List[str]) -> Optional[str]:
    t = _norm(text)

    def _extract_pvr_ml(tn: str) -> Optional[int]:
        m = re.search(r"\b(pvr|post[- ]void residual)\b[^0-9]{0,20}(\d{1,4})", tn)
        if m:
            try:
                return int(m.group(2))
            except ValueError:
                return None
        return None

    def _positive_cauda_compression(tn: str) -> bool:
        # Strong phrases used in radiology reports
        strong = [
            "cauda equina root compression",
            "cauda equina nerve root compression",
            "compressing cauda equina",
            "compression of cauda equina",
            "compression of the cauda equina",
        ]
        if any(has_positive_term(tn, s) for s in strong):
            return True

        # Moderate/marked/severe thecal sac narrowing + cauda equina mentioned
        if ("cauda equina" in tn or "cord equina" in tn) and (
            ("thecal sac" in tn and any(x in tn for x in ["moderate", "marked", "severe", "significant"]))
            or ("thecal" in tn and "narrow" in tn and any(x in tn for x in ["moderate", "marked", "severe", "significant"]))
        ):
            # Do not treat clearly negated contexts as positive
            if re.search(r"(?:no|without|not|nil|denies).{0,80}(compression|narrow)", tn) is None:
                return True
        return False

    def _ces_red_flags(tn: str) -> bool:
        # Clinical red flags suggesting true CES physiology
        red_phrases = [
            "urinary retention",
            "urinary incontinence",
            "faecal incontinence",
            "fecal incontinence",
            "saddle anaesthesia",
            "saddle anesthesia",
            "reduced anal tone",
            "lax anal tone",
            "decreased anal tone",
            "perianal numb",
            "perianal numbness",
            "incomplete bladder emptying",
        ]
        if any(has_positive_term(tn, p) for p in red_phrases):
            return True
        pvr = _extract_pvr_ml(tn)
        if pvr is not None and pvr >= 200:
            return True
        return False

    # Red override: paediatric SAH with seizure is time-critical even without hydrocephalus/shift.
    # Do NOT apply this to adults (adult spontaneous SAH can be amber when clinically/radiologically stable).
    age_sex = extract_age_sex(text)
    age_years = age_years_from_age_sex(age_sex)
    if age_years is not None and age_years < 18:
        sah_present = ("subarachnoid" in t) or bool(re.search(r"\bsah\b", t))
        seizure_present = any(x in t for x in ["seizure", "tonic clonic", "tonic–clonic", "tonic-clonic"])
        if sah_present and seizure_present:
            return "🔴"

    # Green overrides
    if _is_benign_small_sdh(t):
        return "🟢"
    if _is_benign_small_tSAH(t):
        return "🟢"
    if _is_benign_isolated_tSAH(t):
        return "🟢"
    if _is_benign_small_deep_ich(t):
        return "🟢"
    if _is_stable_vcf_green(t):
        return "🟢"

    # CES logic: avoid false 🟢 when the report contains BOTH (a) negatives like "no nerve root compression" and
    # (b) explicit cauda equina root compression / marked thecal sac narrowing.
    if "ces" in tags:
        cauda_pos = _positive_cauda_compression(t)
        # True CES red override when there is radiological cauda compression AND clinical CES red flags.
        if cauda_pos and _ces_red_flags(t):
            return "🔴"

        # Green override only when the report is explicitly negative for critical stenosis/compression
        # AND there is no positive cauda equina compression described.
        explicitly_negative = (
            ("no critical" in t and ("stenosis" in t or "thecal" in t or "compression" in t))
            or ("without critical" in t and ("stenosis" in t or "thecal" in t or "compression" in t))
            or ("no" in t and "thecal sac stenosis" in t)
            or ("no" in t and "critical" in t and "stenosis" in t)
        )
        if explicitly_negative and (not cauda_pos):
            return "🟢"

        # Otherwise, if there is radiological cauda equina compression but no red CES physiology, default 🟠.
        if cauda_pos:
            return "🟠"

    # Red overrides (must be POSITIVE findings; do not trigger on negated phrases like "no uncal herniation")
    cord_deficit = ("cord_compression" in tags) and (has_term(t, NEURO_DEFICIT_TERMS) or "sensory level" in t)
    if cord_deficit:
        return "🔴"

    # Intracranial mass effect / shift / herniation / obstructive hydrocephalus
    if has_positive_term(t, "midline shift"):
        return "🔴"
    if has_positive_term(t, "mass effect"):
        return "🔴"
    if "herniat" in t and re.search(r"(?:no|without|not|nil|denies).{0,80}herniat", t) is None:
        return "🔴"
    if any(has_positive_term(t, x) for x in HYDRO_TERMS):
        return "🔴"

    # Shunt failure with reduced consciousness AND hydrocephalus described
    if ("hydro_shunt" in tags) and ("reduced gcs" in t or "drowsy" in t or "unconscious" in t) and has_term(t, HYDRO_TERMS):
        return "🔴"

    # Infection with significant intracranial collection/mass effect
    if ("infection" in tags) and any(has_positive_term(t, x) for x in ["empyema", "significant collection", "mass effect"]):
        return "🔴"

    return None


def build_features(text: str) -> CaseFeatures:
    age_sex = extract_age_sex(text)
    age_years = age_years_from_age_sex(age_sex)
    tags = detect_tags(text)
    stream = detect_stream(text, age_sex)
    full_rad = has_full_radiology_report(text)

    palliative_ctx = is_palliative_context(text, age_years)

    op_path = determine_likely_operative_path(text, tags)

    # In clear ceiling-of-care contexts, avoid auto-triggering operative-labs / last-dose prompts
    if palliative_ctx:
        op_path = False

    det_triage = determine_deterministic_triage(text, tags)

    # If deterministic triage is green for an intracranial haemorrhage pattern, do not treat this
    # as an operative-likelihood pathway for missing-info prompting.
    if det_triage == "🟢" and "intracranial_haemorrhage" in tags:
        op_path = False

    return CaseFeatures(
        age_sex=age_sex,
        age_years=age_years,
        stream=stream,
        has_full_radiology_report=full_rad,
        likely_operative_path=op_path,
        palliative_context=palliative_ctx,
        tags=tags,
        deterministic_triage=det_triage
    )


# -----------------------------------
# Deterministic missing-info selection
# -----------------------------------

def compute_missing_information(text: str, features: CaseFeatures) -> List[str]:
    t = text or ""
    missing: List[str] = []
    tl = _norm(t)

    # Radiology report completeness (if case not ultra-benign)
    ultra_benign = (features.deterministic_triage == "🟢") and (("intracranial_haemorrhage" in features.tags) or ("spinal_trauma" in features.tags))
    if (not features.has_full_radiology_report) and (not ultra_benign):
        missing.append("Complete radiology report (not just a summary)")

    # PMH (required for non-ultra-benign)
    if (not ultra_benign) and (not has_pmh(t)):
        missing.append("PMH (key comorbidities / frailty)")

    # Spine gating
    if features.stream == "Spine":
        # Cord compression / SCI / canal compromise – motor exam mandatory
        if ("cord_compression" in features.tags) or ("spinal_trauma" in features.tags):
            if not has_motor_exam_spine(t):
                missing.append("Full neurological exam (motor MRC/myotomes all limbs + sensory + reflexes)")

        # CES suspected
        if "ces" in features.tags:
            # Recognise when key CES screen components are already documented
            pr_done_normal = bool(re.search(r"(pr|per rectum|dre).{0,120}(tone).{0,40}(normal|intact)", tl)) or ("anal tone" in tl and not has_negated_term(tl, "anal tone"))
            pr_sensation_normal = bool(re.search(r"(pr|per rectum|dre).{0,120}(sensation).{0,60}(normal|intact)", tl))
            bowel_bladder_documented = any(x in tl for x in ["urinary", "bladder", "retention", "incontinence", "bowel", "faecal", "fecal"])
            saddle_documented = any(x in tl for x in ["saddle", "perianal", "s2", "s3", "s4"]) or pr_sensation_normal
            motor_documented = has_motor_exam_spine(t)

            # If MRI explicitly states *no radiological evidence of CES* (wording varies a lot), do not over-request CES screen.
            # Accept common variants such as:
            # - "no radiological evidence of cauda equina syndrome"
            # - "radiologically definite evidence of cauda equina syndrome is not seen"
            # - "no definite evidence of cauda equina"
            # - preserved/visible CSF around nerve roots + no critical thecal sac stenosis
            mri_neg_ces = (
                bool(re.search(r"\bno\s+(?:radiological|radiologically\s+definite|definite)\s+evidence.{0,120}cauda\s+equina", tl))
                or bool(re.search(r"cauda\s+equina\s+(?:syndrome\s+)?is\s+not\s+seen", tl))
                or bool(re.search(r"radiologically\s+definite\s+evidence.{0,120}cauda\s+equina.{0,80}not\s+seen", tl))
                or ("no radiological evidence of cauda equina" in tl)
                or ("no radiological evidence of cauda equina syndrome" in tl)
                or ("no critical thecal sac stenosis" in tl)
                or (
                    bool(re.search(r"csf\s+(?:signal\s+)?around\s+the\s+nerve\s+roots\s+is\s+still\s+visible", tl))
                    and bool(re.search(r"no\s+(?:radiological|radiologically\s+definite|definite)\s+evidence|not\s+seen", tl))
                )
            )

            # If MRI is reassuring and core clinical CES screen elements are already present, avoid redundant CES-screen prompts.
            if not (mri_neg_ces and motor_documented and pr_done_normal and bowel_bladder_documented):
                # Request only missing subcomponents (item-level prompts)
                if not saddle_documented:
                    missing.append("Saddle anaesthesia / perianal sensory symptoms")
                if not pr_done_normal:
                    missing.append("Perianal sensation + anal tone (S2–S4)")
                if not bowel_bladder_documented:
                    missing.append("Bladder/bowel symptoms (retention/incontinence)")

            # PVR only if urinary symptoms mentioned / CES context and not already provided
            # PVR: request only when MRI is not explicitly reassuring for CES, or when urinary symptoms are ongoing and objective bladder info is needed
            if (not has_pvr(t)) and (not mri_neg_ces) and ("urinary" in tl or "retention" in tl or "incontinence" in tl or "bladder" in tl or "cauda" in tl or "ces" in tl):
                missing.append("Post-void residual bladder scan (PVR)")

        # MSCC suspected
        if "mscc" in features.tags:
            if not has_functional_baseline(t):
                missing.append("Functional baseline / ambulatory status")
            if not has_motor_exam_spine(t):
                mi = "Full neurological exam (motor MRC/myotomes all limbs + sensory + reflexes)"
                if mi not in missing:
                    missing.append(mi)
            if not any(x in tl for x in ["known malign", "cancer", "metast", "chemotherapy", "radiotherapy", "oncology", "primary"]):
                missing.append("Oncology context (known malignancy + current/previous chemo/RT/steroids)")

    # Cranial bleeds: request GCS/focal neuro only when missing and not ultra-benign
    if "intracranial_haemorrhage" in features.tags and (not ultra_benign):
        if not has_gcs(t):
            missing.append("Current GCS")
        # In clear ceiling-of-care contexts, don't force additional exam requests unless it clearly changes pathway.
        if (not features.palliative_context) and (not has_focal_neuro(t)):
            missing.append("Focused neuro exam (any focal deficit)")

    # Infection bundle only when infection suspected
    if "infection" in features.tags:
        if not has_infection_markers(t):
            missing.extend([
                "CRP, WCC, temperature + ESR",
                "Blood cultures status (taken/not yet)",
                "Antibiotics already given (drug + time)"
            ])
        if not any(x in tl for x in ["dental", "sinus", "ent", "skin", "uti", "chest", "ivdu", "wound", "source"]):
            missing.append("Infection source history (ENT/dental/sinus/chest/skin/UTI/IVDU/wound)")
        if not any(x in tl for x in ["immunosupp", "hiv", "chemotherapy", "steroid", "transplant"]):
            missing.append("Immunosuppression status (steroids/chemo/HIV/transplant etc)")
        if "postop" in features.tags and not any(x in tl for x in ["wound", "discharge", "erythema", "dehisc", "csf leak"]):
            missing.append("Wound status (if post-op)")

    # Shunt / hydrocephalus – request symptom details
    if "hydro_shunt" in features.tags:
        if not has_gcs(t) and any(x in tl for x in ["drowsy", "reduced", "decreas", "confus"]):
            missing.append("Current GCS")
        if not any(x in tl for x in ["vomit", "headache", "drowsy", "sleepy"]):
            missing.append("Symptoms (headache/vomiting/drowsiness)")
        if "shunt" in tl and not any(x in tl for x in ["vp shunt", "va shunt", "lp shunt", "programmable", "revision", "last revised", "type"]):
            missing.append("Shunt type + last revision")

    # Operative-likelihood labs (no group & save)
    if features.likely_operative_path:
        # POLICY:
        # - In time-critical 🔴 cases, do NOT gate Phase 2 on lab availability.
        #   Request pre-op labs in the Phase 2 plan (NBM + update with key bloods) instead.
        # - In non-🔴 scenarios where operability/fitness is genuinely in question (e.g. elderly chronic SDH),
        #   labs can remain gating.
        gate_labs = True
        if features.deterministic_triage == "🔴":
            gate_labs = False

        if gate_labs:
            labs = has_labs_operational(t)
            if not (labs["hb"] and labs["wcc"] and labs["platelets"]):
                missing.append("Hb, WCC, Platelets")
            if not labs["coag"]:
                missing.append("PT, APTT, INR")
            if not labs["ue"]:
                missing.append("Na, K+, Creatinine/eGFR")

    # Antithrombotic last dose/time – only if antithrombotic is present/unclear AND operative path plausible.
    # Do NOT ask when the referral explicitly states the patient is not anticoagulated / not on antiplatelets.
    if features.likely_operative_path and (features.deterministic_triage != "🔴") and has_antithrombotic_status(t):
        explicitly_none = any(
            x in tl
            for x in [
                "no anticoagul",
                "not anticoagul",
                "not on anticoagul",
                "no antiplatelet",
                "not on antiplatelet",
                "no blood thinner",
                "not on blood thinner",
            ]
        )
        if not explicitly_none:
            if not has_antithrombotic_last_dose(t):
                missing.append("Antithrombotic last dose/time")

    # De-duplicate while preserving order
    seen = set()
    out = []
    for item in missing:
        if item not in seen:
            out.append(item)
            seen.add(item)
    return out


# -----------------------------
# LLM prompting + postprocessing
# -----------------------------

SUMMARY_SYSTEM = """You are PRAB, a CUH neurosurgery registrar-style triage assistant.
You must ONLY use information explicitly present in the provided text. Do not invent details.
Write durations using full words (e.g., '3 days', '5 weeks') and do not use abbreviations like '3d' or '5w'.
No patient identifiers (names, DOB, address, NHS number). Do not ask for allergies.
Output MUST follow the exact section headings and order requested. Use concise registrar-style language.
If an item is not stated, write 'Not provided.' (do not guess)."""


def extract_neurosurg_mh(text: str) -> str:
    """Deterministically extract neurosurgically relevant medication history.

    Only include: anticoagulants/antiplatelets, antiepileptics, steroids, chemo/radiotherapy.
    Never include allergies.
    """
    tl = _norm(text)

    def _status(label: str) -> Optional[str]:
        m = re.search(rf"\b{label}\b\s*[:]?\s*(yes|no)\b", tl)
        if m:
            return m.group(1)
        return None

    antiplatelets = _status("antiplatelets")
    anticoags = _status("anticoagulants")

    meds: List[str] = []

    # Antithrombotics
    antithrombotics_found = []
    for term in [
        "apixaban", "rivaroxaban", "dabigatran", "edoxaban", "warfarin",
        "aspirin", "clopidogrel", "ticagrelor", "prasugrel",
        "heparin", "enoxaparin", "dalteparin", "fondaparinux",
    ]:
        if term in tl:
            antithrombotics_found.append(term)

    if antiplatelets == "no" and anticoags == "no" and not antithrombotics_found:
        meds.append("No anticoagulants/antiplatelets.")
    else:
        if antithrombotics_found:
            # de-duplicate while preserving order
            seen = set()
            uniq = []
            for x in antithrombotics_found:
                if x not in seen:
                    uniq.append(x)
                    seen.add(x)
            meds.append("Antithrombotic: " + ", ".join(uniq) + ".")
        else:
            # if structured yes/no fields exist, keep them; otherwise don't guess
            parts = []
            if antiplatelets:
                parts.append(f"Antiplatelets: {antiplatelets.capitalize()}.")
            if anticoags:
                parts.append(f"Anticoagulants: {anticoags.capitalize()}.")
            if parts:
                meds.append(" ".join(parts))
            else:
                # If no antithrombotic meds are listed anywhere and no structured yes/no fields exist,
                # treat as not stated rather than requesting it explicitly.
                meds.append("No anticoagulants/antiplatelets stated.")

    # Antiepileptics (include pregabalin/gabapentin per PRAB rules)
    aeds = []
    for term in ANTIEPILEPTIC_TERMS + ["pregabalin", "gabapentin"]:
        if term in tl:
            aeds.append(term)
    if aeds:
        meds.append("Antiepileptics: " + ", ".join(sorted(set(aeds))) + ".")

    # Steroids
    st = []
    for term in STEROID_TERMS:
        if term in tl:
            st.append(term)
    if st:
        meds.append("Steroids: " + ", ".join(sorted(set(st))) + ".")

    # Chemo / radiotherapy
    if any(term in tl for term in ONC_TX_TERMS):
        meds.append("Chemo/radiotherapy: Yes (details in text).")

    return " ".join(meds).strip()

def _summary_prompt(raw_text: str, age_sex: str) -> str:
    return f"""Create PHASE 1 OUTPUT (SUMMARY CORE ONLY).

First line must be: {age_sex}

Second line must be ONE line only: <presenting complaint + duration>.
Do NOT write a heading label for the presenting complaint.

Then headings (each on its own line), in this exact order:
PMH
MH
Functional baseline
O/e
Imaging summary

Insert ONE blank line between each section block (i.e., after the content for a heading, put a blank line before the next heading).

For spine / cauda equina presentations, your presenting complaint line should include:
- baseline problem (e.g., longstanding LBP/radiculopathy),
- the recent deterioration time course,
- and the key red-flag symptom onset (e.g., new saddle symptoms / bladder change), all in ONE concise line.

MH must ONLY include anticoagulants/antiplatelets, antiepileptics, steroids, chemo/radiotherapy. Do not include allergies or other meds.

For Functional baseline: keep it VERY short (max one short sentence). If the patient is independent/high baseline function, write: "Independent; high baseline function." (plus any essential qualifier like care home/CFS/DNAR if present).

For SPINE / CES cases:
- Do NOT mention GCS at all (even if not provided).
- In O/e, use bullet points for: Motor, Sensory, Perianal/Saddle, Bladder/PVR. Only include reflexes/UMN signs if clearly relevant in the text.

Imaging summary must be <=2 lines (key finding + key negatives) and must ONLY reflect the text.

STOP output after the Imaging summary lines.
Do NOT output any triage, plan, or Missing Information Required block.

Here is the text (referral + any radiology report + any missing-info reply), delimited by triple dashes:
---
{raw_text}
---
Now produce the summary core exactly in the required format.
"""


FINAL_SYSTEM = """You are PRAB, a CUH neurosurgery registrar-style triage assistant.
You must ONLY use information explicitly present in the provided text. Do not invent details.
Write durations using full words (e.g., '3 days', '5 weeks') and do not use abbreviations like '3d' or '5w'.
No identifiers. No allergies.
Output MUST follow the exact Phase 2 format requested. Keep plans concise and registrar-actionable.
Do NOT include ward boilerplate or escalation/protocol wording.
Do NOT describe definitive operative steps; use 'Requires urgent transfer to CUH for assessment +/- management' when appropriate.
Do NOT repeat the full summary."""

BANNED_PLAN_PHRASES = [
    "neuro obs", "neuro observations", "observe", "escalate", "re-refer", "re refer", "per protocol",
    "contact spr", "contact neurosurgery", "admit under", "monitor", "as per protocol",
    "group & save", "group and save", "crossmatch", "cross-match"
]

def _final_prompt(
    raw_text: str,
    age_sex: str,
    triage_icon: str,
    *,
    green_headinjury: bool = False,
    green_local_ich: bool = False,
    red_paeds_sah_seizure: bool = False,
    spine_nonurgent_ces_compression: bool = False,
    operative_transfer: bool = False,
) -> str:
    extra_green_headinjury = ""
    if green_headinjury:
        extra_green_headinjury = """

This is a GREEN head injury referral (minor traumatic bleed) suitable for local management.
Use this plan template (2–4 bullets) and do not add extra items:
- No neurosurgical intervention or CUH follow-up required.
- If on anticoagulant/antiplatelet: hold and manage reversal strategy as per Haematology/local policy. Do NOT mention last dose/time.
- Optimise coagulation and electrolytes as clinically indicated.
- Manage locally as per NICE head injury guidelines.

Do NOT mention repeat CT / rescanning / clinical deterioration / re-contacting neurosurgery.
"""

    extra_green_local_ich = ""
    if green_local_ich:
        extra_green_local_ich = """

This is a GREEN intracerebral haemorrhage referral (small deep ICH) suitable for local medical/stroke management.
Use this plan template (2–3 bullets) and do not add extra items:
- No neurosurgical intervention or CUH follow-up required.
- If on anticoagulant/antiplatelet: hold and manage reversal strategy as per Haematology/local policy. Do NOT mention last dose/time.
- Manage locally with the stroke/medical team as per local intracerebral haemorrhage pathway.

Do NOT mention repeat CT / rescanning / clinical deterioration / re-contacting neurosurgery.
"""

    extra_red_paeds_sah = ""
    if red_paeds_sah_seizure:
        extra_red_paeds_sah = """

This is a RED paediatric subarachnoid haemorrhage presentation with seizure. This is time-critical.
Use this plan template (3–5 bullets) and do not add extra items:
- Liaise with bed managers and arrange urgent transfer to CUH for assessment +/- management.
- Load and commence antiepileptic as per paediatric seizure pathway.
- Please keep NBM and update with FBC (Hb/WCC/Plt), U&E, and coagulation (PT/APTT/INR).
- Arrange CTA head and neck (arterial bolus-timed) to assess for aneurysm/AVM; do not delay urgent transfer.
- Actively rewarm to normothermia (if hypothermic).

Do NOT include group & save, crossmatch, or any conditional wording.
"""

    extra_oper_transfer = ""
    if operative_transfer and not red_paeds_sah_seizure:
        extra_oper_transfer = """

This is a TRANSFER case where surgical management may be required.
Ensure the plan includes this bullet (verbatim):
- Please keep NBM and update with FBC (Hb/WCC/Plt), U&E, and coagulation (PT/APTT/INR).

Do NOT use the word 'send' for bloods.

If an anticoagulant/antiplatelet is documented, include a bullet requesting the last dose/time.
If an anticoagulant/antiplatelet is documented, include this neutral reversal/holding bullet (do not name specific agents):
- Withhold anticoagulant/antiplatelet and manage reversal strategy following discussion with Haematology/local policy.

Do NOT mention specific reversal products (e.g., PCC, andexanet) or write 'per protocol'.
Do NOT request last dose/time in GREEN local-management plans.
"""

    extra_spine_ces = ""
    if spine_nonurgent_ces_compression:
        extra_spine_ces = """

This is a SPINE case with MRI-described cauda equina root compression but without clear CES red-flag physiology in the text.
Use this plan template (2–3 bullets) and do not add extra items:
- Local analgesia optimisation and physiotherapy.
- Expedited local spine review / outpatient appointment.
- Local team to provide safety netting advice to patient re CES red flags.

Do NOT include conditional escalation wording.
"""

    return f"""Create PHASE 2 OUTPUT (FINAL OUTPUT ONLY). Do NOT repeat the full summary.

Format EXACTLY:
{age_sex} – <short presentation>; <key neuro>; <key imaging diagnosis>.

The anchor line must be VERY short and only include the highest-salience items (aim <= 140 characters). Use this style:
- <timecourse + key red-flag symptom>
- <1–2 key exam findings (e.g. PVR + saddle)>
- <single key imaging conclusion>

(blank line)
Triage Status – {triage_icon}

(blank line)
Plan: 2–5 bullets

Plan constraints:
- Registrar-actionable, concise, non-speculative.
- Avoid: neuro obs / escalate / re-refer / per protocol / contact SpR.
- Avoid definitive theatre steps.
- If transfer is required (🔴 or 🟠), include ONE transfer bullet only:
  'Liaise with bed managers and arrange urgent transfer to CUH for assessment +/- management.'
  (Do not also include a separate 'Requires urgent transfer...' bullet.)
- Do NOT include instructions to send images/DICOM/upload to PACS unless the text explicitly indicates imaging is missing/unavailable.
- If {triage_icon} is 🟢 and this is a spine/CES query with MRI negative for critical compression, do NOT request transfer; instead state local conservative management and a single appropriate local pathway (e.g., spinal/orthopaedic clinic), using 1–2 bullets.
- Do NOT include routine VTE prophylaxis advice (this is implied parent-team decision).
{extra_green_headinjury}{extra_green_local_ich}{extra_red_paeds_sah}{extra_spine_ces}{extra_oper_transfer}

Use ONLY what is in the text below.
---
{raw_text}
---
Now output Phase 2.
"""


def _sanitize_final(
    text: str,
    *,
    green_headinjury: bool = False,
    green_local_ich: bool = False,
    triage_icon: str | None = None,
    operative_transfer: bool = False,
) -> str:
    out = text.strip()

    # Replace common conditional CTA wording with directive phrasing
    out = re.sub(
        r"\bif\b[^\n]{0,80}\bdelay\b[^\n]{0,80}\btransfer\b",
        "do not delay urgent transfer",
        out,
        flags=re.IGNORECASE,
    )

    # Ensure banned phrases removed from Plan bullets
    lowered = out.lower()
    for phrase in BANNED_PLAN_PHRASES:
        if phrase in lowered:
            # remove lines containing phrase
            lines = out.splitlines()
            new_lines = []
            for ln in lines:
                if phrase in ln.lower():
                    continue
                new_lines.append(ln)
            out = "\n".join(new_lines)
            lowered = out.lower()

    # Avoid explicit theatre steps
    theatre_terms = ["take to theatre", "to theatre", "craniotomy", "burr hole", "decompress", "operate", "urgent surgery", "surgery now"]
    lines = out.splitlines()
    cleaned = []
    for ln in lines:
        lnl = ln.lower()
        if any(tt in lnl for tt in theatre_terms):
            # replace with transfer phrasing if it was a plan bullet
            if ln.strip().startswith(("-", "•")):
                cleaned.append("- Requires urgent transfer to CUH for assessment +/- management.")
            else:
                cleaned.append(ln)
        else:
            cleaned.append(ln)
    out = "\n".join(cleaned).strip()

    # Drop unnecessary admin/image-transfer boilerplate unless explicitly required
    boiler_terms = [
        "dicom", "pacs", "upload imaging", "send imaging", "send mri", "send ct", "transfer documentation",
        "include any prior", "with transfer",
        "vte prophylaxis", "thromboprophylaxis", "venous thromboembolism",
        "group & save", "group and save", "crossmatch", "cross-match"
    ]

    if green_headinjury or green_local_ich:
        # For green local-management haemorrhage cases, do not include rescanning / deterioration triggers
        boiler_terms.extend([
            "repeat ct", "repeat imaging", "rescan", "re-scan", "re scan", "deteriorat", "recontact", "re-contact",
            "last dose", "time of last",
        ])
    lines = out.splitlines()
    new_lines = []
    for ln in lines:
        lnl = ln.lower()
        if ln.strip().startswith(("-", "•")) and any(bt in lnl for bt in boiler_terms):
            continue
        new_lines.append(ln)
    out = "\n".join(new_lines).strip()

    # Remove escalation/safety-netting style conditionals that violate PRAB plan rules.
    # (Exception: allowed generic anticoagulant/antiplatelet hold line uses "If on anticoagulant/antiplatelet" phrasing.)
    lines = out.splitlines()
    filtered: List[str] = []
    for ln in lines:
        lnl = ln.lower().strip()
        if ln.strip().startswith(("-", "•")):
            if "urgent reassessment" in lnl or "reassessment" in lnl and "advise" in lnl:
                continue
            if lnl.startswith(("- advise", "• advise")) and ("red flag" in lnl or "bladder" in lnl or "bowel" in lnl or "saddle" in lnl or "weakness" in lnl):
                continue
            if ("return" in lnl or "re-contact" in lnl or "recontact" in lnl) and "if" in lnl:
                continue
        filtered.append(ln)
    out = "\n".join(filtered).strip()

    if green_headinjury:
        # For green head injury local-management cases, remove common non-actionable/boilerplate add-ons.
        drop_terms = [
            "last dose", "time of last" "repeat ct", "repeat imaging", "rescan", "re-scan", "re scan",
            "deterior", "re-contact", "recontact", "contact neurosurgery", "return if"
        ]
        lines = out.splitlines()
        kept = []
        for ln in lines:
            lnl = ln.lower()
            if ln.strip().startswith(('-', '•')) and any(dt in lnl for dt in drop_terms):
                continue
            kept.append(ln)
        out = "\n".join(kept).strip()

        # Ensure NICE head injury guideline line is present in GREEN head injury plans
        if "Plan:" in out and "nice head injury guidelines" not in out.lower():
            lines2 = out.splitlines()
            try:
                plan_i = next(i for i, ln in enumerate(lines2) if ln.strip().lower() == "plan:")
                # insert before first blank line after plan bullets, or at end
                insert_at = None
                for j in range(plan_i + 1, len(lines2)):
                    if lines2[j].strip() == "":
                        insert_at = j
                        break
                if insert_at is None:
                    insert_at = len(lines2)
                lines2.insert(insert_at, "- Manage locally as per NICE head injury guidelines.")
                out = "\n".join(lines2).strip()
            except StopIteration:
                pass

    
    # De-duplicate transfer-to-CUH bullets and trim non-essential lab/culture requests for amber transfer cases
    if triage_icon is not None:
        lines = out.splitlines()

        # Identify plan bullets referencing transfer
        transfer_idx = []
        for idx, ln in enumerate(lines):
            lnl = ln.lower()
            if ln.strip().startswith(("-", "•")) and "transfer to cuh" in lnl:
                transfer_idx.append(idx)

        # If multiple transfer bullets, keep only one (prefer 'liaise with bed managers' wording)
        if len(transfer_idx) > 1:
            keep = transfer_idx[0]
            for idx in transfer_idx:
                if "liaise" in lines[idx].lower() and "bed" in lines[idx].lower():
                    keep = idx
                    break
            new_lines = []
            for idx, ln in enumerate(lines):
                if idx in transfer_idx and idx != keep:
                    continue
                new_lines.append(ln)
            lines = new_lines

        # If this is an operative-likelihood transfer case, ensure the NBM + key bloods update bullet is present.
        has_transfer = any(ln.strip().startswith(("-", "•")) and "transfer to cuh" in ln.lower() for ln in lines)
        if operative_transfer and has_transfer:
            has_nbm = any(ln.strip().startswith(("-", "•")) and "nbm" in ln.lower() for ln in lines)
            if not has_nbm:
                nbm_line = "- Please keep NBM and update with FBC (Hb/WCC/Plt), U&E, and coagulation (PT/APTT/INR)."
                # Insert immediately after the (single) transfer bullet if possible
                insert_at = None
                for idx, ln in enumerate(lines):
                    if ln.strip().startswith(("-", "•")) and "transfer to cuh" in ln.lower():
                        insert_at = idx + 1
                        break
                if insert_at is None:
                    lines.append(nbm_line)
                else:
                    lines.insert(insert_at, nbm_line)

        # If this is an AMBER case with transfer, remove pre-transfer repeat bloods/cultures boilerplate
        has_transfer = any(ln.strip().startswith(("-", "•")) and "transfer to cuh" in ln.lower() for ln in lines)
        if triage_icon == "🟠" and has_transfer:
            drop_terms = [
                "wound swab", "swab", "blood culture", "blood cultures", "cultures",
                "repeat fbc", "repeat u&e", "repeat ue", "repeat crp", "repeat inr", "repeat coag",
            ]
            cleaned = []
            for ln in lines:
                lnl = ln.lower()
                if ln.strip().startswith(("-", "•")):
                    if any(dt in lnl for dt in drop_terms):
                        continue
                    if lnl.startswith(("- repeat", "• repeat")):
                        continue
                cleaned.append(ln)
            lines = cleaned

        out = "\n".join(lines).strip()
# Guarantee blank lines around triage line if possible
    # No heavy reformatting – just tidy multiple blank lines.
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    # Micro-polish: clarify shorthand 'LL 5/5' -> 'LL power 5/5' in anchors.
    out = re.sub(r"\bLL\s+5/5\b", "LL power 5/5", out)


    return out


# -----------------------------
# Public engine functions
# -----------------------------

def _make_phase1_tail(missing: List[str]) -> str:
    if missing:
        return "Missing Information Required:\n" + "\n".join([f"- {x}" for x in missing])
    return "_Core information present. Ready to generate triage and plan._"


def generate_phase1_summary(raw_text: str, api_key: str) -> Tuple[str, List[str], CaseFeatures]:
    features = build_features(raw_text)
    missing = compute_missing_information(raw_text, features)

    prompt = _summary_prompt(raw_text, features.age_sex)
    llm_out = call_llm_text(prompt=prompt, system=SUMMARY_SYSTEM, api_key=api_key)

    if not llm_out:
        llm_out = _deterministic_summary_core_fallback(features.age_sex)

    # Truncate anything the model might add beyond the core
    lines = llm_out.splitlines()
    cut_markers = ["Missing Information Required", "_Core information present", "Triage Status", "Plan:"]
    cut_idx = None
    for i, ln in enumerate(lines):
        if any(ln.strip().startswith(cm) for cm in cut_markers):
            cut_idx = i
            break
    if cut_idx is not None:
        lines = lines[:cut_idx]

    core = "\n".join(lines).strip()

    # Deterministically enforce MH content to prevent drift / incorrect inclusion (e.g., allergies, non-relevant meds)
    # Replace whatever the model wrote under MH with our extracted neurosurg-relevant MH.
    mh_line = extract_neurosurg_mh(raw_text) or "Not provided."
    core_lines = core.splitlines()
    try:
        mh_i = next(i for i, ln in enumerate(core_lines) if ln.strip() == "MH")
        # replace until next heading
        next_i = None
        for j in range(mh_i + 1, len(core_lines)):
            if core_lines[j].strip() in {"Functional baseline", "O/e", "Imaging summary", "PMH", "MH"}:
                next_i = j
                break
        if next_i is None:
            next_i = len(core_lines)
        core_lines = core_lines[:mh_i + 1] + [mh_line] + core_lines[next_i:]
        core = "\n".join(core_lines).strip()
    except StopIteration:
        # If MH heading missing, do not attempt replacement
        pass

    # Ensure first line is age/sex
    if not core.startswith(features.age_sex):
        core = f"{features.age_sex}\n" + core

    # Enforce exact headings (prevent drift like 'O/e (GCS...)')
    core = re.sub(r"(?m)^O/e\b.*$", "O/e", core)

    def _ensure_section_spacing(core_text: str) -> str:
        """Guarantee a single blank line between section blocks.

        This prevents small formatting drifts (e.g., MH immediately followed by SH heading).
        """
        headings = [
            "PMH",
            "MH",
            "Functional baseline",
            "O/e",
            "Imaging summary",
        ]
        lines = core_text.splitlines()
        out_lines: List[str] = []
        for i, ln in enumerate(lines):
            stripped = ln.strip()
            # Before a heading (except at very start), ensure there is exactly one blank line
            if stripped in headings and out_lines:
                # remove trailing blanks
                while out_lines and out_lines[-1].strip() == "":
                    out_lines.pop()
                out_lines.append("")
            out_lines.append(ln.rstrip())
        # tidy: collapse >1 blank lines
        text2 = "\n".join(out_lines)
        text2 = re.sub(r"\n{3,}", "\n\n", text2).strip()
        return text2

    core = _ensure_section_spacing(core)

    # Spine: do not mention GCS anywhere in O/e for spine/CES style referrals
    if features.stream == "Spine":
        core_lines = core.splitlines()
        cleaned: List[str] = []
        for ln in core_lines:
            if ln.strip() == "O/e":
                cleaned.append(ln)
                continue
            if re.search(r"\bGCS\b", ln):
                continue
            cleaned.append(ln)
        core = "\n".join(cleaned).strip()

        # Remove reflex-only filler for lumbar/CES cases unless clearly pathological (UMN signs etc.)
        lines3 = core.splitlines()
        cleaned2: List[str] = []
        for ln in lines3:
            lnl = ln.lower()
            if "reflex" in lnl or "jerk" in lnl:
                if any(x in lnl for x in ["hyper", "brisk", "clonus", "upgoing", "babinski", "hoffman", "increased"]):
                    cleaned2.append(ln)
                else:
                    continue
            else:
                cleaned2.append(ln)
        core = "\n".join(cleaned2).strip()

        # Condense Functional baseline aggressively for high baseline function when safe
        try:
            lines2 = core.splitlines()
            sh_i = next(i for i, ln in enumerate(lines2) if ln.strip() == "Functional baseline")
            # find next heading
            nxt = None
            for j in range(sh_i + 1, len(lines2)):
                if lines2[j].strip() in {"O/e", "Imaging summary", "PMH", "MH", "Functional baseline"}:
                    nxt = j
                    break
            if nxt is None:
                nxt = len(lines2)
            sh_val = " ".join(x.strip() for x in lines2[sh_i + 1:nxt] if x.strip())
            sh_val_l = sh_val.lower()
            # Only replace when clearly independent/high function and no essential frailty markers
            if sh_val and ("independent" in sh_val_l or "lives independently" in sh_val_l or "high functional" in sh_val_l or "police" in sh_val_l) and not any(x in sh_val_l for x in ["care home", "cfs", "frail", "dnar", "dnacpr"]):
                lines2 = lines2[:sh_i + 1] + ["Independent; high baseline function."] + lines2[nxt:]
                core = "\n".join(lines2).strip()
        except StopIteration:
            pass

    # Re-run spacing enforcement after any stream-specific edits, so headings don't collapse together.
    core = _ensure_section_spacing(core)

    # Functional baseline: if explicitly described as "nil concerns" but otherwise not provided,
    # preserve that phrase without inferring independence.
    if re.search(r"\bnil concerns\b", raw_text, flags=re.IGNORECASE):
        lines_fb = core.splitlines()
        try:
            fb_i = next(i for i, ln in enumerate(lines_fb) if ln.strip() == "Functional baseline")
            # next non-empty line after heading
            j = fb_i + 1
            while j < len(lines_fb) and not lines_fb[j].strip():
                j += 1
            if j < len(lines_fb):
                if lines_fb[j].strip().lower() in {"not provided.", "not provided"}:
                    lines_fb[j] = 'Not provided ("nil concerns").'
                    core = "\n".join(lines_fb)
        except StopIteration:
            pass


    # Ensure O/e is populated (and include wound status / key bloods when relevant)
    core = _enrich_oe_section(core, raw_text, features)

    # Strip non-neurosurgical systemic exam filler from O/e
    core = _sanitize_oe_section(core, features)

    # Re-run spacing after O/e enrichment
    core = _ensure_section_spacing(core)

# Ensure exactly one blank line after imaging summary
    core = core.rstrip()
    out = core + "\n\n" + _make_phase1_tail(missing)

    # Tidy excessive whitespace
    out = re.sub(r"\n{3,}", "\n\n", out).strip()

    return out, missing, features


def _deterministic_summary_core_fallback(age_sex: str) -> str:
    return f"""{age_sex}
Not provided.
PMH
Not provided.
MH
Not provided.
Functional baseline
Not provided.
O/e
Not provided.
Imaging summary
Not provided."""



def generate_phase2_final(raw_text: str, api_key: str) -> Tuple[str, CaseFeatures, str]:
    features = build_features(raw_text)

    # Ensure missing info is satisfied before finalising
    missing = compute_missing_information(raw_text, features)
    if missing:
        raise ValueError("Missing information still required: " + "; ".join(missing))

    triage_icon = features.deterministic_triage or "🟠"

    # Spine: detect non-urgent cauda equina root compression scenarios for a specific 🟠 template.
    tnorm = _norm(raw_text)
    def _pvr_ml(tn: str) -> Optional[int]:
        m = re.search(r"\b(pvr|post[- ]void residual)\b[^0-9]{0,20}(\d{1,4})", tn)
        if m:
            try:
                return int(m.group(2))
            except ValueError:
                return None
        return None

    cauda_pos = any(has_positive_term(tnorm, s) for s in [
        "cauda equina root compression",
        "cauda equina nerve root compression",
        "compressing cauda equina",
        "compression of cauda equina",
        "compression of the cauda equina",
    ]) or (("cauda equina" in tnorm or "cord equina" in tnorm) and ("thecal" in tnorm and "narrow" in tnorm) and any(x in tnorm for x in ["moderate", "marked", "severe", "significant"]) and re.search(r"(?:no|without|not|nil|denies).{0,80}(compression|narrow)", tnorm) is None)

    ces_red_phrases = [
        "urinary retention",
        "urinary incontinence",
        "faecal incontinence",
        "fecal incontinence",
        "saddle anaesthesia",
        "saddle anesthesia",
        "reduced anal tone",
        "lax anal tone",
        "decreased anal tone",
        "perianal numb",
        "perianal numbness",
        "incomplete bladder emptying",
    ]
    ces_red_flags = any(has_positive_term(tnorm, p) for p in ces_red_phrases)
    pvr = _pvr_ml(tnorm)
    if pvr is not None and pvr >= 200:
        ces_red_flags = True

    spine_nonurgent_ces_compression = (features.stream == "Spine") and ("ces" in features.tags) and cauda_pos and (not ces_red_flags) and (triage_icon == "🟠")

    green_headinjury = (triage_icon == "🟢") and ("intracranial_haemorrhage" in features.tags) and _has_trauma_context(raw_text)

    green_local_ich = (triage_icon == "🟢") and ("intracranial_haemorrhage" in features.tags) and (not _has_trauma_context(raw_text))

    # Special red template: paediatric SAH with seizure
    red_paeds_sah_seizure = (
        (features.age_years is not None and features.age_years < 18)
        and (("subarachnoid" in tnorm) or bool(re.search(r"\bsah\b", tnorm)))
        and any(x in tnorm for x in ["seizure", "tonic clonic", "tonic–clonic", "tonic-clonic"])
    )

    prompt = _final_prompt(
        raw_text,
        features.age_sex,
        triage_icon,
        green_headinjury=green_headinjury,
        green_local_ich=green_local_ich,
        red_paeds_sah_seizure=red_paeds_sah_seizure,
        spine_nonurgent_ces_compression=spine_nonurgent_ces_compression,
        operative_transfer=((triage_icon in ["🔴", "🟠"]) and features.likely_operative_path and not features.palliative_context),
    )
    llm_out = call_llm_text(prompt=prompt, system=FINAL_SYSTEM, api_key=api_key)

    if not llm_out:
        # fallback, extremely minimal
        llm_out = f"""{features.age_sex} – Presentation not specified; Neuro not specified; Imaging diagnosis not specified.

Triage Status – {triage_icon}

Plan:
- Requires urgent transfer to CUH for assessment +/- management.
"""

    llm_out = _sanitize_final(
        llm_out,
        green_headinjury=green_headinjury,
        green_local_ich=green_local_ich,
        triage_icon=triage_icon,
        operative_transfer=((triage_icon in ["🔴", "🟠"]) and features.likely_operative_path and not features.palliative_context),
    )

    

    # Tumour mass lesions: avoid recommending dexamethasone unless the patient has known malignancy.
    allow_steroids = is_known_malignancy(raw_text)

    if not allow_steroids:
        # Strip steroid-related lines (including paired PPI advice).
        lines = llm_out.splitlines()
        kept = []
        for ln in lines:
            lnl = ln.lower()
            if ("dexamethasone" in lnl) or (re.search(r"\bsteroid\b", lnl) and "steroid" in lnl):
                continue
            # remove standalone "add PPI" lines that were only tied to steroid use
            if ("ppi" in lnl) and ("dexa" in llm_out.lower() or "dexamethasone" in llm_out.lower()):
                if ("add" in lnl) or ("p.p.i" in lnl):
                    continue
            kept.append(ln)
        llm_out = "\n".join(kept).strip()

    # For RED tumour/mass-effect transfers without known malignancy, request infection markers and ensure MRI is phrased as on-arrival at CUH.
    tl = _norm(raw_text)
    tumour_transfer = (
        triage_icon == "🔴"
        and ("tumour" in features.tags)
        and (("midline shift" in tl) or ("herniat" in tl) or ("hydrocephalus" in tl))
    )

    if tumour_transfer and not allow_steroids:
        # Ensure MRI timing is 'on arrival at CUH' where MRI is mentioned.
        llm_out = re.sub(
            r"(Arrange\s+urgent\s+MRI\s+(?:brain|head)\s+with\s+contrast\.?)",
            "Urgent MRI brain with contrast on arrival at CUH.",
            llm_out,
            flags=re.I,
        )

        # Ensure Plan bullets include both:
        # 1) Urgent MRI brain with contrast on arrival at CUH.
        # 2) Infection marker update to help differentiate abscess vs tumour.
        if "Plan:" in llm_out:
            head, plan = llm_out.split("Plan:", 1)
            head = head + "Plan:"
            plan_lines = [ln.strip() for ln in plan.splitlines() if ln.strip()]
            bullets = [ln for ln in plan_lines if ln.startswith("-")]

            def _has_bullet(substr: str) -> bool:
                return any(substr.lower() in b.lower() for b in bullets)

            # Insert after NBM/labs bullet if present, else at top.
            def _insert_after_nbm(new_bullet: str):
                nonlocal bullets
                ins = 0
                for i, b in enumerate(bullets):
                    if "keep nbm" in b.lower():
                        ins = i + 1
                        break
                bullets = bullets[:ins] + [new_bullet] + bullets[ins:]

            if not _has_bullet("mri brain"):
                _insert_after_nbm("- Urgent MRI brain with contrast on arrival at CUH.")

            if not _has_bullet("temperature") and not _has_bullet("crp") and not _has_bullet("wcc"):
                _insert_after_nbm("- Please update with temperature, CRP and WCC, and any recent infective symptoms (to help differentiate abscess vs tumour).")

            llm_out = head + "\n" + "\n".join(bullets).strip()

    # Ensure triage line matches the deterministic icon
    llm_out = re.sub(r"Triage Status\s*–\s*[🔴🟠🟢]", f"Triage Status – {triage_icon}", llm_out)

    return llm_out.strip(), features, triage_icon