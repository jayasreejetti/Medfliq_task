"""Layout-aware PDF parser for official ICMR Standard Treatment Workflows (STWs) and clinical guidelines."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import fitz

from configs.settings import PARSED_DOCS_PATH, RAW_PDF_DIR

# Known document metadata & specialty defaults
DOCUMENT_CATALOG: Dict[str, Dict[str, str]] = {
    "1793170680_1725444938_stw_manual_v1_stw_i.pdf": {
        "title": "ICMR Standard Treatment Workflows Volume I",
        "doc_type": "STW_VOLUME",
        "edition": "2019 (Vol 1)",
        "default_specialty": "General Medicine",
    },
    "1733131854_icmr_stw_ptb_eptb.pdf": {
        "title": "ICMR STW Special Edition: Paediatric & Extrapulmonary Tuberculosis",
        "doc_type": "STW_VOLUME",
        "edition": "2022 (Vol 2)",
        "default_specialty": "Tuberculosis",
    },
    "1733131850_stw_vol_3_20222.pdf": {
        "title": "ICMR Standard Treatment Workflows Volume III",
        "doc_type": "STW_VOLUME",
        "edition": "2022 (Vol 3)",
        "default_specialty": "Multi-Specialty",
    },
    "1733131852_stw_vol_4_2024.pdf": {
        "title": "ICMR Standard Treatment Workflows Volume IV",
        "doc_type": "STW_VOLUME",
        "edition": "2024 (Vol 4)",
        "default_specialty": "Multi-Specialty",
    },
    "1733214641_endocrinology.pdf": {
        "title": "ICMR STW Endocrinology",
        "doc_type": "STW_SPECIALTY",
        "edition": "2024",
        "default_specialty": "Endocrinology",
    },
    "1742815718_tibialplateaufractures.pdf": {
        "title": "ICMR STW Tibial Plateau Fractures",
        "doc_type": "STW_SINGLE",
        "edition": "2025",
        "default_specialty": "Orthopaedics",
    },
    "1765885318_maleinfertility2.pdf": {
        "title": "ICMR STW Male Infertility",
        "doc_type": "STW_SINGLE",
        "edition": "2025",
        "default_specialty": "Urology",
    },
    "1768800256_urology_all.pdf": {
        "title": "ICMR STW Urology (Updated)",
        "doc_type": "STW_SPECIALTY",
        "edition": "2025",
        "default_specialty": "Urology",
    },
    "1771492063_bradyarrthymia13_2_2.pdf": {
        "title": "ICMR STW Bradyarrhythmias (Updated)",
        "doc_type": "STW_SINGLE",
        "edition": "2026",
        "default_specialty": "Cardiology",
    },
    "1771568637_obg_all-2.pdf": {
        "title": "ICMR STW Obstetrics & Gynecology (Updated)",
        "doc_type": "STW_SPECIALTY",
        "edition": "2026",
        "default_specialty": "Obstetrics & Gynecology",
    },
    "1778941063_hypertensioninadults_final.pdf": {
        "title": "ICMR STW Hypertension in Adults (May 2026)",
        "doc_type": "STW_SINGLE",
        "edition": "May 2026",
        "default_specialty": "Cardiology",
    },
    "1793170714_cardiologyall.pdf": {
        "title": "ICMR STW Cardiology (Updated)",
        "doc_type": "STW_SPECIALTY",
        "edition": "2026",
        "default_specialty": "Cardiology",
    },
    "1793170716_nephrology.pdf": {
        "title": "ICMR STW Nephrology (Updated)",
        "doc_type": "STW_SPECIALTY",
        "edition": "2026",
        "default_specialty": "Nephrology",
    },
    "Treatment_Guidelines_2019_Final.pdf": {
        "title": "ICMR Treatment Guidelines for Antimicrobial Use in Common Syndromes",
        "doc_type": "CLINICAL_GUIDELINE",
        "edition": "2019",
        "default_specialty": "Infectious Diseases & Antimicrobial Stewardship",
    },
    "ICMR_GuidelinesType2diabetes2018_0.pdf": {
        "title": "ICMR Guidelines for Management of Type 2 Diabetes",
        "doc_type": "CLINICAL_GUIDELINE",
        "edition": "2018",
        "default_specialty": "Endocrinology",
    },
    "ICMR_Guidelines_for_Management_of_Type_1_Diabetes.pdf": {
        "title": "ICMR Guidelines for Management of Type 1 Diabetes",
        "doc_type": "CLINICAL_GUIDELINE",
        "edition": "2022",
        "default_specialty": "Endocrinology",
    },
    "Diagnosis_and_management_of_CROs.pdf": {
        "title": "ICMR Guidelines on Diagnosis and Management of Carbapenem Resistant Organisms (CROs)",
        "doc_type": "CLINICAL_GUIDELINE",
        "edition": "2024",
        "default_specialty": "Infectious Diseases & Antimicrobial Stewardship",
    },
    "NEDL_2019.pdf": {
        "title": "ICMR National Essential Diagnostics List (NEDL)",
        "doc_type": "CLINICAL_GUIDELINE",
        "edition": "2019",
        "default_specialty": "Diagnostics & Laboratory Medicine",
    },
}

KNOWN_SPECIALTIES = {
    "NEPHROLOGY",
    "PULMONOLOGY",
    "UROLOGY",
    "NEUROLOGY",
    "CARDIOLOGY",
    "PAEDIATRICS",
    "PEDIATRICS",
    "OBG",
    "OBSTETRICS & GYNECOLOGY",
    "OBSTETRICS AND GYNECOLOGY",
    "PSYCHIATRY",
    "ENT",
    "DERMATOLOGY",
    "ENDOCRINOLOGY",
    "GASTROENTEROLOGY",
    "GENERAL SURGERY",
    "HAEMOLYTIC ANAEMIA",
    "INFERTILITY",
    "NEONATOLOGY",
    "ONCOLOGY",
    "OPHTHALMOLOGY",
    "ORTHOPAEDICS",
    "PAEDIATRIC SURGERY",
    "PEDIATRIC SURGERY",
    "PAEDIATRIC TUBERCULOSIS",
    "ADULT EXTRAPULMONARY TUBERCULOSIS",
    "INVESTIGATIONS & TREATMENT",
    "CARDIOTHORACIC AND VASCULAR SURGERY (CTVS)",
    "INTERVENTIONAL RADIOLOGY",
    "NEUROSURGERY",
    "PEDIATRIC CARDIOLOGY",
}

BOILERPLATE_PATTERNS = [
    re.compile(r"This STW has been prepared by national experts of India.*?Government of India\.?", re.I | re.S),
    re.compile(r"These STWs have been prepared by national experts of India.*?Government of India\.?", re.I | re.S),
    re.compile(r"There will be no indemnity for direct or indirect consequences\.?", re.I),
    re.compile(r"Kindly visit (our web portal|the website of (DHR|ICMR)).*?for more information\.?", re.I),
    re.compile(r"©\s*(Indian Council of Medical Research|Department of Health Research|DHR and ICMR|ICMR).*?(India\.?)?", re.I),
    re.compile(r"Department of Health Research\s*\n\s*Ministry of Health.*?Government of India", re.I),
    re.compile(r"All rights reserved\. No part of these workflows.*", re.I),
]

ICD_RE = re.compile(r"\b(ICD[-\s]*(?:10|11)[-\s:]*[A-Z][A-Z0-9][A-Z0-9.\-]{1,9})\b", re.I)

SECTION_KEYWORDS = (
    "DIAGNOSIS",
    "WHEN TO SUSPECT",
    "CONSIDER",
    "CLINICAL FEATURES",
    "PRESENTATION",
    "SYMPTOMS",
    "SIGNS",
    "HISTORY",
    "EXAMINATION",
    "RISK FACTORS",
    "ETIOLOGY",
    "CAUSES",
    "CLASSIFICATION",
    "CATEGORIZE",
    "EVALUATION",
    "WORKUP",
    "WORK-UP",
    "INVESTIGATIONS",
    "ESSENTIAL INVESTIGATIONS",
    "OTHER INVESTIGATIONS",
    "OPTIONAL INVESTIGATIONS",
    "DIAGNOSTIC ALGORITHM",
    "MANAGEMENT",
    "PHARMACOTHERAPY",
    "TREATMENT",
    "THERAPY",
    "DRUG",
    "DOSAGE",
    "SURGICAL",
    "GENERAL MEASURES",
    "INITIAL ASSESSMENT",
    "LIFESTYLE MODIFICATION",
    "NON-PHARMACOLOGICAL",
    "DIETARY",
    "COUNSELLING",
    "COUNSELING",
    "MONITORING",
    "FOLLOW UP",
    "FOLLOW-UP",
    "COMPLICATIONS",
    "RED FLAG",
    "REFERRAL",
    "WHEN TO REFER",
    "PREVENTION",
    "CONTRAINDICATIONS",
    "ABBREVIATIONS",
    "REFERENCES",
    "TARGET",
    "INDICATIONS",
    "PREGNANCY",
    "SPECIAL POPULATIONS",
)


@dataclass
class ExtractedSection:
    section_title: str
    section_category: str
    page_number: int
    statements: List[str] = field(default_factory=list)
    raw_text: str = ""


@dataclass
class ExtractedWorkflow:
    workflow_id: str
    doc_filename: str
    doc_title: str
    doc_type: str
    edition: str
    specialty: str
    condition_name: str
    icd_codes: List[str]
    page_start: int
    page_end: int
    sections: List[ExtractedSection] = field(default_factory=list)
    abbreviations: Dict[str, str] = field(default_factory=dict)


def normalize_text(text: str) -> str:
    """Normalize Unicode ligatures, whitespace, and punctuation artifacts from PDFs."""
    text = (
        text.replace("\ufb01", "fi")
        .replace("\ufb02", "fl")
        .replace("\ufb00", "ff")
        .replace("\ufb03", "ffi")
        .replace("\ufb04", "ffl")
        .replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\xa0", " ")
    )
    text = unicodedata.normalize("NFKC", text)
    for pat in BOILERPLATE_PATTERNS:
        text = pat.sub("", text)
    # Collapse excess spaces on each line
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def categorize_section(header: str) -> str:
    h = header.upper()
    if any(k in h for k in ("ABBREVIATION",)):
        return "Abbreviations"
    if any(k in h for k in ("REFERENCE",)):
        return "References"
    if any(k in h for k in ("ESSENTIAL INVESTIGATION", "OPTIONAL INVESTIGATION", "OTHER INVESTIGATION", "INVESTIGATION", "DIAGNOSTIC", "WORKUP", "WORK-UP", "LAB")):
        return "Investigations"
    if any(k in h for k in ("PHARMACOTHERAPY", "DRUG", "DOSAGE", "ANTIBIOTIC", "ANTIMICROBIAL", "MEDICATION", "REGIMEN", "THERAPY", "ATT ")):
        return "Pharmacotherapy"
    if any(k in h for k in ("LIFESTYLE", "DIET", "COUNSEL", "NON-PHARMACOLOGICAL", "PREVENTION")):
        return "Lifestyle & Prevention"
    if any(k in h for k in ("RED FLAG", "WHEN TO REFER", "REFERRAL", "EMERGENCY", "URGENCY", "LIFE THREATENING")):
        return "Red Flags & Referral"
    if any(k in h for k in ("MONITOR", "FOLLOW UP", "FOLLOW-UP", "TARGET")):
        return "Monitoring & Targets"
    if any(k in h for k in ("MANAGEMENT", "TREATMENT", "SURGICAL", "GENERAL MEASURES", "INITIAL ASSESSMENT")):
        return "Management"
    if any(k in h for k in ("DIAGNOSIS", "WHEN TO SUSPECT", "CONSIDER", "CLINICAL FEATURE", "SYMPTOM", "SIGN", "PRESENTATION", "EXAMINATION", "HISTORY", "CLASSIFICATION", "CATEGORIZE")):
        return "Diagnosis & Clinical Features"
    if any(k in h for k in ("RISK FACTOR", "ETIOLOGY", "CAUSE")):
        return "Risk Factors & Etiology"
    if any(k in h for k in ("COMPLICATION", "CONTRAINDICATION", "CAUTION", "AVOID", "DO NOT")):
        return "Complications & Cautions"
    return "Clinical Guidance"


def split_statements(text: str) -> List[str]:
    """Split a block of clinical text into clean, atomic guideline statements."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    statements: List[str] = []
    buf: List[str] = []

    bullet_start = re.compile(r"^(?:[•●▪▸►›◦\-*]|\d{1,2}[.)]|\([a-z0-9]{1,3}\)|[a-z]\))\s+", re.I)

    def flush():
        if not buf:
            return
        joined = " ".join(buf).strip()
        joined = re.sub(r"\s+", " ", joined)
        # Clean leading bullet
        joined = re.sub(r"^[•●▪▸►›◦\-*]+\s*", "", joined).strip()
        if len(joined) >= 6:
            statements.append(joined)
        buf.clear()

    for ln in lines:
        if bullet_start.match(ln):
            flush()
            buf.append(ln)
        else:
            # If line ends sentence or is short standalone header-like item, append thoughtfully
            if buf and (buf[-1].endswith((".", ":", ";")) and len(" ".join(buf)) > 160):
                flush()
            buf.append(ln)
    flush()

    # Further split overly long non-bullet prose paragraphs into sentences
    final_stmts: List[str] = []
    for st in statements:
        if len(st) > 420:
            sents = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", st)
            for s in sents:
                s = s.strip()
                if len(s) >= 12:
                    final_stmts.append(s)
        else:
            final_stmts.append(st)
    return final_stmts


def parse_abbreviations(text: str) -> Dict[str, str]:
    """Extract abbreviation -> full expansion pairs from ABBREVIATIONS blocks."""
    abbrs: Dict[str, str] = {}
    # Match patterns like "ACEi: Angiotensin-converting enzyme inhibitor" or "BP: Blood pressure"
    for m in re.finditer(r"\b([A-Za-z][A-Za-z0-9/\-]{1,12})\s*[:=]\s*([A-Za-z][^;\n,]{3,80})", text):
        k, v = m.group(1).strip(), m.group(2).strip().rstrip(".")
        if k.lower() not in {"note", "dose", "http", "https", "age"} and len(k) <= 12:
            abbrs[k] = v
    return abbrs


def _is_toc_or_frontmatter(text: str, page_idx: int, doc_type: str) -> bool:
    upper = text.upper()
    if page_idx < 4 and any(k in upper for k in ("SUGGESTED CITATION", "CONTRIBUTORS", "EDITORIAL COMMITTEE", "FOREWORD", "PREFACE", "ACKNOWLEDGEMENT")):
        return True
    if "TABLE OF CONTENTS" in upper or "SPECIALITIES COVERED IN THIS EDITION" in upper:
        return True
    if page_idx < 8 and doc_type == "STW_VOLUME" and "STANDARD TREATMENT WORKFLOW" not in upper and len(text.splitlines()) > 18:
        # Check if it's TOC (many short lines without bullets/verbs)
        bullets = text.count("•") + text.count("›")
        if bullets <= 3 and ("INTRODUCTION" in upper or "CARDIOLOGY" in upper and "NEPHROLOGY" in upper):
            return True
    return False


def _detect_specialty_divider(text: str) -> Optional[str]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if 1 <= len(lines) <= 4:
        joined = " ".join(lines).upper()
        for spec in KNOWN_SPECIALTIES:
            if spec == joined or (spec in joined and len(joined) < 48):
                return spec.title()
    return None


def _extract_stw_page_blocks(page: fitz.Page) -> List[Tuple[str, float, bool]]:
    """Extract visually ordered text blocks with max font size and bold indicator."""
    d = page.get_text("dict")
    blocks_out: List[Tuple[float, float, str, float, bool]] = []
    for blk in d.get("blocks", []):
        if blk.get("type") != 0:
            continue
        x0, y0, x1, y1 = blk["bbox"]
        lines_txt: List[str] = []
        max_size = 0.0
        bold_chars = 0
        total_chars = 0
        for ln in blk.get("lines", []):
            spans_txt: List[str] = []
            for sp in ln.get("spans", []):
                t = sp.get("text", "")
                if not t.strip():
                    spans_txt.append(t)
                    continue
                sz = float(sp.get("size", 0.0))
                max_size = max(max_size, sz)
                is_bold = bool(sp.get("flags", 0) & 16) or ("bold" in sp.get("font", "").lower())
                if is_bold:
                    bold_chars += len(t.strip())
                total_chars += len(t.strip())
                spans_txt.append(t)
            joined = "".join(spans_txt).strip()
            if joined:
                lines_txt.append(joined)
        raw = normalize_text("\n".join(lines_txt))
        if raw:
            is_predom_bold = (bold_chars / max(total_chars, 1)) > 0.55
            blocks_out.append((round(y0 / 40.0), x0, raw, max_size, is_predom_bold))
    blocks_out.sort(key=lambda b: (b[0], b[1]))
    return [(b[2], b[3], b[4]) for b in blocks_out]


ICD_TITLE_FALLBACK = {
    "ICD-11-JA43": "Postpartum Haemorrhage (PPH)",
    "ICD-11-BA00": "Hypertension in Adults",
}


def _is_garbled_title(t: str) -> bool:
    if not t or len(t.strip()) < 4:
        return True
    if ICD_RE.fullmatch(t.strip()):
        return True
    non_ascii = sum(1 for c in t if ord(c) > 126 or c in "§¤©®°±µ¶")
    alpha = sum(1 for c in t if c.isalpha() and ord(c) <= 126)
    return (non_ascii > 0 and non_ascii / max(len(t), 1) > 0.1) or alpha < 4


def _fallback_title_from_content(page_text: str, icd_codes: List[str]) -> Optional[str]:
    for code in icd_codes:
        if code in ICD_TITLE_FALLBACK:
            return ICD_TITLE_FALLBACK[code]
    low = page_text.lower()
    if "atonic pph" in low or ("500 ml of blood loss" in low and "pph" in low):
        return "Postpartum Haemorrhage (PPH)"
    if "pentoxifylline" in low or ("claudication" in low and "ischemia" in low):
        return "Chronic Lower Limb Ischemia (CLLI)"
    if "drainage tube" in low and ("abscess" in low or "percutaneous" in low):
        return "Image Guided Drainage of Intra Abdominal Abscess"
    if "cabg" in low and "coronary artery disease" in low:
        return "Surgical Management of Coronary Artery Disease"
    return None


def _extract_stw_title_and_icd(page_text: str, blocks: List[Tuple[str, float, bool]]) -> Tuple[Optional[str], List[str], bool]:
    """Identify condition title, ICD codes, and whether page starts a new STW."""
    is_new_stw = bool(re.search(r"Standard Treatment Work\s*flow", page_text, re.I))
    is_continued = "(Continued)" in page_text or "(continued)" in page_text
    icd_codes = sorted(set(m.group(1).upper().replace(" ", "-") for m in ICD_RE.finditer(page_text)))

    title: Optional[str] = None
    if is_new_stw:
        # Look for text right after "Standard Treatment Workflow..."
        lines = [ln.strip() for ln in page_text.splitlines() if ln.strip()]
        for idx, ln in enumerate(lines):
            if re.search(r"Standard Treatment Work\s*flow", ln, re.I):
                # Check next 1-3 lines for condition name
                cand_parts = []
                for j in range(idx + 1, min(idx + 4, len(lines))):
                    nxt = lines[j]
                    if ICD_RE.search(nxt) or re.match(r"^(Department|Ministry|March|July|May|June|Jan|Feb|Apr|Aug|Sep|Oct|Nov|Dec|\d{4})", nxt, re.I):
                        break
                    if nxt.startswith("(") and "continued" in nxt.lower():
                        continue
                    cand_parts.append(nxt)
                    if len(" ".join(cand_parts)) > 6 and not nxt.endswith(("of", "for", "in", "and", "with", "on")):
                        break
                if cand_parts:
                    cand = " ".join(cand_parts).strip(" :-")
                    if not _is_garbled_title(cand):
                        title = cand
                break
        # Content / ICD fallback (for vector/graphic banner titles like ICD-11-JA43 PPH)
        if not title or _is_garbled_title(title):
            fb = _fallback_title_from_content(page_text, icd_codes)
            if fb:
                title = fb
        # Fallback: largest font block that isn't boilerplate/STW banner/ICD/garbled
        if not title and blocks:
            ranked = sorted(blocks, key=lambda b: b[1], reverse=True)
            for txt, sz, _ in ranked[:6]:
                first = txt.splitlines()[0].strip()
                if (
                    len(first) > 3
                    and "standard treatment" not in first.lower()
                    and not ICD_RE.search(first)
                    and not _is_garbled_title(first)
                ):
                    title = first
                    break
    return title, icd_codes, is_new_stw and not is_continued


def _parse_stw_document(pdf_path: Path, meta: Dict[str, str]) -> List[ExtractedWorkflow]:
    doc = fitz.open(pdf_path)
    workflows: List[ExtractedWorkflow] = []
    current_specialty = meta["default_specialty"]
    current_wf: Optional[ExtractedWorkflow] = None
    wf_counter = 0

    for page_idx, page in enumerate(doc):
        page_num = page_idx + 1
        raw_page_text = normalize_text(page.get_text("text"))
        if not raw_page_text or len(raw_page_text) < 15:
            continue

        spec_div = _detect_specialty_divider(raw_page_text)
        if spec_div:
            current_specialty = spec_div.replace("Paediatrics", "Paediatrics").replace("Pediatrics", "Paediatrics")
            continue

        if _is_toc_or_frontmatter(raw_page_text, page_idx, meta["doc_type"]):
            continue

        blocks = _extract_stw_page_blocks(page)
        title, icd_codes, starts_new = _extract_stw_title_and_icd(raw_page_text, blocks)

        if starts_new or current_wf is None:
            wf_counter += 1
            clean_title = title or f"{meta['title']} - Page {page_num}"
            clean_title = re.sub(r"\s+", " ", clean_title).strip()
            # Infer specialty override from condition title when generic or drifted
            spec = _infer_specialty(clean_title, current_specialty)
            wf_id = f"wf::{pdf_path.stem}::{wf_counter}"
            current_wf = ExtractedWorkflow(
                workflow_id=wf_id,
                doc_filename=pdf_path.name,
                doc_title=meta["title"],
                doc_type=meta["doc_type"],
                edition=meta["edition"],
                specialty=spec,
                condition_name=clean_title.title() if clean_title.isupper() else clean_title,
                icd_codes=icd_codes,
                page_start=page_num,
                page_end=page_num,
            )
            workflows.append(current_wf)
        else:
            current_wf.page_end = page_num
            for code in icd_codes:
                if code not in current_wf.icd_codes:
                    current_wf.icd_codes.append(code)

        # Parse blocks into sections on this page
        active_sec_title = "Clinical Overview"
        for blk_txt, font_sz, is_bold in blocks:
            lines = [ln.strip() for ln in blk_txt.splitlines() if ln.strip()]
            if not lines:
                continue
            # Skip STW banner / ICD line / Date line
            filtered = []
            for ln in lines:
                if re.match(r"^Standard Treatment Work\s*flow", ln, re.I):
                    continue
                if current_wf.condition_name.lower() == ln.lower():
                    continue
                if ICD_RE.fullmatch(ln):
                    continue
                if re.match(r"^(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s*/?\s*\d{4}$", ln, re.I):
                    continue
                filtered.append(ln)
            if not filtered:
                continue

            # Check if first line(s) act as a section heading
            first_ln = filtered[0]
            is_heading = (
                len(first_ln) <= 75
                and not first_ln.startswith(("•", "›", "-", "*"))
                and (
                    first_ln.isupper()
                    or any(k in first_ln.upper() for k in SECTION_KEYWORDS)
                    or (is_bold and len(filtered) > 1 and len(first_ln.split()) <= 7)
                )
            )

            if is_heading:
                active_sec_title = first_ln.rstrip(":").strip()
                body_lines = filtered[1:]
            else:
                body_lines = filtered

            body_text = "\n".join(body_lines).strip()
            if not body_text:
                continue

            if "ABBREVIATION" in active_sec_title.upper():
                current_wf.abbreviations.update(parse_abbreviations(body_text))

            stmts = split_statements(body_text)
            if not stmts and len(body_text) >= 10:
                stmts = [body_text]

            if stmts:
                cat = categorize_section(active_sec_title)
                current_wf.sections.append(
                    ExtractedSection(
                        section_title=active_sec_title.title() if active_sec_title.isupper() else active_sec_title,
                        section_category=cat,
                        page_number=page_num,
                        statements=stmts,
                        raw_text=body_text,
                    )
                )

    return [wf for wf in workflows if wf.sections]


def _infer_specialty(title: str, fallback: str) -> str:
    t = title.lower()
    mapping = [
        ("Cardiology", ["angina", "stemi", "nstemi", "hypertension", "atrial fibrillation", "bradyarr", "heart failure", "aortic", "coronary"]),
        ("Pediatric Cardiology", ["kawasaki", "rheumatic fever", "shunt", "pediatric heart", "newborn", "tachyarrhythmia"]),
        ("Nephrology", ["kidney", "aki", "ckd", "glomerul", "dialysis", "urinary tract"]),
        ("Urology", ["scrotal", "haematuria", "stones", "urinary retention", "infertility"]),
        ("Neurology", ["stroke", "epilepsy", "seizure", "dementia", "headache", "paralysis", "neuroinfection", "brain tumor", "head injury", "spinal injury"]),
        ("Endocrinology", ["diabetes", "ketoacidosis", "hypothyroidism", "hyponatremia", "fragility fracture"]),
        ("Pulmonology", ["asthma", "copd", "pulmonary", "respiratory", "pneumonia"]),
        ("Tuberculosis", ["tubercul", "tb ", "att ", "ntep"]),
        ("Obstetrics & Gynecology", ["pregnancy", "antenatal", "haemorrhage", "pph", "hysterectomy", "fibroid", "menstrual", "curettage", "infertility"]),
        ("Neonatology", ["neonat", "newborn", "post-asphyxial", "thermal care", "feeds & fluids"]),
        ("Paediatrics", ["paediatric", "pediatric", "malnutrition", "dengue", "diarrhea", "encephalitis", "febrile"]),
        ("Dermatology", ["acne", "rosacea", "vitiligo", "psoriasis", "scabies", "eczema", "urticaria", "dermatophyt", "varicella", "herpes", "alopecia", "bullous", "cutaneous"]),
        ("Psychiatry", ["depression", "anxiety", "psychos", "alcohol", "somatoform", "behavioral"]),
        ("ENT", ["rhinosinusitis", "epistaxis", "hearing", "otorrhoea", "pharyngitis", "neck space"]),
        ("Orthopaedics", ["fracture", "osteoarthritis", "back pain", "neck pain", "septic arthritis"]),
        ("Oncology", ["cancer", "tumor", "tumour"]),
        ("Ophthalmology", ["cataract", "glaucoma", "retinopathy"]),
        ("Gastroenterology", ["jaundice", "liver failure", "gastrointestinal bleed"]),
        ("General Surgery", ["hernia", "appendicitis", "gall stone", "bile duct", "diabetic foot"]),
    ]
    for spec, kws in mapping:
        if any(k in t for k in kws):
            return spec
    return fallback


def _parse_clinical_guideline_manual(pdf_path: Path, meta: Dict[str, str]) -> List[ExtractedWorkflow]:
    """Parse multi-page clinical guideline manuals (AMR 2019, T1DM, T2DM, CROs, NEDL)."""
    doc = fitz.open(pdf_path)
    workflows: List[ExtractedWorkflow] = []
    current_chapter = meta["title"]
    current_wf: Optional[ExtractedWorkflow] = None
    chapter_idx = 0

    chapter_pat = re.compile(
        r"^(?:CHAPTER|SECTION)\s*:?\s*[0-9IVX]+\s*[:.\-]?\s*(.+)$|^(?:Chapter|Section)\s*:?\s*\d+\s*[:.\-]?\s*(.+)$",
        re.M,
    )
    subhead_pat = re.compile(r"^(\d+(?:\.\d+){1,3})\s+([A-Z][^\n]{3,90})$")

    for page_idx, page in enumerate(doc):
        page_num = page_idx + 1
        text = normalize_text(page.get_text("text"))
        if not text or len(text) < 40:
            continue
        upper = text.upper()
        if page_idx < 10 and any(k in upper for k in ("TABLE OF CONTENTS", "CONTENTS", "FOREWORD", "PREFACE", "ACKNOWLEDGEMENT", "LIST OF CONTRIBUTORS", "EXPERT GROUP")):
            if text.count("....") > 2 or "CONTENTS" in upper[:120]:
                continue

        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        # Detect new chapter / major syndrome
        new_ch_title = None
        for idx, ln in enumerate(lines[:8]):
            if re.match(r"^(?:CHAPTER|SECTION)\s*:?\s*\d+\s*$", ln, re.I) and idx + 1 < len(lines):
                new_ch_title = lines[idx + 1].strip()
                break
            m = chapter_pat.match(ln)
            if m:
                cand = (m.group(1) or m.group(2) or "").strip()
                if cand and not cand.isdigit():
                    new_ch_title = cand
                    break
        # Also detect Type-1 Diabetes odd-page chapter title running headers (line 1 is page#, line 2 is chapter title)
        if not new_ch_title and "Type_1_Diabetes" in pdf_path.name and len(lines) >= 3:
            if lines[0].isdigit() and 10 <= len(lines[1]) <= 75 and lines[1] != "Guidelines for Management of Type 1 Diabetes":
                if lines[1].lower() != current_chapter.lower():
                    new_ch_title = lines[1]

        if new_ch_title or current_wf is None:
            chapter_idx += 1
            cond = new_ch_title or f"{meta['title']} - Overview"
            # Avoid duplicate chapter titles with just page noise
            if len(cond) < 4 or cond.isdigit():
                cond = f"{meta['title']} - Part {chapter_idx}"
            current_chapter = cond.title() if cond.isupper() else cond
            wf_id = f"wf::{pdf_path.stem}::ch{chapter_idx}"
            current_wf = ExtractedWorkflow(
                workflow_id=wf_id,
                doc_filename=pdf_path.name,
                doc_title=meta["title"],
                doc_type=meta["doc_type"],
                edition=meta["edition"],
                specialty=_infer_specialty(current_chapter, meta["default_specialty"]),
                condition_name=current_chapter,
                icd_codes=sorted(set(m.group(1).upper() for m in ICD_RE.finditer(text))),
                page_start=page_num,
                page_end=page_num,
            )
            workflows.append(current_wf)
        else:
            current_wf.page_end = page_num

        # Group lines by subheading on page
        sec_title = "Clinical Guidelines & Recommendations"
        sec_buf: List[str] = []

        def flush_sec():
            nonlocal sec_buf
            if not sec_buf:
                return
            raw = "\n".join(sec_buf)
            stmts = split_statements(raw)
            if stmts:
                current_wf.sections.append(
                    ExtractedSection(
                        section_title=sec_title,
                        section_category=categorize_section(sec_title),
                        page_number=page_num,
                        statements=stmts,
                        raw_text=raw,
                    )
                )
            sec_buf = []

        for ln in lines:
            # Skip running headers/footers like page numbers
            if re.fullmatch(r"\d{1,3}", ln):
                continue
            sm = subhead_pat.match(ln)
            if sm:
                flush_sec()
                sec_title = sm.group(2).strip()
            elif ln.isupper() and 5 <= len(ln) <= 75 and not ln.startswith(("•", "-")):
                flush_sec()
                sec_title = ln.title()
            else:
                sec_buf.append(ln)
        flush_sec()

    return [wf for wf in workflows if wf.sections]


def parse_all_pdfs(raw_dir: Path = RAW_PDF_DIR, out_path: Path = PARSED_DOCS_PATH) -> List[ExtractedWorkflow]:
    """Parse all downloaded official ICMR PDFs and persist structured JSONL."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_workflows: List[ExtractedWorkflow] = []

    for pdf_path in sorted(raw_dir.glob("*.pdf")):
        meta = DOCUMENT_CATALOG.get(
            pdf_path.name,
            {
                "title": pdf_path.stem.replace("_", " ").title(),
                "doc_type": "CLINICAL_GUIDELINE",
                "edition": "ICMR",
                "default_specialty": "General Medicine",
            },
        )
        print(f"[parse] {pdf_path.name} ({meta['doc_type']})...")
        if meta["doc_type"] == "CLINICAL_GUIDELINE":
            wfs = _parse_clinical_guideline_manual(pdf_path, meta)
        else:
            wfs = _parse_stw_document(pdf_path, meta)
        stmt_count = sum(len(s.statements) for wf in wfs for s in wf.sections)
        print(f"   -> {len(wfs)} workflows/chapters, {sum(len(wf.sections) for wf in wfs)} sections, {stmt_count} statements")
        all_workflows.extend(wfs)

    with out_path.open("w", encoding="utf-8") as fh:
        for wf in all_workflows:
            fh.write(json.dumps(asdict(wf), ensure_ascii=False) + "\n")

    print(f"Saved {len(all_workflows)} structured workflows/chapters to {out_path}")
    return all_workflows


if __name__ == "__main__":
    parse_all_pdfs()
