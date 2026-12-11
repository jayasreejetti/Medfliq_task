"""Biomedical entity & clinical rule extraction for ICMR STWs and guidelines."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Set

# Curated canonical ICMR clinical medications (covering STWs + AMR + Diabetes + TB)
KNOWN_MEDICATIONS: Dict[str, str] = {
    # Cardiology & Hypertension
    "aspirin": "Aspirin",
    "clopidogrel": "Clopidogrel",
    "ticagrelor": "Ticagrelor",
    "prasugrel": "Prasugrel",
    "atorvastatin": "Atorvastatin",
    "rosuvastatin": "Rosuvastatin",
    "ramipril": "Ramipril",
    "enalapril": "Enalapril",
    "lisinopril": "Lisinopril",
    "perindopril": "Perindopril",
    "losartan": "Losartan",
    "telmisartan": "Telmisartan",
    "valsartan": "Valsartan",
    "olmesartan": "Olmesartan",
    "amlodipine": "Amlodipine",
    "cilnidipine": "Cilnidipine",
    "nifedipine": "Nifedipine",
    "verapamil": "Verapamil",
    "diltiazem": "Diltiazem",
    "metoprolol": "Metoprolol",
    "bisoprolol": "Bisoprolol",
    "carvedilol": "Carvedilol",
    "atenolol": "Atenolol",
    "propranolol": "Propranolol",
    "labetalol": "Labetalol",
    "chlorthalidone": "Chlorthalidone",
    "hydrochlorothiazide": "Hydrochlorothiazide",
    "indapamide": "Indapamide",
    "furosemide": "Furosemide",
    "torsemide": "Torsemide",
    "spironolactone": "Spironolactone",
    "eplerenone": "Eplerenone",
    "sacubitril": "Sacubitril/Valsartan (ARNI)",
    "arni": "Sacubitril/Valsartan (ARNI)",
    "digoxin": "Digoxin",
    "amiodarone": "Amiodarone",
    "adenosine": "Adenosine",
    "atropine": "Atropine",
    "nitroglycerin": "Nitroglycerin",
    "nitroglycerine": "Nitroglycerin",
    "isosorbide mononitrate": "Isosorbide Mononitrate",
    "isosorbide dinitrate": "Isosorbide Dinitrate",
    "nicorandil": "Nicorandil",
    "ranolazine": "Ranolazine",
    "trimetazidine": "Trimetazidine",
    "ivabradine": "Ivabradine",
    "warfarin": "Warfarin",
    "rivaroxaban": "Rivaroxaban",
    "apixaban": "Apixaban",
    "dabigatran": "Dabigatran",
    "heparin": "Heparin",
    "enoxaparin": "Enoxaparin",
    "streptokinase": "Streptokinase",
    "tenecteplase": "Tenecteplase",
    "alteplase": "Alteplase",
    "dopamine": "Dopamine",
    "dobutamine": "Dobutamine",
    "noradrenaline": "Noradrenaline",
    "norepinephrine": "Noradrenaline",
    "adrenaline": "Adrenaline",
    "epinephrine": "Adrenaline",
    # Endocrinology & Diabetes
    "metformin": "Metformin",
    "glimepiride": "Glimepiride",
    "gliclazide": "Gliclazide",
    "glipizide": "Glipizide",
    "sitagliptin": "Sitagliptin",
    "vildagliptin": "Vildagliptin",
    "teneligliptin": "Teneligliptin",
    "linagliptin": "Linagliptin",
    "empagliflozin": "Empagliflozin",
    "dapagliflozin": "Dapagliflozin",
    "canagliflozin": "Canagliflozin",
    "pioglitazone": "Pioglitazone",
    "voglibose": "Voglibose",
    "acarbose": "Acarbose",
    "liraglutide": "Liraglutide",
    "semaglutide": "Semaglutide",
    "insulin": "Insulin",
    "glargine": "Insulin Glargine",
    "lispro": "Insulin Lispro",
    "aspart": "Insulin Aspart",
    "levothyroxine": "Levothyroxine",
    "carbimazole": "Carbimazole",
    "methimazole": "Methimazole",
    "propylthiouracil": "Propylthiouracil",
    "hydrocortisone": "Hydrocortisone",
    "prednisolone": "Prednisolone",
    "dexamethasone": "Dexamethasone",
    "methylprednisolone": "Methylprednisolone",
    "alendronate": "Alendronate",
    "zoledronic acid": "Zoledronic Acid",
    "vitamin d": "Vitamin D",
    "cholecalciferol": "Cholecalciferol",
    "calcium": "Calcium",
    # Tuberculosis (NTEP)
    "isoniazid": "Isoniazid",
    "rifampicin": "Rifampicin",
    "pyrazinamide": "Pyrazinamide",
    "ethambutol": "Ethambutol",
    "streptomycin": "Streptomycin",
    "pyridoxine": "Pyridoxine",
    "bedaquiline": "Bedaquiline",
    "delamanid": "Delamanid",
    "linezolid": "Linezolid",
    "levofloxacin": "Levofloxacin",
    "moxifloxacin": "Moxifloxacin",
    "cycloserine": "Cycloserine",
    "clofazimine": "Clofazimine",
    # Antimicrobials & Infectious Diseases
    "amoxicillin": "Amoxicillin",
    "amoxycillin": "Amoxicillin",
    "clavulanate": "Amoxicillin-Clavulanate",
    "co-amoxiclav": "Amoxicillin-Clavulanate",
    "ampicillin": "Ampicillin",
    "piperacillin": "Piperacillin-Tazobactam",
    "tazobactam": "Piperacillin-Tazobactam",
    "ceftriaxone": "Ceftriaxone",
    "cefotaxime": "Cefotaxime",
    "cefixime": "Cefixime",
    "cefuroxime": "Cefuroxime",
    "ceftazidime": "Ceftazidime",
    "cefepime": "Cefepime",
    "meropenem": "Meropenem",
    "imipenem": "Imipenem",
    "ertapenem": "Ertapenem",
    "colistin": "Colistin",
    "polymyxin b": "Polymyxin B",
    "vancomycin": "Vancomycin",
    "teicoplanin": "Teicoplanin",
    "daptomycin": "Daptomycin",
    "azithromycin": "Azithromycin",
    "clarithromycin": "Clarithromycin",
    "erythromycin": "Erythromycin",
    "doxycycline": "Doxycycline",
    "tigecycline": "Tigecycline",
    "minocycline": "Minocycline",
    "ciprofloxacin": "Ciprofloxacin",
    "ofloxacin": "Ofloxacin",
    "norfloxacin": "Norfloxacin",
    "metronidazole": "Metronidazole",
    "tinidazole": "Tinidazole",
    "clindamycin": "Clindamycin",
    "gentamicin": "Gentamicin",
    "amikacin": "Amikacin",
    "nitrofurantoin": "Nitrofurantoin",
    "fosfomycin": "Fosfomycin",
    "trimethoprim": "Cotrimoxazole (TMP-SMX)",
    "cotrimoxazole": "Cotrimoxazole (TMP-SMX)",
    "fluconazole": "Fluconazole",
    "itraconazole": "Itraconazole",
    "voriconazole": "Voriconazole",
    "amphotericin b": "Amphotericin B",
    "caspofungin": "Caspofungin",
    "acyclovir": "Acyclovir",
    "valacyclovir": "Valacyclovir",
    "oseltamivir": "Oseltamivir",
    "artesunate": "Artesunate",
    "artemether": "Artemether",
    "chloroquine": "Chloroquine",
    "primaquine": "Primaquine",
    "albendazole": "Albendazole",
    "ivermectin": "Ivermectin",
    "permethrin": "Permethrin",
    # Neurology, Psychiatry & Pain
    "levetiracetam": "Levetiracetam",
    "valproate": "Sodium Valproate",
    "phenytoin": "Phenytoin",
    "carbamazepine": "Carbamazepine",
    "oxcarbazepine": "Oxcarbazepine",
    "lamotrigine": "Lamotrigine",
    "phenobarbitone": "Phenobarbitone",
    "lorazepam": "Lorazepam",
    "diazepam": "Diazepam",
    "midazolam": "Midazolam",
    "mannitol": "Mannitol",
    "sumatriptan": "Sumatriptan",
    "amitriptyline": "Amitriptyline",
    "sertraline": "Sertraline",
    "fluoxetine": "Fluoxetine",
    "escitalopram": "Escitalopram",
    "risperidone": "Risperidone",
    "olanzapine": "Olanzapine",
    "haloperidol": "Haloperidol",
    "donepezil": "Donepezil",
    "paracetamol": "Paracetamol",
    "acetaminophen": "Paracetamol",
    "ibuprofen": "Ibuprofen",
    "diclofenac": "Diclofenac",
    "naproxen": "Naproxen",
    "tramadol": "Tramadol",
    "morphine": "Morphine",
    # Pulmonology, GI, OBG, Dermatology, Urology
    "salbutamol": "Salbutamol",
    "budesonide": "Budesonide",
    "formoterol": "Formoterol",
    "fluticasone": "Fluticasone",
    "ipratropium": "Ipratropium",
    "tiotropium": "Tiotropium",
    "montelukast": "Montelukast",
    "omeprazole": "Omeprazole",
    "pantoprazole": "Pantoprazole",
    "rabeprazole": "Rabeprazole",
    "ondansetron": "Ondansetron",
    "lactulose": "Lactulose",
    "ursodeoxycholic acid": "Ursodeoxycholic Acid",
    "oxytocin": "Oxytocin",
    "misoprostol": "Misoprostol",
    "tranexamic acid": "Tranexamic Acid",
    "magnesium sulphate": "Magnesium Sulphate",
    "magnesium sulfate": "Magnesium Sulphate",
    "methylergometrine": "Methylergometrine",
    "carboprost": "Carboprost",
    "ferrous": "Iron / Ferrous Supplementation",
    "folic acid": "Folic Acid",
    "tamsulosin": "Tamsulosin",
    "alfuzosin": "Alfuzosin",
    "finasteride": "Finasteride",
    "isotretinoin": "Isotretinoin",
    "terbinafine": "Terbinafine",
    "clotrimazole": "Clotrimazole",
    "cetirizine": "Cetirizine",
    "loratadine": "Loratadine",
    "methotrexate": "Methotrexate",
    "azathioprine": "Azathioprine",
    "cyclosporine": "Cyclosporine",
    "tacrolimus": "Tacrolimus",
    "cyclophosphamide": "Cyclophosphamide",
    "hydroxyurea": "Hydroxyurea",
    "oral rehydration": "ORS (Oral Rehydration Solution)",
    "zinc": "Zinc",
}

KNOWN_INVESTIGATIONS: Dict[str, str] = {
    "ecg": "ECG (Electrocardiogram)",
    "electrocardiogram": "ECG (Electrocardiogram)",
    "echocardiography": "Echocardiography (ECHO)",
    "echo": "Echocardiography (ECHO)",
    "troponin": "Serum Troponin",
    "bnp": "BNP / NT-proBNP",
    "coronary angiography": "Coronary Angiography",
    "treadmill test": "Exercise Treadmill Test (TMT)",
    "cbc": "Complete Blood Count (CBC / Hemogram)",
    "hemogram": "Complete Blood Count (CBC / Hemogram)",
    "haemogram": "Complete Blood Count (CBC / Hemogram)",
    "hemoglobin": "Hemoglobin (Hb)",
    "haemoglobin": "Hemoglobin (Hb)",
    "hba1c": "HbA1c (Glycated Hemoglobin)",
    "fasting plasma glucose": "Fasting Plasma Glucose (FPG)",
    "ogtt": "Oral Glucose Tolerance Test (OGTT)",
    "blood glucose": "Blood Glucose",
    "blood sugar": "Blood Glucose",
    "serum creatinine": "Serum Creatinine",
    "creatinine": "Serum Creatinine",
    "egfr": "Estimated GFR (eGFR)",
    "blood urea": "Blood Urea / BUN",
    "electrolytes": "Serum Electrolytes (Na+/K+)",
    "serum potassium": "Serum Potassium",
    "serum sodium": "Serum Sodium",
    "lipid profile": "Lipid Profile",
    "liver function test": "Liver Function Test (LFT)",
    "lft": "Liver Function Test (LFT)",
    "bilirubin": "Serum Bilirubin",
    "ast": "AST / SGOT",
    "alt": "ALT / SGPT",
    "thyroid function test": "Thyroid Function Test (TFT)",
    "tsh": "Serum TSH",
    "chest x-ray": "Chest X-Ray (CXR)",
    "chest radiograph": "Chest X-Ray (CXR)",
    "x-ray": "X-Ray Radiography",
    "ultrasound": "Ultrasonography (USG)",
    "usg": "Ultrasonography (USG)",
    "ct scan": "CT Scan",
    "ct angiography": "CT Angiography",
    "mri": "MRI",
    "cbnaat": "CBNAAT / GeneXpert",
    "genexpert": "CBNAAT / GeneXpert",
    "truenat": "TrueNat",
    "sputum": "Sputum Microscopy / AFB",
    "blood culture": "Blood Culture & Sensitivity",
    "urine culture": "Urine Culture & Sensitivity",
    "urine routine": "Urine Routine & Microscopy",
    "urinalysis": "Urinalysis",
    "csf": "CSF Analysis",
    "fundoscopy": "Fundoscopy",
    "spirometry": "Spirometry (PFT)",
    "abg": "Arterial Blood Gas (ABG)",
    "pulse oximetry": "Pulse Oximetry (SpO2)",
    "biopsy": "Tissue Biopsy / Histopathology",
    "fnac": "FNAC",
    "mantoux": "Tuberculin Skin Test (Mantoux)",
    "d-dimer": "D-Dimer",
    "crp": "C-Reactive Protein (CRP)",
    "procalcitonin": "Serum Procalcitonin",
    "lactate": "Serum Lactate",
    "ferritin": "Serum Ferritin",
    "ns1": "Dengue NS1 Antigen",
    "elisa": "ELISA",
    "rt-pcr": "RT-PCR",
    "eeg": "EEG (Electroencephalogram)",
    "endoscopy": "Upper GI Endoscopy",
    "colonoscopy": "Colonoscopy",
    "mammography": "Mammography",
    "pap smear": "Pap Smear",
}

KNOWN_SYMPTOMS: Dict[str, str] = {
    "fever": "Fever",
    "cough": "Cough",
    "dyspnoea": "Dyspnea / Breathlessness",
    "dyspnea": "Dyspnea / Breathlessness",
    "breathlessness": "Dyspnea / Breathlessness",
    "shortness of breath": "Dyspnea / Breathlessness",
    "chest pain": "Chest Pain",
    "retrosternal pain": "Retrosternal Pain",
    "palpitations": "Palpitations",
    "syncope": "Syncope",
    "headache": "Headache",
    "vomiting": "Vomiting",
    "nausea": "Nausea",
    "seizure": "Seizures",
    "seizures": "Seizures",
    "convulsions": "Seizures",
    "altered sensorium": "Altered Sensorium",
    "weight loss": "Weight Loss",
    "night sweats": "Night Sweats",
    "abdominal pain": "Abdominal Pain",
    "pain abdomen": "Abdominal Pain",
    "diarrhoea": "Diarrhea",
    "diarrhea": "Diarrhea",
    "jaundice": "Jaundice",
    "edema": "Edema",
    "oedema": "Edema",
    "haematuria": "Hematuria",
    "hematuria": "Hematuria",
    "dysuria": "Dysuria",
    "oliguria": "Oliguria",
    "polyuria": "Polyuria",
    "polydipsia": "Polydipsia",
    "bleeding": "Bleeding / Hemorrhage",
    "haemorrhage": "Bleeding / Hemorrhage",
    "hemorrhage": "Bleeding / Hemorrhage",
    "haemoptysis": "Hemoptysis",
    "hemoptysis": "Hemoptysis",
    "rash": "Skin Rash",
    "pruritus": "Pruritus / Itching",
    "itching": "Pruritus / Itching",
    "sweating": "Diaphoresis / Sweating",
    "fatigue": "Fatigue",
    "weakness": "Weakness",
    "paralysis": "Paralysis",
    "lymphadenopathy": "Lymphadenopathy",
    "hepatomegaly": "Hepatomegaly",
    "splenomegaly": "Splenomegaly",
    "hypotension": "Hypotension",
    "tachycardia": "Tachycardia",
    "bradycardia": "Bradycardia",
    "tachypnea": "Tachypnea",
    "tachypnoea": "Tachypnea",
    "cyanosis": "Cyanosis",
    "anemia": "Anemia",
    "anaemia": "Anemia",
    "dizziness": "Dizziness",
    "vertigo": "Vertigo",
    "blurring of vision": "Blurred Vision",
    "back pain": "Back Pain",
    "joint pain": "Arthralgia / Joint Pain",
}

KNOWN_PATHOGENS: Dict[str, str] = {
    "mycobacterium tuberculosis": "Mycobacterium tuberculosis",
    "m. tuberculosis": "Mycobacterium tuberculosis",
    "staphylococcus aureus": "Staphylococcus aureus",
    "s. aureus": "Staphylococcus aureus",
    "mrsa": "Methicillin-resistant S. aureus (MRSA)",
    "streptococcus pneumoniae": "Streptococcus pneumoniae",
    "escherichia coli": "Escherichia coli",
    "e. coli": "Escherichia coli",
    "klebsiella": "Klebsiella pneumoniae",
    "pseudomonas": "Pseudomonas aeruginosa",
    "acinetobacter": "Acinetobacter baumannii",
    "enterobacter": "Enterobacterales",
    "esbl": "ESBL-producing Enterobacterales",
    "carbapenem resistant": "Carbapenem-Resistant Organisms (CRO)",
    "salmonella": "Salmonella enterica",
    "plasmodium": "Plasmodium spp. (Malaria)",
    "dengue": "Dengue Virus",
    "chikungunya": "Chikungunya Virus",
    "scrub typhus": "Orientia tsutsugamushi (Scrub Typhus)",
    "leptospira": "Leptospira spp.",
    "candida": "Candida spp.",
    "aspergillus": "Aspergillus spp.",
    "cryptococcus": "Cryptococcus neoformans",
    "helicobacter pylori": "Helicobacter pylori",
    "neisseria": "Neisseria spp.",
    "haemophilus influenzae": "Haemophilus influenzae",
    "group a": "Group A Streptococcus",
    "varicella": "Varicella-Zoster Virus",
    "herpes": "Herpes Simplex / Zoster Virus",
    "hiv": "HIV",
    "hepatitis b": "Hepatitis B Virus",
    "hepatitis c": "Hepatitis C Virus",
}

DOSAGE_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9/\-]{2,24})\s*[:\-]?\s*"
    r"(\d+(?:\.\d+)?(?:\s*[-–to]+\s*\d+(?:\.\d+)?)?\s*"
    r"(?:mg/kg(?:/day)?|mcg/kg|mg|mcg|gm|g|IU|units|ml|mL|%)\b"
    r"(?:\s*(?:OD|BD|TDS|TID|QID|HS|PRN|SOS|IV|IM|SC|PO|oral|daily|once daily|twice daily|weekly|stat))?)",
    re.I,
)

THRESHOLD_RE = re.compile(
    r"\b((?:SBP|DBP|BP|HbA1c|FPG|PPG|RBS|FBS|BMI|eGFR|SpO2|HR|RR|Hb|WBC|platelets|creatinine|potassium|K\+|sodium|Na\+|bilirubin|INR|TSH|age|blood loss|glucose|fever)\s*"
    r"(?:>=|<=|≥|≤|>|<|=|of)?\s*\d+(?:\.\d+)?(?:\s*[-–/]\s*\d+(?:\.\d+)?)?\s*"
    r"(?:mmHg|mm Hg|mg/dl|mg/dL|mmol/L|kg/m2|%|mL|ml|L|bpm|years|yrs|days|weeks|months|hours|g/dL|g/day|IU/L)?)",
    re.I,
)

HEALTHCARE_LEVEL_PATTERNS = {
    "Primary Care (PHC / Sub-centre)": re.compile(r"\b(primary\s*(?:health\s*)?care|PHC|sub-?centre|ambulatory)\b", re.I),
    "Secondary Care (CHC / District Hospital)": re.compile(r"\b(secondary\s*(?:health\s*)?care|CHC|district\s*hospital|FRU)\b", re.I),
    "Tertiary Care / ICU / Specialist Referral": re.compile(r"\b(tertiary|ICU|NICU|PICU|refer(?:ral)?\s*(?:to|immediately|urgent)|specialist)\b", re.I),
}


@dataclass
class ExtractedEntities:
    medications: Set[str] = field(default_factory=set)
    dosage_regimens: Set[str] = field(default_factory=set)
    investigations: Set[str] = field(default_factory=set)
    symptoms: Set[str] = field(default_factory=set)
    pathogens: Set[str] = field(default_factory=set)
    thresholds: Set[str] = field(default_factory=set)
    care_levels: Set[str] = field(default_factory=set)


def _compile_dict_regex(mapping: Dict[str, str]) -> re.Pattern[str]:
    keys = sorted(mapping.keys(), key=len, reverse=True)
    escaped = [re.escape(k) for k in keys]
    return re.compile(r"\b(" + "|".join(escaped) + r")\b", re.I)


_MED_RE = _compile_dict_regex(KNOWN_MEDICATIONS)
_INV_RE = _compile_dict_regex(KNOWN_INVESTIGATIONS)
_SYM_RE = _compile_dict_regex(KNOWN_SYMPTOMS)
_PAT_RE = _compile_dict_regex(KNOWN_PATHOGENS)

_STOP_DRUG_PREFIXES = {
    "dose", "give", "start", "take", "max", "upto", "about", "below", "above",
    "less", "more", "than", "with", "within", "after", "before", "every",
    "total", "daily", "salt", "fluid", "water", "blood", "loss", "weight",
    "target", "keep", "around", "nearly", "over", "under", "step", "table",
    "age", "day", "days", "week", "weeks", "month", "months", "year", "years",
    "infusion", "bolus", "loading", "maintenance", "solution", "suspension",
}


def extract_entities(text: str) -> ExtractedEntities:
    """Extract normalized biomedical entities, thresholds, and regimens from a clinical statement."""
    res = ExtractedEntities()
    if not text:
        return res

    for m in _MED_RE.finditer(text):
        res.medications.add(KNOWN_MEDICATIONS[m.group(1).lower()])

    for m in _INV_RE.finditer(text):
        res.investigations.add(KNOWN_INVESTIGATIONS[m.group(1).lower()])

    for m in _SYM_RE.finditer(text):
        res.symptoms.add(KNOWN_SYMPTOMS[m.group(1).lower()])

    for m in _PAT_RE.finditer(text):
        res.pathogens.add(KNOWN_PATHOGENS[m.group(1).lower()])

    for m in DOSAGE_RE.finditer(text):
        drug_tok = m.group(1).strip()
        if drug_tok.lower() in _STOP_DRUG_PREFIXES or len(drug_tok) < 3:
            continue
        # Require either known medication or non-numeric clinical token
        if drug_tok.lower() in KNOWN_MEDICATIONS or (
            drug_tok[0].isalpha() and not drug_tok.isupper() or len(drug_tok) >= 4
        ):
            regimen = re.sub(r"\s+", " ", f"{drug_tok} {m.group(2)}").strip()
            if len(regimen) <= 60:
                res.dosage_regimens.add(regimen)

    for m in THRESHOLD_RE.finditer(text):
        th = re.sub(r"\s+", " ", m.group(1)).strip()
        # Filter out trivial matches without a digit or operator/unit
        if any(c.isdigit() for c in th) and len(th) >= 4 and len(th) <= 45:
            res.thresholds.add(th)

    for lvl, pat in HEALTHCARE_LEVEL_PATTERNS.items():
        if pat.search(text):
            res.care_levels.add(lvl)

    return res
