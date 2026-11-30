"""Central configuration and clinical ontologies for MIMIC-IV Demo v2.2."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MIMIC_DEMO_URL = (
    "https://physionet.org/static/published-projects/mimic-iv-demo/"
    "mimic-iv-clinical-database-demo-2.2.zip"
)
MIMIC_ROOT = DATA_DIR / "mimic-iv-clinical-database-demo-2.2"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
CHECKPOINTS_DIR = OUTPUT_DIR / "checkpoints"

# Temporal observation parameters
OBSERVATION_WINDOW_HOURS = 48.0
STAGE_BIN_HOURS = 6.0
NUM_STAGES = int(OBSERVATION_WINDOW_HOURS // STAGE_BIN_HOURS)  # 8 sequential 6h stages
LEAD_TIME_CENSOR_HOURS = 6.0  # Exclude terminal events within 6h prior to death/discharge
RANDOM_SEED = 42

# 20 Core Clinical Laboratory Biomarkers (MIMIC-IV d_labitems itemid -> metadata)
# Selected across SOFA/APACHE physiological organ systems
CORE_LAB_ITEMS = {
    "50813": {"name": "Lactate", "unit": "mmol/L", "low": 0.5, "high": 2.0, "domain": "Perfusion / Shock"},
    "50820": {"name": "Arterial pH", "unit": "units", "low": 7.35, "high": 7.45, "domain": "Acid-Base"},
    "50868": {"name": "Anion Gap", "unit": "mEq/L", "low": 8.0, "high": 16.0, "domain": "Acid-Base"},
    "50882": {"name": "Bicarbonate (HCO3)", "unit": "mEq/L", "low": 22.0, "high": 29.0, "domain": "Acid-Base"},
    "50912": {"name": "Creatinine", "unit": "mg/dL", "low": 0.6, "high": 1.2, "domain": "Renal"},
    "51006": {"name": "Blood Urea Nitrogen (BUN)", "unit": "mg/dL", "low": 6.0, "high": 20.0, "domain": "Renal"},
    "50971": {"name": "Potassium", "unit": "mEq/L", "low": 3.5, "high": 5.1, "domain": "Electrolytes"},
    "50983": {"name": "Sodium", "unit": "mEq/L", "low": 136.0, "high": 145.0, "domain": "Electrolytes"},
    "50902": {"name": "Chloride", "unit": "mEq/L", "low": 98.0, "high": 107.0, "domain": "Electrolytes"},
    "50893": {"name": "Calcium (Total)", "unit": "mg/dL", "low": 8.6, "high": 10.2, "domain": "Electrolytes"},
    "50960": {"name": "Magnesium", "unit": "mg/dL", "low": 1.6, "high": 2.6, "domain": "Electrolytes"},
    "50970": {"name": "Phosphate", "unit": "mg/dL", "low": 2.5, "high": 4.5, "domain": "Electrolytes"},
    "50931": {"name": "Glucose", "unit": "mg/dL", "low": 70.0, "high": 140.0, "domain": "Metabolic"},
    "51301": {"name": "White Blood Cells (WBC)", "unit": "K/uL", "low": 4.5, "high": 11.0, "domain": "Hematologic / Sepsis"},
    "51265": {"name": "Platelet Count", "unit": "K/uL", "low": 150.0, "high": 400.0, "domain": "Coagulation"},
    "51222": {"name": "Hemoglobin", "unit": "g/dL", "low": 12.0, "high": 16.0, "domain": "Hematologic"},
    "51277": {"name": "RDW", "unit": "%", "low": 11.5, "high": 14.5, "domain": "Hematologic"},
    "51237": {"name": "INR (PT)", "unit": "ratio", "low": 0.8, "high": 1.2, "domain": "Coagulation"},
    "51275": {"name": "PTT", "unit": "sec", "low": 25.0, "high": 36.5, "domain": "Coagulation"},
    "50885": {"name": "Bilirubin (Total)", "unit": "mg/dL", "low": 0.1, "high": 1.2, "domain": "Hepatic"},
    # ICU Bedside Continuous Vital Signs & Neurological Status (icu/chartevents.csv.gz)
    "V_HR": {"name": "Heart Rate (ICU Vital)", "unit": "bpm", "low": 60.0, "high": 100.0, "domain": "Hemodynamics"},
    "V_MAP": {"name": "Mean Arterial Pressure (MAP)", "unit": "mmHg", "low": 65.0, "high": 105.0, "domain": "Hemodynamics"},
    "V_RR": {"name": "Respiratory Rate (ICU Vital)", "unit": "insp/min", "low": 12.0, "high": 20.0, "domain": "Respiratory"},
    "V_SPO2": {"name": "SpO2 Oxygen Saturation", "unit": "%", "low": 94.0, "high": 100.0, "domain": "Respiratory"},
    "V_TEMP": {"name": "Temperature (ICU Vital)", "unit": "°F", "low": 97.0, "high": 99.5, "domain": "Sepsis / Thermoregulation"},
    "V_GCS_M": {"name": "GCS Motor Score", "unit": "score (1-6)", "low": 5.5, "high": 6.0, "domain": "Neurological"},
}

ICU_CHARTEVENT_MAP = {
    "220045": "V_HR",
    "220181": "V_MAP",
    "220052": "V_MAP",
    "220210": "V_RR",
    "220277": "V_SPO2",
    "223761": "V_TEMP",
    "223901": "V_GCS_M",
}

LAB_ITEM_IDS = list(CORE_LAB_ITEMS.keys())

# Curated High-Acuity Medication Classes extracted from early prescriptions
CRITICAL_DRUG_CLASSES = {
    "rx_vasopressor": {
        "label": "Vasopressors / Inotropes (Norepinephrine, Vasopressin, Epinephrine, Phenylephrine)",
        "keywords": ["norepinephrine", "levophed", "vasopressin", "epinephrine", "phenylephrine", "dopamine", "dobutamine"],
    },
    "rx_sedative_intubation": {
        "label": "ICU Sedation & Analgesia (Propofol, Fentanyl, Midazolam, Dexmedetomidine)",
        "keywords": ["propofol", "fentanyl", "midazolam", "dexmedetomidine", "cisatracurium", "rocuronium", "etomidate"],
    },
    "rx_broad_abx": {
        "label": "Broad-Spectrum Sepsis Antibiotics (Vancomycin, Zosyn, Cefepime, Meropenem)",
        "keywords": ["vancomycin", "piperacillin", "zosyn", "cefepime", "meropenem", "ceftriaxone", "metronidazole"],
    },
    "rx_loop_diuretic": {
        "label": "Loop Diuretics (Furosemide / Bumetanide)",
        "keywords": ["furosemide", "lasix", "bumetanide", "torsemide"],
    },
    "rx_electrolyte_resusc": {
        "label": "Critical Electrolyte / Acidosis Rescue (Calcium Gluconate, Sodium Bicarbonate)",
        "keywords": ["calcium gluconate", "sodium bicarbonate", "potassium chloride replacement (critical care"],
    },
    "rx_anticoagulant": {
        "label": "Parenteral Anticoagulation (Heparin / Enoxaparin)",
        "keywords": ["heparin", "enoxaparin", "argatroban"],
    },
    "rx_insulin": {
        "label": "Glycemic Control (Insulin)",
        "keywords": ["insulin"],
    },
}

DRUG_CLASS_KEYS = list(CRITICAL_DRUG_CLASSES.keys())

# Historical Comorbidity Groups mapped from strictly PRIOR admissions' ICD-9/ICD-10 diagnoses
HISTORICAL_COMORBIDITY_GROUPS = {
    "hx_heart_failure": {
        "label": "Prior Heart Failure / Cardiomyopathy",
        "icd9_prefixes": ("428", "425"),
        "icd10_prefixes": ("I50", "I42", "I110", "I130", "I132"),
    },
    "hx_renal_disease": {
        "label": "Prior Chronic / Acute Kidney Disease",
        "icd9_prefixes": ("584", "585", "586", "403", "404"),
        "icd10_prefixes": ("N17", "N18", "N19", "I12", "I13"),
    },
    "hx_liver_disease": {
        "label": "Prior Liver Disease / Cirrhosis",
        "icd9_prefixes": ("570", "571", "572"),
        "icd10_prefixes": ("K70", "K71", "K72", "K74", "K76"),
    },
    "hx_malignancy": {
        "label": "Prior Malignancy / Neoplasm",
        "icd9_prefixes": tuple(str(i) for i in range(140, 209)),
        "icd10_prefixes": ("C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9"),
    },
    "hx_sepsis_infection": {
        "label": "Prior Sepsis / Severe Infection",
        "icd9_prefixes": ("038", "99591", "99592", "78552", "486"),
        "icd10_prefixes": ("A40", "A41", "R652", "J18"),
    },
    "hx_resp_failure_copd": {
        "label": "Prior Respiratory Failure / COPD",
        "icd9_prefixes": ("5188", "491", "492", "496"),
        "icd10_prefixes": ("J96", "J44", "J43", "J80"),
    },
    "hx_diabetes": {
        "label": "Prior Diabetes Mellitus",
        "icd9_prefixes": ("250",),
        "icd10_prefixes": ("E10", "E11", "E13"),
    },
    "hx_arrhythmia_cad": {
        "label": "Prior Atrial Fibrillation / Coronary Artery Disease",
        "icd9_prefixes": ("4273", "410", "414"),
        "icd10_prefixes": ("I48", "I21", "I25"),
    },
}

COMORBIDITY_KEYS = list(HISTORICAL_COMORBIDITY_GROUPS.keys())
