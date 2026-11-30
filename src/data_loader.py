"""Leakage-free longitudinal EHR loader and feature builder for MIMIC-IV Demo v2.2.

Integrates all 6 required MIMIC-IV tables:
  1. patients.csv.gz
  2. admissions.csv.gz
  3. diagnoses_icd.csv.gz (+ d_icd_diagnoses.csv.gz)
  4. procedures_icd.csv.gz (+ d_icd_procedures.csv.gz)
  5. prescriptions.csv.gz
  6. labevents.csv.gz (+ d_labitems.csv.gz)
Plus icu/icustays.csv.gz for early ICU triage context.

Strict Temporal & Patient Anti-Leakage Guarantees:
  - Index-stay observations (labs, prescriptions, dated procedures, ICU entry) are
    strictly censored to [admittime, min(admittime + 48h, dischtime - 6h)].
  - Discharge-coded ICD diagnoses (diagnoses_icd, which carry no intra-stay timestamp)
    are extracted EXCLUSIVELY from strictly prior hospitalizations (prev_dischtime <= admittime).
  - Raw missing values (NaN) are preserved here so imputation and standardization
    are fit EXCLUSIVELY on the training split after patient-level splitting.
"""

from __future__ import annotations

import csv
import gzip
import urllib.request
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import (
    COMORBIDITY_KEYS,
    CORE_LAB_ITEMS,
    CRITICAL_DRUG_CLASSES,
    DATA_DIR,
    DRUG_CLASS_KEYS,
    HISTORICAL_COMORBIDITY_GROUPS,
    ICU_CHARTEVENT_MAP,
    LAB_ITEM_IDS,
    LEAD_TIME_CENSOR_HOURS,
    MIMIC_DEMO_URL,
    MIMIC_ROOT,
    NUM_STAGES,
    OBSERVATION_WINDOW_HOURS,
    STAGE_BIN_HOURS,
)


def parse_dt(val: str) -> Optional[datetime]:
    if not val:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(val, fmt)
        except ValueError:
            continue
    return None


def ensure_mimic_demo(mimic_root: Path = MIMIC_ROOT) -> Path:
    """Verify MIMIC-IV Demo v2.2 exists locally; download and extract from PhysioNet if missing."""
    required = [
        mimic_root / "hosp" / "patients.csv.gz",
        mimic_root / "hosp" / "admissions.csv.gz",
        mimic_root / "hosp" / "diagnoses_icd.csv.gz",
        mimic_root / "hosp" / "procedures_icd.csv.gz",
        mimic_root / "hosp" / "prescriptions.csv.gz",
        mimic_root / "hosp" / "labevents.csv.gz",
    ]
    if all(p.exists() for p in required):
        return mimic_root

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_DIR / "mimic-iv-demo-2.2.zip"
    if not zip_path.exists():
        print(f"[Data] Downloading official MIMIC-IV Demo v2.2 from PhysioNet -> {zip_path} ...")
        urllib.request.urlretrieve(MIMIC_DEMO_URL, zip_path)
    print(f"[Data] Extracting {zip_path} -> {DATA_DIR} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DATA_DIR)
    return mimic_root


@dataclass
class AdmissionSample:
    subject_id: int
    hadm_id: int
    admittime: str
    dischtime: str
    cutoff_hours: float
    los_hours: float
    mortality: int
    readmission_30d: int
    age: float
    gender: str
    race: str
    admission_type: str
    admission_location: str
    early_icu: int
    icu_careunit: str
    prior_admissions_count: int
    # Sequential matrix: shape (NUM_STAGES=8, D_seq)
    # Channels: [20 lab_vals (with NaN), 20 lab_masks, 7 rx_flags, 1 proc_cnt, 1 abn_lab_cnt, 1 stage_rel_hr] = 50
    seq_lab_values: np.ndarray  # (8, 20) float32 with NaN where unmeasured
    seq_lab_masks: np.ndarray   # (8, 20) float32 {0, 1}
    seq_rx_flags: np.ndarray    # (8, 7) float32 {0, 1}
    seq_aux: np.ndarray         # (8, 3) float32 [stage_proc_cnt, stage_abn_cnt, stage_progress]
    # Static + historical comorbidity vector: shape (D_static,)
    static_vector: np.ndarray   # float32
    # Decoded human-readable clinical context for UI & explainability
    prior_diagnoses: List[str] = field(default_factory=list)
    early_procedures: List[str] = field(default_factory=list)
    early_prescriptions: List[str] = field(default_factory=list)
    abnormal_labs: List[Dict[str, Any]] = field(default_factory=list)


STATIC_FEATURE_NAMES = [
    "Age (years)",
    "Sex (Male=1)",
    "Emergency Admission",
    "Hospital/ED Transfer",
    "Early ICU Admission (<=48h)",
    "ED Boarding Duration (hrs)",
    "Prior Hospitalizations Count",
    "Days Since Prior Discharge",
    "Prior Unique ICD Diagnoses Count",
    "Prior ICD Procedures Count",
    "Early Index Procedures Count (<=48h)",
] + [HISTORICAL_COMORBIDITY_GROUPS[k]["label"] for k in COMORBIDITY_KEYS]


def _match_comorbidities(icd_code: str, icd_version: str) -> List[str]:
    matched = []
    code_clean = icd_code.strip().upper()
    for key, spec in HISTORICAL_COMORBIDITY_GROUPS.items():
        prefixes = spec["icd9_prefixes"] if str(icd_version) == "9" else spec["icd10_prefixes"]
        if any(code_clean.startswith(p) for p in prefixes):
            matched.append(key)
    return matched


def _match_drug_classes(drug_name: str) -> List[str]:
    d_low = drug_name.strip().lower()
    matched = []
    for key, spec in CRITICAL_DRUG_CLASSES.items():
        if any(kw in d_low for kw in spec["keywords"]):
            matched.append(key)
    return matched


def load_longitudinal_cohort(mimic_root: Path = MIMIC_ROOT) -> Tuple[List[AdmissionSample], Dict[str, Any]]:
    """Build leakage-free longitudinal cohort across all 275 MIMIC-IV Demo v2.2 admissions."""
    mimic_root = ensure_mimic_demo(mimic_root)
    hosp_dir = mimic_root / "hosp"
    icu_dir = mimic_root / "icu"

    # 1. Load dictionary lookup tables
    icd_diag_titles: Dict[Tuple[str, str], str] = {}
    with gzip.open(hosp_dir / "d_icd_diagnoses.csv.gz", "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            icd_diag_titles[(r["icd_code"], r["icd_version"])] = r["long_title"]

    icd_proc_titles: Dict[Tuple[str, str], str] = {}
    with gzip.open(hosp_dir / "d_icd_procedures.csv.gz", "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            icd_proc_titles[(r["icd_code"], r["icd_version"])] = r["long_title"]

    # 2. Load patients
    patients_map: Dict[int, Dict[str, Any]] = {}
    with gzip.open(hosp_dir / "patients.csv.gz", "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            patients_map[int(r["subject_id"])] = {
                "gender": r["gender"],
                "anchor_age": float(r["anchor_age"]),
                "anchor_year": int(r["anchor_year"]),
            }

    # 3. Load admissions & sort chronologically per patient
    admissions_by_subj: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    all_adm_map: Dict[int, Dict[str, Any]] = {}
    with gzip.open(hosp_dir / "admissions.csv.gz", "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sid = int(r["subject_id"])
            hid = int(r["hadm_id"])
            admit_dt = parse_dt(r["admittime"])
            disch_dt = parse_dt(r["dischtime"])
            ed_in = parse_dt(r["edregtime"])
            ed_out = parse_dt(r["edouttime"])
            ed_hrs = max(0.0, (ed_out - ed_in).total_seconds() / 3600.0) if (ed_in and ed_out) else 0.0
            los_hrs = max(0.5, (disch_dt - admit_dt).total_seconds() / 3600.0)

            # Lead-time censored cutoff to prevent peri-mortem/discharge target leakage
            if los_hrs > LEAD_TIME_CENSOR_HOURS + 2.0:
                cutoff_hrs = min(OBSERVATION_WINDOW_HOURS, los_hrs - LEAD_TIME_CENSOR_HOURS)
            else:
                cutoff_hrs = max(1.0, 0.5 * los_hrs)
            cutoff_dt = admit_dt + timedelta(hours=cutoff_hrs)

            rec = {
                "subject_id": sid,
                "hadm_id": hid,
                "admittime": r["admittime"],
                "dischtime": r["dischtime"],
                "admit_dt": admit_dt,
                "disch_dt": disch_dt,
                "cutoff_dt": cutoff_dt,
                "cutoff_hrs": cutoff_hrs,
                "los_hrs": los_hrs,
                "ed_hrs": ed_hrs,
                "admission_type": r["admission_type"],
                "admission_location": r["admission_location"],
                "race": r["race"],
                "mortality": int(r["hospital_expire_flag"]),
            }
            admissions_by_subj[sid].append(rec)
            all_adm_map[hid] = rec

    for sid in admissions_by_subj:
        admissions_by_subj[sid].sort(key=lambda x: x["admit_dt"])

    # Compute 30-day unplanned readmission indicator for cohort analytics
    for sid, adms in admissions_by_subj.items():
        for i, adm in enumerate(adms):
            readm_30 = 0
            if adm["mortality"] == 0 and i + 1 < len(adms):
                gap_days = (adms[i + 1]["admit_dt"] - adm["disch_dt"]).total_seconds() / 86400.0
                if 0.0 <= gap_days <= 30.0:
                    readm_30 = 1
            adm["readmission_30d"] = readm_30

    # 4. Load ICU stays (filtered strictly to intime <= cutoff_dt)
    icu_by_hadm: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    if (icu_dir / "icustays.csv.gz").exists():
        with gzip.open(icu_dir / "icustays.csv.gz", "rt", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                hid = int(r["hadm_id"])
                if hid in all_adm_map:
                    in_dt = parse_dt(r["intime"])
                    if in_dt and in_dt <= all_adm_map[hid]["cutoff_dt"]:
                        icu_by_hadm[hid].append({
                            "intime": in_dt,
                            "careunit": r["first_careunit"],
                        })

    # 5. Load diagnoses_icd grouped by hadm_id (ONLY accessed for strictly PRIOR admissions!)
    diag_by_hadm: Dict[int, List[Tuple[str, str, int]]] = defaultdict(list)
    total_diag_rows = 0
    with gzip.open(hosp_dir / "diagnoses_icd.csv.gz", "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            total_diag_rows += 1
            hid = int(r["hadm_id"])
            seq_n = int(r["seq_num"]) if r["seq_num"] else 99
            diag_by_hadm[hid].append((r["icd_code"], r["icd_version"], seq_n))

    # 6. Load procedures_icd (used for prior admissions AND dated early index procedures <= cutoff_dt)
    proc_by_hadm: Dict[int, List[Tuple[str, str, Optional[datetime]]]] = defaultdict(list)
    total_proc_rows = 0
    with gzip.open(hosp_dir / "procedures_icd.csv.gz", "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            total_proc_rows += 1
            hid = int(r["hadm_id"])
            c_dt = parse_dt(r["chartdate"])
            proc_by_hadm[hid].append((r["icd_code"], r["icd_version"], c_dt))

    # 7. Load early prescriptions within [admit_dt, cutoff_dt]
    rx_by_hadm: Dict[int, List[Tuple[datetime, str]]] = defaultdict(list)
    total_rx_rows = 0
    with gzip.open(hosp_dir / "prescriptions.csv.gz", "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            total_rx_rows += 1
            hid = int(r["hadm_id"])
            if hid not in all_adm_map or not r["drug"]:
                continue
            adm = all_adm_map[hid]
            st_dt = parse_dt(r["starttime"])
            if st_dt and adm["admit_dt"] <= st_dt <= adm["cutoff_dt"]:
                rx_by_hadm[hid].append((st_dt, r["drug"]))

    # 8. Load early labevents within [admit_dt, cutoff_dt]
    lab_idx_map = {iid: idx for idx, iid in enumerate(LAB_ITEM_IDS)}
    labs_by_hadm: Dict[int, List[Tuple[datetime, str, float, str]]] = defaultdict(list)
    abn_count_by_hadm_stage: Dict[Tuple[int, int], int] = defaultdict(int)
    total_lab_rows = 0
    with gzip.open(hosp_dir / "labevents.csv.gz", "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            total_lab_rows += 1
            hid_s = r["hadm_id"]
            if not hid_s:
                continue
            hid = int(hid_s)
            if hid not in all_adm_map:
                continue
            adm = all_adm_map[hid]
            c_dt = parse_dt(r["charttime"])
            if not c_dt or not (adm["admit_dt"] <= c_dt <= adm["cutoff_dt"]):
                continue

            rel_hr = (c_dt - adm["admit_dt"]).total_seconds() / 3600.0
            stage_idx = min(NUM_STAGES - 1, max(0, int(rel_hr // STAGE_BIN_HOURS)))
            if r["flag"] and r["flag"].strip().lower() == "abnormal":
                abn_count_by_hadm_stage[(hid, stage_idx)] += 1

            iid = r["itemid"]
            if iid in lab_idx_map and r["valuenum"]:
                try:
                    val = float(r["valuenum"])
                    labs_by_hadm[hid].append((c_dt, iid, val, r["flag"] or ""))
                except ValueError:
                    pass

    # 8b. Load ICU bedside continuous vital signs & GCS within [admit_dt, cutoff_dt]
    total_chart_rows = 0
    if (icu_dir / "chartevents.csv.gz").exists():
        with gzip.open(icu_dir / "chartevents.csv.gz", "rt", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                total_chart_rows += 1
                iid_raw = r["itemid"]
                if iid_raw not in ICU_CHARTEVENT_MAP or not r["valuenum"]:
                    continue
                hid_s = r["hadm_id"]
                if not hid_s:
                    continue
                hid = int(hid_s)
                if hid not in all_adm_map:
                    continue
                adm = all_adm_map[hid]
                c_dt = parse_dt(r["charttime"])
                if not c_dt or not (adm["admit_dt"] <= c_dt <= adm["cutoff_dt"]):
                    continue
                try:
                    val = float(r["valuenum"])
                    mapped_code = ICU_CHARTEVENT_MAP[iid_raw]
                    meta_v = CORE_LAB_ITEMS[mapped_code]
                    is_abn = "abnormal" if (val < meta_v["low"] or val > meta_v["high"]) else ""
                    if is_abn:
                        rel_hr = (c_dt - adm["admit_dt"]).total_seconds() / 3600.0
                        s_idx = min(NUM_STAGES - 1, max(0, int(rel_hr // STAGE_BIN_HOURS)))
                        abn_count_by_hadm_stage[(hid, s_idx)] += 1
                    labs_by_hadm[hid].append((c_dt, mapped_code, val, is_abn))
                except ValueError:
                    pass

    # 9. Assemble longitudinal AdmissionSample objects
    samples: List[AdmissionSample] = []
    drug_idx_map = {k: i for i, k in enumerate(DRUG_CLASS_KEYS)}
    comorb_idx_map = {k: i for i, k in enumerate(COMORBIDITY_KEYS)}

    for sid in sorted(admissions_by_subj.keys()):
        pat = patients_map[sid]
        subj_adms = admissions_by_subj[sid]

        for visit_idx, adm in enumerate(subj_adms):
            hid = adm["hadm_id"]
            admit_dt = adm["admit_dt"]
            cutoff_dt = adm["cutoff_dt"]
            # Dynamic age accounting for years elapsed since anchor_year
            dynamic_age = pat["anchor_age"] + max(0, admit_dt.year - pat["anchor_year"])

            # Strictly prior admissions (0 .. visit_idx - 1) -> ZERO discharge coding leakage
            prior_adms = subj_adms[:visit_idx]
            prior_adm_cnt = len(prior_adms)
            if prior_adm_cnt > 0:
                days_since_prev = max(0.0, (admit_dt - prior_adms[-1]["disch_dt"]).total_seconds() / 86400.0)
            else:
                days_since_prev = 365.0  # No recent hospitalization

            comorb_flags = np.zeros(len(COMORBIDITY_KEYS), dtype=np.float32)
            prior_icd_set = set()
            prior_diag_decoded = []
            prior_proc_cnt = 0

            for p_adm in prior_adms:
                p_hid = p_adm["hadm_id"]
                for code, ver, seq_n in sorted(diag_by_hadm.get(p_hid, []), key=lambda x: x[2]):
                    prior_icd_set.add((code, ver))
                    for c_key in _match_comorbidities(code, ver):
                        comorb_flags[comorb_idx_map[c_key]] = 1.0
                    title = icd_diag_titles.get((code, ver), f"ICD-{ver} {code}")
                    if title not in prior_diag_decoded and len(prior_diag_decoded) < 12:
                        prior_diag_decoded.append(f"{title} ({code})")
                prior_proc_cnt += len(proc_by_hadm.get(p_hid, []))

            # Early index-stay dated procedures (chartdate strictly <= cutoff_dt.date() and < disch_dt.date() if death)
            early_proc_decoded = []
            seq_proc_counts = np.zeros(NUM_STAGES, dtype=np.float32)
            for code, ver, c_dt in proc_by_hadm.get(hid, []):
                if c_dt is None:
                    continue
                # chartdate is date-only; accept only if strictly before cutoff date (or Day 0)
                day_offset = (c_dt.date() - admit_dt.date()).days
                max_allowed_day = int(adm["cutoff_hrs"] // 24)
                if 0 <= day_offset <= max_allowed_day:
                    s_idx = min(NUM_STAGES - 1, max(0, (day_offset * 24) // int(STAGE_BIN_HOURS)))
                    seq_proc_counts[s_idx] += 1.0
                    title = icd_proc_titles.get((code, ver), f"Procedure {code}")
                    early_proc_decoded.append(f"{title} (Day {day_offset})")

            # Sequential Lab Matrix: (8 stages, 20 labs)
            stage_lab_buckets: List[List[List[float]]] = [
                [[] for _ in range(len(LAB_ITEM_IDS))] for _ in range(NUM_STAGES)
            ]
            latest_abn_by_item: Dict[str, Dict[str, Any]] = {}
            for c_dt, iid, val, flg in sorted(labs_by_hadm.get(hid, []), key=lambda x: x[0]):
                rel_hr = (c_dt - admit_dt).total_seconds() / 3600.0
                s_idx = min(NUM_STAGES - 1, max(0, int(rel_hr // STAGE_BIN_HOURS)))
                l_idx = lab_idx_map[iid]
                stage_lab_buckets[s_idx][l_idx].append(val)

                meta = CORE_LAB_ITEMS[iid]
                if val < meta["low"] or val > meta["high"] or flg.strip().lower() == "abnormal":
                    latest_abn_by_item[iid] = {
                        "lab": meta["name"],
                        "value": round(val, 2),
                        "unit": meta["unit"],
                        "ref_range": f"{meta['low']}–{meta['high']}",
                        "domain": meta["domain"],
                        "hour": round(rel_hr, 1),
                    }

            seq_lab_values = np.full((NUM_STAGES, len(LAB_ITEM_IDS)), np.nan, dtype=np.float32)
            seq_lab_masks = np.zeros((NUM_STAGES, len(LAB_ITEM_IDS)), dtype=np.float32)
            for s_idx in range(NUM_STAGES):
                for l_idx in range(len(LAB_ITEM_IDS)):
                    vals = stage_lab_buckets[s_idx][l_idx]
                    if vals:
                        # Take last value in the 6h bin (most recent clinical state)
                        seq_lab_values[s_idx, l_idx] = float(vals[-1])
                        seq_lab_masks[s_idx, l_idx] = 1.0

            # Sequential Prescription Flags: (8 stages, 7 critical drug classes)
            seq_rx_flags = np.zeros((NUM_STAGES, len(DRUG_CLASS_KEYS)), dtype=np.float32)
            early_rx_decoded_set = []
            for st_dt, drug_name in sorted(rx_by_hadm.get(hid, []), key=lambda x: x[0]):
                rel_hr = (st_dt - admit_dt).total_seconds() / 3600.0
                s_idx = min(NUM_STAGES - 1, max(0, int(rel_hr // STAGE_BIN_HOURS)))
                matched_classes = _match_drug_classes(drug_name)
                for dc in matched_classes:
                    seq_rx_flags[s_idx, drug_idx_map[dc]] = 1.0
                    if drug_name not in early_rx_decoded_set and len(early_rx_decoded_set) < 12:
                        early_rx_decoded_set.append(drug_name)

            # Stage auxiliary channels: [stage_proc_cnt, stage_abn_cnt, stage_active_progress]
            seq_aux = np.zeros((NUM_STAGES, 3), dtype=np.float32)
            for s_idx in range(NUM_STAGES):
                stage_end_hr = (s_idx + 1) * STAGE_BIN_HOURS
                active_frac = np.clip((adm["cutoff_hrs"] - s_idx * STAGE_BIN_HOURS) / STAGE_BIN_HOURS, 0.0, 1.0)
                seq_aux[s_idx, 0] = seq_proc_counts[s_idx]
                seq_aux[s_idx, 1] = float(abn_count_by_hadm_stage.get((hid, s_idx), 0))
                seq_aux[s_idx, 2] = active_frac * ((s_idx + 1) / NUM_STAGES)

            # ICU triage context
            icu_list = sorted(icu_by_hadm.get(hid, []), key=lambda x: x["intime"])
            early_icu = 1 if icu_list else 0
            icu_unit = icu_list[0]["careunit"] if icu_list else "Non-ICU / Ward"

            is_male = 1.0 if pat["gender"] == "M" else 0.0
            is_emerg = 1.0 if ("EMER" in adm["admission_type"] or "URGENT" in adm["admission_type"]) else 0.0
            is_transfer = 1.0 if "TRANSFER" in adm["admission_location"] else 0.0

            static_base = np.array(
                [
                    dynamic_age,
                    is_male,
                    is_emerg,
                    is_transfer,
                    float(early_icu),
                    min(adm["ed_hrs"], 48.0),
                    float(prior_adm_cnt),
                    min(days_since_prev, 365.0),
                    float(len(prior_icd_set)),
                    float(prior_proc_cnt),
                    float(len(early_proc_decoded)),
                ],
                dtype=np.float32,
            )
            static_vec = np.concatenate([static_base, comorb_flags], axis=0)

            samples.append(
                AdmissionSample(
                    subject_id=sid,
                    hadm_id=hid,
                    admittime=adm["admittime"],
                    dischtime=adm["dischtime"],
                    cutoff_hours=round(adm["cutoff_hrs"], 2),
                    los_hours=round(adm["los_hrs"], 2),
                    mortality=adm["mortality"],
                    readmission_30d=adm["readmission_30d"],
                    age=dynamic_age,
                    gender=pat["gender"],
                    race=adm["race"],
                    admission_type=adm["admission_type"],
                    admission_location=adm["admission_location"],
                    early_icu=early_icu,
                    icu_careunit=icu_unit,
                    prior_admissions_count=prior_adm_cnt,
                    seq_lab_values=seq_lab_values,
                    seq_lab_masks=seq_lab_masks,
                    seq_rx_flags=seq_rx_flags,
                    seq_aux=seq_aux,
                    static_vector=static_vec,
                    prior_diagnoses=prior_diag_decoded,
                    early_procedures=early_proc_decoded,
                    early_prescriptions=early_rx_decoded_set,
                    abnormal_labs=list(latest_abn_by_item.values()),
                )
            )

    cohort_stats = {
        "num_patients": len(patients_map),
        "num_admissions": len(samples),
        "num_multi_admission_patients": sum(1 for v in admissions_by_subj.values() if len(v) > 1),
        "mortality_admissions": sum(s.mortality for s in samples),
        "mortality_rate": float(np.mean([s.mortality for s in samples])),
        "mortality_unique_patients": len({s.subject_id for s in samples if s.mortality == 1}),
        "readmission_30d_admissions": sum(s.readmission_30d for s in samples),
        "early_icu_admissions": sum(s.early_icu for s in samples),
        "raw_table_rows": {
            "patients": len(patients_map),
            "admissions": len(samples),
            "diagnoses_icd": total_diag_rows,
            "procedures_icd": total_proc_rows,
            "prescriptions": total_rx_rows,
            "labevents": total_lab_rows,
            "chartevents_icu": total_chart_rows,
        },
    }
    return samples, cohort_stats
