import React, { useEffect, useMemo, useRef, useState } from "react";
import { format, parseISO } from "date-fns";
import {
  AlertCircle,
  ArrowDown,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronsLeft,
  ChevronsRight,
  FlaskConical,
  Search,
  Sparkles,
  X,
} from "lucide-react";
import { useAppTheme } from "../context/ThemeAndChartContext";

const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });
const PAGE_SIZE = 16;

function formatReadableDate(isoStr) {
  if (!isoStr) return "—";
  try {
    const normalized = isoStr.replace(" ", "T");
    return format(parseISO(normalized), "MMM dd, yyyy");
  } catch {
    return isoStr.slice(0, 10);
  }
}

function FilterDropdown({ label, value, options, onChange }) {
  const [open, setOpen] = useState(false);
  const wrapRef = useRef(null);

  useEffect(() => {
    const onOutside = (e) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target)) {
        setOpen(false);
      }
    };
    document.addEventListener("mousedown", onOutside);
    return () => document.removeEventListener("mousedown", onOutside);
  }, []);

  const currentLabel = options.find((o) => o.value === value)?.label ?? label;

  return (
    <div ref={wrapRef} className="relative">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-haspopup="listbox"
        aria-expanded={open}
        className="inline-flex items-center gap-2 bg-white dark:bg-[#0c0c0f] hover:bg-zinc-50 dark:hover:bg-zinc-800/80 text-zinc-700 dark:text-zinc-200 border border-zinc-200 dark:border-zinc-800 rounded-[8px] px-3 py-2 text-xs font-medium transition-colors shadow-sm"
      >
        <span className="text-zinc-400 dark:text-zinc-500">{label}:</span>
        <span>{currentLabel}</span>
        <ChevronDown className="w-3.5 h-3.5 text-zinc-400" aria-hidden="true" />
      </button>

      {open && (
        <div
          role="listbox"
          className="absolute left-0 mt-1.5 min-w-[200px] bg-white dark:bg-[#0c0c0f] shadow-xl border border-zinc-200 dark:border-zinc-800 rounded-[12px] py-1 z-50"
        >
          {options.map((opt) => {
            const active = opt.value === value;
            return (
              <button
                key={opt.value}
                type="button"
                role="option"
                aria-selected={active}
                onClick={() => {
                  onChange(opt.value);
                  setOpen(false);
                }}
                className={`w-full text-left px-3 py-2 text-xs flex items-center justify-between transition-colors ${
                  active
                    ? "bg-blue-50 dark:bg-blue-950/50 text-blue-600 dark:text-blue-400 font-semibold"
                    : "text-zinc-700 dark:text-zinc-300 hover:bg-zinc-100 dark:hover:bg-zinc-800"
                }`}
              >
                <span>{opt.label}</span>
                {active && <Check className="w-3.5 h-3.5" aria-hidden="true" />}
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}

function RiskSparkBar({ prob }) {
  const pct = Math.min(100, Math.max(1, prob * 100));
  const fillClass =
    prob >= 0.22 ? "bg-rose-500" : prob >= 0.1 ? "bg-orange-400" : "bg-emerald-500";

  return (
    <div className="flex items-center gap-2.5 min-w-[135px]">
      <div className="flex-1 h-2 bg-zinc-200 dark:bg-zinc-800 rounded-sm overflow-hidden">
        <div
          className={`h-full ${fillClass} rounded-sm transition-all duration-300`}
          style={{ width: `${pct.toFixed(1)}%` }}
        />
      </div>
      <span className="font-mono text-xs tabular-nums font-semibold text-zinc-900 dark:text-zinc-100 w-12 text-right">
        {(prob * 100).toFixed(1)}%
      </span>
    </div>
  );
}

export default function PatientTriageView({
  patients,
  selectedPatient,
  onSelectPatient,
  drawerOpen,
  setDrawerOpen,
  onNavigateTab,
}) {
  const { triageDecisions, setPatientTriageStatus } = useAppTheme();

  const [searchQuery, setSearchQuery] = useState("");
  const [outcomeFilter, setOutcomeFilter] = useState("all");
  const [tierFilter, setTierFilter] = useState("all");
  const [splitFilter, setSplitFilter] = useState("all");
  const [sortCol, setSortCol] = useState("prob_retain");
  const [sortDir, setSortDir] = useState("descending");
  const [sortAnnouncement, setSortAnnouncement] = useState("");
  const [page, setPage] = useState(1);

  const filteredAndSorted = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const filtered = patients.filter((p) => {
      if (outcomeFilter === "deceased" && p.mortality !== 1) return false;
      if (outcomeFilter === "survived" && p.mortality !== 0) return false;
      if (tierFilter !== "all" && p.risk_tier !== tierFilter) return false;
      if (splitFilter !== "all" && p.holdout_split !== splitFilter) return false;
      if (q) {
        const hay = `${p.subject_id} ${p.hadm_id} ${p.icu_careunit} ${p.admission_type}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    const factor = sortDir === "ascending" ? 1 : -1;
    const numericCols = new Set(["subject_id", "age", "prob_retain", "prob_xgboost", "mortality"]);

    return [...filtered].sort((a, b) => {
      if (sortCol === "admittime") {
        return factor * collator.compare(a.admittime, b.admittime);
      }
      if (numericCols.has(sortCol)) {
        return factor * (Number(a[sortCol]) - Number(b[sortCol]));
      }
      return factor * collator.compare(String(a[sortCol] ?? ""), String(b[sortCol] ?? ""));
    });
  }, [patients, searchQuery, outcomeFilter, tierFilter, splitFilter, sortCol, sortDir]);

  useEffect(() => {
    setPage(1);
  }, [searchQuery, outcomeFilter, tierFilter, splitFilter]);

  const totalPages = Math.max(1, Math.ceil(filteredAndSorted.length / PAGE_SIZE));
  const safePage = Math.min(page, totalPages);
  const pageRows = filteredAndSorted.slice((safePage - 1) * PAGE_SIZE, safePage * PAGE_SIZE);

  const handleSort = (colKey, colLabel) => {
    let nextDir = "ascending";
    if (sortCol === colKey) {
      nextDir = sortDir === "ascending" ? "descending" : "ascending";
    }
    setSortCol(colKey);
    setSortDir(nextDir);
    setSortAnnouncement(`Sorted by ${colLabel}, ${nextDir}, ${filteredAndSorted.length} rows`);
  };

  const renderSortableTh = (colKey, label) => {
    const isSorted = sortCol === colKey;
    return (
      <th
        scope="col"
        {...(isSorted ? { "aria-sort": sortDir } : {})}
        className="text-left text-xs font-semibold uppercase tracking-wider text-zinc-500 dark:text-zinc-400 border-b border-zinc-200 dark:border-zinc-800 select-none"
      >
        <button
          type="button"
          aria-description="Sortable"
          onClick={() => handleSort(colKey, label)}
          className="w-full min-h-[38px] px-3.5 py-2.5 flex items-center gap-1.5 text-left hover:text-zinc-900 dark:hover:text-zinc-100 focus-visible:outline focus-visible:outline-2 focus-visible:outline-blue-500 transition-colors"
        >
          <span>{label}</span>
          <ArrowDown className="w-3.5 h-3.5 sort-indicator shrink-0" aria-hidden="true" />
        </button>
      </th>
    );
  };

  return (
    <div className="space-y-4">
      {/* Toolbar with relative z-30 so dropdowns stack above sticky z-10 table headers */}
      <div className="relative z-30 flex flex-wrap items-center justify-between gap-3 bg-white dark:bg-[#0c0c0f] border border-zinc-200 dark:border-zinc-800 rounded-xl p-3.5 shadow-sm">
        <div className="flex flex-wrap items-center gap-2.5">
          <div className="relative min-w-[230px]">
            <Search
              className="w-3.5 h-3.5 text-zinc-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none"
              aria-hidden="true"
            />
            <input
              type="search"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search subject_id, hadm_id, unit..."
              aria-label="Search patient admissions"
              className="w-full bg-white dark:bg-[#09090b] border border-zinc-200 dark:border-zinc-800 rounded-[8px] pl-8 pr-3 py-1.5 text-xs shadow-sm focus:outline-none focus:ring-2 focus:ring-blue-500/40 focus:border-blue-500 text-zinc-950 dark:text-zinc-100 transition-all"
            />
          </div>

          <FilterDropdown
            label="Outcome"
            value={outcomeFilter}
            onChange={setOutcomeFilter}
            options={[
              { value: "all", label: "All Outcomes (275)" },
              { value: "deceased", label: "Deceased In-Hospital (15)" },
              { value: "survived", label: "Survived to Discharge (260)" },
            ]}
          />

          <FilterDropdown
            label="Risk Tier"
            value={tierFilter}
            onChange={setTierFilter}
            options={[
              { value: "all", label: "All Risk Tiers" },
              { value: "Critical Risk", label: "Critical Risk (≥45%)" },
              { value: "High Risk", label: "High Risk (22–45%)" },
              { value: "Moderate Risk", label: "Moderate Risk (10–22%)" },
              { value: "Low Risk", label: "Low Risk (<10%)" },
            ]}
          />

          <FilterDropdown
            label="Split"
            value={splitFilter}
            onChange={setSplitFilter}
            options={[
              { value: "all", label: "All Patient Splits" },
              { value: "Test", label: "Holdout Test" },
              { value: "Validation", label: "Validation" },
              { value: "Train", label: "Train" },
            ]}
          />
        </div>

        <div className="text-xs text-zinc-500 dark:text-zinc-400 font-mono">
          Showing <span className="text-zinc-900 dark:text-zinc-100 font-semibold">{filteredAndSorted.length}</span>{" "}
          admissions • Click any row to inspect XAI
        </div>
      </div>

      <div role="status" className="sr-status">
        {sortAnnouncement}
      </div>

      {/* Main Content Split: w-full normal -> w-2/3 + w-1/3 side investigation panel when open */}
      <div className="flex flex-col lg:flex-row gap-5 items-start">
        <div
          className={`${
            drawerOpen && selectedPatient ? "w-full lg:w-2/3" : "w-full"
          } transition-all duration-300 bg-white dark:bg-[#0c0c0f] border border-zinc-200 dark:border-zinc-800 rounded-[12px] overflow-hidden shadow-sm`}
        >
          <div
            tabIndex={0}
            role="region"
            aria-labelledby="icu-triage-caption"
            className="table-wrapper max-h-[620px]"
          >
            <table className="triage-table">
              <caption id="icu-triage-caption" className="sr-only">
                MIMIC-IV longitudinal hospital admissions risk stratification queue
              </caption>
              <thead className="sticky top-0 bg-zinc-100/95 dark:bg-zinc-900/95 backdrop-blur-sm z-10">
                <tr>
                  {renderSortableTh("subject_id", "Patient / Stay")}
                  {renderSortableTh("admittime", "Admission Date")}
                  {renderSortableTh("age", "Profile")}
                  {renderSortableTh("icu_careunit", "Care Unit")}
                  {renderSortableTh("prob_retain", "RETAIN DL Risk")}
                  {renderSortableTh("prob_xgboost", "XGBoost")}
                  {renderSortableTh("mortality", "Actual Outcome")}
                  <th
                    scope="col"
                    className="px-3.5 py-2.5 text-left text-xs font-semibold uppercase tracking-wider text-zinc-500 dark:text-zinc-400 border-b border-zinc-200 dark:border-zinc-800"
                  >
                    Workflow
                  </th>
                </tr>
              </thead>
              <tbody>
                {pageRows.map((p) => {
                  const isSelected = selectedPatient && selectedPatient.hadm_id === p.hadm_id && drawerOpen;
                  const wfStatus = triageDecisions[p.hadm_id];
                  return (
                    <tr
                      key={p.hadm_id}
                      onClick={() => {
                        onSelectPatient(p);
                        setDrawerOpen(true);
                      }}
                      className={`border-b border-zinc-100 dark:border-zinc-800/80 cursor-pointer transition-colors ${
                        isSelected
                          ? "bg-blue-50/90 dark:bg-blue-950/40 hover:bg-blue-100/80 dark:hover:bg-blue-900/50"
                          : "text-zinc-900 dark:text-zinc-200 hover:bg-zinc-50 dark:hover:bg-zinc-800/60"
                      }`}
                    >
                      <th
                        scope="row"
                        className={`px-3.5 py-3 text-left font-normal whitespace-nowrap ${
                          isSelected
                            ? "bg-blue-50/95 dark:bg-[#101c38]"
                            : "bg-white dark:bg-[#0c0c0f]"
                        }`}
                      >
                        <div className="flex flex-col gap-0.5">
                          <span className="font-mono text-xs font-semibold text-zinc-900 dark:text-zinc-100">
                            #{p.subject_id}
                          </span>
                          <span className="font-mono text-[11px] text-zinc-500 dark:text-zinc-400">
                            Stay {p.hadm_id} • {p.holdout_split}
                          </span>
                        </div>
                      </th>
                      <td className="px-3.5 py-3 text-xs text-zinc-600 dark:text-zinc-300 whitespace-nowrap">
                        {formatReadableDate(p.admittime)}
                      </td>
                      <td className="px-3.5 py-3 text-xs text-zinc-600 dark:text-zinc-300 whitespace-nowrap">
                        {Math.round(p.age)}y • {p.gender} • {p.prior_admissions_count} prior
                      </td>
                      <td className="px-3.5 py-3 text-xs whitespace-nowrap">
                        <span className="inline-block max-w-[155px] truncate text-zinc-700 dark:text-zinc-300" title={p.icu_careunit}>
                          {p.icu_careunit}
                        </span>
                      </td>
                      <td className="px-3.5 py-3 whitespace-nowrap">
                        <RiskSparkBar prob={p.prob_retain} />
                      </td>
                      <td className="px-3.5 py-3 font-mono text-xs tabular-nums text-zinc-600 dark:text-zinc-300 whitespace-nowrap">
                        {(p.prob_xgboost * 100).toFixed(1)}%
                      </td>
                      <td className="px-3.5 py-3 whitespace-nowrap">
                        {p.mortality === 1 ? (
                          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-medium bg-rose-100 text-rose-700 dark:bg-rose-900/30 dark:text-rose-400">
                            Deceased
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-medium bg-emerald-100 text-emerald-700 dark:bg-emerald-900/30 dark:text-emerald-400">
                            Survived
                          </span>
                        )}
                      </td>
                      <td className="px-3.5 py-3 whitespace-nowrap text-xs">
                        {wfStatus === "escalated" ? (
                          <span className="px-2 py-0.5 rounded bg-rose-600 text-white text-[11px] font-medium">
                            Escalated
                          </span>
                        ) : wfStatus === "reviewed" ? (
                          <span className="px-2 py-0.5 rounded bg-emerald-600 text-white text-[11px] font-medium">
                            Reviewed
                          </span>
                        ) : (
                          <span className="text-zinc-400 dark:text-zinc-500 text-[11px]">Pending</span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {/* Icon-only Pagination Controls per react_framework.md */}
          <div className="flex items-center justify-between px-4 py-3 border-t border-zinc-200 dark:border-zinc-800 bg-zinc-50/60 dark:bg-zinc-900/40">
            <span className="text-xs text-zinc-500 dark:text-zinc-400 font-mono">
              Page {safePage} of {totalPages}
            </span>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                aria-label="First page"
                disabled={safePage <= 1}
                onClick={() => setPage(1)}
                className="p-1.5 rounded-lg border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-[#0c0c0f] text-zinc-700 dark:text-zinc-300 hover:bg-zinc-100 dark:hover:bg-zinc-800 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
              >
                <ChevronsLeft className="w-4 h-4" />
              </button>
              <button
                type="button"
                aria-label="Previous page"
                disabled={safePage <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                className="p-1.5 rounded-lg border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-[#0c0c0f] text-zinc-700 dark:text-zinc-300 hover:bg-zinc-100 dark:hover:bg-zinc-800 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
              >
                <ChevronLeft className="w-4 h-4" />
              </button>
              <button
                type="button"
                aria-label="Next page"
                disabled={safePage >= totalPages}
                onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                className="p-1.5 rounded-lg border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-[#0c0c0f] text-zinc-700 dark:text-zinc-300 hover:bg-zinc-100 dark:hover:bg-zinc-800 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
              >
                <ChevronRight className="w-4 h-4" />
              </button>
              <button
                type="button"
                aria-label="Last page"
                disabled={safePage >= totalPages}
                onClick={() => setPage(totalPages)}
                className="p-1.5 rounded-lg border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-[#0c0c0f] text-zinc-700 dark:text-zinc-300 hover:bg-zinc-100 dark:hover:bg-zinc-800 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
              >
                <ChevronsRight className="w-4 h-4" />
              </button>
            </div>
          </div>
        </div>

        {/* Conditional 1/3 Investigation / Clinical Explainability Side Panel */}
        {drawerOpen && selectedPatient && (
          <aside
            aria-label="Selected patient clinical investigation panel"
            className="w-full lg:w-1/3 bg-white dark:bg-[#0c0c0f] border border-zinc-200 dark:border-zinc-800 rounded-xl p-5 shadow-sm transition-all duration-300 space-y-4"
          >
            <div className="flex items-start justify-between gap-3 border-b border-zinc-200 dark:border-zinc-800 pb-3.5">
              <div>
                <div className="flex items-center gap-2 mb-1">
                  <span className="font-mono text-xs font-semibold bg-zinc-100 dark:bg-zinc-800 text-zinc-700 dark:text-zinc-200 rounded px-1.5 py-0.5">
                    subject_id: {selectedPatient.subject_id}
                  </span>
                  <span className="font-mono text-xs text-zinc-500 dark:text-zinc-400">
                    hadm: {selectedPatient.hadm_id}
                  </span>
                </div>
                <h3 className="text-base font-bold text-zinc-950 dark:text-zinc-50 tracking-tight">
                  Clinical Risk Investigation
                </h3>
              </div>
              <button
                type="button"
                aria-label="Close investigation panel"
                onClick={() => setDrawerOpen(false)}
                className="p-1.5 rounded-lg text-zinc-400 hover:text-zinc-700 dark:hover:text-zinc-200 hover:bg-zinc-100 dark:hover:bg-zinc-800 transition-colors"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            {/* 4-Model Consensus Block */}
            <div className="grid grid-cols-2 gap-2.5">
              {[
                { name: "StageAwareRetainNet", val: selectedPatient.prob_retain },
                { name: "ClinicalTransformer", val: selectedPatient.prob_transformer },
                { name: "XGBoost Baseline", val: selectedPatient.prob_xgboost },
                { name: "Logistic Regression", val: selectedPatient.prob_logreg },
              ].map((m) => (
                <div
                  key={m.name}
                  className="bg-zinc-50 dark:bg-zinc-900 border border-zinc-200/80 dark:border-zinc-800 rounded-lg p-2.5"
                >
                  <div className="text-[11px] text-zinc-500 dark:text-zinc-400 truncate">{m.name}</div>
                  <div className="text-base font-bold font-mono tabular-nums text-zinc-950 dark:text-zinc-50 mt-0.5">
                    {(m.val * 100).toFixed(1)}%
                  </div>
                </div>
              ))}
            </div>

            {/* Top Integrated Gradients Drivers */}
            <div className="bg-zinc-50 dark:bg-zinc-900 border border-zinc-200/80 dark:border-zinc-800 rounded-lg p-3.5 space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold uppercase tracking-wider text-zinc-500 dark:text-zinc-400">
                  Top Integrated Gradients Drivers
                </span>
                <span className="text-[11px] text-zinc-400 font-mono">0–{selectedPatient.cutoff_hours}h</span>
              </div>
              <div className="space-y-2">
                {selectedPatient.ig_drivers.slice(0, 5).map((drv, idx) => {
                  const pos = drv.attribution >= 0;
                  return (
                    <div key={idx} className="text-xs space-y-0.5">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-medium text-zinc-900 dark:text-zinc-100 truncate">
                          {drv.feature}
                        </span>
                        <span
                          className={`font-mono text-[11px] font-semibold px-1.5 py-0.5 rounded ${
                            pos
                              ? "bg-rose-100 text-rose-700 dark:bg-rose-900/30 dark:text-rose-400"
                              : "bg-emerald-100 text-emerald-700 dark:bg-emerald-900/30 dark:text-emerald-400"
                          }`}
                        >
                          {drv.attribution >= 0 ? "+" : ""}
                          {drv.attribution.toFixed(4)}
                        </span>
                      </div>
                      <div className="text-[11px] text-zinc-500 dark:text-zinc-400 truncate">
                        {drv.observed}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Decoded EHR Clinical Summary */}
            <div className="bg-zinc-50 dark:bg-zinc-900 border border-zinc-200/80 dark:border-zinc-800 rounded-lg p-3.5 space-y-2 text-xs">
              <div>
                <span className="font-semibold text-zinc-700 dark:text-zinc-300">Admission Date: </span>
                <span className="text-zinc-500 dark:text-zinc-400">
                  {formatReadableDate(selectedPatient.admittime)} ({selectedPatient.admission_type})
                </span>
              </div>
              <div>
                <span className="font-semibold text-zinc-700 dark:text-zinc-300">Early ICU Meds: </span>
                <span className="text-zinc-500 dark:text-zinc-400">
                  {selectedPatient.early_prescriptions.length > 0
                    ? selectedPatient.early_prescriptions.slice(0, 5).join(", ")
                    : "None in critical vasoactive/sedative set"}
                </span>
              </div>
              <div>
                <span className="font-semibold text-zinc-700 dark:text-zinc-300">Prior ICD History: </span>
                <span className="text-zinc-500 dark:text-zinc-400">
                  {selectedPatient.prior_diagnoses.length > 0
                    ? selectedPatient.prior_diagnoses.slice(0, 3).join(" • ")
                    : "Index visit (0 prior hospitalizations)"}
                </span>
              </div>
            </div>

            {/* Deep Navigation + Clinical Triage Workflow Buttons */}
            <div className="grid grid-cols-2 gap-2 pt-1">
              <button
                type="button"
                onClick={() => onNavigateTab("xai")}
                className="inline-flex items-center justify-center gap-1.5 bg-white dark:bg-[#262626] hover:bg-zinc-50 dark:hover:bg-zinc-800 text-zinc-800 dark:text-zinc-100 border border-zinc-200 dark:border-zinc-700 rounded-[8px] px-3 py-2 text-xs font-medium transition-colors shadow-sm"
              >
                <Sparkles className="w-3.5 h-3.5 text-blue-500" />
                Deep XAI Charts
              </button>
              <button
                type="button"
                onClick={() => onNavigateTab("simulator")}
                className="inline-flex items-center justify-center gap-1.5 bg-white dark:bg-[#262626] hover:bg-zinc-50 dark:hover:bg-zinc-800 text-zinc-800 dark:text-zinc-100 border border-zinc-200 dark:border-zinc-700 rounded-[8px] px-3 py-2 text-xs font-medium transition-colors shadow-sm"
              >
                <FlaskConical className="w-3.5 h-3.5 text-emerald-500" />
                What-If Simulator
              </button>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={() => setPatientTriageStatus(selectedPatient.hadm_id, "reviewed")}
                className="bg-[#059669] hover:bg-[#047857] text-[#000000] rounded-[8px] px-3 py-2 text-xs font-semibold transition-colors shadow-sm"
              >
                Acknowledge Review
              </button>
              <button
                type="button"
                onClick={() => setPatientTriageStatus(selectedPatient.hadm_id, "escalated")}
                className="inline-flex items-center justify-center gap-1 bg-[#e11d48] hover:bg-[#be123c] text-white rounded-[8px] px-3 py-2 text-xs font-medium transition-colors shadow-sm"
              >
                <AlertCircle className="w-3.5 h-3.5" />
                Escalate ICU Alert
              </button>
            </div>
          </aside>
        )}
      </div>
    </div>
  );
}
