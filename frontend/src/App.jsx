import React, { useEffect, useRef, useState } from "react";
import axios from "axios";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  FlaskConical,
  HeartPulse,
  Moon,
  RefreshCw,
  Sparkles,
  Sun,
} from "lucide-react";
import { useAppTheme } from "./context/ThemeAndChartContext";
import KpiRow from "./components/KpiRow";
import PatientTriageView from "./components/PatientTriageView";
import PatientDeepXaiView from "./components/PatientDeepXaiView";
import CounterfactualSimulatorView from "./components/CounterfactualSimulatorView";
import BenchmarkAndAuditView from "./components/BenchmarkAndAuditView";

const TABS = [
  { id: "triage", label: "ICU Triage & Risk Queue", icon: Activity },
  { id: "xai", label: "Patient XAI & Biomarker Telemetry", icon: Sparkles },
  { id: "simulator", label: "Counterfactual Bedside Simulator", icon: FlaskConical },
  { id: "benchmark", label: "Model Benchmark & Leakage Audit", icon: BarChart3 },
];

export default function App() {
  const { isDark, toggleTheme } = useAppTheme();
  const [overview, setOverview] = useState(null);
  const [patients, setPatients] = useState([]);
  const [selectedPatient, setSelectedPatient] = useState(null);
  const [drawerOpen, setDrawerOpen] = useState(true);
  const [activeTab, setActiveTab] = useState("triage");
  const [loading, setLoading] = useState(true);
  const [fetchError, setFetchError] = useState(null);

  const tabRefs = useRef({});

  const loadData = async () => {
    setLoading(true);
    setFetchError(null);
    try {
      let ovData = null;
      let patData = null;
      try {
        const [ovRes, patRes] = await Promise.all([
          axios.get("/api/overview", { headers: { Accept: "application/json" } }),
          axios.get("/api/patients", { headers: { Accept: "application/json" } }),
        ]);
        if (
          ovRes.data &&
          typeof ovRes.data === "object" &&
          ovRes.data.cohort_stats &&
          Array.isArray(patRes.data)
        ) {
          ovData = ovRes.data;
          patData = patRes.data;
        } else {
          throw new Error("Static host rewrite detected; using bundled clinical JSON.");
        }
      } catch {
        // Seamless static CDN fallback for Vercel / Netlify / GitHub Pages hosting
        const [ovStatic, patStatic] = await Promise.all([
          axios.get("/data/overview.json"),
          axios.get("/data/patients.json"),
        ]);
        ovData = ovStatic.data;
        patData = patStatic.data;
      }
      if (!ovData || !ovData.cohort_stats || !Array.isArray(patData)) {
        throw new Error("Telemetry payload malformed.");
      }
      const sortedPats = [...patData].sort((a, b) => b.prob_retain - a.prob_retain);
      setOverview(ovData);
      setPatients(sortedPats);
      // Select top true high-risk mortality patient initially so drawer showcases rich XAI
      const topDeceased = sortedPats.find((p) => p.mortality === 1) || sortedPats[0];
      setSelectedPatient(topDeceased);
    } catch (err) {
      setFetchError(
        err.response?.data?.error ||
          "Failed to fetch clinical telemetry from /api/overview. Ensure api_server.py is running."
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  const selectTab = (tabId) => {
    setActiveTab(tabId);
    const btn = tabRefs.current[tabId];
    if (btn && typeof btn.scrollIntoView === "function") {
      btn.scrollIntoView({ block: "nearest", inline: "nearest" });
    }
  };

  const handleTabKeyDown = (e, idx) => {
    if (e.key === "ArrowRight") {
      e.preventDefault();
      const next = TABS[(idx + 1) % TABS.length];
      selectTab(next.id);
      tabRefs.current[next.id]?.focus();
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      const prev = TABS[(idx - 1 + TABS.length) % TABS.length];
      selectTab(prev.id);
      tabRefs.current[prev.id]?.focus();
    }
  };

  return (
    <div className="min-h-screen bg-zinc-50 dark:bg-[#09090b] text-zinc-950 dark:text-zinc-50 transition-colors duration-200">
      <div className="max-w-[1600px] mx-auto px-4 sm:px-6 py-6 space-y-6">
        {/* Top SaaS Brand & Telemetry Header */}
        <header className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3.5">
            <div className="w-10 h-10 rounded-xl bg-blue-600/10 dark:bg-blue-500/15 border border-blue-500/25 flex items-center justify-center text-blue-600 dark:text-blue-400">
              <HeartPulse className="w-5 h-5" aria-hidden="true" />
            </div>
            <div>
              <div className="flex items-center gap-2.5 flex-wrap">
                <h1 className="text-xl sm:text-2xl font-extrabold tracking-tight text-zinc-950 dark:text-zinc-50">
                  PulseGuard ICU
                </h1>
                <span className="text-[11px] font-mono font-medium px-2 py-0.5 rounded-md bg-zinc-200/70 dark:bg-zinc-800 text-zinc-700 dark:text-zinc-300">
                  MIMIC-IV v2.2 Longitudinal EHR
                </span>
              </div>
              <p className="text-xs text-zinc-500 dark:text-zinc-400">
                Explainable Clinical Risk Stratification • RETAIN + Transformer + XGBoost + Integrated Gradients
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            {selectedPatient && (
              <div className="hidden md:flex items-center gap-2 px-3 py-1.5 rounded-lg bg-white dark:bg-[#0c0c0f] border border-zinc-200 dark:border-zinc-800 text-xs">
                <span className="text-zinc-400">Active Chart:</span>
                <span className="font-mono font-semibold text-zinc-900 dark:text-zinc-100">
                  #{selectedPatient.subject_id}
                </span>
                <span className="font-mono text-blue-600 dark:text-blue-400 font-semibold">
                  {(selectedPatient.prob_retain * 100).toFixed(1)}%
                </span>
              </div>
            )}

            <button
              type="button"
              onClick={toggleTheme}
              aria-label={isDark ? "Switch to light theme" : "Switch to dark theme"}
              className="inline-flex items-center gap-2 bg-white dark:bg-[#0c0c0f] hover:bg-zinc-100 dark:hover:bg-zinc-800 text-zinc-700 dark:text-zinc-200 border border-zinc-200 dark:border-zinc-800 rounded-[8px] px-3 py-2 text-xs font-medium transition-colors shadow-sm"
            >
              {isDark ? (
                <>
                  <Sun className="w-4 h-4 text-amber-400" aria-hidden="true" />
                  <span>Light</span>
                </>
              ) : (
                <>
                  <Moon className="w-4 h-4 text-zinc-600" aria-hidden="true" />
                  <span>Dark</span>
                </>
              )}
            </button>
          </div>
        </header>

        {/* Loading Skeletons */}
        {loading && (
          <div className="space-y-5" aria-busy="true" aria-label="Loading clinical dashboard">
            <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
              {[1, 2, 3, 4].map((n) => (
                <div
                  key={n}
                  className="h-32 animate-pulse bg-zinc-200/80 dark:bg-zinc-800/70 rounded-xl"
                />
              ))}
            </div>
            <div className="h-[460px] animate-pulse bg-zinc-200/80 dark:bg-zinc-800/70 rounded-xl" />
          </div>
        )}

        {/* Error State */}
        {!loading && fetchError && (
          <div
            role="alert"
            className="bg-rose-50 dark:bg-rose-900/20 border border-rose-200 dark:border-rose-800/40 text-rose-800 dark:text-rose-300 rounded-xl p-5 flex items-center justify-between gap-4"
          >
            <div className="flex items-center gap-3 text-sm">
              <AlertTriangle className="w-5 h-5 shrink-0" />
              <span>{fetchError}</span>
            </div>
            <button
              type="button"
              onClick={loadData}
              className="inline-flex items-center gap-1.5 bg-rose-600 hover:bg-rose-700 text-white rounded-lg px-3.5 py-2 text-xs font-medium transition-colors"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              Retry
            </button>
          </div>
        )}

        {/* Loaded Main Workspace */}
        {!loading && !fetchError && overview && selectedPatient && (
          <>
            <KpiRow overview={overview} patients={patients} />

            {/* Accessible Single-Row Underline Tabs (modern-web-guidance: tabs) */}
            <div className="border-b border-zinc-200 dark:border-zinc-800">
              <div
                role="tablist"
                aria-label="Clinical decision support views"
                className="mwg-tablist gap-1"
              >
                {TABS.map((t, idx) => {
                  const Icon = t.icon;
                  const selected = activeTab === t.id;
                  return (
                    <button
                      key={t.id}
                      ref={(el) => {
                        tabRefs.current[t.id] = el;
                      }}
                      id={`tab-${t.id}`}
                      type="button"
                      role="tab"
                      aria-selected={selected}
                      tabIndex={selected ? 0 : -1}
                      onClick={() => selectTab(t.id)}
                      onKeyDown={(e) => handleTabKeyDown(e, idx)}
                      className={`mwg-tab inline-flex items-center gap-2 px-4 py-3 text-xs sm:text-sm font-medium transition-colors whitespace-nowrap ${
                        selected
                          ? "text-[#2563eb] dark:text-[#60a5fa]"
                          : "text-zinc-500 hover:text-zinc-800 dark:hover:text-zinc-200"
                      }`}
                    >
                      <Icon className="w-4 h-4 shrink-0" aria-hidden="true" />
                      <span>{t.label}</span>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Tab Panels: styles placed on inner child wrappers per modern-web-guidance */}
            <div
              role="tabpanel"
              aria-labelledby="tab-triage"
              hidden={activeTab !== "triage"}
            >
              {activeTab === "triage" && (
                <PatientTriageView
                  patients={patients}
                  selectedPatient={selectedPatient}
                  onSelectPatient={setSelectedPatient}
                  drawerOpen={drawerOpen}
                  setDrawerOpen={setDrawerOpen}
                  onNavigateTab={selectTab}
                />
              )}
            </div>

            <div
              role="tabpanel"
              aria-labelledby="tab-xai"
              hidden={activeTab !== "xai"}
            >
              {activeTab === "xai" && (
                <PatientDeepXaiView
                  patient={selectedPatient}
                  patients={patients}
                  onSelectPatient={setSelectedPatient}
                  overview={overview}
                />
              )}
            </div>

            <div
              role="tabpanel"
              aria-labelledby="tab-simulator"
              hidden={activeTab !== "simulator"}
            >
              {activeTab === "simulator" && (
                <CounterfactualSimulatorView patient={selectedPatient} />
              )}
            </div>

            <div
              role="tabpanel"
              aria-labelledby="tab-benchmark"
              hidden={activeTab !== "benchmark"}
            >
              {activeTab === "benchmark" && (
                <BenchmarkAndAuditView overview={overview} patients={patients} />
              )}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
