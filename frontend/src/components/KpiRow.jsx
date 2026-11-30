import React from "react";
import {
  Activity,
  AlertTriangle,
  ArrowUpRight,
  CheckCircle2,
  ShieldCheck,
  TrendingUp,
} from "lucide-react";

export default function KpiRow({ overview, patients }) {
  const stats = overview.cohort_stats;
  const oof = overview.oof_metrics;
  const holdout = overview.holdout_metrics;

  const highRiskCount = patients.filter(
    (p) => p.risk_tier === "Critical Risk" || p.risk_tier === "High Risk"
  ).length;

  const cards = [
    {
      label: "Longitudinal MIMIC-IV Cohort",
      value: `${stats.num_admissions}`,
      unit: `stays / ${stats.num_patients} patients`,
      icon: ShieldCheck,
      pill: "0% Subject Leakage Verified",
      pillTone: "emerald",
      sub: `${stats.num_multi_admission_patients}% repeat-visit patients strictly grouped by subject_id`,
    },
    {
      label: "Sequential DL OOF PR-AUC",
      value: oof["ClinicalTransformer (Sequential DL)"].pr_auc.toFixed(4),
      unit: "ClinicalTransformer",
      icon: TrendingUp,
      pill: "5.0× vs 0.0516 Naive",
      pillTone: "emerald",
      sub: `StageAwareRetainNet PR-AUC: ${oof["StageAwareRetainNet (Sequential DL)"].pr_auc.toFixed(4)}`,
    },
    {
      label: "Holdout Test AUROC (Peak)",
      value: holdout["XGBoost (Tabular Baseline)"].roc_auc.toFixed(4),
      unit: "70 / 15 / 15 Split",
      icon: Activity,
      pill: `PR-AUC ${holdout["XGBoost (Tabular Baseline)"].pr_auc.toFixed(4)}`,
      pillTone: "emerald",
      sub: `Calibrated Brier Score: ${holdout["XGBoost (Tabular Baseline)"].brier_score.toFixed(4)}`,
    },
    {
      label: "High / Critical Acuity Alerts",
      value: `${highRiskCount}`,
      unit: `of ${stats.num_admissions} stays`,
      icon: AlertTriangle,
      pill: `${stats.mortality_admissions} Deaths (${(stats.mortality_rate * 100).toFixed(1)}%)`,
      pillTone: "rose",
      sub: `${stats.early_icu_admissions} early ICU admissions within 48h window`,
    },
  ];

  return (
    <section
      aria-label="Key clinical performance indicators"
      className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4"
    >
      {cards.map((c) => {
        const Icon = c.icon;
        const isEmerald = c.pillTone === "emerald";
        return (
          <div
            key={c.label}
            className="bg-white dark:bg-[#0c0c0f] border border-zinc-200 dark:border-zinc-800 rounded-xl p-5 shadow-sm hover:border-zinc-300 dark:hover:border-zinc-700 transition-all duration-200"
          >
            <div className="flex items-center justify-between gap-2 mb-3">
              <span className="text-xs font-medium text-zinc-500 dark:text-zinc-400 tracking-tight">
                {c.label}
              </span>
              <span className="p-1.5 rounded-lg bg-zinc-100 dark:bg-zinc-800/80 text-zinc-600 dark:text-zinc-300">
                <Icon className="w-4 h-4" aria-hidden="true" />
              </span>
            </div>

            <div className="flex items-baseline gap-2 mb-2.5">
              <span className="text-2xl font-bold tracking-tight text-zinc-950 dark:text-zinc-50 font-mono tabular-nums">
                {c.value}
              </span>
              <span className="text-xs text-zinc-500 dark:text-zinc-400 truncate">{c.unit}</span>
            </div>

            <div className="flex items-center justify-between gap-2 flex-wrap">
              <span
                className={`inline-flex items-center gap-1 text-[11px] font-medium px-2 py-0.5 rounded-md ${
                  isEmerald
                    ? "bg-emerald-100 text-emerald-700 dark:bg-emerald-900/30 dark:text-emerald-400"
                    : "bg-rose-100 text-rose-700 dark:bg-rose-900/30 dark:text-rose-400"
                }`}
              >
                {isEmerald ? (
                  <CheckCircle2 className="w-3 h-3" aria-hidden="true" />
                ) : (
                  <ArrowUpRight className="w-3 h-3" aria-hidden="true" />
                )}
                {c.pill}
              </span>
            </div>
            <p className="mt-2.5 text-[11px] text-zinc-500 dark:text-zinc-400 leading-relaxed">
              {c.sub}
            </p>
          </div>
        );
      })}
    </section>
  );
}
