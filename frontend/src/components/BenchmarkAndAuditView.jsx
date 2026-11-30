import React, { useMemo, useState } from "react";
import ReactECharts from "echarts-for-react";
import {
  DndContext,
  PointerSensor,
  closestCenter,
  useSensor,
  useSensors,
} from "@dnd-kit/core";
import {
  SortableContext,
  arrayMove,
  horizontalListSortingStrategy,
  useSortable,
} from "@dnd-kit/sortable";
import { CSS } from "@dnd-kit/utilities";
import { GripVertical, ShieldCheck } from "lucide-react";
import { useAppTheme } from "../context/ThemeAndChartContext";

const MODEL_ORDER = [
  "ClinicalTransformer (Sequential DL)",
  "StageAwareRetainNet (Sequential DL)",
  "Logistic Regression (Linear Baseline)",
  "XGBoost (Tabular Baseline)",
  "Naive Prevalence Baseline",
];

function SortableColorChip({ id, color, label }) {
  const { attributes, listeners, setNodeRef, transform, transition } = useSortable({ id });
  const style = {
    transform: CSS.Transform.toString(transform),
    transition,
  };
  return (
    <div
      ref={setNodeRef}
      style={style}
      {...attributes}
      {...listeners}
      className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg border border-zinc-200 dark:border-zinc-800 bg-zinc-50 dark:bg-zinc-900 text-xs text-zinc-700 dark:text-zinc-200 cursor-grab active:cursor-grabbing select-none"
    >
      <GripVertical className="w-3 h-3 text-zinc-400" />
      <span className="w-2.5 h-2.5 rounded-full shrink-0" style={{ backgroundColor: color }} />
      <span className="truncate max-w-[155px]">{label.replace(" (Sequential DL)", "")}</span>
    </div>
  );
}

export default function BenchmarkAndAuditView({ overview, patients }) {
  const { isDark, chartPalette, setChartPalette } = useAppTheme();
  const [evalMode, setEvalMode] = useState("oof");
  const [threshold, setThreshold] = useState(0.22);

  const sensors = useSensors(useSensor(PointerSensor));

  const activeMetrics = evalMode === "oof" ? overview.oof_metrics : overview.holdout_metrics;
  const axisTextColor = isDark ? "#a1a1aa" : "#71717a";
  const splitLineColor = isDark ? "rgba(255,255,255,0.06)" : "rgba(0,0,0,0.06)";
  const tooltipBase = {
    backgroundColor: "rgba(255, 255, 255, 0.96)",
    borderColor: "#e2e8f0",
    textStyle: { color: "#0f172a", fontSize: 12 },
  };

  const handleDragEnd = (event) => {
    const { active, over } = event;
    if (!over || active.id === over.id) return;
    const oldIndex = MODEL_ORDER.indexOf(active.id);
    const newIndex = MODEL_ORDER.indexOf(over.id);
    if (oldIndex !== -1 && newIndex !== -1) {
      const nextColors = [...chartPalette];
      const sub = arrayMove(nextColors.slice(0, MODEL_ORDER.length), oldIndex, newIndex);
      setChartPalette([...sub, ...nextColors.slice(MODEL_ORDER.length)]);
    }
  };

  // 1. Precision-Recall EChart
  const prOption = useMemo(() => {
    return {
      tooltip: { ...tooltipBase, trigger: "axis" },
      legend: {
        bottom: 0,
        textStyle: { color: axisTextColor, fontSize: 11 },
      },
      grid: { left: 60, right: 32, top: 22, bottom: 56 },
      xAxis: {
        type: "value",
        min: 0,
        max: 1,
        name: "Recall (Sensitivity)",
        nameLocation: "middle",
        nameGap: 26,
        nameTextStyle: { color: axisTextColor, fontSize: 11 },
        axisLabel: { color: axisTextColor, fontFamily: "JetBrains Mono, monospace" },
        splitLine: { lineStyle: { color: splitLineColor } },
      },
      yAxis: {
        type: "value",
        min: 0,
        max: 1,
        name: "Precision (PPV)",
        nameTextStyle: { color: axisTextColor, fontSize: 11 },
        axisLabel: { color: axisTextColor, fontFamily: "JetBrains Mono, monospace" },
        splitLine: { lineStyle: { color: splitLineColor } },
      },
      series: MODEL_ORDER.map((mName, idx) => {
        const c = overview.curves[mName];
        const pts = c.pr_recall.map((r, i) => [r, c.pr_precision[i]]);
        const prVal = overview.oof_metrics[mName].pr_auc.toFixed(3);
        return {
          name: `${mName.split(" (")[0]} (PR-AUC ${prVal})`,
          type: "line",
          showSymbol: false,
          lineStyle: {
            width: idx < 2 ? 3 : 2,
            type: mName.includes("Naive") ? "dashed" : "solid",
            color: chartPalette[idx],
          },
          itemStyle: { color: chartPalette[idx] },
          data: pts,
        };
      }),
    };
  }, [overview, chartPalette, isDark]);

  // 2. ROC EChart
  const rocOption = useMemo(() => {
    return {
      tooltip: { ...tooltipBase, trigger: "axis" },
      legend: {
        bottom: 0,
        textStyle: { color: axisTextColor, fontSize: 11 },
      },
      grid: { left: 60, right: 32, top: 22, bottom: 56 },
      xAxis: {
        type: "value",
        min: 0,
        max: 1,
        name: "False Positive Rate (1 − Specificity)",
        nameLocation: "middle",
        nameGap: 26,
        nameTextStyle: { color: axisTextColor, fontSize: 11 },
        axisLabel: { color: axisTextColor, fontFamily: "JetBrains Mono, monospace" },
        splitLine: { lineStyle: { color: splitLineColor } },
      },
      yAxis: {
        type: "value",
        min: 0,
        max: 1,
        name: "True Positive Rate (Sensitivity)",
        nameTextStyle: { color: axisTextColor, fontSize: 11 },
        axisLabel: { color: axisTextColor, fontFamily: "JetBrains Mono, monospace" },
        splitLine: { lineStyle: { color: splitLineColor } },
      },
      series: MODEL_ORDER.map((mName, idx) => {
        const c = overview.curves[mName];
        const pts = c.roc_fpr.map((fpr, i) => [fpr, c.roc_tpr[i]]);
        const aucVal = overview.oof_metrics[mName].roc_auc.toFixed(3);
        return {
          name: `${mName.split(" (")[0]} (AUROC ${aucVal})`,
          type: "line",
          showSymbol: false,
          lineStyle: {
            width: idx < 2 ? 3 : 2,
            type: mName.includes("Naive") ? "dashed" : "solid",
            color: chartPalette[idx],
          },
          itemStyle: { color: chartPalette[idx] },
          data: pts,
        };
      }),
    };
  }, [overview, chartPalette, isDark]);

  // 3. Global TreeSHAP Summary EChart
  const globalShapOption = useMemo(() => {
    const items = [...overview.global_shap_summary].slice(0, 12).reverse();
    return {
      tooltip: { ...tooltipBase, trigger: "axis", axisPointer: { type: "shadow" } },
      grid: { left: 270, right: 40, top: 18, bottom: 36 },
      xAxis: {
        type: "value",
        name: "Mean |TreeSHAP| Log-Odds Impact Across All 275 Admissions",
        nameLocation: "middle",
        nameGap: 24,
        nameTextStyle: { color: axisTextColor, fontSize: 11 },
        axisLabel: { color: axisTextColor, fontFamily: "JetBrains Mono, monospace" },
        splitLine: { lineStyle: { color: splitLineColor } },
      },
      yAxis: {
        type: "category",
        data: items.map((d) => d.feature),
        axisLabel: { color: isDark ? "#e4e4e7" : "#18181b", fontSize: 11 },
      },
      series: [
        {
          type: "bar",
          barWidth: 16,
          data: items.map((d) => d.mean_abs_shap),
          itemStyle: { color: chartPalette[0], borderRadius: [0, 4, 4, 0] },
        },
      ],
    };
  }, [overview, chartPalette, isDark]);

  // Operating threshold stats
  const threshStats = useMemo(() => {
    let tp = 0, fp = 0, tn = 0, fn = 0;
    for (const p of patients) {
      const pred = p.prob_retain >= threshold ? 1 : 0;
      if (pred === 1 && p.mortality === 1) tp++;
      else if (pred === 1 && p.mortality === 0) fp++;
      else if (pred === 0 && p.mortality === 0) tn++;
      else fn++;
    }
    return {
      tp, fp, tn, fn,
      sens: tp / Math.max(1, tp + fn),
      spec: tn / Math.max(1, tn + fp),
      ppv: tp / Math.max(1, tp + fp),
      burden: (tp + fp) / patients.length,
    };
  }, [patients, threshold]);

  return (
    <div className="space-y-5">
      {/* Segmented Evaluation Protocol Switcher + Sortable Series Palette */}
      <div className="bg-white dark:bg-[#0c0c0f] border border-zinc-200 dark:border-zinc-800 rounded-xl p-5 shadow-sm space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-base font-bold text-zinc-950 dark:text-zinc-50 tracking-tight">
              Sequential Deep Learning vs. Tabular Baselines Benchmark
            </h2>
            <p className="text-xs text-zinc-500 dark:text-zinc-400">
              1,000-iteration non-parametric bootstrap 95% confidence intervals under strict patient-level (subject_id) grouping.
            </p>
          </div>

          {/* Segmented Control per react_framework.md */}
          <div className="inline-flex bg-zinc-100 dark:bg-[#09090b] p-1 rounded-[8px] border border-zinc-200/70 dark:border-zinc-800">
            <button
              type="button"
              onClick={() => setEvalMode("oof")}
              className={`px-3 py-1.5 rounded-[6px] text-xs font-medium transition-all ${
                evalMode === "oof"
                  ? "bg-white dark:bg-zinc-800 text-[#2563eb] dark:text-[#60a5fa] shadow-sm"
                  : "text-zinc-500 hover:text-zinc-800 dark:hover:text-zinc-200"
              }`}
            >
              5-Fold Patient OOF (N=275)
            </button>
            <button
              type="button"
              onClick={() => setEvalMode("holdout")}
              className={`px-3 py-1.5 rounded-[6px] text-xs font-medium transition-all ${
                evalMode === "holdout"
                  ? "bg-white dark:bg-zinc-800 text-[#2563eb] dark:text-[#60a5fa] shadow-sm"
                  : "text-zinc-500 hover:text-zinc-800 dark:hover:text-zinc-200"
              }`}
            >
              70 / 15 / 15 Holdout Test (N=68)
            </button>
          </div>
        </div>

        {/* Benchmark Comparison Table */}
        <div className="overflow-x-auto border border-zinc-200 dark:border-zinc-800 rounded-lg">
          <table className="w-full text-left border-collapse text-xs">
            <thead className="bg-zinc-100 dark:bg-zinc-900 text-zinc-500 dark:text-zinc-400 uppercase tracking-wider text-[11px]">
              <tr>
                <th className="px-4 py-2.5 font-semibold">Model Architecture</th>
                <th className="px-4 py-2.5 font-semibold">PR-AUC (95% CI) ↑</th>
                <th className="px-4 py-2.5 font-semibold">AUROC (95% CI) ↑</th>
                <th className="px-4 py-2.5 font-semibold">Brier ↓</th>
                <th className="px-4 py-2.5 font-semibold">Opt-F1</th>
                <th className="px-4 py-2.5 font-semibold">Spec / Sens</th>
                <th className="px-4 py-2.5 font-semibold">Complexity</th>
              </tr>
            </thead>
            <tbody>
              {MODEL_ORDER.map((mName, idx) => {
                const m = activeMetrics[mName];
                const op = overview.operational_profile[mName];
                return (
                  <tr
                    key={mName}
                    className="border-t border-zinc-100 dark:border-zinc-800 text-zinc-900 dark:text-zinc-200 hover:bg-zinc-50 dark:hover:bg-zinc-800/50 transition-colors"
                  >
                    <td className="px-4 py-3 font-medium flex items-center gap-2">
                      <span
                        className="w-2.5 h-2.5 rounded-full shrink-0"
                        style={{ backgroundColor: chartPalette[idx] }}
                      />
                      <span>{mName}</span>
                    </td>
                    <td className="px-4 py-3 font-mono font-semibold text-blue-600 dark:text-blue-400">
                      {m.pr_auc.toFixed(4)}{" "}
                      <span className="text-zinc-400 font-normal">
                        [{m.pr_auc_ci95[0].toFixed(2)}, {m.pr_auc_ci95[1].toFixed(2)}]
                      </span>
                    </td>
                    <td className="px-4 py-3 font-mono">
                      {m.roc_auc.toFixed(4)}{" "}
                      <span className="text-zinc-400">
                        [{m.roc_auc_ci95[0].toFixed(2)}, {m.roc_auc_ci95[1].toFixed(2)}]
                      </span>
                    </td>
                    <td className="px-4 py-3 font-mono">{m.brier_score.toFixed(4)}</td>
                    <td className="px-4 py-3 font-mono">{m.optimal_f1.toFixed(4)}</td>
                    <td className="px-4 py-3 font-mono">
                      {(m.specificity * 100).toFixed(1)}% / {(m.sensitivity * 100).toFixed(1)}%
                    </td>
                    <td className="px-4 py-3 font-mono text-zinc-500">
                      {op ? `${op.params} (${op.train_sec}s)` : "Baseline"}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        {/* Drag-and-Drop Reorderable Chart Color Swatches (@dnd-kit/sortable) */}
        <div className="pt-1 flex flex-wrap items-center gap-2">
          <span className="text-[11px] font-medium text-zinc-400 mr-1">
            Drag to reorder series palette:
          </span>
          <DndContext sensors={sensors} collisionDetection={closestCenter} onDragEnd={handleDragEnd}>
            <SortableContext items={MODEL_ORDER} strategy={horizontalListSortingStrategy}>
              {MODEL_ORDER.map((mName, idx) => (
                <SortableColorChip key={mName} id={mName} label={mName} color={chartPalette[idx]} />
              ))}
            </SortableContext>
          </DndContext>
        </div>
      </div>

      {/* 1 Chart Per Row Analytical ECharts */}
      <div className="bg-white dark:bg-[#0c0c0f] rounded-xl border border-zinc-200 dark:border-zinc-800 p-5 shadow-sm">
        <h3 className="text-sm font-semibold text-zinc-950 dark:text-zinc-50 mb-1">
          Precision–Recall Curve (Primary Imbalanced Clinical Metric)
        </h3>
        <p className="text-xs text-zinc-500 dark:text-zinc-400 mb-2">
          Evaluates Positive Predictive Value vs. Sensitivity at 5.45% mortality prevalence, directly quantifying ICU false-alarm fatigue.
        </p>
        <ReactECharts option={prOption} style={{ height: 370, width: "100%" }} />
      </div>

      <div className="bg-white dark:bg-[#0c0c0f] rounded-xl border border-zinc-200 dark:border-zinc-800 p-5 shadow-sm">
        <h3 className="text-sm font-semibold text-zinc-950 dark:text-zinc-50 mb-1">
          Receiver Operating Characteristic (AUROC)
        </h3>
        <p className="text-xs text-zinc-500 dark:text-zinc-400 mb-2">
          Pairwise rank discrimination across all 5 sequential and tabular model families.
        </p>
        <ReactECharts option={rocOption} style={{ height: 370, width: "100%" }} />
      </div>

      <div className="bg-white dark:bg-[#0c0c0f] rounded-xl border border-zinc-200 dark:border-zinc-800 p-5 shadow-sm">
        <h3 className="text-sm font-semibold text-zinc-950 dark:text-zinc-50 mb-1">
          Global Cohort Biomarker &amp; Comorbidity Importance (Mean |TreeSHAP|)
        </h3>
        <p className="text-xs text-zinc-500 dark:text-zinc-400 mb-2">
          Coagulation (PTT, Platelets), Heart Rate trend, Renal function (BUN, Creatinine), Potassium, and Anion Gap dominate cohort-wide risk.
        </p>
        <ReactECharts option={globalShapOption} style={{ height: 370, width: "100%" }} />
      </div>

      {/* Threshold Analyzer + Anti-Leakage & Subgroup Fairness */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="bg-white dark:bg-[#0c0c0f] rounded-xl border border-zinc-200 dark:border-zinc-800 p-5 shadow-sm space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-zinc-950 dark:text-zinc-50">
              Clinical Decision Threshold &amp; Alert-Burden Simulator
            </h3>
            <span className="font-mono text-xs font-semibold text-blue-500">
              Threshold: {(threshold * 100).toFixed(0)}%
            </span>
          </div>
          <input
            type="range"
            aria-label="Clinical alert probability threshold"
            min={0.05}
            max={0.75}
            step={0.01}
            value={threshold}
            onChange={(e) => setThreshold(Number(e.target.value))}
            className="w-full cursor-pointer"
          />
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-center">
            <div className="p-2.5 rounded-lg bg-zinc-50 dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800">
              <div className="text-[11px] text-zinc-500">Sensitivity</div>
              <div className="font-mono font-bold text-sm mt-0.5">
                {(threshStats.sens * 100).toFixed(1)}%
              </div>
            </div>
            <div className="p-2.5 rounded-lg bg-zinc-50 dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800">
              <div className="text-[11px] text-zinc-500">Specificity</div>
              <div className="font-mono font-bold text-sm mt-0.5">
                {(threshStats.spec * 100).toFixed(1)}%
              </div>
            </div>
            <div className="p-2.5 rounded-lg bg-zinc-50 dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800">
              <div className="text-[11px] text-zinc-500">Precision (PPV)</div>
              <div className="font-mono font-bold text-sm mt-0.5">
                {(threshStats.ppv * 100).toFixed(1)}%
              </div>
            </div>
            <div className="p-2.5 rounded-lg bg-zinc-50 dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800">
              <div className="text-[11px] text-zinc-500">ICU Alert Rate</div>
              <div className="font-mono font-bold text-sm mt-0.5">
                {(threshStats.burden * 100).toFixed(1)}%
              </div>
            </div>
          </div>
          <div className="text-xs font-mono text-zinc-500 dark:text-zinc-400">
            Confusion Matrix: TP={threshStats.tp} • FP={threshStats.fp} • TN={threshStats.tn} • FN={threshStats.fn}
          </div>
        </div>

        <div className="bg-white dark:bg-[#0c0c0f] rounded-xl border border-zinc-200 dark:border-zinc-800 p-5 shadow-sm space-y-3">
          <div className="flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-emerald-500" />
            <h3 className="text-sm font-semibold text-zinc-950 dark:text-zinc-50">
              Demographic &amp; Clinical Acuity Fairness Slices
            </h3>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="text-[11px] uppercase text-zinc-500 border-b border-zinc-200 dark:border-zinc-800">
                <tr>
                  <th className="py-2">Subpopulation</th>
                  <th className="py-2">Stays</th>
                  <th className="py-2">Prevalence</th>
                  <th className="py-2">PR-AUC</th>
                  <th className="py-2">AUROC</th>
                </tr>
              </thead>
              <tbody>
                {overview.subgroup_slices.map((s) => (
                  <tr key={s.subpopulation} className="border-b border-zinc-100 dark:border-zinc-800/70">
                    <td className="py-2 font-medium text-zinc-800 dark:text-zinc-200">{s.subpopulation}</td>
                    <td className="py-2 font-mono">{s.n_admissions}</td>
                    <td className="py-2 font-mono">{(s.prevalence * 100).toFixed(1)}%</td>
                    <td className="py-2 font-mono font-semibold text-blue-600 dark:text-blue-400">
                      {s.pr_auc?.toFixed(4) ?? "—"}
                    </td>
                    <td className="py-2 font-mono">{s.roc_auc?.toFixed(4) ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
