import React, { useMemo, useState } from "react";
import ReactECharts from "echarts-for-react";
import { format, parseISO } from "date-fns";
import { useAppTheme } from "../context/ThemeAndChartContext";

function fmtDate(s) {
  if (!s) return "—";
  try {
    return format(parseISO(s.replace(" ", "T")), "MMM dd, yyyy HH:mm");
  } catch {
    return s;
  }
}

export default function PatientDeepXaiView({
  patient,
  patients,
  onSelectPatient,
  overview,
}) {
  const { isDark } = useAppTheme();
  const [selectedLabIdx, setSelectedLabIdx] = useState(0);

  const stageLabels = overview.stage_labels;
  const labMeta = overview.lab_metadata;

  const axisTextColor = isDark ? "#a1a1aa" : "#71717a";
  const splitLineColor = isDark ? "rgba(255,255,255,0.06)" : "rgba(0,0,0,0.06)";
  const tooltipBase = {
    backgroundColor: "rgba(255, 255, 255, 0.96)",
    borderColor: "#e2e8f0",
    textStyle: { color: "#0f172a", fontFamily: "DM Sans, sans-serif", fontSize: 12 },
  };

  // 1. Integrated Gradients Diverging Bar Option
  const igOption = useMemo(() => {
    const drivers = [...patient.ig_drivers].slice(0, 10).reverse();
    return {
      tooltip: {
        ...tooltipBase,
        trigger: "axis",
        axisPointer: { type: "shadow" },
        formatter: (params) => {
          const item = drivers[params[0].dataIndex];
          const sign = item.attribution >= 0 ? "+" : "";
          return `<b>${item.feature}</b><br/>IG Attribution: <b>${sign}${item.attribution.toFixed(
            4
          )}</b><br/>Observed: ${item.observed}<br/>Domain: ${item.category} (${item.peak_window})`;
        },
      },
      grid: { left: 230, right: 48, top: 20, bottom: 38 },
      xAxis: {
        type: "value",
        name: "Integrated Gradients Attribution (+ Increases Mortality Risk | − Protective)",
        nameLocation: "middle",
        nameGap: 26,
        nameTextStyle: { color: axisTextColor, fontSize: 11 },
        axisLabel: { color: axisTextColor, fontFamily: "JetBrains Mono, monospace", fontSize: 11 },
        splitLine: { lineStyle: { color: splitLineColor } },
      },
      yAxis: {
        type: "category",
        data: drivers.map((d) => d.feature),
        axisLabel: { color: isDark ? "#e4e4e7" : "#18181b", fontSize: 11.5 },
        axisLine: { lineStyle: { color: splitLineColor } },
      },
      series: [
        {
          type: "bar",
          barWidth: 16,
          data: drivers.map((d) => ({
            value: d.attribution,
            itemStyle: {
              color: d.attribution >= 0 ? "#ef4444" : "#10b981",
              borderRadius: d.attribution >= 0 ? [0, 4, 4, 0] : [4, 0, 0, 4],
            },
          })),
        },
      ],
    };
  }, [patient, isDark]);

  // 2. Exact C++ TreeSHAP Log-Odds Bar Option
  const shapOption = useMemo(() => {
    const drivers = [...patient.shap_drivers].slice(0, 10).reverse();
    return {
      tooltip: {
        ...tooltipBase,
        trigger: "axis",
        axisPointer: { type: "shadow" },
        formatter: (params) => {
          const item = drivers[params[0].dataIndex];
          const sign = item.shap_log_odds >= 0 ? "+" : "";
          return `<b>${item.feature}</b><br/>TreeSHAP Log-Odds: <b>${sign}${item.shap_log_odds.toFixed(
            4
          )}</b><br/>Observed Feature Value: <code>${item.value}</code>`;
        },
      },
      grid: { left: 260, right: 48, top: 20, bottom: 38 },
      xAxis: {
        type: "value",
        name: "Exact TreeSHAP Log-Odds Contribution (XGBoost Baseline)",
        nameLocation: "middle",
        nameGap: 26,
        nameTextStyle: { color: axisTextColor, fontSize: 11 },
        axisLabel: { color: axisTextColor, fontFamily: "JetBrains Mono, monospace", fontSize: 11 },
        splitLine: { lineStyle: { color: splitLineColor } },
      },
      yAxis: {
        type: "category",
        data: drivers.map((d) =>
          d.feature.length > 38 ? d.feature.slice(0, 38) + "…" : d.feature
        ),
        axisLabel: { color: isDark ? "#e4e4e7" : "#18181b", fontSize: 11.5 },
        axisLine: { lineStyle: { color: splitLineColor } },
      },
      series: [
        {
          type: "bar",
          barWidth: 16,
          data: drivers.map((d) => ({
            value: d.shap_log_odds,
            itemStyle: {
              color: d.shap_log_odds >= 0 ? "#f59e0b" : "#3b82f6",
              borderRadius: d.shap_log_odds >= 0 ? [0, 4, 4, 0] : [4, 0, 0, 4],
            },
          })),
        },
      ],
    };
  }, [patient, isDark]);

  // 3. RETAIN Stage Attention (alpha_t) Bar + Line Option
  const stageAttnOption = useMemo(() => {
    const attn = patient.stage_attention;
    const maxIdx = attn.indexOf(Math.max(...attn));
    return {
      tooltip: {
        ...tooltipBase,
        trigger: "axis",
        formatter: (params) => {
          const idx = params[0].dataIndex;
          return `<b>Stage ${stageLabels[idx]}</b><br/>Temporal Attention α_t: <b>${(
            attn[idx] * 100
          ).toFixed(1)}%</b>`;
        },
      },
      grid: { left: 64, right: 32, top: 28, bottom: 38 },
      xAxis: {
        type: "category",
        data: stageLabels,
        name: "6-Hour Clinical Observation Window Post-Admission",
        nameLocation: "middle",
        nameGap: 26,
        nameTextStyle: { color: axisTextColor, fontSize: 11 },
        axisLabel: { color: axisTextColor, fontFamily: "JetBrains Mono, monospace", fontSize: 11 },
      },
      yAxis: {
        type: "value",
        name: "Attention Weight (α_t)",
        nameTextStyle: { color: axisTextColor, fontSize: 11 },
        axisLabel: {
          color: axisTextColor,
          fontFamily: "JetBrains Mono, monospace",
          formatter: (v) => `${(v * 100).toFixed(0)}%`,
        },
        splitLine: { lineStyle: { color: splitLineColor } },
      },
      series: [
        {
          type: "bar",
          barWidth: 34,
          data: attn.map((v, i) => ({
            value: v,
            itemStyle: {
              color: i === maxIdx ? "#ef4444" : "#3b82f6",
              borderRadius: [6, 6, 0, 0],
            },
          })),
        },
      ],
    };
  }, [patient, stageLabels, isDark]);

  // 4. Spatiotemporal Biomarker Integrated Gradients Heatmap (Top 12 active channels x 8 stages)
  const heatmapOption = useMemo(() => {
    const mat = patient.ig_lab_heatmap; // [26][8]
    const rowScores = mat.map((row, idx) => ({
      idx,
      score: row.reduce((acc, v) => acc + Math.abs(v), 0),
    }));
    rowScores.sort((a, b) => b.score - a.score);
    const topRows = rowScores.slice(0, 12).reverse();

    const yLabels = topRows.map((r) => `${labMeta[r.idx].name} (${labMeta[r.idx].unit})`);
    const points = [];
    let maxAbs = 0.001;
    topRows.forEach((r, yPos) => {
      mat[r.idx].forEach((val, xPos) => {
        maxAbs = Math.max(maxAbs, Math.abs(val));
        points.push([xPos, yPos, Number(val.toFixed(4)), r.idx]);
      });
    });

    return {
      tooltip: {
        ...tooltipBase,
        position: "top",
        formatter: (p) => {
          const [xPos, yPos, igVal, origLabIdx] = p.data;
          const rawVal = patient.raw_stage_labs[origLabIdx]?.[xPos];
          const meta = labMeta[origLabIdx];
          const obsText =
            rawVal !== null && rawVal !== undefined
              ? `${rawVal} ${meta.unit} (Ref ${meta.low}–${meta.high})`
              : "Unmeasured (Forward-filled)";
          return `<b>${meta.name}</b> @ <b>${stageLabels[xPos]}</b><br/>IG Score: <b>${
            igVal >= 0 ? "+" : ""
          }${igVal}</b><br/>Recorded: ${obsText}`;
        },
      },
      grid: { left: 225, right: 75, top: 20, bottom: 42 },
      xAxis: {
        type: "category",
        data: stageLabels,
        axisLabel: { color: axisTextColor, fontFamily: "JetBrains Mono, monospace", fontSize: 11 },
      },
      yAxis: {
        type: "category",
        data: yLabels,
        axisLabel: { color: isDark ? "#e4e4e7" : "#18181b", fontSize: 11 },
      },
      visualMap: {
        min: -maxAbs,
        max: maxAbs,
        calculable: true,
        orient: "vertical",
        right: 8,
        top: "center",
        inRange: {
          color: ["#10b981", "#f4f4f5", "#ef4444"],
        },
        textStyle: { color: axisTextColor, fontSize: 10 },
      },
      series: [
        {
          type: "heatmap",
          data: points,
          itemStyle: { borderWidth: 1, borderColor: isDark ? "#0c0c0f" : "#ffffff" },
        },
      ],
    };
  }, [patient, labMeta, stageLabels, isDark]);

  // 5. Longitudinal Lab / Vital Trajectory with Reference Band
  const trajectoryOption = useMemo(() => {
    const meta = labMeta[selectedLabIdx];
    const seriesVals = patient.raw_stage_labs[selectedLabIdx] || [];
    return {
      tooltip: {
        ...tooltipBase,
        trigger: "axis",
      },
      grid: { left: 64, right: 36, top: 28, bottom: 38 },
      xAxis: {
        type: "category",
        data: stageLabels,
        axisLabel: { color: axisTextColor, fontFamily: "JetBrains Mono, monospace", fontSize: 11 },
      },
      yAxis: {
        type: "value",
        name: `${meta.name} (${meta.unit})`,
        scale: true,
        nameTextStyle: { color: axisTextColor, fontSize: 11 },
        axisLabel: { color: axisTextColor, fontFamily: "JetBrains Mono, monospace" },
        splitLine: { lineStyle: { color: splitLineColor } },
      },
      series: [
        {
          name: meta.name,
          type: "line",
          connectNulls: true,
          symbolSize: 9,
          lineStyle: { width: 3, color: "#3b82f6" },
          itemStyle: { color: "#ef4444" },
          data: seriesVals,
          markArea: {
            silent: true,
            itemStyle: { color: "rgba(16, 185, 129, 0.12)" },
            data: [[{ yAxis: meta.low }, { yAxis: meta.high }]],
          },
        },
      ],
    };
  }, [patient, selectedLabIdx, labMeta, stageLabels, isDark]);

  return (
    <div className="grid grid-cols-1 gap-5">
      {/* Patient Selector Header Card */}
      <div className="bg-white dark:bg-[#0c0c0f] border border-zinc-200 dark:border-zinc-800 rounded-xl p-5 shadow-sm flex flex-wrap items-center justify-between gap-4">
        <div className="space-y-1">
          <div className="flex items-center gap-2.5 flex-wrap">
            <h2 className="text-lg font-bold text-zinc-950 dark:text-zinc-50 tracking-tight">
              Patient #{patient.subject_id} • Stay {patient.hadm_id}
            </h2>
            <span
              className={`px-2.5 py-0.5 rounded-md text-xs font-semibold ${
                patient.mortality === 1
                  ? "bg-rose-100 text-rose-700 dark:bg-rose-900/30 dark:text-rose-400"
                  : "bg-emerald-100 text-emerald-700 dark:bg-emerald-900/30 dark:text-emerald-400"
              }`}
            >
              {patient.mortality === 1 ? "Deceased In-Hospital" : "Survived to Discharge"}
            </span>
            <span className="font-mono text-xs px-2 py-0.5 rounded bg-zinc-100 dark:bg-zinc-800 text-zinc-600 dark:text-zinc-300">
              RETAIN Risk: {(patient.prob_retain * 100).toFixed(1)}% • XGBoost:{" "}
              {(patient.prob_xgboost * 100).toFixed(1)}%
            </span>
          </div>
          <p className="text-xs text-zinc-500 dark:text-zinc-400">
            Admitted {fmtDate(patient.admittime)} • {Math.round(patient.age)} yrs ({patient.gender}) •{" "}
            {patient.icu_careunit} • Observed Window: 0–{patient.cutoff_hours}h (Total LOS:{" "}
            {patient.los_hours}h)
          </p>
        </div>

        <div className="min-w-[280px]">
          <label
            htmlFor="xai-patient-select"
            className="block text-xs font-medium text-zinc-500 mb-1"
          >
            Switch Patient Admission
          </label>
          <select
            id="xai-patient-select"
            value={patient.hadm_id}
            onChange={(e) => {
              const found = patients.find((x) => x.hadm_id === Number(e.target.value));
              if (found) onSelectPatient(found);
            }}
            className="w-full bg-white dark:bg-[#09090b] border border-zinc-200 dark:border-zinc-800 rounded-[8px] px-3 py-2 text-xs font-mono shadow-sm focus:outline-none focus:ring-2 focus:ring-blue-500/40 text-zinc-950 dark:text-zinc-100"
          >
            {patients.slice(0, 80).map((p) => (
              <option key={p.hadm_id} value={p.hadm_id}>
                {p.mortality === 1 ? "[Deceased] " : "[Survived] "}
                Risk {(p.prob_retain * 100).toFixed(1)}% — Subj #{p.subject_id} / Adm {p.hadm_id}
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Strict 1 Chart Per Row Analytical Layout per react_framework.md */}
      <div className="bg-white dark:bg-[#0c0c0f] rounded-xl border border-zinc-200 dark:border-zinc-800 p-5 shadow-sm">
        <div className="mb-2">
          <h3 className="text-sm font-semibold text-zinc-950 dark:text-zinc-50">
            1. Sequential Deep Learning Feature Attributions (Exact Integrated Gradients)
          </h3>
          <p className="text-xs text-zinc-500 dark:text-zinc-400">
            Riemann path integral (StageAwareRetainNet) relative to healthy physiological reference midpoints. Red bars elevate predicted mortality; emerald bars act protectively.
          </p>
        </div>
        <ReactECharts option={igOption} style={{ height: 360, width: "100%" }} />
      </div>

      <div className="bg-white dark:bg-[#0c0c0f] rounded-xl border border-zinc-200 dark:border-zinc-800 p-5 shadow-sm">
        <div className="mb-2">
          <h3 className="text-sm font-semibold text-zinc-950 dark:text-zinc-50">
            2. Spatiotemporal Biomarker × 6-Hour Stage Attribution Matrix
          </h3>
          <p className="text-xs text-zinc-500 dark:text-zinc-400">
            Pinpoints both which organ-system biomarker and which exact 6-hour clinical stage drove the neural risk trajectory. Hover any cell for recorded physiological values.
          </p>
        </div>
        <ReactECharts option={heatmapOption} style={{ height: 390, width: "100%" }} />
      </div>

      <div className="bg-white dark:bg-[#0c0c0f] rounded-xl border border-zinc-200 dark:border-zinc-800 p-5 shadow-sm">
        <div className="mb-2">
          <h3 className="text-sm font-semibold text-zinc-950 dark:text-zinc-50">
            3. RETAIN Reverse-Time Temporal Stage Attention (α_t)
          </h3>
          <p className="text-xs text-zinc-500 dark:text-zinc-400">
            Attention distribution across the 8 sequential 6-hour windows post-admission, highlighting the peak window of acute physiological instability in crimson.
          </p>
        </div>
        <ReactECharts option={stageAttnOption} style={{ height: 300, width: "100%" }} />
      </div>

      <div className="bg-white dark:bg-[#0c0c0f] rounded-xl border border-zinc-200 dark:border-zinc-800 p-5 shadow-sm">
        <div className="mb-2">
          <h3 className="text-sm font-semibold text-zinc-950 dark:text-zinc-50">
            4. Tabular Baseline Comparison (Exact C++ TreeSHAP Log-Odds)
          </h3>
          <p className="text-xs text-zinc-500 dark:text-zinc-400">
            Shapley log-odds contributions from the regularized XGBoost baseline trained on summary statistics over the identical leakage-free split.
          </p>
        </div>
        <ReactECharts option={shapOption} style={{ height: 350, width: "100%" }} />
      </div>

      <div className="bg-white dark:bg-[#0c0c0f] rounded-xl border border-zinc-200 dark:border-zinc-800 p-5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
          <div>
            <h3 className="text-sm font-semibold text-zinc-950 dark:text-zinc-50">
              5. Longitudinal Biomarker &amp; Bedside Vital Trajectory (0–48h)
            </h3>
            <p className="text-xs text-zinc-500 dark:text-zinc-400">
              Green shaded band denotes healthy reference interval ({labMeta[selectedLabIdx].low}–
              {labMeta[selectedLabIdx].high} {labMeta[selectedLabIdx].unit}).
            </p>
          </div>
          <select
            aria-label="Select biomarker trajectory"
            value={selectedLabIdx}
            onChange={(e) => setSelectedLabIdx(Number(e.target.value))}
            className="bg-white dark:bg-[#09090b] border border-zinc-200 dark:border-zinc-800 rounded-[8px] px-3 py-1.5 text-xs font-medium text-zinc-900 dark:text-zinc-100"
          >
            {labMeta.map((m, idx) => (
              <option key={m.itemid} value={idx}>
                {m.name} ({m.unit}) — {m.domain}
              </option>
            ))}
          </select>
        </div>
        <ReactECharts option={trajectoryOption} style={{ height: 310, width: "100%" }} />
      </div>
    </div>
  );
}
