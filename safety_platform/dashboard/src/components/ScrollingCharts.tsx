import { useEffect, useRef, useState } from "react";
import { TELEMETRY_WINDOW_S } from "../types/telemetry";
import type {
  TelemetryRingBuffer,
  TelemetrySample,
} from "../services/telemetryClient";

interface SeriesSpec {
  readonly key: keyof Omit<TelemetrySample, "t_s">;
  readonly label: string;
  readonly unit: string;
  readonly color: string;
  readonly axis?: "left" | "right";
}

interface ChartGroupSpec {
  readonly id: "safety" | "tracking" | "adaptation" | "actuation";
  readonly tabLabel: string;
  readonly title: string;
  readonly zeroLine?: boolean;
  readonly dualAxis?: boolean;
  readonly series: readonly SeriesSpec[];
}

const CHART_GROUPS: readonly ChartGroupSpec[] = [
  {
    id: "safety",
    tabLabel: "Safety",
    title: "Safety & Barriers",
    zeroLine: true,
    series: [
      { key: "min_h", label: "min h", unit: "", color: "#10b981" },
      { key: "max_torque_slack", label: "slack", unit: "", color: "#f59e0b" },
      {
        key: "max_robust_margin",
        label: "margin",
        unit: "",
        color: "#38bdf8",
      },
    ],
  },
  {
    id: "tracking",
    tabLabel: "Tracking",
    title: "Tracking & Impedance",
    series: [
      { key: "ee_pos_err_mm", label: "pos", unit: "mm", color: "#38bdf8" },
      { key: "ee_ori_err_deg", label: "ori", unit: "deg", color: "#a78bfa" },
      { key: "max_abs_r", label: "max |r|", unit: "", color: "#2dd4bf" },
    ],
  },
  {
    id: "adaptation",
    tabLabel: "Adaptation",
    title: "NN Adaptation & Disturbance",
    series: [
      { key: "nn_weight_norm", label: "‖W‖_F", unit: "", color: "#a78bfa" },
      { key: "max_w_hat", label: "max ŵ", unit: "", color: "#facc15" },
      { key: "max_abs_do", label: "max |d̂_o|", unit: "", color: "#fb7185" },
      { key: "max_abs_ah", label: "max |a_h|", unit: "", color: "#38bdf8" },
    ],
  },
  {
    id: "actuation",
    tabLabel: "Actuation",
    title: "Actuation & Timing",
    dualAxis: true,
    series: [
      {
        key: "max_abs_tau",
        label: "max |τ|",
        unit: "Nm",
        color: "#f59e0b",
        axis: "left",
      },
      {
        key: "max_ddq_diff",
        label: "Δq̈",
        unit: "",
        color: "#fb7185",
        axis: "left",
      },
      {
        key: "tcp_force_n",
        label: "F_TCP",
        unit: "N",
        color: "#2dd4bf",
        axis: "left",
      },
      {
        key: "qp_time_us",
        label: "QP",
        unit: "µs",
        color: "#38bdf8",
        axis: "right",
      },
      {
        key: "ctrl_time_us",
        label: "Ctrl",
        unit: "µs",
        color: "#a78bfa",
        axis: "right",
      },
    ],
  },
];

type TabId = "all" | ChartGroupSpec["id"];

function computeRange(
  items: readonly TelemetrySample[],
  tMin: number,
  series: readonly SeriesSpec[],
  includeZero: boolean,
): { min: number; max: number; exp: number } {
  let lo = Number.POSITIVE_INFINITY;
  let hi = Number.NEGATIVE_INFINITY;

  for (let i = 0; i < items.length; i += 1) {
    const s = items[i];
    if (!s || s.t_s < tMin) continue;
    for (const ser of series) {
      const v = s[ser.key];
      if (Number.isFinite(v)) {
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
    }
  }

  if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
    return { min: 0, max: 1, exp: 0 };
  }

  if (includeZero) {
    if (lo > 0) lo = 0;
    if (hi < 0) hi = 0;
  }

  const span = hi - lo;
  const pad = span > 1e-9 ? span * 0.1 : Math.max(0.05, Math.abs(hi) * 0.1);
  const min = lo - pad;
  const max = hi + pad;
  const maxAbs = Math.max(Math.abs(min), Math.abs(max));
  const exp =
    maxAbs > 0 && (maxAbs < 1e-2 || maxAbs >= 1e3)
      ? Math.floor(Math.log10(maxAbs))
      : 0;

  return { min, max, exp };
}

function formatTick(val: number, exp: number): string {
  const scaled = exp !== 0 ? val / Math.pow(10, exp) : val;
  if (Math.abs(scaled) < 0.005) return "0";
  if (Math.abs(scaled) >= 100) return scaled.toFixed(0);
  if (Math.abs(scaled) >= 10) return scaled.toFixed(1);
  return scaled.toFixed(2);
}

interface CanvasChartProps {
  readonly title: string;
  readonly series: readonly SeriesSpec[];
  readonly history: TelemetryRingBuffer;
  readonly zeroLine?: boolean;
  readonly dualAxis?: boolean;
}

function CanvasChart({
  title,
  series,
  history,
  zeroLine = false,
  dualAxis = false,
}: CanvasChartProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [hiddenKeys, setHiddenKeys] = useState<ReadonlySet<string>>(
    () => new Set(),
  );
  const hiddenRef = useRef(hiddenKeys);
  hiddenRef.current = hiddenKeys;

  const toggleSeries = (key: string) => {
    setHiddenKeys((prev) => {
      const next = new Set(prev);
      if (next.has(key)) {
        next.delete(key);
      } else {
        next.add(key);
      }
      return next;
    });
  };

  useEffect(() => {
    let rafId = 0;
    let lastVersion = -1;
    let lastW = 0;
    let lastH = 0;
    let lastHiddenSet: ReadonlySet<string> | null = null;

    const render = () => {
      rafId = window.requestAnimationFrame(render);
      const canvas = canvasRef.current;
      if (!canvas) return;

      const rect = canvas.getBoundingClientRect();
      const width = Math.floor(rect.width);
      const height = Math.floor(rect.height);
      if (width <= 2 || height <= 2) return;

      const version = history.getVersion();
      const hidden = hiddenRef.current;
      if (
        version === lastVersion &&
        width === lastW &&
        height === lastH &&
        hidden === lastHiddenSet
      ) {
        return;
      }

      lastVersion = version;
      lastW = width;
      lastH = height;
      lastHiddenSet = hidden;

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
        canvas.width = Math.round(width * dpr);
        canvas.height = Math.round(height * dpr);
      }

      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      ctx.save();
      ctx.scale(dpr, dpr);

      // Clear background
      ctx.fillStyle = "#0a0f18";
      ctx.fillRect(0, 0, width, height);

      const visibleSeries = series.filter((s) => !hidden.has(s.key));
      const leftSeries = dualAxis
        ? visibleSeries.filter((s) => s.axis !== "right")
        : visibleSeries;
      const rightSeries = dualAxis
        ? visibleSeries.filter((s) => s.axis === "right")
        : [];

      const padLeft = 42;
      const padRight = rightSeries.length > 0 ? 40 : 8;
      const padTop = 10;
      const padBottom = 18;
      const plotW = Math.max(10, width - padLeft - padRight);
      const plotH = Math.max(10, height - padTop - padBottom);

      const items = history.getItems();
      const latest = items[items.length - 1];
      const tMax = latest ? Math.max(TELEMETRY_WINDOW_S, latest.t_s) : TELEMETRY_WINDOW_S;
      const tMin = tMax - TELEMETRY_WINDOW_S;

      const leftRange = computeRange(
        items,
        tMin,
        leftSeries.length > 0 ? leftSeries : visibleSeries,
        zeroLine,
      );
      const rightRange =
        rightSeries.length > 0
          ? computeRange(items, tMin, rightSeries, false)
          : null;

      // Grid lines (4 horizontal, 4 vertical)
      ctx.strokeStyle = "#172233";
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let g = 0; g <= 3; g += 1) {
        const y = padTop + (plotH * g) / 3;
        ctx.moveTo(padLeft, Math.round(y) + 0.5);
        ctx.lineTo(padLeft + plotW, Math.round(y) + 0.5);
      }
      for (let g = 0; g <= 4; g += 1) {
        const x = padLeft + (plotW * g) / 4;
        ctx.moveTo(Math.round(x) + 0.5, padTop);
        ctx.lineTo(Math.round(x) + 0.5, padTop + plotH);
      }
      ctx.stroke();

      // Zero reference line (e.g. min h = 0 safety boundary)
      if (zeroLine && leftRange.min <= 0 && leftRange.max >= 0) {
        const yZero =
          padTop +
          plotH * (1 - (0 - leftRange.min) / (leftRange.max - leftRange.min));
        ctx.save();
        ctx.strokeStyle = "rgba(239, 68, 68, 0.55)";
        ctx.setLineDash([4, 4]);
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(padLeft, yZero);
        ctx.lineTo(padLeft + plotW, yZero);
        ctx.stroke();
        ctx.restore();
      }

      // Plot traces
      ctx.save();
      ctx.beginPath();
      ctx.rect(padLeft, padTop, plotW, plotH);
      ctx.clip();

      const drawGroup = (
        groupSeries: readonly SeriesSpec[],
        range: { min: number; max: number },
      ) => {
        const denom = Math.max(1e-12, range.max - range.min);
        for (const ser of groupSeries) {
          ctx.strokeStyle = ser.color;
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          let started = false;
          for (let i = 0; i < items.length; i += 1) {
            const sample = items[i];
            if (!sample || sample.t_s < tMin - 0.1) continue;
            const val = sample[ser.key];
            if (!Number.isFinite(val)) continue;
            const x = padLeft + ((sample.t_s - tMin) / TELEMETRY_WINDOW_S) * plotW;
            const y = padTop + plotH * (1 - (val - range.min) / denom);
            if (!started) {
              ctx.moveTo(x, y);
              started = true;
            } else {
              ctx.lineTo(x, y);
            }
          }
          if (started) {
            ctx.stroke();
          }
        }
      };

      if (leftSeries.length > 0) {
        drawGroup(leftSeries, leftRange);
      }
      if (rightSeries.length > 0 && rightRange) {
        drawGroup(rightSeries, rightRange);
      }
      ctx.restore();

      // Axis labels
      ctx.font = '10px "JetBrains Mono", ui-monospace, monospace';
      ctx.fillStyle = "#64748b";
      ctx.textBaseline = "middle";
      ctx.textAlign = "right";

      for (let g = 0; g <= 3; g += 1) {
        const frac = 1 - g / 3;
        const val = leftRange.min + frac * (leftRange.max - leftRange.min);
        const y = padTop + (plotH * g) / 3;
        ctx.fillText(formatTick(val, leftRange.exp), padLeft - 5, y);
      }

      if (leftRange.exp !== 0) {
        ctx.textAlign = "left";
        ctx.fillStyle = "#94a3b8";
        ctx.fillText(`×1e${leftRange.exp}`, padLeft + 3, padTop + 7);
      }

      if (rightRange) {
        ctx.textAlign = "left";
        ctx.fillStyle = "#38bdf8";
        for (let g = 0; g <= 3; g += 1) {
          const frac = 1 - g / 3;
          const val = rightRange.min + frac * (rightRange.max - rightRange.min);
          const y = padTop + (plotH * g) / 3;
          ctx.fillText(
            formatTick(val, rightRange.exp),
            padLeft + plotW + 5,
            y,
          );
        }
        if (rightRange.exp !== 0) {
          ctx.textAlign = "right";
          ctx.fillText(`×1e${rightRange.exp}`, padLeft + plotW - 3, padTop + 7);
        }
      }

      // Time axis ticks
      ctx.textBaseline = "top";
      ctx.fillStyle = "#64748b";
      for (let g = 0; g <= 4; g += 1) {
        const tTick = tMin + (TELEMETRY_WINDOW_S * g) / 4;
        const x = padLeft + (plotW * g) / 4;
        ctx.textAlign = g === 0 ? "left" : g === 4 ? "right" : "center";
        ctx.fillText(`${tTick.toFixed(0)}s`, x, padTop + plotH + 4);
      }

      ctx.restore();
    };

    rafId = window.requestAnimationFrame(render);
    return () => {
      window.cancelAnimationFrame(rafId);
    };
  }, [dualAxis, history, series, zeroLine]);

  return (
    <div className="chart-card">
      <div className="chart-card-header">
        <span className="chart-title">{title}</span>
        <div className="chart-legend">
          {series.map((s) => {
            const isHidden = hiddenKeys.has(s.key);
            return (
              <button
                key={s.key}
                type="button"
                className={`legend-item ${isHidden ? "legend-item-hidden" : ""}`}
                onClick={() => toggleSeries(s.key)}
              >
                <span
                  className="legend-swatch"
                  style={{ backgroundColor: s.color }}
                />
                <span>
                  {s.label}
                  {s.unit ? ` (${s.unit})` : ""}
                </span>
              </button>
            );
          })}
        </div>
      </div>
      <div className="chart-canvas-wrap">
        <canvas ref={canvasRef} className="chart-canvas" />
      </div>
    </div>
  );
}

interface ScrollingChartsProps {
  readonly history: TelemetryRingBuffer;
}

export function ScrollingCharts({ history }: ScrollingChartsProps) {
  const [activeTab, setActiveTab] = useState<TabId>("all");

  const activeGroup = CHART_GROUPS.find((g) => g.id === activeTab);

  return (
    <section className="charts-section" data-testid="scrolling-charts">
      <div className="charts-tabs">
        <div className="tab-group" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "all"}
            className={`tab-btn ${activeTab === "all" ? "tab-btn-active" : ""}`}
            onClick={() => setActiveTab("all")}
          >
            All
          </button>
          {CHART_GROUPS.map((g) => (
            <button
              key={g.id}
              type="button"
              role="tab"
              aria-selected={activeTab === g.id}
              className={`tab-btn ${activeTab === g.id ? "tab-btn-active" : ""}`}
              onClick={() => setActiveTab(g.id)}
            >
              {g.tabLabel}
            </button>
          ))}
        </div>
        <span className="mono" style={{ fontSize: 10, color: "#64748b" }}>
          {TELEMETRY_WINDOW_S.toFixed(0)}s WINDOW
        </span>
      </div>

      {activeTab === "all" ? (
        <div className="charts-grid-all">
          {CHART_GROUPS.map((g) => (
            <CanvasChart
              key={g.id}
              title={g.title}
              series={g.series}
              history={history}
              zeroLine={g.zeroLine}
              dualAxis={g.dualAxis}
            />
          ))}
        </div>
      ) : activeGroup ? (
        <div className="charts-grid-single">
          {activeGroup.series.map((s) => (
            <CanvasChart
              key={s.key}
              title={`${s.label}${s.unit ? ` (${s.unit})` : ""}`}
              series={[s]}
              history={history}
              zeroLine={s.key === "min_h"}
            />
          ))}
        </div>
      ) : null}
    </section>
  );
}
