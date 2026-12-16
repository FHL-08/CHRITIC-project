import type { TelemetryFrame } from "../types/telemetry";

interface KpiGridProps {
  readonly frame: TelemetryFrame | null;
}

const RAD_TO_DEG = 180 / Math.PI;
const M_TO_MM = 1000;

function formatNum(value: number | undefined, decimals: number): string {
  if (value === undefined || !Number.isFinite(value)) return "—";
  return value.toFixed(decimals);
}

export function KpiGrid({ frame }: KpiGridProps) {
  const m = frame?.metrics;
  const minH = m?.min_h;
  const eePosMm = frame ? frame.ee_pos_err_m * M_TO_MM : undefined;
  const eeOriDeg = frame ? frame.ee_ori_err_rad * RAD_TO_DEG : undefined;

  const minHSeverity =
    minH === undefined
      ? ""
      : minH < 0
        ? "kpi-tile-crit"
        : minH < 0.05
          ? "kpi-tile-warn"
          : "";

  const minHColor =
    minH === undefined
      ? "#94a3b8"
      : minH < 0
        ? "#f87171"
        : minH < 0.05
          ? "#fbbf24"
          : "#34d399";

  const qpTag = m ? (m.qp_bypassed ? "BYPASS" : m.qp_status.toUpperCase()) : "";

  return (
    <div className="kpi-grid" data-testid="kpi-grid">
      <div className={`kpi-tile ${minHSeverity}`}>
        <div className="kpi-header">
          <span className="kpi-label">min h</span>
        </div>
        <div className="kpi-value-row">
          <span className="kpi-value mono" style={{ color: minHColor }}>
            {formatNum(minH, 3)}
          </span>
        </div>
      </div>

      <div className="kpi-tile">
        <div className="kpi-header">
          <span className="kpi-label">EE Pos Err</span>
        </div>
        <div className="kpi-value-row">
          <span className="kpi-value mono">{formatNum(eePosMm, 1)}</span>
          <span className="kpi-unit">mm</span>
        </div>
      </div>

      <div className="kpi-tile">
        <div className="kpi-header">
          <span className="kpi-label">EE Ori Err</span>
        </div>
        <div className="kpi-value-row">
          <span className="kpi-value mono">{formatNum(eeOriDeg, 2)}</span>
          <span className="kpi-unit">deg</span>
        </div>
      </div>

      <div className="kpi-tile">
        <div className="kpi-header">
          <span className="kpi-label">max |r|</span>
        </div>
        <div className="kpi-value-row">
          <span className="kpi-value mono">{formatNum(m?.max_abs_r, 3)}</span>
        </div>
      </div>

      <div className="kpi-tile">
        <div className="kpi-header">
          <span className="kpi-label">‖W‖_F</span>
        </div>
        <div className="kpi-value-row">
          <span className="kpi-value mono">
            {formatNum(m?.nn_weight_norm, 2)}
          </span>
        </div>
      </div>

      <div className="kpi-tile">
        <div className="kpi-header">
          <span className="kpi-label">max |τ|</span>
        </div>
        <div className="kpi-value-row">
          <span className="kpi-value mono">{formatNum(m?.max_abs_tau, 1)}</span>
          <span className="kpi-unit">Nm</span>
        </div>
      </div>

      <div className="kpi-tile">
        <div className="kpi-header">
          <span className="kpi-label">‖F_TCP‖</span>
        </div>
        <div className="kpi-value-row">
          <span className="kpi-value mono">{formatNum(m?.tcp_force_n, 2)}</span>
          <span className="kpi-unit">N</span>
        </div>
      </div>

      <div className="kpi-tile">
        <div className="kpi-header">
          <span className="kpi-label">QP</span>
          {qpTag && <span className="kpi-tag mono">{qpTag}</span>}
        </div>
        <div className="kpi-value-row">
          <span className="kpi-value mono">{formatNum(m?.qp_time_us, 0)}</span>
          <span className="kpi-unit">µs</span>
        </div>
      </div>

      <div className="kpi-tile">
        <div className="kpi-header">
          <span className="kpi-label">Ctrl</span>
        </div>
        <div className="kpi-value-row">
          <span className="kpi-value mono">{formatNum(m?.ctrl_time_us, 0)}</span>
          <span className="kpi-unit">µs</span>
        </div>
      </div>
    </div>
  );
}
