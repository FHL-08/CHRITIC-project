import {
  TORQUE_CRIT_RATIO,
  TORQUE_WARN_RATIO,
  type RobotSpec,
  type TelemetryFrame,
} from "../types/telemetry";

interface JointMetersProps {
  readonly spec: RobotSpec | null;
  readonly frame: TelemetryFrame | null;
}

const DEFAULT_JOINT_COUNT = 7;

export function JointMeters({ spec, frame }: JointMetersProps) {
  const ndof = spec?.ndof ?? frame?.tau_cmd.length ?? DEFAULT_JOINT_COUNT;
  const tauCmd = frame?.tau_cmd ?? [];
  const tauLim = frame?.tau_lim ?? spec?.tau_lim ?? [];
  const cbfMask = frame?.metrics.cbf_active_mask ?? [];

  const indices = Array.from({ length: ndof }, (_, i) => i);

  return (
    <section className="joint-section" data-testid="joint-meters">
      <div className="section-header">
        <span className="section-title">Joint Torque &amp; CBF</span>
        <span className="mono" style={{ fontSize: 10, color: "#64748b" }}>
          |τ_i| / τ_lim_i
        </span>
      </div>

      <div className="joint-grid">
        {indices.map((i) => {
          const tau = tauCmd[i] ?? 0;
          const lim = Math.max(1e-6, tauLim[i] ?? 1);
          const ratio = Math.min(1, Math.abs(tau) / lim);
          const pct = Math.round(ratio * 100);
          const cbfActive = Boolean(cbfMask[i]);

          const barColor =
            ratio >= TORQUE_CRIT_RATIO
              ? "#ef4444"
              : ratio >= TORQUE_WARN_RATIO
                ? "#f59e0b"
                : "#38bdf8";

          return (
            <div
              key={i}
              className={`joint-cell ${cbfActive ? "joint-cell-cbf" : ""}`}
            >
              <div className="joint-cell-top">
                <span className="joint-name mono">J{i + 1}</span>
                <span
                  className={
                    cbfActive ? "joint-cbf-pill" : "joint-cbf-pill-off"
                  }
                >
                  CBF
                </span>
              </div>

              <div className="joint-bar-track">
                <div
                  className="joint-bar-fill"
                  style={{ width: `${pct}%`, backgroundColor: barColor }}
                />
                <div className="joint-bar-marker80" />
              </div>

              <span className="joint-val mono">{tau.toFixed(1)} Nm</span>
            </div>
          );
        })}
      </div>
    </section>
  );
}
