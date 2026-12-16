import {
  Circle,
  Hand,
  OctagonX,
  RotateCcw,
  ShieldCheck,
  Zap,
} from "lucide-react";
import {
  DEFAULT_VARIANTS,
  formatRobotLabel,
  formatVariantLabel,
  type ClientCommand,
  type ConnectionStatus,
  type SystemInfo,
  type TelemetryFrame,
} from "../types/telemetry";

interface TopBarProps {
  readonly info: SystemInfo | null;
  readonly frame: TelemetryFrame | null;
  readonly status: ConnectionStatus;
  readonly onCommand: (cmd: ClientCommand) => void;
}

function fsmBadgeClass(state: string): string {
  switch (state.toUpperCase()) {
    case "ACTIVE":
      return "badge badge-emerald";
    case "ESTOP":
    case "FAULT":
      return "badge badge-crimson";
    case "PREPARED":
      return "badge badge-sky";
    default:
      return "badge badge-amber";
  }
}

function statusBadgeClass(status: ConnectionStatus): string {
  switch (status) {
    case "live":
      return "badge badge-emerald";
    case "mock":
      return "badge badge-violet";
    case "connecting":
      return "badge badge-amber";
    default:
      return "badge badge-crimson";
  }
}

export function TopBar({ info, frame, status, onCommand }: TopBarProps) {
  const mode = info?.mode ?? "sim";
  const isSim = mode === "sim";
  const currentRobot = frame?.robot ?? info?.robot ?? "kinova";
  const currentVariant = frame?.variant ?? info?.variant ?? "full";
  const availableRobots = info?.available_robots ?? ["kinova", "panda"];
  const availableVariants = info?.available_variants ?? DEFAULT_VARIANTS;

  const fsmState = (frame?.state ?? "IDLE").toUpperCase();
  const isLatched = fsmState === "ESTOP" || fsmState === "FAULT";

  const ndof = info?.spec.ndof ?? frame?.tau_cmd.length ?? 7;
  const cbfCount = frame?.metrics.cbf_active_count ?? 0;
  const qpTimeUs = frame?.metrics.qp_time_us ?? 0;
  const qpBypassed = frame?.metrics.qp_bypassed ?? false;
  const qpStatus = frame?.metrics.qp_status ?? (qpBypassed ? "BYPASS" : "SOLVED");

  const recordingActive = frame?.recording.active ?? false;
  const recordingSamples = frame?.recording.samples ?? 0;

  return (
    <header className="topbar">
      {/* Left: Brand + Robot & Variant Selectors */}
      <div className="topbar-group">
        <div className="brand-mark">
          <span className="brand-dot" />
          <span>SCIC</span>
        </div>

        <label className="select-field">
          <span className="select-field-label">Robot</span>
          <select
            className="select-input"
            aria-label="Robot"
            value={currentRobot}
            disabled={!isSim}
            onChange={(e) =>
              onCommand({ type: "set_robot", robot: e.target.value })
            }
          >
            {availableRobots.map((r) => (
              <option key={r} value={r}>
                {formatRobotLabel(r)}
              </option>
            ))}
          </select>
        </label>

        <label className="select-field">
          <span className="select-field-label">Variant</span>
          <select
            className="select-input"
            aria-label="Variant"
            value={currentVariant}
            onChange={(e) =>
              onCommand({ type: "set_variant", variant: e.target.value })
            }
          >
            {availableVariants.map((v) => (
              <option key={v} value={v}>
                {formatVariantLabel(v)}
              </option>
            ))}
          </select>
        </label>
      </div>

      {/* Center: Mode, FSM, CBF, QP, Connection */}
      <div className="topbar-group">
        <span className="badge badge-sky">{mode.toUpperCase()}</span>
        <span className={fsmBadgeClass(fsmState)} data-testid="fsm-badge">
          <span className="badge-dot" />
          <span>{fsmState}</span>
        </span>
        <span
          className={`badge mono ${cbfCount > 0 ? "badge-amber" : ""}`}
          data-testid="cbf-badge"
        >
          CBF {cbfCount}/{ndof}
        </span>
        <span className="badge mono" data-testid="qp-badge">
          QP {qpTimeUs.toFixed(0)} µs · {qpStatus.toUpperCase()}
        </span>
        <span className={statusBadgeClass(status)} data-testid="conn-badge">
          <span className="badge-dot" />
          <span>{status.toUpperCase()}</span>
        </span>
      </div>

      {/* Right: Perturbation Triggers, Record, Reset, E-STOP */}
      <div className="topbar-group">
        <button
          type="button"
          className="btn"
          disabled={!isSim || isLatched}
          onClick={() => onCommand({ type: "pulse_test", target: "tcp" })}
        >
          <Zap size={13} />
          <span>TCP Push</span>
        </button>

        <button
          type="button"
          className="btn"
          disabled={!isSim || isLatched}
          onClick={() => onCommand({ type: "pulse_test", target: "body" })}
        >
          <Hand size={13} />
          <span>Body Push</span>
        </button>

        <div className="divider-v" />

        <button
          type="button"
          className={`btn ${recordingActive ? "btn-recording" : ""}`}
          onClick={() =>
            onCommand({
              type: "record",
              action: recordingActive ? "stop" : "start",
            })
          }
        >
          {recordingActive ? (
            <span className="rec-dot" />
          ) : (
            <Circle size={12} fill="currentColor" />
          )}
          <span className="mono">
            {recordingActive
              ? `REC ${recordingSamples.toLocaleString()}`
              : "Record"}
          </span>
        </button>

        <button
          type="button"
          className="btn"
          onClick={() => onCommand({ type: "reset" })}
        >
          <RotateCcw size={13} />
          <span>Reset</span>
        </button>

        <div className="divider-v" />

        {isLatched && (
          <button
            type="button"
            className="btn btn-clear-estop"
            onClick={() => onCommand({ type: "clear_estop" })}
          >
            <ShieldCheck size={14} />
            <span>Clear E-STOP</span>
          </button>
        )}

        <button
          type="button"
          className="btn btn-estop"
          onClick={() => onCommand({ type: "estop" })}
        >
          <OctagonX size={15} />
          <span>E-STOP</span>
        </button>
      </div>
    </header>
  );
}
