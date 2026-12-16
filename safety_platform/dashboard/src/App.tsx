import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { JointMeters } from "./components/JointMeters";
import { KpiGrid } from "./components/KpiGrid";
import { ScrollingCharts } from "./components/ScrollingCharts";
import { TopBar } from "./components/TopBar";
import { RobotViewport } from "./components/viewport/RobotViewport";
import { TelemetryClient } from "./services/telemetryClient";
import type {
  ClientCommand,
  ConnectionStatus,
  SystemInfo,
  TelemetryFrame,
} from "./types/telemetry";

const UI_STATE_THROTTLE_MS = 65;

export function App() {
  const isMock = useMemo(() => {
    const params = new URLSearchParams(window.location.search);
    return params.get("mock") === "1";
  }, []);

  const [info, setInfo] = useState<SystemInfo | null>(null);
  const [frame, setFrame] = useState<TelemetryFrame | null>(null);
  const [status, setStatus] = useState<ConnectionStatus>(
    isMock ? "mock" : "connecting",
  );

  // Full 30 Hz frame ref consumed directly by 3D Three.js useFrame with zero React re-renders
  const frameRef = useRef<TelemetryFrame | null>(null);
  const lastUiSyncRef = useRef(0);

  const client = useMemo(
    () =>
      new TelemetryClient(isMock, {
        onInfo: (nextInfo) => {
          setInfo(nextInfo);
        },
        onFrame: (nextFrame) => {
          const prev = frameRef.current;
          frameRef.current = nextFrame;
          const now = performance.now();
          const urgentChange =
            prev === null ||
            nextFrame.state !== prev.state ||
            nextFrame.variant !== prev.variant ||
            nextFrame.robot !== prev.robot ||
            nextFrame.drag_force.active !== prev.drag_force.active ||
            nextFrame.recording.active !== prev.recording.active;
          if (urgentChange || now - lastUiSyncRef.current >= UI_STATE_THROTTLE_MS) {
            lastUiSyncRef.current = now;
            setFrame(nextFrame);
          }
        },
        onStatus: (nextStatus) => {
          setStatus(nextStatus);
        },
      }),
    [isMock],
  );

  useEffect(() => {
    client.start();
    return () => {
      client.stop();
    };
  }, [client]);

  const handleCommand = useCallback(
    (cmd: ClientCommand) => {
      client.sendCommand(cmd);
    },
    [client],
  );

  return (
    <div className="app-shell">
      <TopBar
        info={info}
        frame={frame}
        status={status}
        onCommand={handleCommand}
      />

      <main className="workspace">
        <RobotViewport
          spec={info?.spec ?? null}
          mode={info?.mode ?? "sim"}
          frame={frame}
          frameRef={frameRef}
          onCommand={handleCommand}
        />

        <aside className="telemetry-panel">
          <KpiGrid frame={frame} />
          <JointMeters spec={info?.spec ?? null} frame={frame} />
          <ScrollingCharts history={client.history} />
        </aside>
      </main>
    </div>
  );
}
