import {
  RING_BUFFER_CAPACITY,
  type ClientCommand,
  type ConnectionStatus,
  type SystemInfo,
  type TelemetryFrame,
} from "../types/telemetry";
import { MockTelemetryEngine } from "./mockTelemetry";

export interface TelemetrySample {
  readonly t_s: number;
  readonly min_h: number;
  readonly max_torque_slack: number;
  readonly max_robust_margin: number;
  readonly ee_pos_err_mm: number;
  readonly ee_ori_err_deg: number;
  readonly max_abs_r: number;
  readonly nn_weight_norm: number;
  readonly max_w_hat: number;
  readonly max_abs_do: number;
  readonly max_abs_ah: number;
  readonly max_abs_tau: number;
  readonly max_ddq_diff: number;
  readonly tcp_force_n: number;
  readonly qp_time_us: number;
  readonly ctrl_time_us: number;
}

const RAD_TO_DEG = 180 / Math.PI;
const M_TO_MM = 1000;
const RECONNECT_DELAY_MS = 1200;

export class TelemetryRingBuffer {
  private readonly items: TelemetrySample[] = [];
  private readonly capacity: number;
  private version = 0;

  public constructor(capacity: number = RING_BUFFER_CAPACITY) {
    this.capacity = capacity;
  }

  public push(frame: TelemetryFrame): void {
    const last = this.items[this.items.length - 1];
    if (last && frame.t_s < last.t_s - 0.5) {
      // Simulation clock reset — clear stale history
      this.items.length = 0;
    }

    const m = frame.metrics;
    const sample: TelemetrySample = {
      t_s: frame.t_s,
      min_h: m.min_h,
      max_torque_slack: m.max_torque_slack,
      max_robust_margin: m.max_robust_margin,
      ee_pos_err_mm: frame.ee_pos_err_m * M_TO_MM,
      ee_ori_err_deg: frame.ee_ori_err_rad * RAD_TO_DEG,
      max_abs_r: m.max_abs_r,
      nn_weight_norm: m.nn_weight_norm,
      max_w_hat: m.max_w_hat,
      max_abs_do: m.max_abs_do,
      max_abs_ah: m.max_abs_ah,
      max_abs_tau: m.max_abs_tau,
      max_ddq_diff: m.max_ddq_diff,
      tcp_force_n: m.tcp_force_n,
      qp_time_us: m.qp_time_us,
      ctrl_time_us: m.ctrl_time_us,
    };

    if (this.items.length >= this.capacity) {
      this.items.shift();
    }
    this.items.push(sample);
    this.version += 1;
  }

  public clear(): void {
    this.items.length = 0;
    this.version += 1;
  }

  public getItems(): readonly TelemetrySample[] {
    return this.items;
  }

  public getVersion(): number {
    return this.version;
  }
}

export interface TelemetryStoreCallbacks {
  readonly onInfo: (info: SystemInfo) => void;
  readonly onFrame: (frame: TelemetryFrame) => void;
  readonly onStatus: (status: ConnectionStatus) => void;
}

export class TelemetryClient {
  private readonly isMock: boolean;
  private readonly callbacks: TelemetryStoreCallbacks;
  private readonly mockEngine: MockTelemetryEngine;
  public readonly history: TelemetryRingBuffer;
  public latestFrame: TelemetryFrame | null = null;

  private ws: WebSocket | null = null;
  private reconnectTimer: number | null = null;
  private disposed = false;
  private currentRobot = "";
  private fetchingInfo = false;

  public constructor(isMock: boolean, callbacks: TelemetryStoreCallbacks) {
    this.isMock = isMock;
    this.callbacks = callbacks;
    this.mockEngine = new MockTelemetryEngine();
    this.history = new TelemetryRingBuffer();
  }

  public start(): void {
    this.disposed = false;
    if (this.isMock) {
      this.callbacks.onStatus("mock");
      this.mockEngine.start(
        (frame) => {
          this.handleIncomingFrame(frame);
        },
        (info) => {
          this.currentRobot = info.robot;
          this.callbacks.onInfo(info);
        },
      );
      return;
    }

    this.callbacks.onStatus("connecting");
    void this.fetchInfo();
    this.connectWs();
  }

  public stop(): void {
    this.disposed = true;
    this.mockEngine.stop();
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.ws !== null) {
      this.ws.close();
      this.ws = null;
    }
  }

  public sendCommand(cmd: ClientCommand): void {
    if (this.isMock) {
      if (cmd.type === "reset" || cmd.type === "set_robot") {
        this.history.clear();
      }
      this.mockEngine.handleCommand(cmd, (info) => {
        this.currentRobot = info.robot;
        this.callbacks.onInfo(info);
      });
      return;
    }

    if (cmd.type === "reset" || cmd.type === "set_robot") {
      this.history.clear();
    }

    if (this.ws !== null && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(cmd));
      if (cmd.type === "set_robot") {
        window.setTimeout(() => {
          void this.fetchInfo();
        }, 250);
      }
      return;
    }

    // Fallback over REST POST /api/command when WS is not open yet
    void fetch("/api/command", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(cmd),
    })
      .then(() => {
        if (cmd.type === "set_robot") {
          void this.fetchInfo();
        }
      })
      .catch(() => {
        // Ignore transient offline error; WS reconnect loop handles recovery
      });
  }

  private async fetchInfo(): Promise<void> {
    if (this.fetchingInfo || this.disposed) return;
    this.fetchingInfo = true;
    try {
      const response = await fetch("/api/info", { cache: "no-store" });
      if (!response.ok) return;
      const data = (await response.json()) as SystemInfo;
      if (this.disposed) return;
      this.currentRobot = data.robot;
      this.callbacks.onInfo(data);
    } catch {
      // Backend may still be booting; retry on WS open
    } finally {
      this.fetchingInfo = false;
    }
  }

  private connectWs(): void {
    if (this.disposed) return;

    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${protocol}//${window.location.host}/ws/telemetry`;

    try {
      const socket = new WebSocket(wsUrl);
      this.ws = socket;

      socket.onopen = () => {
        if (this.disposed) {
          socket.close();
          return;
        }
        this.callbacks.onStatus("live");
        void this.fetchInfo();
      };

      socket.onmessage = (event: MessageEvent<string>) => {
        if (this.disposed) return;
        try {
          const parsed = JSON.parse(event.data) as TelemetryFrame;
          if (parsed && typeof parsed.t_s === "number" && parsed.metrics) {
            this.handleIncomingFrame(parsed);
          }
        } catch {
          // Skip malformed frame
        }
      };

      socket.onerror = () => {
        socket.close();
      };

      socket.onclose = () => {
        this.ws = null;
        if (this.disposed) return;
        this.callbacks.onStatus("offline");
        this.scheduleReconnect();
      };
    } catch {
      this.callbacks.onStatus("offline");
      this.scheduleReconnect();
    }
  }

  private handleIncomingFrame(frame: TelemetryFrame): void {
    this.latestFrame = frame;
    this.history.push(frame);
    if (!this.isMock && frame.robot && frame.robot !== this.currentRobot) {
      this.currentRobot = frame.robot;
      void this.fetchInfo();
    }
    this.callbacks.onFrame(frame);
  }

  private scheduleReconnect(): void {
    if (this.reconnectTimer !== null || this.disposed) return;
    this.reconnectTimer = window.setTimeout(() => {
      this.reconnectTimer = null;
      if (!this.disposed) {
        this.callbacks.onStatus("connecting");
        this.connectWs();
      }
    }, RECONNECT_DELAY_MS);
  }
}
