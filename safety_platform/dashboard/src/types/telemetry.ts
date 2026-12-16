export type Vec3 = readonly [number, number, number];
export type QuatXYZW = readonly [number, number, number, number];

export interface LinkVisualSpec {
  readonly link_name: string;
  readonly mesh_url: string;
  readonly origin_xyz: Vec3;
  readonly origin_rpy: Vec3;
  readonly scale: Vec3;
}

export interface RobotSpec {
  readonly ndof: number;
  readonly joint_names: readonly string[];
  readonly link_names: readonly string[];
  readonly ee_link: string;
  readonly tcp_offset: Vec3;
  readonly q_min: readonly number[];
  readonly q_max: readonly number[];
  readonly pos_limited_mask: readonly boolean[];
  readonly continuous_joint_mask: readonly boolean[];
  readonly dq_max: readonly number[];
  readonly tau_lim: readonly number[];
  readonly tau_peak: readonly number[];
  readonly urdf_url: string;
  readonly meshes_base_url: string;
  readonly links_visual: readonly LinkVisualSpec[];
}

export interface SystemInfo {
  readonly robot: string;
  readonly mode: string;
  readonly variant: string;
  readonly available_variants: readonly string[];
  readonly available_robots: readonly string[];
  readonly spec: RobotSpec;
}

export interface LinkPose {
  readonly pos: Vec3;
  readonly quat_xyzw: QuatXYZW;
}

export interface DragForceState {
  readonly active: boolean;
  readonly link_name: string;
  readonly role: string;
  readonly origin_world: Vec3;
  readonly force_world: Vec3;
  readonly mag_n: number;
}

export interface TelemetryMetrics {
  readonly min_h: number;
  readonly max_abs_r: number;
  readonly nn_weight_norm: number;
  readonly max_ddq_diff: number;
  readonly max_torque_slack: number;
  readonly qp_time_us: number;
  readonly ctrl_time_us: number;
  readonly max_abs_tau: number;
  readonly tcp_force_n: number;
  readonly max_abs_ah: number;
  readonly max_w_hat: number;
  readonly max_abs_do: number;
  readonly max_robust_margin: number;
  readonly cbf_active_mask: readonly boolean[];
  readonly cbf_active_count: number;
  readonly qp_bypassed: boolean;
  readonly qp_status: string;
}

export interface RecordingState {
  readonly active: boolean;
  readonly samples: number;
  readonly path: string;
}

export interface TelemetryFrame {
  readonly t_s: number;
  readonly state: string;
  readonly robot: string;
  readonly variant: string;
  readonly q: readonly number[];
  readonly dq: readonly number[];
  readonly q_ref: readonly number[];
  readonly tau_cmd: readonly number[];
  readonly tau_lim: readonly number[];
  readonly link_poses: Readonly<Record<string, LinkPose>>;
  readonly ee_pos: Vec3;
  readonly ee_des: Vec3;
  readonly ee_pos_err_m: number;
  readonly ee_ori_err_rad: number;
  readonly wrench_tcp: readonly number[];
  readonly drag_force: DragForceState;
  readonly metrics: TelemetryMetrics;
  readonly recording: RecordingState;
  readonly fault_reason: string;
}

export type ClientCommand =
  | {
      readonly type: "drag_force";
      readonly active: boolean;
      readonly link_name?: string;
      readonly hit_local?: Vec3;
      readonly target_world?: Vec3;
    }
  | {
      readonly type: "set_target";
      readonly ee_pos: Vec3;
      readonly ee_quat_xyzw?: QuatXYZW;
    }
  | { readonly type: "set_variant"; readonly variant: string }
  | { readonly type: "set_robot"; readonly robot: string }
  | {
      readonly type: "pulse_test";
      readonly target: "tcp" | "body";
      readonly force_n?: number;
      readonly duration_s?: number;
    }
  | { readonly type: "record"; readonly action: "start" | "stop" }
  | { readonly type: "reset" }
  | { readonly type: "estop" }
  | { readonly type: "clear_estop" };

export type ConnectionStatus = "connecting" | "live" | "mock" | "offline";

export const DEFAULT_VARIANTS: readonly string[] = [
  "full",
  "smc_cbf_qp",
  "cbf_qp",
  "mr_nn",
  "aworm",
  "nominal",
  "gravity_comp",
];

export const VARIANT_LABELS: Readonly<Record<string, string>> = {
  full: "Full (NN+NCBF-QP)",
  smc_cbf_qp: "SMC + CBF-QP",
  cbf_qp: "CBF-QP",
  mr_nn: "MR-NN",
  aworm: "AWORM",
  nominal: "Nominal",
  gravity_comp: "Gravity Comp",
};

export const ROBOT_LABELS: Readonly<Record<string, string>> = {
  kinova: "Kinova Gen3",
  kinova_gen3: "Kinova Gen3",
  panda: "Franka Panda",
  franka_panda: "Franka Panda",
};

export const TELEMETRY_WINDOW_S = 20.0;
export const RING_BUFFER_CAPACITY = 900;
export const FORCE_COLOR_MAX_N = 30.0;
export const TORQUE_WARN_RATIO = 0.8;
export const TORQUE_CRIT_RATIO = 0.95;

export function formatRobotLabel(robot: string): string {
  return ROBOT_LABELS[robot] ?? robot;
}

export function formatVariantLabel(variant: string): string {
  return VARIANT_LABELS[variant] ?? variant;
}
