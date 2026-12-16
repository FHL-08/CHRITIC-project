import type {
  ClientCommand,
  LinkPose,
  SystemInfo,
  TelemetryFrame,
  Vec3,
} from "../types/telemetry";

const MOCK_KINOVA_LINKS = [
  "base_link",
  "shoulder_link",
  "half_arm_1_link",
  "half_arm_2_link",
  "forearm_link",
  "spherical_wrist_1_link",
  "spherical_wrist_2_link",
  "bracelet_with_vision_link",
] as const;

const MOCK_PANDA_LINKS = [
  "panda_link0",
  "panda_link1",
  "panda_link2",
  "panda_link3",
  "panda_link4",
  "panda_link5",
  "panda_link6",
  "panda_link7",
] as const;

const MOCK_LINK_LENGTHS = [0.16, 0.14, 0.21, 0.21, 0.21, 0.11, 0.11, 0.08] as const;
const MOCK_HZ = 30;
const MOCK_DT = 1 / MOCK_HZ;
const PULSE_DEFAULT_FORCE_N = 18.0;
const PULSE_DEFAULT_DURATION_S = 1.6;
const DRAG_SPRING_K = 300.0;
const DRAG_MAX_FORCE_N = 30.0;

function quatFromAxisAngle(
  ax: number,
  ay: number,
  az: number,
  angle: number,
): readonly [number, number, number, number] {
  const half = angle * 0.5;
  const s = Math.sin(half);
  return [ax * s, ay * s, az * s, Math.cos(half)];
}

function quatMultiply(
  a: readonly [number, number, number, number],
  b: readonly [number, number, number, number],
): readonly [number, number, number, number] {
  const [ax, ay, az, aw] = a;
  const [bx, by, bz, bw] = b;
  return [
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
    aw * bw - ax * bx - ay * by - az * bz,
  ];
}

function rotateVecByQuat(
  v: Vec3,
  q: readonly [number, number, number, number],
): readonly [number, number, number] {
  const [qx, qy, qz, qw] = q;
  const [vx, vy, vz] = v;
  const tx = 2 * (qy * vz - qz * vy);
  const ty = 2 * (qz * vx - qx * vz);
  const tz = 2 * (qx * vy - qy * vx);
  return [
    vx + qw * tx + (qy * tz - qz * ty),
    vy + qw * ty + (qz * tx - qx * tz),
    vz + qw * tz + (qx * ty - qy * tx),
  ];
}

function buildMockInfo(robot: string, variant: string): SystemInfo {
  const isPanda = robot.includes("panda");
  const linkNames = isPanda ? [...MOCK_PANDA_LINKS] : [...MOCK_KINOVA_LINKS];
  const tauLim = isPanda
    ? [87, 87, 87, 87, 12, 12, 12]
    : [32, 32, 32, 32, 13, 13, 13];
  const tauPeak = isPanda
    ? [87, 87, 87, 87, 12, 12, 12]
    : [74, 74, 74, 74, 34, 34, 34];

  return {
    robot: isPanda ? "panda" : "kinova",
    mode: "sim",
    variant,
    available_variants: [
      "full",
      "smc_cbf_qp",
      "cbf_qp",
      "mr_nn",
      "aworm",
      "nominal",
      "gravity_comp",
    ],
    available_robots: ["kinova", "panda"],
    spec: {
      ndof: 7,
      joint_names: ["J1", "J2", "J3", "J4", "J5", "J6", "J7"],
      link_names: linkNames,
      ee_link: linkNames[linkNames.length - 1] ?? "bracelet_with_vision_link",
      tcp_offset: [0, 0, 0.06],
      q_min: isPanda
        ? [-2.897, -1.763, -2.897, -3.072, -2.897, -0.017, -2.897]
        : [-1e9, -2.199, -1e9, -2.566, -1e9, -2.042, -1e9],
      q_max: isPanda
        ? [2.897, 1.763, 2.897, -0.07, 2.897, 3.752, 2.897]
        : [1e9, 2.199, 1e9, 2.566, 1e9, 2.042, 1e9],
      pos_limited_mask: isPanda
        ? [true, true, true, true, true, true, true]
        : [false, true, false, true, false, true, false],
      continuous_joint_mask: isPanda
        ? [false, false, false, false, false, false, false]
        : [true, false, true, false, true, false, true],
      dq_max: isPanda
        ? [2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61]
        : [1.78, 1.78, 1.78, 1.78, 2.618, 2.618, 2.618],
      tau_lim: tauLim,
      tau_peak: tauPeak,
      urdf_url: "",
      meshes_base_url: "",
      links_visual: [],
    },
  };
}

export class MockTelemetryEngine {
  private robot = "kinova";
  private variant = "full";
  private state = "ACTIVE";
  private faultReason = "";
  private t = 0;
  private eeDes: [number, number, number] = [0.46, 0.0, 0.44];
  private recordingActive = false;
  private recordingSamples = 0;
  private pulseEnd = -1;
  private pulseRole: "tcp" | "body" = "tcp";
  private pulseForceN = PULSE_DEFAULT_FORCE_N;
  private dragActive = false;
  private dragLink = "bracelet_with_vision_link";
  private dragHitLocal: Vec3 = [0, 0, 0];
  private dragTargetWorld: Vec3 = [0.46, 0, 0.44];
  private timerId: number | null = null;

  public getInfo(): SystemInfo {
    return buildMockInfo(this.robot, this.variant);
  }

  public start(onFrame: (frame: TelemetryFrame) => void, onInfo: (info: SystemInfo) => void): void {
    this.stop();
    onInfo(this.getInfo());
    onFrame(this.step());
    this.timerId = window.setInterval(() => {
      onFrame(this.step());
    }, Math.round(MOCK_DT * 1000));
  }

  public stop(): void {
    if (this.timerId !== null) {
      window.clearInterval(this.timerId);
      this.timerId = null;
    }
  }

  public handleCommand(cmd: ClientCommand, onInfo: (info: SystemInfo) => void): void {
    switch (cmd.type) {
      case "set_variant": {
        this.variant = cmd.variant;
        onInfo(this.getInfo());
        break;
      }
      case "set_robot": {
        this.robot = cmd.robot;
        this.t = 0;
        onInfo(this.getInfo());
        break;
      }
      case "set_target": {
        this.eeDes = [cmd.ee_pos[0], cmd.ee_pos[1], cmd.ee_pos[2]];
        break;
      }
      case "pulse_test": {
        this.pulseRole = cmd.target;
        this.pulseForceN = cmd.force_n ?? PULSE_DEFAULT_FORCE_N;
        this.pulseEnd = this.t + (cmd.duration_s ?? PULSE_DEFAULT_DURATION_S);
        break;
      }
      case "drag_force": {
        this.dragActive = cmd.active;
        if (cmd.link_name) {
          this.dragLink = cmd.link_name;
        }
        if (cmd.hit_local) {
          this.dragHitLocal = cmd.hit_local;
        }
        if (cmd.target_world) {
          this.dragTargetWorld = cmd.target_world;
        }
        break;
      }
      case "record": {
        if (cmd.action === "start") {
          this.recordingActive = true;
        } else {
          this.recordingActive = false;
        }
        break;
      }
      case "reset": {
        this.t = 0;
        this.eeDes = [0.46, 0.0, 0.44];
        this.pulseEnd = -1;
        this.dragActive = false;
        this.recordingSamples = 0;
        if (this.state === "FAULT") {
          this.state = "ACTIVE";
          this.faultReason = "";
        }
        break;
      }
      case "estop": {
        this.state = "ESTOP";
        this.dragActive = false;
        this.pulseEnd = -1;
        break;
      }
      case "clear_estop": {
        this.state = "ACTIVE";
        this.faultReason = "";
        break;
      }
      default:
        break;
    }
  }

  private step(): TelemetryFrame {
    const info = this.getInfo();
    const isActive = this.state === "ACTIVE";
    if (isActive) {
      this.t += MOCK_DT;
      if (this.recordingActive) {
        this.recordingSamples += 33;
      }
    }

    const phase = this.t;
    const pulseOn = isActive && this.t <= this.pulseEnd;
    const pulseEnvelope = pulseOn
      ? Math.sin(Math.PI * Math.max(0, Math.min(1, (this.pulseEnd - this.t) / PULSE_DEFAULT_DURATION_S)))
      : 0;

    const q = [
      0.22 * Math.sin(phase * 0.55) + (this.eeDes[1] * 1.1),
      0.38 + 0.25 * Math.sin(phase * 0.42 + 0.5) + (0.44 - this.eeDes[2]) * 0.8,
      -0.15 + 0.18 * Math.cos(phase * 0.6),
      1.35 + 0.35 * Math.sin(phase * 0.48 + 1.1) + (this.eeDes[0] - 0.46) * 0.9,
      0.12 * Math.sin(phase * 0.75),
      0.88 + 0.32 * Math.cos(phase * 0.52),
      -0.3 + 0.25 * Math.sin(phase * 0.9),
    ];

    const dq = isActive
      ? [
          0.12 * Math.cos(phase * 0.55),
          0.11 * Math.cos(phase * 0.42 + 0.5),
          -0.11 * Math.sin(phase * 0.6),
          0.17 * Math.cos(phase * 0.48 + 1.1),
          0.09 * Math.cos(phase * 0.75),
          -0.16 * Math.sin(phase * 0.52),
          0.22 * Math.cos(phase * 0.9),
        ]
      : [0, 0, 0, 0, 0, 0, 0];

    // Forward kinematics chain for realistic 3D capsule articulation
    const linkNames = info.spec.link_names;
    const linkPoses: Record<string, LinkPose> = {};
    let curPos: [number, number, number] = [0, 0, 0];
    let curQuat: readonly [number, number, number, number] = [0, 0, 0, 1];

    const jointAxes: readonly Vec3[] = [
      [0, 0, 1],
      [0, 1, 0],
      [0, 0, 1],
      [0, 1, 0],
      [0, 0, 1],
      [0, 1, 0],
      [0, 0, 1],
    ];

    for (let i = 0; i < linkNames.length; i += 1) {
      const name = linkNames[i] ?? `link_${i}`;
      if (i > 0) {
        const axis = jointAxes[i - 1] ?? [0, 0, 1];
        const angle = q[i - 1] ?? 0;
        const rot = quatFromAxisAngle(axis[0], axis[1], axis[2], angle);
        curQuat = quatMultiply(curQuat, rot);
      }
      linkPoses[name] = {
        pos: [curPos[0], curPos[1], curPos[2]],
        quat_xyzw: curQuat,
      };
      const len = MOCK_LINK_LENGTHS[i] ?? 0.1;
      const stepVec = rotateVecByQuat([0, 0, len], curQuat);
      curPos = [
        curPos[0] + stepVec[0],
        curPos[1] + stepVec[1],
        curPos[2] + stepVec[2],
      ];
    }

    const eePos: Vec3 = [curPos[0], curPos[1], curPos[2]];

    // Compute drag/pulse force
    let forceActive = false;
    let forceLink = info.spec.ee_link;
    let forceRole = "tcp";
    let originWorld: Vec3 = eePos;
    let forceWorld: Vec3 = [0, 0, 0];
    let magN = 0;

    if (this.dragActive && isActive) {
      const pose = linkPoses[this.dragLink] ?? linkPoses[info.spec.ee_link];
      const hitWorldOffset = pose
        ? rotateVecByQuat(this.dragHitLocal, pose.quat_xyzw)
        : [0, 0, 0] as const;
      originWorld = pose
        ? [
            pose.pos[0] + hitWorldOffset[0],
            pose.pos[1] + hitWorldOffset[1],
            pose.pos[2] + hitWorldOffset[2],
          ]
        : eePos;
      const fx = DRAG_SPRING_K * (this.dragTargetWorld[0] - originWorld[0]);
      const fy = DRAG_SPRING_K * (this.dragTargetWorld[1] - originWorld[1]);
      const fz = DRAG_SPRING_K * (this.dragTargetWorld[2] - originWorld[2]);
      const rawMag = Math.hypot(fx, fy, fz);
      const scale = rawMag > DRAG_MAX_FORCE_N ? DRAG_MAX_FORCE_N / rawMag : 1;
      forceWorld = [fx * scale, fy * scale, fz * scale];
      magN = Math.min(rawMag, DRAG_MAX_FORCE_N);
      forceActive = true;
      forceLink = this.dragLink;
      forceRole = this.dragLink === info.spec.ee_link ? "tcp" : "body";
    } else if (pulseOn) {
      forceActive = true;
      forceRole = this.pulseRole;
      forceLink =
        this.pulseRole === "tcp"
          ? info.spec.ee_link
          : (linkNames[4] ?? info.spec.ee_link);
      const pose = linkPoses[forceLink];
      originWorld = pose ? pose.pos : eePos;
      magN = this.pulseForceN * pulseEnvelope;
      forceWorld = [magN * 0.85, magN * 0.45, -magN * 0.25];
    }

    const disturbFactor = forceActive ? magN / 20.0 : 0;
    const isFull = this.variant === "full";
    const isCbf = this.variant === "full" || this.variant === "cbf_qp" || this.variant === "smc_cbf_qp";

    const tauLim = info.spec.tau_lim;
    const tauCmd = tauLim.map((lim, idx) => {
      if (!isActive) return 0;
      const base =
        idx === 1
          ? 0.56 * lim
          : idx === 3
            ? 0.62 * lim
            : idx === 5
              ? 0.48 * lim
              : 0.25 * lim;
      const wave = 0.22 * lim * Math.sin(phase * (0.7 + idx * 0.17) + idx);
      const ext = disturbFactor * 0.28 * lim * (idx % 2 === 0 ? 1 : -1);
      const raw = base + wave + ext;
      return Math.max(-lim, Math.min(lim, raw));
    });

    const cbfMask = tauCmd.map((tau, idx) => {
      if (!isCbf || !isActive) return false;
      const ratio = Math.abs(tau) / (tauLim[idx] ?? 1);
      return ratio > 0.72 || (idx === 3 && disturbFactor > 0.35);
    });
    const cbfCount = cbfMask.filter(Boolean).length;

    const minH = isCbf
      ? Math.max(0.06, 0.34 - 0.18 * disturbFactor - 0.08 * Math.abs(Math.sin(phase * 0.7)))
      : 0.12 - 0.25 * disturbFactor - 0.08 * Math.sin(phase * 0.6);

    const posErrM = Math.hypot(
      eePos[0] - this.eeDes[0],
      eePos[1] - this.eeDes[1],
      eePos[2] - this.eeDes[2],
    );
    const oriErrRad = 0.035 + 0.025 * Math.abs(Math.sin(phase * 0.65)) + 0.06 * disturbFactor;
    const maxAbsTau = Math.max(...tauCmd.map((v) => Math.abs(v)));
    const qpBypassed = isCbf && cbfCount === 0;

    return {
      t_s: phase,
      state: this.state,
      robot: info.robot,
      variant: this.variant,
      q,
      dq,
      q_ref: q.map((val, i) => val - 0.03 * Math.sin(phase + i)),
      tau_cmd: tauCmd,
      tau_lim: tauLim,
      link_poses: linkPoses,
      ee_pos: eePos,
      ee_des: [...this.eeDes],
      ee_pos_err_m: posErrM,
      ee_ori_err_rad: oriErrRad,
      wrench_tcp:
        forceActive && forceRole === "tcp"
          ? [forceWorld[0], forceWorld[1], forceWorld[2], 0, 0, 0]
          : [0, 0, 0, 0, 0, 0],
      drag_force: {
        active: forceActive,
        link_name: forceLink,
        role: forceRole,
        origin_world: originWorld,
        force_world: forceWorld,
        mag_n: magN,
      },
      metrics: {
        min_h: minH,
        max_abs_r: 0.045 + 0.03 * Math.abs(Math.sin(phase * 1.1)) + 0.09 * disturbFactor,
        nn_weight_norm: isFull ? 2.4 + 0.65 * (1 - Math.exp(-phase * 0.12)) + 0.3 * disturbFactor : 0,
        max_ddq_diff: cbfCount > 0 ? 1.8 + 3.4 * disturbFactor : 0.02,
        max_torque_slack: cbfCount > 0 ? 0.002 + 0.014 * disturbFactor : 0,
        qp_time_us: qpBypassed ? 12 : 68 + 24 * Math.abs(Math.sin(phase * 2.1)),
        ctrl_time_us: 124 + 32 * Math.abs(Math.cos(phase * 1.7)),
        max_abs_tau: maxAbsTau,
        tcp_force_n: forceActive && forceRole === "tcp" ? magN : 0.15 * Math.abs(Math.sin(phase)),
        max_abs_ah: 0.18 + 0.42 * disturbFactor + 0.12 * Math.abs(Math.sin(phase * 0.9)),
        max_w_hat: isFull ? 1.15 + 0.85 * disturbFactor : 0,
        max_abs_do: isFull ? 0.42 + 1.45 * disturbFactor : 0,
        max_robust_margin: isFull ? 0.28 + 0.22 * disturbFactor : 0.05,
        cbf_active_mask: cbfMask,
        cbf_active_count: cbfCount,
        qp_bypassed: qpBypassed,
        qp_status: !isCbf ? "OFF" : qpBypassed ? "BYPASS" : "SOLVED",
      },
      recording: {
        active: this.recordingActive,
        samples: this.recordingSamples,
        path: this.recordingActive ? "logs/mock_session.csv" : "",
      },
      fault_reason: this.faultReason,
    };
  }
}
