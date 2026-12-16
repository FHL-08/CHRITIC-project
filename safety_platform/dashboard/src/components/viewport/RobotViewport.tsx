import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useThree } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import * as THREE from "three";
import { AlertTriangle, Crosshair } from "lucide-react";
import type {
  ClientCommand,
  RobotSpec,
  TelemetryFrame,
  Vec3,
} from "../../types/telemetry";
import { ForceArrow } from "./ForceArrow";
import { RobotModel } from "./RobotModel";
import { TargetMarker } from "./TargetMarker";

interface RobotViewportProps {
  readonly spec: RobotSpec | null;
  readonly mode: string;
  readonly frame: TelemetryFrame | null;
  readonly frameRef: React.MutableRefObject<TelemetryFrame | null>;
  readonly onCommand: (cmd: ClientCommand) => void;
}

type CameraPreset = "iso" | "front" | "side" | "top";

const CAMERA_PRESETS: Readonly<
  Record<CameraPreset, { readonly pos: Vec3; readonly target: Vec3 }>
> = {
  iso: { pos: [1.18, -1.08, 0.94], target: [0.18, 0.0, 0.42] },
  front: { pos: [1.45, 0.0, 0.52], target: [0.15, 0.0, 0.42] },
  side: { pos: [0.22, -1.45, 0.52], target: [0.22, 0.0, 0.42] },
  top: { pos: [0.25, -0.02, 1.75], target: [0.25, 0.0, 0.35] },
};

const TARGET_NUDGE_M = 0.02;

function BaseAxesTriad() {
  const axisLen = 0.2;
  const r = 0.004;
  return (
    <group position={[0, 0, 0.002]}>
      {/* +X Red */}
      <mesh position={[axisLen * 0.5, 0, 0]} rotation={[0, 0, -Math.PI / 2]}>
        <cylinderGeometry args={[r, r, axisLen, 10]} />
        <meshBasicMaterial color="#ef4444" />
      </mesh>
      {/* +Y Green */}
      <mesh position={[0, axisLen * 0.5, 0]}>
        <cylinderGeometry args={[r, r, axisLen, 10]} />
        <meshBasicMaterial color="#10b981" />
      </mesh>
      {/* +Z Blue */}
      <mesh position={[0, 0, axisLen * 0.5]} rotation={[Math.PI / 2, 0, 0]}>
        <cylinderGeometry args={[r, r, axisLen, 10]} />
        <meshBasicMaterial color="#38bdf8" />
      </mesh>
    </group>
  );
}

interface CameraControllerProps {
  readonly preset: CameraPreset;
  readonly presetTick: number;
  readonly orbitEnabled: boolean;
}

function CameraController({
  preset,
  presetTick,
  orbitEnabled,
}: CameraControllerProps) {
  const { camera } = useThree();
  const controlsRef = useRef<OrbitControlsImpl>(null);

  useEffect(() => {
    camera.up.set(0, 0, 1);
    const cfg = CAMERA_PRESETS[preset];
    camera.position.set(cfg.pos[0], cfg.pos[1], cfg.pos[2]);
    if (controlsRef.current) {
      controlsRef.current.target.set(cfg.target[0], cfg.target[1], cfg.target[2]);
      controlsRef.current.update();
    } else {
      camera.lookAt(cfg.target[0], cfg.target[1], cfg.target[2]);
    }
  }, [camera, preset, presetTick]);

  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      enabled={orbitEnabled}
      enableDamping
      dampingFactor={0.08}
      minDistance={0.45}
      maxDistance={4.0}
      maxPolarAngle={Math.PI * 0.49}
      mouseButtons={{
        LEFT: THREE.MOUSE.ROTATE,
        MIDDLE: THREE.MOUSE.DOLLY,
        RIGHT: THREE.MOUSE.ROTATE,
      }}
    />
  );
}

export function RobotViewport({
  spec,
  mode,
  frame,
  frameRef,
  onCommand,
}: RobotViewportProps) {
  const [orbitEnabled, setOrbitEnabled] = useState(true);
  const [preset, setPreset] = useState<CameraPreset>("iso");
  const [presetTick, setPresetTick] = useState(0);
  const [showTargetEditor, setShowTargetEditor] = useState(false);
  const [draftTarget, setDraftTarget] = useState<[string, string, string]>([
    "0.460",
    "0.000",
    "0.440",
  ]);

  const simMode = mode === "sim";

  const handleDraggingChange = useCallback((dragging: boolean) => {
    setOrbitEnabled(!dragging);
  }, []);

  const handleDragForce = useCallback(
    (
      active: boolean,
      linkName?: string,
      hitLocal?: Vec3,
      targetWorld?: Vec3,
    ) => {
      onCommand({
        type: "drag_force",
        active,
        link_name: linkName,
        hit_local: hitLocal,
        target_world: targetWorld,
      });
    },
    [onCommand],
  );

  const handleSetTarget = useCallback(
    (eePos: Vec3) => {
      onCommand({ type: "set_target", ee_pos: eePos });
      setDraftTarget([
        eePos[0].toFixed(3),
        eePos[1].toFixed(3),
        eePos[2].toFixed(3),
      ]);
    },
    [onCommand],
  );

  const openTargetEditor = () => {
    if (!showTargetEditor && frame) {
      setDraftTarget([
        frame.ee_des[0].toFixed(3),
        frame.ee_des[1].toFixed(3),
        frame.ee_des[2].toFixed(3),
      ]);
    }
    setShowTargetEditor((prev) => !prev);
  };

  const applyDraftTarget = (nextDraft: [string, string, string]) => {
    const x = Number.parseFloat(nextDraft[0]);
    const y = Number.parseFloat(nextDraft[1]);
    const z = Number.parseFloat(nextDraft[2]);
    if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
      onCommand({ type: "set_target", ee_pos: [x, y, z] });
    }
  };

  const nudgeAxis = (axisIdx: 0 | 1 | 2, delta: number) => {
    const cur = frame?.ee_des ?? [0.46, 0, 0.44];
    const next: [number, number, number] = [cur[0], cur[1], cur[2]];
    next[axisIdx] = Number((next[axisIdx] + delta).toFixed(3));
    handleSetTarget(next);
  };

  const dragForce = frame?.drag_force;
  const forceRoleUpper = useMemo(() => {
    if (!dragForce?.active) return "";
    return dragForce.role.toLowerCase() === "tcp" ? "TCP" : "BODY";
  }, [dragForce?.active, dragForce?.role]);

  const showFaultBanner =
    frame && (frame.state === "FAULT" || frame.state === "ESTOP") && frame.fault_reason;

  return (
    <section
      className="viewport-panel"
      onContextMenu={(e) => e.preventDefault()}
    >
      {/* Fault / E-Stop reason banner */}
      {showFaultBanner && (
        <div className="fault-banner" role="alert">
          <AlertTriangle size={14} />
          <span>
            {frame.state}: {frame.fault_reason}
          </span>
        </div>
      )}

      {/* Top-Left Camera & Target Controls */}
      <div className="viewport-hud-top-left">
        <div className="viewport-hud-row">
          {(["iso", "front", "side", "top"] as const).map((p) => (
            <button
              key={p}
              type="button"
              className="btn btn-sm"
              style={
                preset === p
                  ? { borderColor: "#38bdf8", color: "#38bdf8" }
                  : undefined
              }
              onClick={() => {
                setPreset(p);
                setPresetTick((n) => n + 1);
              }}
            >
              {p.toUpperCase()}
            </button>
          ))}
          <button
            type="button"
            className="btn btn-sm"
            style={
              showTargetEditor
                ? { borderColor: "#10b981", color: "#34d399" }
                : undefined
            }
            onClick={openTargetEditor}
          >
            <Crosshair size={12} />
            <span>EE Target</span>
          </button>
        </div>

        {showTargetEditor && (
          <div className="target-popover">
            <div className="target-popover-header">
              <span>EE Target (m)</span>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => applyDraftTarget(draftTarget)}
              >
                Set
              </button>
            </div>
            {(
              [
                { idx: 0 as const, label: "X", color: "#f87171" },
                { idx: 1 as const, label: "Y", color: "#34d399" },
                { idx: 2 as const, label: "Z", color: "#38bdf8" },
              ] as const
            ).map(({ idx, label, color }) => (
              <div key={label} className="target-axis-row">
                <span className="target-axis-label" style={{ color }}>
                  {label}
                </span>
                <button
                  type="button"
                  className="nudge-btn"
                  onClick={() => nudgeAxis(idx, -TARGET_NUDGE_M)}
                >
                  −
                </button>
                <input
                  type="number"
                  step="0.01"
                  className="target-num-input"
                  value={draftTarget[idx]}
                  onChange={(e) => {
                    const next: [string, string, string] = [...draftTarget];
                    next[idx] = e.target.value;
                    setDraftTarget(next);
                  }}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      applyDraftTarget(draftTarget);
                    }
                  }}
                />
                <button
                  type="button"
                  className="nudge-btn"
                  onClick={() => nudgeAxis(idx, TARGET_NUDGE_M)}
                >
                  +
                </button>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Top-Right Active Force Badge (TCP vs BODY) */}
      <div className="viewport-hud-top-right">
        {dragForce?.active && (
          <div
            className={`hud-pill ${
              forceRoleUpper === "TCP" ? "hud-pill-tcp" : "hud-pill-body"
            }`}
            data-testid="force-role-badge"
          >
            <span>{forceRoleUpper}</span>
            <span className="mono">{dragForce.mag_n.toFixed(1)} N</span>
            <span style={{ opacity: 0.75 }}>{dragForce.link_name}</span>
          </div>
        )}
      </div>

      {/* Bottom-Left Live EE Coordinates & Sim Clock */}
      <div className="viewport-hud-bottom-left">
        {frame && (
          <>
            <div className="hud-pill mono">
              <span style={{ color: "#38bdf8" }}>EE</span>
              <span>
                {frame.ee_pos[0].toFixed(3)}, {frame.ee_pos[1].toFixed(3)},{" "}
                {frame.ee_pos[2].toFixed(3)} m
              </span>
            </div>
            <div className="hud-pill mono">
              <span style={{ color: "#10b981" }}>DES</span>
              <span>
                {frame.ee_des[0].toFixed(3)}, {frame.ee_des[1].toFixed(3)},{" "}
                {frame.ee_des[2].toFixed(3)} m
              </span>
            </div>
            <div className="hud-pill mono">
              <span>t = {frame.t_s.toFixed(2)} s</span>
            </div>
          </>
        )}
      </div>

      {/* Three.js Z-up Scene */}
      <Canvas
        shadows
        dpr={[1, 2]}
        camera={{
          position: [1.18, -1.08, 0.94],
          fov: 38,
          near: 0.02,
          far: 25,
          up: [0, 0, 1],
        }}
        gl={{ antialias: true, powerPreference: "high-performance" }}
      >
        <ambientLight intensity={0.48} />
        <hemisphereLight args={["#dbeafe", "#0f172a", 0.55]} />
        <directionalLight
          position={[2.2, -1.8, 3.2]}
          intensity={1.35}
          castShadow
          shadow-mapSize-width={1024}
          shadow-mapSize-height={1024}
        />
        <directionalLight position={[-2.0, 2.2, 1.5]} intensity={0.45} color="#bae6fd" />

        {/* Metric Ground Grid in XY plane (Z=0) */}
        <gridHelper
          args={[2.4, 24, "#263a57", "#142033"]}
          rotation={[Math.PI / 2, 0, 0]}
          position={[0, 0, 0]}
        />
        <mesh position={[0, 0, -0.002]} receiveShadow>
          <circleGeometry args={[1.25, 48]} />
          <meshStandardMaterial
            color="#0b111b"
            roughness={0.92}
            metalness={0.05}
          />
        </mesh>

        <BaseAxesTriad />

        {spec && (
          <RobotModel
            key={spec.ee_link + spec.urdf_url}
            spec={spec}
            frameRef={frameRef}
            simMode={simMode}
            onDraggingChange={handleDraggingChange}
            onDragForce={handleDragForce}
          />
        )}

        <TargetMarker
          frameRef={frameRef}
          interactive={simMode}
          onDraggingChange={handleDraggingChange}
          onSetTarget={handleSetTarget}
        />

        <ForceArrow frameRef={frameRef} />

        <CameraController
          preset={preset}
          presetTick={presetTick}
          orbitEnabled={orbitEnabled}
        />
      </Canvas>
    </section>
  );
}
