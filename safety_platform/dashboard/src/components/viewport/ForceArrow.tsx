import { useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import { FORCE_COLOR_MAX_N, type TelemetryFrame } from "../../types/telemetry";

interface ForceArrowProps {
  readonly frameRef: React.MutableRefObject<TelemetryFrame | null>;
}

const COLOR_LOW = new THREE.Color("#10b981");
const COLOR_MID = new THREE.Color("#f59e0b");
const COLOR_HIGH = new THREE.Color("#ef4444");
const UP_AXIS = new THREE.Vector3(0, 1, 0);

const MIN_FORCE_VISIBLE_N = 0.05;
const MIN_ARROW_LEN_M = 0.08;
const MAX_ARROW_EXTRA_M = 0.34;
const HEAD_LENGTH_M = 0.055;

export function ForceArrow({ frameRef }: ForceArrowProps) {
  const rootRef = useRef<THREE.Group>(null);
  const shaftRef = useRef<THREE.Mesh>(null);
  const headRef = useRef<THREE.Mesh>(null);
  const anchorRef = useRef<THREE.Mesh>(null);

  const dirVec = useMemo(() => new THREE.Vector3(), []);
  const quat = useMemo(() => new THREE.Quaternion(), []);
  const color = useMemo(() => new THREE.Color(), []);

  const shaftMat = useMemo(
    () =>
      new THREE.MeshStandardMaterial({
        color: "#10b981",
        emissive: "#10b981",
        emissiveIntensity: 0.55,
        roughness: 0.3,
        metalness: 0.2,
      }),
    [],
  );

  const headMat = useMemo(
    () =>
      new THREE.MeshStandardMaterial({
        color: "#10b981",
        emissive: "#10b981",
        emissiveIntensity: 0.7,
        roughness: 0.25,
        metalness: 0.2,
      }),
    [],
  );

  useFrame(() => {
    const root = rootRef.current;
    const shaft = shaftRef.current;
    const head = headRef.current;
    const anchor = anchorRef.current;
    if (!root || !shaft || !head || !anchor) return;

    const df = frameRef.current?.drag_force;
    if (!df || !df.active || df.mag_n < MIN_FORCE_VISIBLE_N) {
      root.visible = false;
      return;
    }

    const [fx, fy, fz] = df.force_world;
    const lenRaw = Math.hypot(fx, fy, fz);
    if (lenRaw < 1e-6) {
      root.visible = false;
      return;
    }

    root.visible = true;
    const [ox, oy, oz] = df.origin_world;
    root.position.set(ox, oy, oz);

    dirVec.set(fx / lenRaw, fy / lenRaw, fz / lenRaw);
    quat.setFromUnitVectors(UP_AXIS, dirVec);
    root.quaternion.copy(quat);

    const ratio = Math.min(1, Math.max(0, df.mag_n / FORCE_COLOR_MAX_N));
    const totalLen = MIN_ARROW_LEN_M + MAX_ARROW_EXTRA_M * ratio;
    const shaftLen = Math.max(0.02, totalLen - HEAD_LENGTH_M);

    shaft.scale.set(1, shaftLen, 1);
    shaft.position.set(0, shaftLen * 0.5, 0);
    head.position.set(0, shaftLen + HEAD_LENGTH_M * 0.5, 0);

    if (ratio < 0.5) {
      color.copy(COLOR_LOW).lerp(COLOR_MID, ratio * 2);
    } else {
      color.copy(COLOR_MID).lerp(COLOR_HIGH, (ratio - 0.5) * 2);
    }

    shaftMat.color.copy(color);
    shaftMat.emissive.copy(color);
    headMat.color.copy(color);
    headMat.emissive.copy(color);
  });

  return (
    <group ref={rootRef} visible={false}>
      <mesh ref={anchorRef} material={headMat} raycast={() => null}>
        <sphereGeometry args={[0.014, 16, 16]} />
      </mesh>
      <mesh ref={shaftRef} material={shaftMat} raycast={() => null}>
        <cylinderGeometry args={[0.007, 0.007, 1, 14]} />
      </mesh>
      <mesh ref={headRef} material={headMat} raycast={() => null}>
        <coneGeometry args={[0.02, HEAD_LENGTH_M, 18]} />
      </mesh>
    </group>
  );
}
