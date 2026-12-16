import { useEffect, useMemo, useRef, useState } from "react";
import { useFrame, useThree, type ThreeEvent } from "@react-three/fiber";
import * as THREE from "three";
import type { TelemetryFrame, Vec3 } from "../../types/telemetry";

interface TargetMarkerProps {
  readonly frameRef: React.MutableRefObject<TelemetryFrame | null>;
  readonly interactive: boolean;
  readonly onDraggingChange: (dragging: boolean) => void;
  readonly onSetTarget: (eePos: Vec3) => void;
}

const WORKSPACE_XY_LIMIT = 0.85;
const WORKSPACE_Z_MIN = 0.05;
const WORKSPACE_Z_MAX = 1.05;
const SEND_INTERVAL_MS = 33;

function clampTarget(v: THREE.Vector3): Vec3 {
  return [
    Math.max(-WORKSPACE_XY_LIMIT, Math.min(WORKSPACE_XY_LIMIT, v.x)),
    Math.max(-WORKSPACE_XY_LIMIT, Math.min(WORKSPACE_XY_LIMIT, v.y)),
    Math.max(WORKSPACE_Z_MIN, Math.min(WORKSPACE_Z_MAX, v.z)),
  ];
}

export function TargetMarker({
  frameRef,
  interactive,
  onDraggingChange,
  onSetTarget,
}: TargetMarkerProps) {
  const { camera, gl } = useThree();
  const desGroupRef = useRef<THREE.Group>(null);
  const liveGroupRef = useRef<THREE.Group>(null);
  const errorLineGeo = useMemo(() => new THREE.BufferGeometry(), []);
  const errorLinePositions = useMemo(() => new Float32Array(6), []);

  const [hovered, setHovered] = useState(false);
  const draggingRef = useRef(false);
  const dragPlaneRef = useRef(new THREE.Plane());
  const localDesRef = useRef(new THREE.Vector3(0.45, 0, 0.45));
  const lastSentAtRef = useRef(0);

  const raycaster = useMemo(() => new THREE.Raycaster(), []);
  const pointerNdc = useMemo(() => new THREE.Vector2(), []);
  const planeHit = useMemo(() => new THREE.Vector3(), []);
  const camDir = useMemo(() => new THREE.Vector3(), []);

  useEffect(() => {
    errorLineGeo.setAttribute(
      "position",
      new THREE.BufferAttribute(errorLinePositions, 3),
    );
    return () => {
      errorLineGeo.dispose();
    };
  }, [errorLineGeo, errorLinePositions]);

  useEffect(() => {
    const dom = gl.domElement;

    const handleMove = (event: PointerEvent) => {
      if (!draggingRef.current) return;
      const rect = dom.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;

      pointerNdc.set(
        ((event.clientX - rect.left) / rect.width) * 2 - 1,
        -((event.clientY - rect.top) / rect.height) * 2 + 1,
      );
      raycaster.setFromCamera(pointerNdc, camera);
      if (raycaster.ray.intersectPlane(dragPlaneRef.current, planeHit)) {
        const clamped = clampTarget(planeHit);
        localDesRef.current.set(clamped[0], clamped[1], clamped[2]);
        const now = performance.now();
        if (now - lastSentAtRef.current >= SEND_INTERVAL_MS) {
          lastSentAtRef.current = now;
          onSetTarget(clamped);
        }
      }
    };

    const endDrag = () => {
      if (!draggingRef.current) return;
      draggingRef.current = false;
      onDraggingChange(false);
      const clamped = clampTarget(localDesRef.current);
      onSetTarget(clamped);
    };

    window.addEventListener("pointermove", handleMove);
    window.addEventListener("pointerup", endDrag);
    window.addEventListener("pointercancel", endDrag);
    window.addEventListener("blur", endDrag);
    return () => {
      window.removeEventListener("pointermove", handleMove);
      window.removeEventListener("pointerup", endDrag);
      window.removeEventListener("pointercancel", endDrag);
      window.removeEventListener("blur", endDrag);
    };
  }, [camera, gl.domElement, onDraggingChange, onSetTarget, planeHit, pointerNdc, raycaster]);

  const handlePointerDown = (event: ThreeEvent<PointerEvent>) => {
    if (!interactive || event.button !== 0 || event.altKey || event.ctrlKey || event.shiftKey) {
      return;
    }
    event.stopPropagation();

    const frame = frameRef.current;
    if (frame) {
      localDesRef.current.set(frame.ee_des[0], frame.ee_des[1], frame.ee_des[2]);
    }
    camera.getWorldDirection(camDir);
    dragPlaneRef.current.setFromNormalAndCoplanarPoint(camDir, localDesRef.current);
    draggingRef.current = true;
    onDraggingChange(true);
  };

  useFrame(({ clock }) => {
    const frame = frameRef.current;
    const desGroup = desGroupRef.current;
    const liveGroup = liveGroupRef.current;
    if (!frame || !desGroup || !liveGroup) return;

    if (draggingRef.current) {
      desGroup.position.copy(localDesRef.current);
    } else {
      desGroup.position.set(frame.ee_des[0], frame.ee_des[1], frame.ee_des[2]);
      localDesRef.current.set(frame.ee_des[0], frame.ee_des[1], frame.ee_des[2]);
    }

    const pulse = 1 + 0.06 * Math.sin(clock.getElapsedTime() * 3.2);
    desGroup.scale.setScalar(hovered || draggingRef.current ? 1.18 : pulse);

    liveGroup.position.set(frame.ee_pos[0], frame.ee_pos[1], frame.ee_pos[2]);

    const attr = errorLineGeo.getAttribute("position") as THREE.BufferAttribute | undefined;
    if (attr) {
      errorLinePositions[0] = frame.ee_pos[0];
      errorLinePositions[1] = frame.ee_pos[1];
      errorLinePositions[2] = frame.ee_pos[2];
      errorLinePositions[3] = desGroup.position.x;
      errorLinePositions[4] = desGroup.position.y;
      errorLinePositions[5] = desGroup.position.z;
      attr.needsUpdate = true;
    }
  });

  return (
    <group>
      {/* Desired EE target marker */}
      <group
        ref={desGroupRef}
        onPointerDown={handlePointerDown}
        onPointerOver={(e) => {
          if (!interactive) return;
          e.stopPropagation();
          setHovered(true);
        }}
        onPointerOut={() => setHovered(false)}
      >
        <mesh>
          <sphereGeometry args={[0.048, 18, 18]} />
          <meshBasicMaterial transparent opacity={0} depthWrite={false} />
        </mesh>
        <mesh raycast={() => null}>
          <sphereGeometry args={[0.034, 20, 20]} />
          <meshStandardMaterial
            color={hovered ? "#34d399" : "#10b981"}
            emissive="#10b981"
            emissiveIntensity={hovered ? 1.0 : 0.5}
            wireframe
          />
        </mesh>
        <mesh raycast={() => null}>
          <sphereGeometry args={[0.033, 20, 20]} />
          <meshStandardMaterial
            color={hovered ? "#34d399" : "#10b981"}
            emissive="#10b981"
            emissiveIntensity={hovered ? 0.55 : 0.2}
            transparent
            opacity={hovered ? 0.28 : 0.12}
            depthWrite={false}
          />
        </mesh>
        <mesh raycast={() => null}>
          <sphereGeometry args={[0.009, 14, 14]} />
          <meshStandardMaterial
            color="#6ee7b7"
            emissive="#10b981"
            emissiveIntensity={0.8}
          />
        </mesh>
      </group>

      {/* Live EE marker */}
      <group ref={liveGroupRef}>
        <mesh>
          <octahedronGeometry args={[0.017, 0]} />
          <meshStandardMaterial
            color="#38bdf8"
            emissive="#38bdf8"
            emissiveIntensity={0.75}
            roughness={0.2}
            metalness={0.4}
          />
        </mesh>
      </group>

      {/* Connector between live EE and desired target */}
      <lineSegments geometry={errorLineGeo}>
        <lineBasicMaterial color="#38bdf8" transparent opacity={0.55} />
      </lineSegments>
    </group>
  );
}
