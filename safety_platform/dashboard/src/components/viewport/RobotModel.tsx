import { useEffect, useMemo, useRef, useState } from "react";
import { useFrame, useThree, type ThreeEvent } from "@react-three/fiber";
import * as THREE from "three";
import { ColladaLoader } from "three/examples/jsm/loaders/ColladaLoader.js";
import { STLLoader } from "three/examples/jsm/loaders/STLLoader.js";
import type {
  LinkVisualSpec,
  RobotSpec,
  TelemetryFrame,
  Vec3,
} from "../../types/telemetry";

interface RobotModelProps {
  readonly spec: RobotSpec;
  readonly frameRef: React.MutableRefObject<TelemetryFrame | null>;
  readonly simMode: boolean;
  readonly onDraggingChange: (dragging: boolean) => void;
  readonly onDragForce: (
    active: boolean,
    linkName?: string,
    hitLocal?: Vec3,
    targetWorld?: Vec3,
  ) => void;
}

const meshCache = new Map<string, Promise<THREE.Object3D | null>>();

const DRAG_SEND_INTERVAL_MS = 16;
const CAPSULE_RADIUS_BASE = 0.036;
const CAPSULE_RADIUS_TIP = 0.022;
const UP_VEC = new THREE.Vector3(0, 1, 0);

function stripLightsAndCameras(root: THREE.Object3D): void {
  const toRemove: THREE.Object3D[] = [];
  root.traverse((obj) => {
    if (
      obj instanceof THREE.Light ||
      obj instanceof THREE.Camera ||
      obj instanceof THREE.Line ||
      obj instanceof THREE.LineSegments ||
      obj instanceof THREE.Points
    ) {
      // Remove embedded CAD lights, cameras, and LineSegments (Three.js Raycaster
      // defaults Line.threshold to 1.0 m, causing Collada LineSegments to hijack clicks
      // across the entire viewport; .clone(true) drops instance raycast overrides).
      toRemove.push(obj);
      return;
    }
    if (obj instanceof THREE.Mesh) {
      obj.castShadow = true;
      obj.receiveShadow = true;
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      const nextMats = mats.map((mat) => {
        if (mat instanceof THREE.MeshStandardMaterial) {
          return mat.clone();
        }
        if (mat instanceof THREE.MeshPhongMaterial || mat instanceof THREE.MeshLambertMaterial) {
          return new THREE.MeshStandardMaterial({
            color: mat.color.clone(),
            roughness: 0.42,
            metalness: 0.28,
            map: mat.map ?? null,
          });
        }
        return new THREE.MeshStandardMaterial({
          color: "#cbd5e1",
          roughness: 0.4,
          metalness: 0.35,
        });
      });
      obj.material = Array.isArray(obj.material) ? nextMats : (nextMats[0] ?? obj.material);
    }
  });
  for (const node of toRemove) {
    node.parent?.remove(node);
  }
}

async function loadVisualMesh(url: string): Promise<THREE.Object3D | null> {
  if (!url) return null;
  const cached = meshCache.get(url);
  if (cached) {
    const template = await cached;
    return template ? template.clone(true) : null;
  }

  const promise = (async (): Promise<THREE.Object3D | null> => {
    const lower = url.toLowerCase();
    try {
      if (lower.endsWith(".dae")) {
        const res = await fetch(url);
        if (!res.ok) return null;
        const rawXml = await res.text();
        // URDF link frames are already Z-up; keep Collada vertices untouched without Z_UP->Y_UP rotation
        const normalizedXml = rawXml.replace(
          /<up_axis>\s*Z_UP\s*<\/up_axis>/gi,
          "<up_axis>Y_UP</up_axis>",
        );
        const baseDir = url.substring(0, url.lastIndexOf("/") + 1);
        const loader = new ColladaLoader();
        const collada = loader.parse(normalizedXml, baseDir);
        const scene = collada.scene;
        scene.rotation.set(0, 0, 0);
        stripLightsAndCameras(scene);
        return scene;
      }

      if (lower.endsWith(".stl")) {
        const res = await fetch(url);
        if (!res.ok) return null;
        const buffer = await res.arrayBuffer();
        const loader = new STLLoader();
        const geometry = loader.parse(buffer);
        geometry.computeVertexNormals();
        const material = new THREE.MeshStandardMaterial({
          color: "#cbd5e1",
          roughness: 0.38,
          metalness: 0.35,
        });
        const mesh = new THREE.Mesh(geometry, material);
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        return mesh;
      }

      return null;
    } catch {
      return null;
    }
  })();

  meshCache.set(url, promise);
  const result = await promise;
  return result ? result.clone(true) : null;
}

interface LinkVisualNodeProps {
  readonly visual: LinkVisualSpec;
  readonly onLoaded: (ok: boolean) => void;
}

function LinkVisualNode({ visual, onLoaded }: LinkVisualNodeProps) {
  const [object, setObject] = useState<THREE.Object3D | null>(null);

  useEffect(() => {
    let active = true;
    void loadVisualMesh(visual.mesh_url).then((loaded) => {
      if (!active) return;
      setObject(loaded);
      onLoaded(loaded !== null);
    });
    return () => {
      active = false;
    };
  }, [visual.mesh_url, onLoaded]);

  const rotation = useMemo(() => {
    const [r, p, y] = visual.origin_rpy;
    // URDF RPY is extrinsic XYZ = intrinsic ZYX
    return new THREE.Euler(r, p, y, "ZYX");
  }, [visual.origin_rpy]);

  if (!object) return null;

  return (
    <primitive
      object={object}
      position={[visual.origin_xyz[0], visual.origin_xyz[1], visual.origin_xyz[2]]}
      rotation={rotation}
      scale={[visual.scale[0], visual.scale[1], visual.scale[2]]}
    />
  );
}

interface LinkNodeProps {
  readonly linkName: string;
  readonly linkIndex: number;
  readonly totalLinks: number;
  readonly visuals: readonly LinkVisualSpec[];
  readonly draggable: boolean;
  readonly registerGroup: (name: string, group: THREE.Group | null) => void;
  readonly registerCapsule: (name: string, mesh: THREE.Mesh | null) => void;
  readonly registerHalo: (jointIdx: number, mesh: THREE.Mesh | null) => void;
  readonly onLinkPointerDown: (linkName: string, event: ThreeEvent<PointerEvent>) => void;
}

function LinkNode({
  linkName,
  linkIndex,
  totalLinks,
  visuals,
  draggable,
  registerGroup,
  registerCapsule,
  registerHalo,
  onLinkPointerDown,
}: LinkNodeProps) {
  const [loadedCount, setLoadedCount] = useState(0);
  const [hovered, setHovered] = useState(false);

  const handleLoaded = useMemo(
    () => (ok: boolean) => {
      if (ok) {
        setLoadedCount((prev) => prev + 1);
      }
    },
    [],
  );

  const isFrameOnlyLink =
    linkName === "end_effector_link" ||
    linkName === "panda_link8" ||
    linkName === "panda_hand_tcp";
  const showFallback = !isFrameOnlyLink && (visuals.length === 0 || loadedCount === 0);
  const radius =
    CAPSULE_RADIUS_BASE -
    ((CAPSULE_RADIUS_BASE - CAPSULE_RADIUS_TIP) * linkIndex) /
      Math.max(1, totalLinks - 1);
  const jointIdx = linkIndex - 1;

  return (
    <group
      name={linkName}
      ref={(el) => registerGroup(linkName, el)}
      onPointerDown={(e) => {
        if (draggable) {
          onLinkPointerDown(linkName, e);
        }
      }}
      onPointerOver={(e) => {
        if (!draggable) return;
        e.stopPropagation();
        setHovered(true);
      }}
      onPointerOut={() => setHovered(false)}
    >
      {visuals.map((v, idx) => (
        <LinkVisualNode
          key={`${v.link_name}-${v.mesh_url}-${idx}`}
          visual={v}
          onLoaded={handleLoaded}
        />
      ))}

      {/* Kinematic capsule fallback when meshes are unavailable or loading */}
      {showFallback && (
        <group>
          <mesh castShadow receiveShadow>
            <sphereGeometry args={[radius * 1.05, 18, 18]} />
            <meshStandardMaterial
              color={hovered ? "#38bdf8" : linkIndex === 0 ? "#475569" : "#94a3b8"}
              metalness={0.55}
              roughness={0.32}
            />
          </mesh>
          <mesh
            ref={(el) => registerCapsule(linkName, el)}
            castShadow
            receiveShadow
          >
            <cylinderGeometry args={[radius * 0.78, radius * 0.9, 1, 18]} />
            <meshStandardMaterial
              color={hovered ? "#7dd3fc" : linkIndex === 0 ? "#334155" : "#cbd5e1"}
              metalness={0.45}
              roughness={0.35}
            />
          </mesh>
        </group>
      )}

      {/* Wrist F/T sensor collar on Franka Panda end-effector flange */}
      {linkName === "panda_hand" && (
        <group position={[0, 0, 0.004]}>
          <mesh rotation={[Math.PI / 2, 0, 0]} castShadow receiveShadow>
            <cylinderGeometry args={[0.046, 0.046, 0.024, 32]} />
            <meshStandardMaterial
              color="#64748b"
              metalness={0.82}
              roughness={0.24}
            />
          </mesh>
          <mesh>
            <torusGeometry args={[0.0465, 0.0024, 10, 32]} />
            <meshStandardMaterial
              color="#38bdf8"
              emissive="#38bdf8"
              emissiveIntensity={0.9}
              roughness={0.2}
            />
          </mesh>
        </group>
      )}

      {/* CBF active barrier indicator halo at each articulated joint (non-raycastable!) */}
      {jointIdx >= 0 && (
        <mesh
          ref={(el) => registerHalo(jointIdx, el)}
          visible={false}
          raycast={() => null}
        >
          <torusGeometry args={[radius * 1.9, 0.0065, 12, 32]} />
          <meshStandardMaterial
            color="#f59e0b"
            emissive="#f59e0b"
            emissiveIntensity={1.6}
            roughness={0.2}
          />
        </mesh>
      )}
    </group>
  );
}

export function RobotModel({
  spec,
  frameRef,
  simMode,
  onDraggingChange,
  onDragForce,
}: RobotModelProps) {
  const { camera, gl } = useThree();

  const linkGroupsRef = useRef<Map<string, THREE.Group>>(new Map());
  const capsuleMeshesRef = useRef<Map<string, THREE.Mesh>>(new Map());
  const haloMeshesRef = useRef<Map<number, THREE.Mesh>>(new Map());

  const dragStateRef = useRef<{
    active: boolean;
    linkName: string;
    hitLocal: Vec3;
    plane: THREE.Plane;
    lastSentAt: number;
  }>({
    active: false,
    linkName: "",
    hitLocal: [0, 0, 0],
    plane: new THREE.Plane(),
    lastSentAt: 0,
  });

  const raycaster = useMemo(() => new THREE.Raycaster(), []);
  const pointerNdc = useMemo(() => new THREE.Vector2(), []);
  const planeHit = useMemo(() => new THREE.Vector3(), []);
  const camDir = useMemo(() => new THREE.Vector3(), []);
  const tmpStart = useMemo(() => new THREE.Vector3(), []);
  const tmpEnd = useMemo(() => new THREE.Vector3(), []);
  const tmpDiff = useMemo(() => new THREE.Vector3(), []);
  const tmpQuat = useMemo(() => new THREE.Quaternion(), []);
  const tmpInvQuat = useMemo(() => new THREE.Quaternion(), []);

  const visualsByLink = useMemo(() => {
    const map = new Map<string, LinkVisualSpec[]>();
    for (const v of spec.links_visual) {
      const list = map.get(v.link_name) ?? [];
      list.push(v);
      map.set(v.link_name, list);
    }
    return map;
  }, [spec.links_visual]);

  const registerGroup = useMemo(
    () => (name: string, group: THREE.Group | null) => {
      if (group) {
        linkGroupsRef.current.set(name, group);
      } else {
        linkGroupsRef.current.delete(name);
      }
    },
    [],
  );

  const registerCapsule = useMemo(
    () => (name: string, mesh: THREE.Mesh | null) => {
      if (mesh) {
        capsuleMeshesRef.current.set(name, mesh);
      } else {
        capsuleMeshesRef.current.delete(name);
      }
    },
    [],
  );

  const registerHalo = useMemo(
    () => (jointIdx: number, mesh: THREE.Mesh | null) => {
      if (mesh) {
        haloMeshesRef.current.set(jointIdx, mesh);
      } else {
        haloMeshesRef.current.delete(jointIdx);
      }
    },
    [],
  );

  useEffect(() => {
    const dom = gl.domElement;

    const handleMove = (event: PointerEvent) => {
      const ds = dragStateRef.current;
      if (!ds.active) return;

      const rect = dom.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;

      pointerNdc.set(
        ((event.clientX - rect.left) / rect.width) * 2 - 1,
        -((event.clientY - rect.top) / rect.height) * 2 + 1,
      );
      raycaster.setFromCamera(pointerNdc, camera);
      if (raycaster.ray.intersectPlane(ds.plane, planeHit)) {
        const now = performance.now();
        if (now - ds.lastSentAt >= DRAG_SEND_INTERVAL_MS) {
          ds.lastSentAt = now;
          onDragForce(true, ds.linkName, ds.hitLocal, [
            planeHit.x,
            planeHit.y,
            planeHit.z,
          ]);
        }
      }
    };

    const endDrag = () => {
      const ds = dragStateRef.current;
      if (!ds.active) return;
      ds.active = false;
      onDraggingChange(false);
      onDragForce(false);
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
  }, [camera, gl.domElement, onDragForce, onDraggingChange, planeHit, pointerNdc, raycaster]);

  const handleLinkPointerDown = useMemo(
    () => (linkName: string, event: ThreeEvent<PointerEvent>) => {
      if (!simMode || event.button !== 0 || event.altKey || event.ctrlKey || event.shiftKey) {
        return;
      }
      event.stopPropagation();

      const group = linkGroupsRef.current.get(linkName);
      if (!group) return;

      const hitWorld = event.point.clone();
      const hitLocalVec = group.worldToLocal(hitWorld.clone());
      const hitLocal: Vec3 = [hitLocalVec.x, hitLocalVec.y, hitLocalVec.z];

      camera.getWorldDirection(camDir);
      const ds = dragStateRef.current;
      ds.active = true;
      ds.linkName = linkName;
      ds.hitLocal = hitLocal;
      ds.plane.setFromNormalAndCoplanarPoint(camDir, hitWorld);
      ds.lastSentAt = performance.now();

      onDraggingChange(true);
      onDragForce(true, linkName, hitLocal, [hitWorld.x, hitWorld.y, hitWorld.z]);
    },
    [camera, camDir, onDragForce, onDraggingChange, simMode],
  );

  // 30 Hz zero-re-render pose & CBF halo updates
  useFrame(({ clock }) => {
    const frame = frameRef.current;
    if (!frame) return;

    const poses = frame.link_poses;
    const linkNames = spec.link_names;

    for (let i = 0; i < linkNames.length; i += 1) {
      const name = linkNames[i];
      if (!name) continue;
      const group = linkGroupsRef.current.get(name);
      const pose = poses[name];
      if (!group || !pose) continue;

      group.position.set(pose.pos[0], pose.pos[1], pose.pos[2]);
      group.quaternion.set(
        pose.quat_xyzw[0],
        pose.quat_xyzw[1],
        pose.quat_xyzw[2],
        pose.quat_xyzw[3],
      );

      // Update fallback capsule cylinder to span toward next link (or EE)
      const capsule = capsuleMeshesRef.current.get(name);
      if (capsule) {
        const nextName = linkNames[i + 1];
        const nextPose = nextName ? poses[nextName] : undefined;
        tmpStart.set(pose.pos[0], pose.pos[1], pose.pos[2]);
        if (nextPose) {
          tmpEnd.set(nextPose.pos[0], nextPose.pos[1], nextPose.pos[2]);
        } else {
          tmpEnd.set(frame.ee_pos[0], frame.ee_pos[1], frame.ee_pos[2]);
        }

        // Express delta in current link local frame
        tmpDiff.subVectors(tmpEnd, tmpStart);
        const dist = tmpDiff.length();
        if (dist > 0.005) {
          tmpInvQuat.copy(group.quaternion).invert();
          tmpDiff.applyQuaternion(tmpInvQuat);
          capsule.visible = true;
          capsule.position.copy(tmpDiff).multiplyScalar(0.5);
          tmpDiff.normalize();
          tmpQuat.setFromUnitVectors(UP_VEC, tmpDiff);
          capsule.quaternion.copy(tmpQuat);
          capsule.scale.set(1, dist, 1);
        } else {
          capsule.visible = false;
        }
      }
    }

    // Update CBF barrier halos on active joints
    const mask = frame.metrics.cbf_active_mask;
    const pulse = 1 + 0.12 * Math.sin(clock.getElapsedTime() * 8.0);
    for (let j = 0; j < spec.ndof; j += 1) {
      const halo = haloMeshesRef.current.get(j);
      if (!halo) continue;
      const active = Boolean(mask[j]);
      halo.visible = active;
      if (active) {
        halo.scale.setScalar(pulse);
      }
    }
  });

  const renderLinkNames = useMemo(() => {
    const names = [...spec.link_names];
    for (const v of spec.links_visual) {
      if (!names.includes(v.link_name)) {
        names.push(v.link_name);
      }
    }
    return names;
  }, [spec.link_names, spec.links_visual]);

  return (
    <group>
      {renderLinkNames.map((linkName, idx) => {
        const isFixedBase =
          idx === 0 &&
          (linkName === "base_link" || linkName === "panda_link0");
        return (
          <LinkNode
            key={linkName}
            linkName={linkName}
            linkIndex={idx}
            totalLinks={renderLinkNames.length}
            visuals={visualsByLink.get(linkName) ?? []}
            draggable={simMode && !isFixedBase}
            registerGroup={registerGroup}
            registerCapsule={registerCapsule}
            registerHalo={registerHalo}
            onLinkPointerDown={handleLinkPointerDown}
          />
        );
      })}
    </group>
  );
}
