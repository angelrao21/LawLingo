import React, { Component, useEffect, useRef, useState } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { Float } from "@react-three/drei";
import LadyJusticeArt from "./LadyJusticeArt";

function detectWebGL() {
  try {
    const canvas = document.createElement("canvas");
    return !!(window.WebGLRenderingContext && (canvas.getContext("webgl") || canvas.getContext("experimental-webgl")));
  } catch {
    return false;
  }
}

class WebGLErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false };
  }
  static getDerivedStateFromError() {
    return { hasError: true };
  }
  render() {
    if (this.state.hasError) return this.props.fallback;
    return this.props.children;
  }
}

function ProceduralScalesScene({ pointer }) {
  const groupRef = useRef();
  const beamRef = useRef();

  useFrame((state) => {
    const t = state.clock.getElapsedTime();
    if (groupRef.current) {
      const targetY = pointer.current.x * 0.35 + Math.sin(t * 0.35) * 0.12;
      const targetX = -pointer.current.y * 0.14;
      groupRef.current.rotation.y += (targetY - groupRef.current.rotation.y) * 0.06;
      groupRef.current.rotation.x += (targetX - groupRef.current.rotation.x) * 0.06;
    }
    if (beamRef.current) {
      beamRef.current.rotation.z = Math.sin(t * 1.1) * 0.06 + pointer.current.x * 0.05;
    }
  });

  const goldMat = { color: "#C9B58A", metalness: 0.78, roughness: 0.25 };
  const obsidianMat = { color: "#1A1F18", metalness: 0.35, roughness: 0.55 };
  const ivoryMat = { color: "#F2EDE1", metalness: 0.1, roughness: 0.6 };

  return (
    <group ref={groupRef} position={[0, -0.35, 0]}>
      {/* Architectural Tiered Pedestal */}
      <mesh position={[0, -1.25, 0]}>
        <cylinderGeometry args={[1.25, 1.4, 0.22, 32]} />
        <meshStandardMaterial {...obsidianMat} />
      </mesh>
      <mesh position={[0, -1.08, 0]}>
        <cylinderGeometry args={[0.95, 1.1, 0.16, 32]} />
        <meshStandardMaterial {...goldMat} />
      </mesh>

      {/* Central Fluted Pillar */}
      <mesh position={[0, 0.15, 0]}>
        <cylinderGeometry args={[0.08, 0.12, 2.3, 24]} />
        <meshStandardMaterial {...goldMat} />
      </mesh>
      <mesh position={[0, 1.38, 0]}>
        <sphereGeometry args={[0.14, 24, 24]} />
        <meshStandardMaterial {...goldMat} />
      </mesh>

      {/* Oscillating Balance Beam & Scale Pans */}
      <group ref={beamRef} position={[0, 1.18, 0]}>
        <mesh rotation={[0, 0, Math.PI / 2]}>
          <cylinderGeometry args={[0.045, 0.045, 2.6, 20]} />
          <meshStandardMaterial {...goldMat} />
        </mesh>

        {/* Left Pan Assembly */}
        <group position={[-1.25, -0.55, 0]}>
          <mesh position={[0, 0.28, 0]}>
            <cylinderGeometry args={[0.015, 0.015, 0.58, 10]} />
            <meshStandardMaterial {...ivoryMat} />
          </mesh>
          <mesh position={[0, -0.05, 0]}>
            <cylinderGeometry args={[0.45, 0.22, 0.14, 28]} />
            <meshStandardMaterial {...goldMat} />
          </mesh>
        </group>

        {/* Right Pan Assembly */}
        <group position={[1.25, -0.55, 0]}>
          <mesh position={[0, 0.28, 0]}>
            <cylinderGeometry args={[0.015, 0.015, 0.58, 10]} />
            <meshStandardMaterial {...ivoryMat} />
          </mesh>
          <mesh position={[0, -0.05, 0]}>
            <cylinderGeometry args={[0.45, 0.22, 0.14, 28]} />
            <meshStandardMaterial {...goldMat} />
          </mesh>
        </group>
      </group>

      {/* Floating Legal Codex Slabs */}
      <Float speed={1.6} rotationIntensity={0.2} floatIntensity={0.35}>
        <mesh position={[-1.45, -0.75, 0.45]} rotation={[0.18, 0.4, -0.1]}>
          <boxGeometry args={[0.62, 0.82, 0.08]} />
          <meshStandardMaterial {...ivoryMat} />
        </mesh>
      </Float>
      <Float speed={1.4} rotationIntensity={0.25} floatIntensity={0.3}>
        <mesh position={[1.45, -0.68, -0.35]} rotation={[-0.12, -0.45, 0.12]}>
          <boxGeometry args={[0.58, 0.78, 0.08]} />
          <meshStandardMaterial {...ivoryMat} />
        </mesh>
      </Float>
    </group>
  );
}

export default function HeroScales3D() {
  const containerRef = useRef(null);
  const pointer = useRef({ x: 0, y: 0 });
  const [canRender3D, setCanRender3D] = useState(false);
  const [inView, setInView] = useState(true);

  useEffect(() => {
    const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;
    if (!reduced && detectWebGL()) {
      setCanRender3D(true);
    }
    const obs = new IntersectionObserver(
      ([entry]) => setInView(entry.isIntersecting),
      { threshold: 0.05 }
    );
    if (containerRef.current) obs.observe(containerRef.current);
    return () => obs.disconnect();
  }, []);

  if (!canRender3D) {
    return <LadyJusticeArt />;
  }

  return (
    <div
      ref={containerRef}
      onMouseMove={(e) => {
        const rect = e.currentTarget.getBoundingClientRect();
        pointer.current = {
          x: ((e.clientX - rect.left) / rect.width) * 2 - 1,
          y: ((e.clientY - rect.top) / rect.height) * 2 - 1,
        };
      }}
      onMouseLeave={() => {
        pointer.current = { x: 0, y: 0 };
      }}
      className="w-full h-[340px] sm:h-[390px] rounded-2xl border border-gold/25 bg-gradient-to-b from-forest/70 to-obsidian overflow-hidden relative"
      aria-label="Interactive 3D Legal Scales Sculpture"
    >
      <WebGLErrorBoundary fallback={<LadyJusticeArt />}>
        <Canvas
          camera={{ position: [0, 0.2, 4.4], fov: 42 }}
          dpr={[1, 1.5]}
          frameloop={inView ? "always" : "never"}
        >
          <ambientLight intensity={0.65} color="#F2EDE1" />
          <directionalLight position={[4, 6, 5]} intensity={1.6} color="#DFCFA8" />
          <pointLight position={[-4, 2, -3]} intensity={0.9} color="#C9B58A" />
          <ProceduralScalesScene pointer={pointer} />
        </Canvas>
      </WebGLErrorBoundary>
      <div className="absolute bottom-3 right-3 px-2.5 py-1 rounded-full bg-obsidian/80 border border-gold/30 text-[10px] font-mono text-gold pointer-events-none">
        Interactive 3D · Move Cursor
      </div>
    </div>
  );
}
