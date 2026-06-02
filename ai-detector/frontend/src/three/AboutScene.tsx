import { useRef } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import * as THREE from 'three'

function NeuralLayer({ position, size, color }: { position: [number, number, number], size: [number, number], color: string }) {
  const groupRef = useRef<THREE.Group>(null)
  
  useFrame(({ clock }) => {
    if (!groupRef.current) return
    const t = clock.getElapsedTime()
    // Subtle hover effect
    groupRef.current.position.y = position[1] + Math.sin(t * 2 + position[1]) * 0.1
    // Subtle rotation
    groupRef.current.rotation.y = Math.sin(t * 0.5) * 0.05
  })

  return (
    <group ref={groupRef} position={position}>
      {/* Glass Plane */}
      <mesh rotation={[-Math.PI / 2, 0, 0]}>
        <planeGeometry args={size} />
        <meshPhysicalMaterial
          color={color}
          transparent
          opacity={0.3}
          roughness={0.1}
          metalness={0.8}
          transmission={0.9}
          thickness={0.5}
          side={THREE.DoubleSide}
        />
      </mesh>

      {/* Glowing Edge */}
      <mesh rotation={[-Math.PI / 2, 0, 0]}>
        <boxGeometry args={[size[0] + 0.1, size[1] + 0.1, 0.05]} />
        <meshBasicMaterial
          color={color}
          transparent
          opacity={0.8}
          wireframe
          blending={THREE.AdditiveBlending}
        />
      </mesh>

      {/* Data particles on the plane */}
      {Array.from({ length: 20 }).map((_, i) => (
        <mesh
          key={i}
          position={[
            (Math.random() - 0.5) * size[0],
            0.05,
            (Math.random() - 0.5) * size[1]
          ]}
        >
          <sphereGeometry args={[0.03, 8, 8]} />
          <meshBasicMaterial color="#ffffff" transparent opacity={0.6 + Math.random() * 0.4} />
        </mesh>
      ))}
    </group>
  )
}

function DataBeams() {
  const beamRef = useRef<THREE.Group>(null)
  
  useFrame(({ clock }) => {
    if (!beamRef.current) return
    const t = clock.getElapsedTime() * 2
    beamRef.current.children.forEach((child, i) => {
      // Move beams down to simulate data flow
      child.position.y = 3 - ((t + i * 1.5) % 6)
    })
  })

  return (
    <group ref={beamRef}>
      {Array.from({ length: 8 }).map((_, i) => (
        <mesh
          key={i}
          position={[
            (Math.random() - 0.5) * 2,
            0,
            (Math.random() - 0.5) * 2
          ]}
        >
          <cylinderGeometry args={[0.01, 0.01, 1, 8]} />
          <meshBasicMaterial
            color="#00f5ff"
            transparent
            opacity={0.6}
            blending={THREE.AdditiveBlending}
          />
        </mesh>
      ))}
    </group>
  )
}

function SceneContents({ scrollProgress }: { scrollProgress: number }) {
  const cameraGroupRef = useRef<THREE.Group>(null)

  useFrame(() => {
    if (!cameraGroupRef.current) return
    // Camera moves down through the layers as you scroll
    const targetY = 2 - scrollProgress * 6
    cameraGroupRef.current.position.y += (targetY - cameraGroupRef.current.position.y) * 0.1
  })

  return (
    <group ref={cameraGroupRef}>
      <ambientLight intensity={0.5} />
      <directionalLight position={[10, 20, 10]} intensity={2} color="#0055ff" />
      <pointLight position={[0, 4, 0]} intensity={1} color="#00f5ff" />
      <pointLight position={[0, -4, 0]} intensity={1} color="#0055ff" />

      {/* Layers */}
      <NeuralLayer position={[0, 3, 0]} size={[4, 4]} color="#00f5ff" />
      <NeuralLayer position={[0, 0, 0]} size={[6, 6]} color="#0088ff" />
      <NeuralLayer position={[0, -3, 0]} size={[5, 5]} color="#ffffff" />

      {/* Vertical Data Beams connecting layers */}
      <DataBeams />
    </group>
  )
}

export default function AboutScene({ scrollProgress }: { scrollProgress: number }) {
  return (
    <Canvas
      camera={{ position: [8, 4, 8], fov: 45 }}
      gl={{ alpha: true, antialias: true }}
    >
      <SceneContents scrollProgress={scrollProgress} />
    </Canvas>
  )
}
