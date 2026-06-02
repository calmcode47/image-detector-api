import { useRef, useMemo } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import * as THREE from 'three'

function HeroSceneContent({ scrollY }: { scrollY: number }) {
  const pointsRef = useRef<THREE.Points>(null)
  const linesRef = useRef<THREE.LineSegments>(null)
  
  // Create Plexus Network
  const particleCount = 600
  const maxDistance = 4.0
  
  const { positions, linePositions, lineColors } = useMemo(() => {
    const pos = new Float32Array(particleCount * 3)
    const pts: THREE.Vector3[] = []
    
    // Distribute points in a wide spatial volume
    for (let i = 0; i < particleCount; i++) {
      const x = (Math.random() - 0.5) * 40
      const y = (Math.random() - 0.5) * 40
      const z = (Math.random() - 0.5) * 25
      pos[i * 3] = x
      pos[i * 3 + 1] = y
      pos[i * 3 + 2] = z
      pts.push(new THREE.Vector3(x, y, z))
    }
    
    // Create connections between close points
    const lines: number[] = []
    const colors: number[] = []
    
    const colorCyan = new THREE.Color('#00f5ff')
    const colorBlue = new THREE.Color('#0055ff')
    
    for (let i = 0; i < particleCount; i++) {
      for (let j = i + 1; j < particleCount; j++) {
        const dist = pts[i].distanceTo(pts[j])
        if (dist < maxDistance) {
          lines.push(
            pts[i].x, pts[i].y, pts[i].z,
            pts[j].x, pts[j].y, pts[j].z
          )
          
          // Color based on distance
          const alpha = 1.0 - (dist / maxDistance)
          const c = colorBlue.clone().lerp(colorCyan, alpha)
          colors.push(c.r, c.g, c.b, c.r, c.g, c.b)
        }
      }
    }
    
    return {
      positions: pos,
      linePositions: new Float32Array(lines),
      lineColors: new Float32Array(colors)
    }
  }, [])

  useFrame(({ clock, pointer, camera }) => {
    const t = clock.getElapsedTime()
    
    // Slow, professional rotation
    if (pointsRef.current && linesRef.current) {
      const rotY = t * 0.05
      const rotX = Math.sin(t * 0.02) * 0.1
      
      pointsRef.current.rotation.y = rotY
      pointsRef.current.rotation.x = rotX
      linesRef.current.rotation.y = rotY
      linesRef.current.rotation.x = rotX
      
      // Mouse interaction (subtle parallax)
      const targetX = pointer.x * 2
      const targetY = pointer.y * 2
      camera.position.x += (targetX - camera.position.x) * 0.02
      camera.position.y += (targetY - camera.position.y) * 0.02
      camera.lookAt(0, 0, 0)
    }
  })

  // Fade out based on scroll
  const opacity = Math.max(0, 1 - scrollY / 800)

  return (
    <>
      <ambientLight intensity={0.2} />
      <directionalLight position={[10, 10, 10]} intensity={1.5} color="#00f5ff" />
      <directionalLight position={[-10, -10, -10]} intensity={2} color="#0055ff" />
      
      <group position={[0, 0, -5]}>
        {/* Nodes */}
        <points ref={pointsRef}>
          <bufferGeometry>
            <bufferAttribute
              attach="attributes-position"
              count={positions.length / 3}
              args={[positions, 3]}
            />
          </bufferGeometry>
          <pointsMaterial
            size={0.15}
            color="#ffffff"
            transparent
            opacity={opacity * 0.8}
            sizeAttenuation
            blending={THREE.AdditiveBlending}
            depthWrite={false}
          />
        </points>

        {/* Connections */}
        <lineSegments ref={linesRef}>
          <bufferGeometry>
            <bufferAttribute
              attach="attributes-position"
              count={linePositions.length / 3}
              args={[linePositions, 3]}
            />
            <bufferAttribute
              attach="attributes-color"
              count={lineColors.length / 3}
              args={[lineColors, 3]}
            />
          </bufferGeometry>
          <lineBasicMaterial
            vertexColors
            transparent
            opacity={opacity * 0.25}
            blending={THREE.AdditiveBlending}
            depthWrite={false}
          />
        </lineSegments>
      </group>
    </>
  )
}

export default function HeroScene({ scrollY }: { scrollY: number }) {
  return (
    <Canvas camera={{ position: [0, 0, 15], fov: 60 }} gl={{ alpha: true, antialias: true }}>
      <HeroSceneContent scrollY={scrollY} />
    </Canvas>
  )
}
