import { useRef, useMemo } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import * as THREE from 'three'

/* ─── ANIMATED NOISE GRID ────────────────────────────────────── */
function NoiseGrid({ noiseLevel }: { noiseLevel: number }) {
  const meshRef = useRef<THREE.Points>(null)
  const COLS = 48
  const ROWS = 24
  const COUNT = COLS * ROWS

  const positions = useMemo(() => {
    const arr = new Float32Array(COUNT * 3)
    let idx = 0
    for (let row = 0; row < ROWS; row++) {
      for (let col = 0; col < COLS; col++) {
        arr[idx++] = (col / (COLS - 1) - 0.5) * 14
        arr[idx++] = (row / (ROWS - 1) - 0.5) * 7
        arr[idx++] = 0
      }
    }
    return arr
  }, [COUNT])

  const colors = useMemo(() => new Float32Array(COUNT * 3).fill(1), [COUNT])
  const sizes  = useMemo(() => new Float32Array(COUNT).fill(0.08), [COUNT])

  useFrame(({ clock }) => {
    if (!meshRef.current) return
    const t = clock.getElapsedTime()
    const geom = meshRef.current.geometry

    const colArr = geom.attributes.colors?.array as Float32Array | undefined
    const sizeArr = geom.attributes.sizes?.array as Float32Array | undefined
    if (!colArr || !sizeArr) return

    const indigo  = new THREE.Color('#6366f1')
    const violet  = new THREE.Color('#8b5cf6')
    const fuchsia = new THREE.Color('#d946ef')
    const bg      = new THREE.Color('#03030a')

    for (let i = 0; i < COUNT; i++) {
      const col = i % COLS
      const row = Math.floor(i / COLS)

      const n = Math.sin(col * 0.28 + t * 1.4) *
                Math.cos(row * 0.45 + t * 0.9) *
                noiseLevel +
                (Math.random() - 0.5) * noiseLevel * 0.8

      const brightness = 0.15 + Math.abs(n) * 0.9

      let c: THREE.Color
      if (n > 0.15) c = fuchsia.clone().lerp(violet, Math.random() * 0.5)
      else if (n > 0) c = violet.clone().lerp(indigo, 0.5)
      else c = indigo.clone().lerp(bg, 1 - brightness)

      colArr[i * 3]     = c.r * brightness
      colArr[i * 3 + 1] = c.g * brightness
      colArr[i * 3 + 2] = c.b * brightness

      sizeArr[i] = 0.04 + Math.abs(n) * 0.28
    }

    geom.attributes.colors.needsUpdate = true
    geom.attributes.sizes.needsUpdate  = true
  })

  return (
    <points ref={meshRef}>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" args={[positions, 3]} />
        <bufferAttribute attach="attributes-colors"   args={[colors,    3]} />
        <bufferAttribute attach="attributes-sizes"    args={[sizes,     1]} />
      </bufferGeometry>
      <pointsMaterial
        vertexColors
        sizeAttenuation
        size={0.08}
        transparent
        opacity={0.95}
        depthWrite={false}
        blending={THREE.AdditiveBlending}
      />
    </points>
  )
}

/* ─── EXPORT ─────────────────────────────────────────────────── */
export function LatentNoise3D({ noiseLevel = 0.05 }: { noiseLevel?: number }) {
  return (
    <Canvas
      camera={{ position: [0, 0, 6], fov: 55 }}
      gl={{ antialias: false, alpha: true }}
      dpr={1}
    >
      <NoiseGrid noiseLevel={noiseLevel} />
    </Canvas>
  )
}
