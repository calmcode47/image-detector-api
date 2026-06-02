import { useRef, useMemo } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import * as THREE from 'three'

interface DenoiseGridProps {
  progress: number
}

function DenoiseGrid({ progress }: DenoiseGridProps) {
  const meshRef = useRef<THREE.Points>(null)
  
  const COLS = 64
  const ROWS = 64
  const COUNT = COLS * ROWS

  // Calculate the flat grid shape coordinates
  const [targetPositions] = useMemo(() => {
    const target = new Float32Array(COUNT * 3)
    
    let idx = 0
    for (let row = 0; row < ROWS; row++) {
      for (let col = 0; col < COLS; col++) {
        // Flat 2D grid matrix coordinates
        target[idx] = (col / (COLS - 1) - 0.5) * 10
        target[idx + 1] = (row / (ROWS - 1) - 0.5) * 10
        target[idx + 2] = 0
        idx += 3
      }
    }
    return [target]
  }, [COUNT])

  const baseColors = useMemo(() => {
    const arr = new Float32Array(COUNT * 3)
    const cyan = new THREE.Color('#00f5ff')
    const deepBlue = new THREE.Color('#0044cc')
    
    for (let i = 0; i < COUNT; i++) {
      const x = targetPositions[i * 3]
      const y = targetPositions[i * 3 + 1]
      const pattern = Math.sin(x * 1.5) * Math.cos(y * 1.5)
      
      const c = pattern > 0 ? cyan.clone().lerp(deepBlue, pattern) : deepBlue.clone().lerp(cyan, -pattern)
      arr[i * 3] = c.r
      arr[i * 3 + 1] = c.g
      arr[i * 3 + 2] = c.b
    }
    return arr
  }, [COUNT, targetPositions])

  const positions = useMemo(() => new Float32Array(targetPositions), [targetPositions])

  useFrame(({ clock }) => {
    if (!meshRef.current) return
    const t = clock.getElapsedTime()
    const posAttr = meshRef.current.geometry.attributes.position
    const colorAttr = meshRef.current.geometry.attributes.color
    const posArray = posAttr.array as Float32Array
    const colorArray = colorAttr.array as Float32Array
    
    // Lerp progress between wavy terrain (0) and flat grid (1)
    const easeProgress = Math.pow(progress, 1.5)
    
    // Scanning laser sweep Y coord
    const laserY = 5 - (progress * 10)
    const laserColor = new THREE.Color('#00ff9d')
    const baseColorObj = new THREE.Color()

    for (let i = 0; i < COUNT; i++) {
      const idx = i * 3
      
      const tx = targetPositions[idx]
      const ty = targetPositions[idx + 1]
      
      // Undulating 3D spectrum landscape waves (rippling over time)
      const waveZ = Math.sin(tx * 1.2 + t * 2.2) * Math.cos(ty * 1.2 + t * 1.8) * 1.6
      
      // During active scan, flatten the waves and run subtle scan perturbations
      const scanPerturb = Math.sin(tx * 3 + t * 6) * Math.cos(ty * 3 + t * 4) * 0.2 * progress * (1 - progress)
      
      // Position calculation: lerps from undulating wave to flat grid
      posArray[idx] = tx
      posArray[idx + 1] = ty
      posArray[idx + 2] = THREE.MathUtils.lerp(waveZ, scanPerturb, easeProgress)
      
      // Dynamic scanning color highlighting
      baseColorObj.setRGB(baseColors[idx], baseColors[idx + 1], baseColors[idx + 2])
      
      if (progress > 0) {
        const distToLaser = Math.abs(posArray[idx + 1] - laserY)
        if (distToLaser < 0.6) {
          const intensity = 1.0 - (distToLaser / 0.6)
          baseColorObj.lerp(laserColor, intensity * 0.95)
        }
      }
      
      colorArray[idx] = baseColorObj.r
      colorArray[idx + 1] = baseColorObj.g
      colorArray[idx + 2] = baseColorObj.b
    }
    
    posAttr.needsUpdate = true
    colorAttr.needsUpdate = true
    
    // Slow rotational telemetry movement to see the 3D peaks
    if (progress === 0) {
      meshRef.current.rotation.x = 0.7 // Tilt forward to view 3D landscape depth
      meshRef.current.rotation.y = t * 0.15
      meshRef.current.rotation.z = Math.sin(t * 0.05) * 0.05
    } else {
      // Flatten rotation to grid view as scan starts
      meshRef.current.rotation.x = THREE.MathUtils.lerp(meshRef.current.rotation.x, 0, 0.05)
      meshRef.current.rotation.y = THREE.MathUtils.lerp(meshRef.current.rotation.y, 0, 0.05)
      meshRef.current.rotation.z = THREE.MathUtils.lerp(meshRef.current.rotation.z, 0, 0.05)
    }
  })

  return (
    <points ref={meshRef}>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" args={[positions, 3]} />
        <bufferAttribute attach="attributes-color" args={[baseColors, 3]} />
      </bufferGeometry>
      <pointsMaterial 
        size={0.065} 
        vertexColors 
        transparent 
        opacity={0.85}
        blending={THREE.AdditiveBlending}
        depthWrite={false}
        sizeAttenuation
      />
    </points>
  )
}

export default function DiffusionAnimation({ progress = 0 }: { progress: number }) {
  return (
    <div style={{ width: '100%', height: '100%', background: 'var(--surface2)', position: 'relative' }}>
      <Canvas camera={{ position: [0, 0, 11], fov: 50 }} gl={{ antialias: true, alpha: true }}>
        <DenoiseGrid progress={progress} />
      </Canvas>
      
      {/* Overlay UI */}
      <div style={{
        position: 'absolute',
        top: 20,
        left: 20,
        fontFamily: 'var(--font-mono)',
        fontSize: '11px',
        color: 'var(--cyan)',
        textShadow: '0 0 10px rgba(0,245,255,0.4)',
        zIndex: 10,
        letterSpacing: '0.1em'
      }}>
        <div>{progress > 0 ? 'NEURAL ANALYSIS SEQUENCE' : 'SCANNER IDLE / WAITING'}</div>
        <div style={{ marginTop: 6, display: 'flex', alignItems: 'center', gap: 8 }}>
          <div style={{ width: 120, height: 4, background: 'rgba(255,255,255,0.05)', borderRadius: 2, overflow: 'hidden', border: '1px solid rgba(0,245,255,0.1)' }}>
            <div style={{ width: `${progress * 100}%`, height: '100%', background: 'var(--cyan)', boxShadow: '0 0 8px var(--cyan)', transition: 'width 0.15s ease-out' }} />
          </div>
          <span style={{ fontSize: '9px' }}>{Math.round(progress * 100)}%</span>
        </div>
      </div>
      
      <div style={{
        position: 'absolute',
        bottom: 20,
        right: 20,
        fontFamily: 'var(--font-mono)',
        fontSize: '9px',
        color: 'var(--text-dim)',
        textAlign: 'right',
        zIndex: 10,
        lineHeight: 1.5,
        letterSpacing: '0.08em'
      }}>
        {progress > 0 ? (
          <>
            SPECTRAL RESOLUTION: 224x224<br/>
            SCAN LEVEL: {progress.toFixed(3)}
          </>
        ) : (
          <>
            SENTRYEYE SCANNING NODE: ONLINE<br/>
            AWAITING IMAGE MULTIPART UPLOAD
          </>
        )}
      </div>
    </div>
  )
}
