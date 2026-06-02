import { useRef, useState } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import * as THREE from 'three'

function OrbCore({ isGenerating }: { isGenerating: boolean }) {
  const meshRef = useRef<THREE.Mesh>(null)
  const wireRef = useRef<THREE.Mesh>(null)
  const ringRef1 = useRef<THREE.Mesh>(null)
  const ringRef2 = useRef<THREE.Mesh>(null)
  
  // Custom shader for scanline effect
  const customMaterial = new THREE.ShaderMaterial({
    uniforms: {
      time: { value: 0 },
      baseColor: { value: new THREE.Color('#0055ff') },
      generatingColor: { value: new THREE.Color('#00ff9d') },
      isGen: { value: 0.0 }
    },
    vertexShader: `
      varying vec2 vUv;
      varying vec3 vPosition;
      void main() {
        vUv = uv;
        vPosition = position;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      uniform float time;
      uniform vec3 baseColor;
      uniform vec3 generatingColor;
      uniform float isGen;
      varying vec2 vUv;
      varying vec3 vPosition;
      
      void main() {
        vec3 color = mix(baseColor, generatingColor, isGen);
        float scanline = sin(vPosition.y * 20.0 - time * 5.0) * 0.5 + 0.5;
        float pulse = sin(time * 2.0) * 0.2 + 0.8;
        float alpha = mix(0.3, 0.7, isGen) * scanline * pulse;
        gl_FragColor = vec4(color, alpha);
      }
    `,
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    side: THREE.DoubleSide
  })

  useFrame(({ clock }) => {
    const t = clock.getElapsedTime()
    const speed = isGenerating ? 3.0 : 1.0
    
    if (meshRef.current) {
      meshRef.current.rotation.y = t * 0.5 * speed
      meshRef.current.rotation.x = Math.sin(t * 0.2) * 0.2
      // Update shader uniforms
      const mat = meshRef.current.material as THREE.ShaderMaterial
      mat.uniforms.time.value = t
      // Smoothly transition isGen uniform
      mat.uniforms.isGen.value = THREE.MathUtils.lerp(mat.uniforms.isGen.value, isGenerating ? 1.0 : 0.0, 0.1)
    }

    if (wireRef.current) {
      wireRef.current.rotation.y = -t * 0.3 * speed
      wireRef.current.rotation.z = Math.cos(t * 0.15) * 0.15
      const wireMat = wireRef.current.material as THREE.MeshBasicMaterial
      const targetColor = isGenerating ? new THREE.Color('#00ff9d') : new THREE.Color('#0055ff')
      wireMat.color.lerp(targetColor, 0.1)
    }

    if (ringRef1.current) {
      ringRef1.current.rotation.x = Math.PI / 2 + Math.sin(t * 0.8 * speed) * 0.2
      ringRef1.current.rotation.y = t * 1.2 * speed
      const mat = ringRef1.current.material as THREE.MeshBasicMaterial
      mat.color.lerp(isGenerating ? new THREE.Color('#00ffa3') : new THREE.Color('#2563eb'), 0.1)
      mat.opacity = 0.4 + Math.sin(t * 4 * speed) * 0.2
    }
    
    if (ringRef2.current) {
      ringRef2.current.rotation.x = Math.PI / 2 - Math.cos(t * 0.6 * speed) * 0.3
      ringRef2.current.rotation.y = -t * 0.9 * speed
      const mat = ringRef2.current.material as THREE.MeshBasicMaterial
      mat.color.lerp(isGenerating ? new THREE.Color('#00f5ff') : new THREE.Color('#a0b0c0'), 0.1)
      mat.opacity = 0.3 + Math.cos(t * 3 * speed) * 0.2
    }
  })

  return (
    <group>
      {/* Core Shader Mesh */}
      <mesh ref={meshRef}>
        <icosahedronGeometry args={[1, 1]} />
        <primitive object={customMaterial} attach="material" />
      </mesh>

      {/* Wireframe Shell */}
      <mesh ref={wireRef} scale={1.05}>
        <icosahedronGeometry args={[1, 1]} />
        <meshBasicMaterial 
          color="#00f5ff" 
          wireframe 
          transparent 
          opacity={0.5} 
          blending={THREE.AdditiveBlending} 
        />
      </mesh>

      {/* Glitch Rings */}
      <mesh ref={ringRef1}>
        <torusGeometry args={[1.3, 0.02, 16, 100]} />
        <meshBasicMaterial color="#2563eb" transparent opacity={0.6} blending={THREE.AdditiveBlending} depthWrite={false} />
      </mesh>
      
      <mesh ref={ringRef2} scale={1.1}>
        <torusGeometry args={[1.5, 0.015, 16, 100]} />
        <meshBasicMaterial color="#a0b0c0" transparent opacity={0.4} blending={THREE.AdditiveBlending} depthWrite={false} />
      </mesh>
      
      {/* Central Glow */}
      <mesh>
        <sphereGeometry args={[0.5, 16, 16]} />
        <meshBasicMaterial color="#e8f4ff" transparent opacity={0.2} blending={THREE.AdditiveBlending} />
      </mesh>
    </group>
  )
}

export default function HologramOrb({ isGenerating = false }: { isGenerating?: boolean }) {
  const [hovered, setHovered] = useState(false)
  const isGen = isGenerating || hovered

  return (
    <div 
      style={{ width: '100%', height: '100%' }}
      onPointerEnter={() => setHovered(true)}
      onPointerLeave={() => setHovered(false)}
    >
      <Canvas camera={{ position: [0, 0, 3.5], fov: 45 }} gl={{ antialias: true, alpha: true }}>
        <ambientLight intensity={0.5} />
        <OrbCore isGenerating={isGen} />
      </Canvas>
    </div>
  )
}
