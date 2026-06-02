import { useRef, useState, useEffect, Suspense } from 'react'
import { Link } from 'react-router-dom'
import { motion, useScroll, useTransform, useInView } from 'framer-motion'
import { Zap, Code, Globe } from 'lucide-react'
import HeroScene from '@/three/HeroScene'

/* ─── FEATURE 3D ICON ────────────────────────────────────────── */
import { Canvas, useFrame } from '@react-three/fiber'
import * as THREE from 'three'

function FeatureIconMesh({ color, shape }: { color: string, shape: 'box' | 'sphere' | 'torus' }) {
  const meshRef = useRef<THREE.Mesh>(null)
  
  useFrame(({ clock }) => {
    if (!meshRef.current) return
    const t = clock.getElapsedTime()
    meshRef.current.rotation.x = t * 0.5
    meshRef.current.rotation.y = t * 0.8
  })

  return (
    <>
      <ambientLight intensity={0.5} />
      <pointLight position={[10, 10, 10]} color={color} intensity={2} />
      <mesh ref={meshRef}>
        {shape === 'box' && <boxGeometry args={[1, 1, 1]} />}
        {shape === 'sphere' && <icosahedronGeometry args={[0.8, 1]} />}
        {shape === 'torus' && <torusKnotGeometry args={[0.5, 0.2, 64, 16]} />}
        <meshBasicMaterial color={color} wireframe transparent opacity={0.6} blending={THREE.AdditiveBlending} />
      </mesh>
    </>
  )
}

function FeatureIcon3D({ color, shape }: { color: string, shape: 'box' | 'sphere' | 'torus' }) {
  return (
    <Canvas camera={{ position: [0, 0, 3], fov: 50 }} gl={{ alpha: true }}>
      <FeatureIconMesh color={color} shape={shape} />
    </Canvas>
  )
}

/* ─── STAT COUNTER ──────────────────────────────────────────── */
function StatItem({ value, label, sub }: { value: string; label: string; sub?: string }) {
  const ref = useRef<HTMLDivElement>(null)
  const inView = useInView(ref, { once: true, margin: '-60px' })

  return (
    <motion.div
      ref={ref}
      className="stat-item"
      initial={{ opacity: 0, y: 16 }}
      animate={inView ? { opacity: 1, y: 0 } : {}}
      transition={{ duration: 0.5 }}
    >
      <span className="stat-value">{value}</span>
      <span className="stat-label">{label}</span>
      {sub && <span className="stat-sub">{sub}</span>}
    </motion.div>
  )
}

/* ─── FEATURE CARD ──────────────────────────────────────────── */
function FeatureCard({
  num, iconShape, iconColor, title, desc, delay
}: { num: string; iconShape: 'box'|'sphere'|'torus'; iconColor: string; title: string; desc: string; delay: number }) {
  const ref = useRef<HTMLDivElement>(null)
  const inView = useInView(ref, { once: true, margin: '-50px' })

  return (
    <motion.div
      ref={ref}
      className="feature-card"
      initial={{ opacity: 0, y: 40 }}
      animate={inView ? { opacity: 1, y: 0 } : {}}
      transition={{ duration: 0.65, ease: [0.23, 1, 0.32, 1], delay }}
    >
      <span className="feature-num">{num}</span>
      <div style={{ width: 80, height: 80, marginBottom: 16, marginLeft: -10 }}>
        <FeatureIcon3D color={iconColor} shape={iconShape} />
      </div>
      <h3 className="feature-title">{title}</h3>
      <p className="feature-desc">{desc}</p>
    </motion.div>
  )
}

/* ─── LANDING PAGE ──────────────────────────────────────────── */
export default function Landing() {
  const heroRef = useRef<HTMLElement>(null)
  const [scrollY, setScrollY] = useState(0)

  const { scrollYProgress } = useScroll({ target: heroRef, offset: ['start start', 'end start'] })
  const heroOpacity = useTransform(scrollYProgress, [0, 0.7], [1, 0])
  const heroY = useTransform(scrollYProgress, [0, 1], ['0%', '40%']) // Parallax effect
  const titleScale = useTransform(scrollYProgress, [0, 1], [1, 1.2])

  useEffect(() => {
    const fn = () => setScrollY(window.scrollY)
    window.addEventListener('scroll', fn, { passive: true })
    return () => window.removeEventListener('scroll', fn)
  }, [])

  const features: { num: string, iconShape: 'box'|'sphere'|'torus', iconColor: string, title: string, desc: string }[] = [
    { num: '01', iconShape: 'sphere', iconColor: '#00f5ff', title: 'Dual-Branch CNN', desc: 'Combines spatial features and frequency-domain spectrum analysis to detect deepfake signatures.' },
    { num: '02', iconShape: 'torus', iconColor: '#0055ff', title: 'FFT Artifacts',   desc: 'Exposes grid regularities and high-frequency discrepancies left by AI upsampling layers.' },
    { num: '03', iconShape: 'box', iconColor: '#00ffa3', title: 'MPS Acceleration',  desc: 'Runs natively on Apple Silicon. Metal Performance Shaders (MPS) provide GPU-accelerated real-time inference.' },
    { num: '04', iconShape: 'sphere', iconColor: '#ffe600', title: 'Grad-CAM XAI',   desc: 'Generates explainable heatmaps highlighting exactly which regions of the image drove the verdict.' },
  ]

  const techStack = [
    'PyTorch', 'EfficientNet V2', 'FFT Forensics', 'FastAPI',
    'Apple MPS', 'Metal Acceleration', 'React 19', 'Three.js',
    'Framer Motion', 'Grad-CAM XAI', 'Calibration Sweep', 'F1-Score 98.3%',
  ]

  return (
    <div>
      {/* ── HERO ────────────────────────────────────────────── */}
      <motion.section
        ref={heroRef}
        className="hero"
      >
        <div className="hero-canvas" style={{ position: 'fixed', top: 0, height: '100vh', width: '100vw' }}>
          <Suspense fallback={null}>
            <HeroScene scrollY={scrollY} />
          </Suspense>
        </div>

        <div className="hero-overlay" />

        <motion.div className="hero-content" style={{ y: heroY, opacity: heroOpacity }}>
          <motion.div
            className="hero-badge"
            initial={{ opacity: 0, scale: 0.9 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ delay: 0.2, duration: 0.6, type: 'spring' }}
          >
            <div className="hero-badge-dot" />
            <span className="hero-badge-text">SentryEye Image Detector</span>
          </motion.div>

          <motion.h1 
            className="hero-title"
            style={{ scale: titleScale }}
          >
            <motion.span
              className="hero-title-line1"
              initial={{ opacity: 0, y: 50, filter: 'blur(20px)' }}
              animate={{ opacity: 1, y: 0, filter: 'blur(0px)' }}
              transition={{ delay: 0.3, duration: 1, ease: [0.25, 1, 0.5, 1] }}
            >
              DETECT
            </motion.span>
            <motion.span
              className="hero-title-line2 grad-cyan"
              initial={{ opacity: 0, y: 50, filter: 'blur(20px)' }}
              animate={{ opacity: 1, y: 0, filter: 'blur(0px)' }}
              transition={{ delay: 0.45, duration: 1, ease: [0.25, 1, 0.5, 1] }}
            >
              AI IMAGES
            </motion.span>
          </motion.h1>

          <motion.p
            className="hero-sub"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ delay: 0.8, duration: 0.8 }}
          >
            SentryEye is a professional local AI image detector.
            Harness the power of dual-branch spatio-frequency forensics on Apple Silicon.
            No cloud dependencies. Zero privacy risks.
          </motion.p>

          <motion.div
            className="hero-ctas"
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 1, duration: 0.7 }}
          >
            <Link to="/generate" className="btn btn-primary">
              <Zap size={14} />
              Access Studio
            </Link>
            <Link to="/about" className="btn btn-ghost">
              View Architecture
            </Link>
          </motion.div>
        </motion.div>

        {/* Scroll cue */}
        <motion.div
          className="scroll-cue"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: 1.5 }}
          style={{ opacity: heroOpacity }}
        >
          <div className="scroll-line">
            <motion.div
              className="scroll-line-inner"
              animate={{ y: ['-100%', '200%'] }}
              transition={{ duration: 1.5, repeat: Infinity, ease: 'linear' }}
            />
          </div>
          <span className="scroll-cue-text">INITIATE SCROLL</span>
        </motion.div>
      </motion.section>

      {/* ── STATS ────────────────────────────────────────────── */}
      <div style={{ position: 'relative', zIndex: 10, background: 'var(--bg)' }}>
        <div className="section-line" />
        <div className="stats-bar">
          <div className="stats-grid">
            <StatItem value="98.3%" label="F1 Score Accuracy" sub="Calibrated Sweep" />
            <StatItem value="16GB" label="Memory Footprint" sub="Unified Memory" />
            <StatItem value="Real-time" label="Inference Speed" sub="Metal Performance Shaders" />
            <StatItem value="100%" label="Local Forensic Scan" sub="Data Privacy Preserved" />
          </div>
        </div>
        <div className="section-line" />

        {/* ── HOW IT WORKS ─────────────────────────────────────── */}
        <div className="section">
          <motion.div
            initial={{ opacity: 0, x: -20 }}
            whileInView={{ opacity: 1, x: 0 }}
            viewport={{ once: true, margin: '-100px' }}
            transition={{ duration: 0.6 }}
          >
            <div className="section-badge">System Operations</div>
            <div style={{ marginTop: 20 }}>
              <span className="section-title-ghost">CORE</span>
              <span className="section-title-main grad-blue">CAPABILITIES</span>
            </div>
          </motion.div>

          <div className="feature-grid">
            {features.map((f, i) => (
              <FeatureCard key={i} {...f} delay={i * 0.1} />
            ))}
          </div>
        </div>

        <div className="section-line" />

        {/* ── TECH TICKER ──────────────────────────────────────── */}
        <div className="tech-section">
          <div style={{ textAlign: 'center', marginBottom: 60 }}>
            <div className="section-badge" style={{ justifyContent: 'center' }}>Technology Stack</div>
            <div className="grad-cyan" style={{ fontFamily: 'var(--font-display)', fontSize: 'clamp(36px,6vw,72px)', fontWeight: 900, marginTop: 12 }}>
              NEURAL ARCHITECTURE
            </div>
          </div>

          <div className="ticker-track" style={{ marginBottom: 20 }}>
            <div className="ticker-row ticker-l">
              {[...techStack, ...techStack].map((item, i) => (
                <span key={i} className="ticker-item">
                  {item}
                  <span className="ticker-dot">◆</span>
                </span>
              ))}
            </div>
          </div>

          <div className="ticker-track">
            <div className="ticker-row ticker-r">
              {[...techStack.slice().reverse(), ...techStack.slice().reverse()].map((item, i) => (
                <span key={i} className="ticker-item" style={{ color: 'var(--text-sub)' }}>
                  {item}
                  <span className="ticker-dot" style={{ color: 'var(--green)' }}>◆</span>
                </span>
              ))}
            </div>
          </div>
        </div>

        <div className="section-line" />

        {/* ── CTA ──────────────────────────────────────────────── */}
        <div className="cta-section">
          <motion.div
            initial={{ opacity: 0, scale: 0.95 }}
            whileInView={{ opacity: 1, scale: 1 }}
            viewport={{ once: true }}
            transition={{ duration: 0.7, type: 'spring' }}
            className="cta-inner"
          >
            <div style={{ marginBottom: 30 }}>
              <Zap size={32} color="var(--cyan)" style={{ filter: 'drop-shadow(0 0 10px rgba(0,245,255,0.8))' }} />
            </div>
            <h2 className="cta-title">INITIALIZE DETECTOR</h2>
            <p className="cta-sub">
              Upload images directly to execute dual-branch spatio-frequency scans and witness real-time forensic verdicts.
            </p>
            <div className="cta-btns">
              <Link to="/generate" className="btn btn-primary">
                <Zap size={14} /> Enter Studio
              </Link>
              <Link to="/about" className="btn btn-ghost">
                <Code size={14} /> View Architecture
              </Link>
            </div>
          </motion.div>
        </div>

        <div className="section-line" />

        {/* ── FOOTER ───────────────────────────────────────────── */}
        <footer className="footer">
          <div className="footer-logo">
            <div style={{ width: 32, height: 32, borderRadius: 8, background: 'rgba(0,245,255,0.1)', border: '1px solid var(--cyan)', display: 'flex', alignItems: 'center', justifyContent: 'center', boxShadow: 'var(--glow-cyan)' }}>
              <Globe size={16} color="var(--cyan)" />
            </div>
            <span style={{ fontFamily: 'var(--font-display)', fontSize: 18, color: 'var(--cyan)', letterSpacing: '0.12em', fontWeight: 800 }}>
              SENTRYEYE
            </span>
          </div>

          <span className="footer-copy">© 2026 · SYSTEM ONLINE. ALL SYSTEMS NOMINAL.</span>

          <div className="footer-links">
            <a href="https://github.com/calmcode47" target="_blank" rel="noreferrer" className="footer-link">
              GitHub ↗
            </a>
            <Link to="/about" className="footer-link">Architecture</Link>
          </div>
        </footer>
      </div>
    </div>
  )
}
