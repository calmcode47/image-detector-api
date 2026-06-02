import { useRef, useState, useEffect, Suspense } from 'react'
import { motion, useScroll, useInView } from 'framer-motion'
import AboutScene from '@/three/AboutScene'

function Section({ badge, titleGhost, titleGrad, children }: {
  badge: string
  titleGhost: string
  titleGrad: string
  children: React.ReactNode
}) {
  const ref = useRef<HTMLDivElement>(null)
  const inView = useInView(ref, { once: true, margin: '-50px' })
  return (
    <motion.div
      ref={ref}
      initial={{ opacity: 0, y: 28 }}
      animate={inView ? { opacity: 1, y: 0 } : {}}
      transition={{ duration: 0.65, ease: [0.23, 1, 0.32, 1] }}
    >
      <div className="section-badge">{badge}</div>
      <div style={{ marginTop: 14, marginBottom: 32 }}>
        <span className="about-title-ghost">{titleGhost}</span>
        <span className="about-title-main grad-cyan">{titleGrad}</span>
      </div>
      {children}
    </motion.div>
  )
}

function PipelineStep({ num, title, tags, desc }: { num: string; title: string; tags: string[]; desc: string }) {
  const ref = useRef<HTMLDivElement>(null)
  const inView = useInView(ref, { once: true, margin: '-20px' })
  return (
    <motion.div
      ref={ref}
      className="pipeline-step"
      initial={{ opacity: 0, x: -16 }}
      animate={inView ? { opacity: 1, x: 0 } : {}}
      transition={{ duration: 0.45 }}
    >
      <div className="pipeline-num">{num}</div>
      <div className="pipeline-content">
        <h4 className="pipeline-title">{title}</h4>
        <p className="pipeline-desc">{desc}</p>
        <div className="pipeline-tags">
          {tags.map((t, i) => <span key={i} className="tag">{t}</span>)}
        </div>
      </div>
    </motion.div>
  )
}

export default function About() {
  const containerRef = useRef<HTMLDivElement>(null)
  const [scrollProgress, setScrollProgress] = useState(0)

  const { scrollYProgress } = useScroll({ target: containerRef, offset: ['start start', 'end end'] })

  useEffect(() => {
    return scrollYProgress.on('change', setScrollProgress)
  }, [scrollYProgress])

  const pipelineData = [
    { num: '01', title: 'Image Preprocessing', tags: ['FastAPI', 'Normalization', 'Resizing'], desc: 'The input image is resized to 224x224 and normalized using standard ImageNet mean and standard deviation.' },
    { num: '02', title: 'Spatial Branch Extraction', tags: ['EfficientNet V2-S', 'Semantic Features', '1280-dim'], desc: 'The spatial branch extracts high-level semantic and texture representations from the pixel space of the image.' },
    { num: '03', title: 'FFT Branch Extraction', tags: ['Fast Fourier Transform', 'Frequency Domain', '256-dim'], desc: 'The frequency branch computes the 2D FFT magnitude spectrum to expose periodic upsampling grid artifacts.' },
    { num: '04', title: 'Feature Fusion', tags: ['Concatenation', 'MLP Head', '1536-dim'], desc: 'The 1280-dim spatial features and 256-dim frequency features are concatenated and fed into a multi-layer perceptron.' },
    { num: '05', title: 'Calibrated Verdict', tags: ['Threshold Sweep', 'F1-Score Optimization', 'Calibrated 0.55'], desc: 'The output probabilities are calibrated against an optimized decision boundary (0.55) to output the final classification.' },
  ]

  const metrics = [
    { val: '98.3%', label: 'F1 Score',     sub: 'Balanced test set' },
    { val: '98.7%', label: 'AI Recall',    sub: 'True positive rate' },
    { val: '0.55',  label: 'Calibrated Threshold', sub: 'Validation optimized' },
  ]

  return (
    <div ref={containerRef} className="page" style={{ paddingTop: 64 }}>
      <div className="about-layout">

        {/* ── LEFT: Scrollable content ─────────────────────── */}
        <div className="about-left">

          {/* 01 Overview */}
          <Section badge="001 / Architecture" titleGhost="NEURAL" titleGrad="ARCHITECTURE">
            <div className="about-prose">
              <p>
                SentryEye implements a state-of-the-art dual-branch image forensic detector, entirely optimized for local execution on Apple Silicon.
              </p>
              <p>
                This project bypasses cloud dependencies, leveraging Metal Performance Shaders (MPS) to execute complex PyTorch tensor operations directly on the M4 GPU. By combining a spatial CNN branch and a frequency-domain Fast Fourier Transform (FFT) branch, we achieve highly accurate deepfake detection.
              </p>
            </div>
            <div className="divider" style={{ marginTop: 40 }} />
          </Section>

          {/* 02 Pipeline */}
          <Section badge="002 / Pipeline" titleGhost="DETECTION" titleGrad="PIPELINE">
            <div className="about-prose">
              <p>
                The dual-branch architecture consists of two specialized feature extraction pipelines operating in tandem. Here is the step-by-step data flow during training and inference:
              </p>
            </div>
            
            <div className="pipeline">
              {pipelineData.map((p, i) => (
                <PipelineStep key={i} num={p.num} title={p.title} tags={p.tags} desc={p.desc} />
              ))}
            </div>
            
            <div className="divider" style={{ marginTop: 40 }} />
          </Section>

          {/* 03 Training Results */}
          <Section badge="003 / Telemetry" titleGhost="SYSTEM" titleGrad="TELEMETRY">
            <div className="metrics-grid">
              {metrics.map((m, i) => (
                <motion.div
                  key={i}
                  className="metric-card"
                  initial={{ opacity: 0, y: 16 }}
                  whileInView={{ opacity: 1, y: 0 }}
                  viewport={{ once: true }}
                  transition={{ delay: i * 0.1, duration: 0.45 }}
                >
                  <span className="metric-val">{m.val}</span>
                  <span className="metric-label">{m.label}</span>
                  <span className="metric-sub">{m.sub}</span>
                </motion.div>
              ))}
            </div>
            <div
              style={{
                borderLeft: '2px solid var(--cyan)',
                paddingLeft: 16,
                background: 'rgba(0,245,255,0.05)',
                borderRadius: '0 6px 6px 0',
                padding: '16px 20px',
                marginTop: 24,
                boxShadow: 'inset 4px 0 0 var(--cyan)'
              }}
            >
              <p style={{ fontFamily: 'var(--font-mono)', fontSize: 12, lineHeight: 1.75, color: 'var(--text-mid)' }}>
                <strong style={{ color: 'var(--cyan)' }}>ANALYSIS:</strong> F1 Score optimized to 98.3% by calibrating the decision threshold to 0.55 on the validation set. Spatio-frequency fusion effectively eliminates false positives in high-frequency natural textures.
              </p>
            </div>
            <div className="divider" style={{ marginTop: 40 }} />

            {/* Mobile 3D scene */}
            <div className="mobile-3d" style={{ marginTop: 24 }}>
              <Suspense fallback={
                <div style={{ width: '100%', height: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center', fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--text-sub)' }}>
                  INITIALIZING NEURAL GRAPH…
                </div>
              }>
                <AboutScene scrollProgress={scrollProgress} />
              </Suspense>
            </div>
          </Section>

          {/* 04 Creator */}
          <Section badge="004 / Operator" titleGhost="SYSTEM" titleGrad="OPERATOR">
            <div className="creator-card">
              <div className="creator-header">
                <div className="creator-avatar" />
                <div>
                  <div className="creator-name">Mayank</div>
                  <div className="creator-role">AI Engineer / Full-Stack</div>
                </div>
              </div>
              <p className="creator-bio">
                Building SentryEye as a solo engineering project on Apple Silicon M4. Final year student at DAV Institute of Engineering and Technology, Jalandhar. Focus: deep learning, digital image forensics, and full-stack product development.
              </p>
              <a
                href="https://github.com/calmcode47"
                target="_blank"
                rel="noreferrer"
                className="btn btn-ghost"
                style={{ width: 'fit-content' }}
              >
                Access GitHub Repository ↗
              </a>
            </div>
          </Section>
        </div>

        {/* ── RIGHT: Sticky 3D Scene ────────────────────────── */}
        <div className="about-right">
          <div className="scroll-indicator">
            <div className="scroll-bar">
              <div className="scroll-fill" style={{ height: `${scrollProgress * 100}%` }} />
            </div>
            <span className="scroll-label">SCROLL / EXPLORE</span>
          </div>

          <Suspense fallback={null}>
            <AboutScene scrollProgress={scrollProgress} />
          </Suspense>
        </div>
      </div>
    </div>
  )
}
