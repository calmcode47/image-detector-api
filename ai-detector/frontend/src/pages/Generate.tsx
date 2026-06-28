import { useState, useEffect, Suspense, useRef } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import axios from 'axios'
import { Zap, Download, RefreshCw, X, AlertCircle } from 'lucide-react'
import HologramOrb from '@/three/HologramOrb'
import DiffusionAnimation from '@/three/DiffusionAnimation'

interface PredictionResult {
  verdict: 'ai' | 'real'
  confidence: number
  ai_probability: number
  real_probability: number
  is_uncertain: boolean
  decision_margin: number
  gradcam: string
}

export default function Generate() {
  const [modelLoaded,  setModelLoaded]  = useState(false)
  const [device,       setDevice]       = useState('cpu')
  
  const [file,         setFile]         = useState<File | null>(null)
  const [previewUrl,   setPreviewUrl]   = useState<string | null>(null)
  const [result,       setResult]       = useState<PredictionResult | null>(null)
  const [dragActive,   setDragActive]   = useState(false)
  const [dimensions,   setDimensions]   = useState<{ width: number; height: number } | null>(null)

  const [loading,      setLoading]      = useState(false)
  const [loadingStep,  setLoadingStep]  = useState(0)
  const [imageB64,     setImageB64]     = useState<string | null>(null)
  const [timeSec,      setTimeSec]      = useState<number | null>(null)
  const [animProgress, setAnimProgress] = useState(0)
  const [toast,        setToast]        = useState<string | null>(null)

  const fileInputRef = useRef<HTMLInputElement>(null)

  const showToast = (msg: string) => {
    setToast(msg)
    setTimeout(() => setToast(null), 5000)
  }

  useEffect(() => {
    axios.get('/api/v1/health')
      .then(r => { setModelLoaded(r.data?.model_loaded ?? false); setDevice(r.data?.device ?? 'cpu') })
      .catch(() => showToast('Backend not connected. Start the FastAPI server first.'))
  }, [])

  // Image clipboard paste support
  useEffect(() => {
    const handlePaste = (e: ClipboardEvent) => {
      if (e.clipboardData && e.clipboardData.files.length > 0) {
        const item = e.clipboardData.files[0]
        if (item.type.startsWith('image/')) {
          handleFile(item)
        }
      }
    }
    window.addEventListener('paste', handlePaste)
    return () => window.removeEventListener('paste', handlePaste)
  }, [previewUrl])

  // Animation and label updates during generation
  useEffect(() => {
    if (!loading) {
      setAnimProgress(0)
      return
    }
    
    // Simulate progress
    const duration = 2.5 // 2.5 seconds estimation
    const interval = 50
    let currentProgress = 0
    
    const timer = setInterval(() => {
      currentProgress += (interval / 1000) / duration
      if (currentProgress >= 0.95) currentProgress = 0.95 // Hold at 95% until actual response
      setAnimProgress(currentProgress)
    }, interval)
    
    // Rotate loading labels
    const labelInt = setInterval(() => setLoadingStep(p => (p + 1) % 4), 600)
    
    return () => {
      clearInterval(timer)
      clearInterval(labelInt)
    }
  }, [loading])

  const handleFile = (selectedFile: File) => {
    const validTypes = ['image/jpeg', 'image/png', 'image/webp']
    if (!validTypes.includes(selectedFile.type)) {
      showToast('Unsupported file type. Please upload JPG, PNG or WEBP.')
      return
    }
    setFile(selectedFile)
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    const objUrl = URL.createObjectURL(selectedFile)
    setPreviewUrl(objUrl)
    setImageB64(null)
    setResult(null)

    // Load dimensions
    const img = new Image()
    img.src = objUrl
    img.onload = () => {
      setDimensions({ width: img.width, height: img.height })
    }
  }

  const handleDrag = (e: React.DragEvent) => {
    e.preventDefault()
    e.stopPropagation()
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true)
    } else if (e.type === 'dragleave') {
      setDragActive(false)
    }
  }

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault()
    e.stopPropagation()
    setDragActive(false)
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFile(e.dataTransfer.files[0])
    }
  }

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      handleFile(e.target.files[0])
    }
  }

  const handleGenerate = async () => {
    if (!file) { showToast('No image selected. Please upload or paste an image.'); return }
    setLoading(true)
    setImageB64(null)
    setResult(null)
    setLoadingStep(0)
    
    const formData = new FormData()
    formData.append('file', file)
    
    const startTime = performance.now()
    
    try {
      const res = await axios.post('/api/v1/predict?gradcam=true&tta=true', formData, {
        headers: { 
          'Content-Type': 'multipart/form-data',
          'X-API-Key': 'your_super_secret_key_here'
        },
      })
      const data = res.data
      setAnimProgress(1) // Force 100%
      const endTime = performance.now()
      const elapsed = parseFloat(((endTime - startTime) / 1000).toFixed(2))
      
      setTimeout(() => {
        setResult({
          verdict: data.label === 'AI_GENERATED' ? 'ai' : 'real',
          confidence: data.confidence,
          ai_probability: data.ai_probability ?? (data.is_ai_generated ? data.confidence : (1 - data.confidence)),
          real_probability: data.real_probability ?? (data.is_ai_generated ? (1 - data.confidence) : data.confidence),
          is_uncertain: data.is_uncertain ?? false,
          decision_margin: data.decision_margin ?? 0,
          gradcam: data.gradcam_overlay,
        })
        if (data.gradcam_overlay) {
          const base64Str = data.gradcam_overlay.includes('base64,') ? data.gradcam_overlay.split('base64,')[1] : data.gradcam_overlay
          setImageB64(base64Str)
        }
        setTimeSec(elapsed)
        setLoading(false)
      }, 300)
    } catch (err: any) {
      showToast(err.response?.data?.error || 'Inference error. Check FastAPI server.')
      setLoading(false)
    }
  }

  const handleRegen = () => {
    setTimeout(handleGenerate, 30)
  }

  const handleSave = () => {
    if (!imageB64) return
    const a = document.createElement('a')
    a.href = `data:image/png;base64,${imageB64}`
    a.download = `sentryeye_analysis_${Date.now()}.png`
    a.click()
  }

  const steps_labels = [
    'Preprocessing image tensor…',
    'Running spatial branch…',
    'Computing FFT magnitude…',
    'Decoding Grad-CAM overlay…',
  ]

  return (
    <div className="page">
      <div className="studio-layout">

        {/* ── HEADER ─────────────────────────────────────────── */}
        <div className="studio-header">
          <div>
            <div className="section-badge">System Interface</div>
            <div className="studio-title">
              <span className="studio-title-main">DETECTOR</span>
              <span className="studio-title-grad grad-cyan">STUDIO</span>
            </div>
          </div>

          <div className="status-badge">
            <div className={`status-dot ${modelLoaded ? 'online' : 'offline'}`} />
            <span className="status-text">
              {modelLoaded ? `Model Online · ${device.toUpperCase()}` : 'Offline'}
            </span>
          </div>
        </div>

        {/* ── STUDIO GRID ────────────────────────────────────── */}
        <div className="studio-grid">

          {/* LEFT: Controls */}
          <div className="panel cyber-card" style={{ border: 'none', background: 'var(--surface2)' }}>
            <div className="panel-head">
              <span className="panel-head-label">Forensic Parameters</span>
              <span className="panel-head-sub">Dual-Branch Fusion</span>
            </div>

            <div className="panel-body">
              {/* Hologram Orb */}
              <div className="orb-area">
                <Suspense fallback={null}>
                  <HologramOrb isGenerating={loading} />
                </Suspense>
              </div>

              <input
                type="file"
                ref={fileInputRef}
                onChange={handleFileChange}
                accept=".jpg,.jpeg,.png,.webp"
                style={{ display: 'none' }}
              />

              {/* Drop / Paste Image Section */}
              <div
                onDragEnter={handleDrag}
                onDragOver={handleDrag}
                onDragLeave={handleDrag}
                onDrop={handleDrop}
                onClick={() => fileInputRef.current?.click()}
                className="cyber-card"
                style={{
                  height: 240,
                  display: 'flex',
                  flexDirection: 'column',
                  alignItems: 'center',
                  justifyContent: 'center',
                  cursor: 'pointer',
                  border: dragActive ? '1px dashed var(--cyan)' : '1px dashed var(--border)',
                  background: dragActive ? 'rgba(0, 245, 255, 0.05)' : 'rgba(6,9,19,0.5)',
                  borderRadius: 'var(--r-md)',
                  padding: 20,
                  marginTop: 10,
                  transition: 'all 0.3s ease',
                  boxShadow: dragActive ? '0 0 15px rgba(0, 245, 255, 0.15)' : 'none',
                }}
                data-hover
              >
                {previewUrl ? (
                  <img src={previewUrl} alt="Preview" style={{ maxHeight: 200, objectFit: 'contain', borderRadius: 'var(--r-sm)' }} />
                ) : (
                  <div style={{ textAlign: 'center', pointerEvents: 'none' }}>
                    <div style={{ fontFamily: 'var(--font-display)', fontSize: 14, color: 'var(--text-mid)', letterSpacing: '0.12em', textTransform: 'uppercase' }}>
                      DROP IMAGE OR PASTE HERE
                    </div>
                    <div style={{ fontFamily: 'var(--font-mono)', fontSize: 9, color: 'var(--text-dim)', marginTop: 8, letterSpacing: '0.08em' }}>
                      CLICK TO BROWSE · JPG/PNG/WEBP
                    </div>
                  </div>
                )}
              </div>

              {file && (
                <div
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    border: '1px solid rgba(0, 245, 255, 0.1)',
                    background: 'var(--surface3)',
                    borderRadius: 'var(--r-sm)',
                    padding: '8px 12px',
                    fontSize: 11,
                    fontFamily: 'var(--font-mono)',
                    color: 'var(--text-mid)',
                    marginTop: 12,
                  }}
                >
                  <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', flex: 1 }}>{file.name}</span>
                  <span style={{ opacity: 0.6, marginLeft: 12, marginRight: 12 }}>{(file.size / 1024).toFixed(1)} KB</span>
                  <button
                    onClick={(e) => { e.stopPropagation(); setFile(null); setPreviewUrl(null); setResult(null); setImageB64(null); setDimensions(null) }}
                    style={{ background: 'none', border: 'none', color: 'var(--cyan)', fontWeight: 'bold', fontSize: 13, cursor: 'pointer' }}
                  >
                    ×
                  </button>
                </div>
              )}

              {/* Generate button */}
              <button
                onClick={handleGenerate}
                disabled={loading || !file}
                className="btn btn-primary gen-btn"
                style={{ marginTop: 16 }}
              >
                {loading ? (
                  <>
                    <motion.span animate={{ rotate: 360 }} transition={{ duration: 1, repeat: Infinity, ease: 'linear' }} style={{ display: 'inline-flex' }}>
                      <Zap size={15} />
                    </motion.span>
                    ANALYSING…
                  </>
                ) : (
                  <>
                    <Zap size={15} />
                    RUN FORENSIC SCAN
                  </>
                )}
              </button>
            </div>
          </div>

          {/* RIGHT: Output */}
          <div className="panel output-panel cyber-card" style={{ border: 'none', background: 'var(--surface2)' }}>
            <div className="panel-head">
              <span className="panel-head-label">Output Buffer</span>
              {timeSec && <span className="panel-head-sub" style={{ color: 'var(--cyan)' }}>Analyzed in {timeSec}s</span>}
            </div>

            <div className="output-body">
              <AnimatePresence mode="wait">

                {/* Image result */}
                {!loading && result && (
                  <motion.div
                    key="result"
                    style={{ width: '100%', display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', padding: '20px 10px' }}
                    initial={{ opacity: 0, scale: 0.97 }}
                    animate={{ opacity: 1, scale: 1 }}
                    exit={{ opacity: 0 }}
                    transition={{ duration: 0.5, ease: [0.23, 1, 0.32, 1] }}
                  >
                    {/* Big Forensic Icon */}
                    <div style={{
                      width: 80,
                      height: 80,
                      borderRadius: '50%',
                      background: result?.is_uncertain ? 'rgba(245, 158, 11, 0.08)' : result?.verdict === 'ai' ? 'rgba(239, 68, 68, 0.08)' : 'rgba(0, 245, 255, 0.08)',
                      border: `1px solid ${result?.is_uncertain ? '#f59e0b' : result?.verdict === 'ai' ? '#ef4444' : 'var(--cyan)'}`,
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      marginBottom: 16,
                      boxShadow: result?.is_uncertain ? '0 0 20px rgba(245, 158, 11, 0.18)' : result?.verdict === 'ai' ? '0 0 20px rgba(239, 68, 68, 0.2)' : '0 0 20px rgba(0, 245, 255, 0.2)',
                    }}>
                      <Zap size={32} color={result?.is_uncertain ? '#f59e0b' : result?.verdict === 'ai' ? '#ef4444' : 'var(--cyan)'} />
                    </div>

                    <div style={{ fontFamily: 'var(--font-display)', fontSize: 44, fontWeight: 900, letterSpacing: '0.06em', textTransform: 'uppercase', color: result?.is_uncertain ? '#f59e0b' : result?.verdict === 'ai' ? '#ef4444' : '#00ff9d', marginBottom: 4 }}>
                      {result?.is_uncertain ? 'UNCERTAIN' : result?.verdict === 'ai' ? 'AI GENERATED' : 'REAL PHOTO'}
                    </div>
                    
                    <div style={{
                      fontFamily: 'var(--font-mono)',
                      fontSize: 13,
                      color: 'var(--cyan)',
                      letterSpacing: '0.12em',
                      textTransform: 'uppercase',
                      marginBottom: 16,
                      background: 'rgba(0, 245, 255, 0.04)',
                      border: '1px solid rgba(0, 245, 255, 0.15)',
                      padding: '8px 16px',
                      borderRadius: 'var(--r-sm)',
                      fontWeight: 700,
                      boxShadow: '0 0 15px rgba(0, 245, 255, 0.08)',
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: '8px',
                    }}>
                      <span className="status-dot online" style={{ background: 'var(--cyan)', boxShadow: '0 0 8px var(--cyan)', margin: 0 }} />
                      {result?.is_uncertain ? 'LOW CONFIDENCE FORENSIC MATCH' : `VERDICT DETERMINED WITH ${((result?.confidence ?? 0) * 100).toFixed(1)}% CONFIDENCE`}
                    </div>

                    {/* Telemetry Dashboard Grid */}
                    <div style={{
                      display: 'grid',
                      gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))',
                      gap: '16px',
                      width: '100%',
                      marginTop: '16px',
                      marginBottom: '20px',
                    }}>
                      {/* Left Block: Image Metadata */}
                      <div className="cyber-card" style={{ padding: '16px', background: 'rgba(255,255,255,0.02)', border: '1px solid var(--border)' }}>
                        <div style={{ fontFamily: 'var(--font-display)', fontSize: '14px', color: 'var(--cyan)', letterSpacing: '0.1em', marginBottom: '12px', textTransform: 'uppercase', fontWeight: 700 }}>
                          File System Telemetry
                        </div>
                        <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                          {[
                            { label: 'File Name', val: file?.name },
                            { label: 'File Size', val: `${((file?.size ?? 0) / 1024).toFixed(1)} KB` },
                            { label: 'MIME Type', val: file?.type },
                            { label: 'Dimensions', val: dimensions ? `${dimensions.width} x ${dimensions.height} px` : 'Detecting...' },
                          ].map((item, i) => (
                            <div key={i} style={{ display: 'flex', justifyContent: 'space-between', fontSize: '13px', fontFamily: 'var(--font-mono)' }}>
                              <span style={{ color: 'var(--text-dim)' }}>{item.label}:</span>
                              <span style={{ color: 'var(--text-mid)', textAlign: 'right', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', maxWidth: '240px' }} title={item.val ?? ''}>{item.val}</span>
                            </div>
                          ))}
                        </div>
                      </div>

                      {/* Right Block: Neural Diagnostics */}
                      <div className="cyber-card" style={{ padding: '16px', background: 'rgba(255,255,255,0.02)', border: '1px solid var(--border)' }}>
                        <div style={{ fontFamily: 'var(--font-display)', fontSize: '14px', color: 'var(--cyan)', letterSpacing: '0.1em', marginBottom: '12px', textTransform: 'uppercase', fontWeight: 700 }}>
                          Neural Diagnostics
                        </div>
                        <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                          {[
                            { label: 'Device Engine', val: device.toUpperCase() },
                            { label: 'Execution Speed', val: timeSec ? `${timeSec}s` : 'N/A' },
                            { label: 'AI Probability', val: `${((result?.ai_probability ?? 0) * 100).toFixed(0)}%` },
                            { label: 'Real Probability', val: `${((result?.real_probability ?? 0) * 100).toFixed(0)}%` },
                            { label: 'Decision Margin', val: `${((result?.decision_margin ?? 0) * 100).toFixed(1)}%` },
                          ].map((item, i) => (
                            <div key={i} style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '13px', fontFamily: 'var(--font-mono)' }}>
                              <span style={{ color: 'var(--text-dim)' }}>{item.label}:</span>
                              {item.label.includes('Probability') ? (
                                <span style={{
                                  background: item.label.includes('AI') ? 'rgba(239, 68, 68, 0.08)' : 'rgba(0, 255, 157, 0.08)',
                                  border: item.label.includes('AI') ? '1px solid rgba(239, 68, 68, 0.25)' : '1px solid rgba(0, 255, 157, 0.25)',
                                  padding: '4px 10px',
                                  borderRadius: '4px',
                                  color: item.label.includes('AI') ? '#ef4444' : '#00ff9d',
                                  fontWeight: 'bold',
                                  fontSize: '13px',
                                  boxShadow: item.label.includes('AI') ? '0 0 8px rgba(239, 68, 68, 0.1)' : '0 0 8px rgba(0, 255, 157, 0.1)'
                                }}>
                                  {item.val}
                                </span>
                              ) : (
                                <span style={{ color: 'var(--text-mid)' }}>{item.val}</span>
                              )}
                            </div>
                          ))}
                        </div>
                      </div>
                    </div>

                    <div className="action-row" style={{ width: '100%' }}>
                      <button className="btn btn-primary" onClick={handleSave}>
                        <Download size={14} /> Save Forensic Map
                      </button>
                      <button className="btn btn-ghost" onClick={handleRegen}>
                        <RefreshCw size={14} /> Re-run
                      </button>
                      <button
                        className="btn btn-ghost"
                        style={{ flex: 'none', padding: '12px 14px' }}
                        onClick={() => { setImageB64(null); setTimeSec(null); setResult(null) }}
                      >
                        <X size={14} />
                      </button>
                    </div>
                  </motion.div>
                )}

                {/* Idle / Loading state */}
                {(!imageB64 || loading) && (
                  <motion.div
                    key="idle"
                    style={{ width: '100%', display: 'flex', flexDirection: 'column', alignItems: 'center' }}
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    exit={{ opacity: 0 }}
                  >
                    <div className="noise-container">
                      <Suspense fallback={null}>
                        <DiffusionAnimation progress={animProgress} />
                      </Suspense>
                    </div>

                    <AnimatePresence mode="wait">
                      {loading ? (
                        <motion.div
                          key={loadingStep}
                          className="loading-label"
                          initial={{ opacity: 0, y: 10 }}
                          animate={{ opacity: 1, y: 0 }}
                          exit={{ opacity: 0, y: -10 }}
                          transition={{ duration: 0.3 }}
                        >
                          <motion.span
                            animate={{ rotate: 360 }}
                            transition={{ duration: 1.2, repeat: Infinity, ease: 'linear' }}
                            style={{ display: 'inline-flex' }}
                          >
                            <Zap size={12} color="var(--cyan)" />
                          </motion.span>
                          {steps_labels[loadingStep]}
                        </motion.div>
                      ) : (
                        <motion.div
                          key="idle-label"
                          className="idle-label"
                          initial={{ opacity: 0 }}
                          animate={{ opacity: 1 }}
                          exit={{ opacity: 0 }}
                        >
                          AWAITING IMAGE INPUT
                          <br />
                          <span style={{ fontSize: 9, letterSpacing: '0.15em', color: 'var(--text-sub)', textTransform: 'uppercase' }}>
                            Paste or drag-drop image to scan
                          </span>
                        </motion.div>
                      )}
                    </AnimatePresence>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
          </div>
        </div>

        {/* Forensic Map section */}
        <AnimatePresence>
          {!loading && imageB64 && (
            <motion.div
              initial={{ opacity: 0, y: 30 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: 20 }}
              transition={{ duration: 0.6, ease: [0.23, 1, 0.32, 1] }}
              className="panel cyber-card"
              style={{ marginTop: 24, border: 'none', background: 'var(--surface2)', width: '100%' }}
            >
              <div className="panel-head" style={{ borderBottom: '1px solid var(--border)', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span className="panel-head-label">Forensic Classification Map</span>
                <span className="panel-head-sub" style={{ color: 'var(--cyan)' }}>Spatio-Frequency Grad-CAM XAI</span>
              </div>
              <div className="panel-body" style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', padding: '24px' }}>
                <div className="generated-img" style={{ maxWidth: '640px', border: '1px solid var(--border)', boxShadow: '0 0 30px rgba(0,245,255,0.06)' }}>
                  <img
                    src={`data:image/png;base64,${imageB64}`}
                    alt="Forensic Scan Map"
                    style={{ width: '100%', height: 'auto', display: 'block', borderRadius: 'var(--r-sm)' }}
                  />
                </div>
                <p style={{ fontFamily: 'var(--font-mono)', fontSize: 12, color: 'var(--text-dim)', marginTop: 16, textAlign: 'center', maxWidth: '600px', lineHeight: 1.6 }}>
                  <strong style={{ color: 'var(--cyan)' }}>EXPLAINABLE AI DIAGNOSTICS:</strong> The activation map above highlights the spatial and spectral regions that most heavily influenced the neural model's prediction. High-intensity areas mark synthetic frequency distortions or upsampling grid anomalies.
                </p>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </div>

      {/* Toast */}
      <AnimatePresence>
        {toast && (
          <motion.div
            key="toast"
            className="toast"
            initial={{ opacity: 0, y: 50, scale: 0.95 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 30, scale: 0.95 }}
            transition={{ duration: 0.35, ease: [0.23, 1, 0.32, 1] }}
          >
            <AlertCircle size={15} />
            {toast}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
