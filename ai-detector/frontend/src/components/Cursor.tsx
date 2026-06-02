import { useEffect, useRef } from 'react'

export default function Cursor() {
  const dotRef  = useRef<HTMLDivElement>(null)
  const ringRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const dot  = dotRef.current
    const ring = ringRef.current
    if (!dot || !ring) return

    let mx = -100, my = -100
    let rx = -100, ry = -100
    let raf: number

    const onMove = (e: MouseEvent) => {
      mx = e.clientX
      my = e.clientY
    }

    const onDown = () => {
      dot.style.transform  = 'translate(-50%, -50%) scale(0.6)'
      ring.style.transform = 'translate(-50%, -50%) scale(0.8)'
    }
    const onUp = () => {
      dot.style.transform  = 'translate(-50%, -50%) scale(1)'
      ring.style.transform = 'translate(-50%, -50%) scale(1)'
    }

    // Scale ring on hovering buttons/links
    const onEnterInteractive = () => {
      ring.style.width   = '54px'
      ring.style.height  = '54px'
      ring.style.opacity = '0.6'
    }
    const onLeaveInteractive = () => {
      ring.style.width   = '36px'
      ring.style.height  = '36px'
      ring.style.opacity = '1'
    }

    const loop = () => {
      // Dot snaps immediately
      dot.style.left = `${mx}px`
      dot.style.top  = `${my}px`

      // Ring uses lag lerp
      rx += (mx - rx) * 0.12
      ry += (my - ry) * 0.12
      ring.style.left = `${rx}px`
      ring.style.top  = `${ry}px`

      raf = requestAnimationFrame(loop)
    }

    window.addEventListener('mousemove', onMove, { passive: true })
    window.addEventListener('mousedown', onDown)
    window.addEventListener('mouseup', onUp)

    // Attach hover to all interactive elements
    const selectors = 'a, button, [role="button"], input, textarea, select, .tag'
    const updateListeners = () => {
      document.querySelectorAll<HTMLElement>(selectors).forEach(el => {
        el.addEventListener('mouseenter', onEnterInteractive)
        el.addEventListener('mouseleave', onLeaveInteractive)
      })
    }

    const observer = new MutationObserver(updateListeners)
    observer.observe(document.body, { childList: true, subtree: true })
    updateListeners()

    raf = requestAnimationFrame(loop)

    return () => {
      cancelAnimationFrame(raf)
      window.removeEventListener('mousemove', onMove)
      window.removeEventListener('mousedown', onDown)
      window.removeEventListener('mouseup', onUp)
      observer.disconnect()
    }
  }, [])

  return (
    <>
      <div ref={dotRef}  className="cursor" />
      <div ref={ringRef} className="cursor-ring" />
    </>
  )
}
