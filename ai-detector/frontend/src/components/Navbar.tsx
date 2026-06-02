import { useState, useEffect } from 'react'
import { Link, useLocation } from 'react-router-dom'
import { motion, AnimatePresence } from 'framer-motion'
import { Sparkles } from 'lucide-react'

export default function Navbar() {
  const location = useLocation()
  const [scrolled, setScrolled] = useState(false)
  const [menuOpen, setMenuOpen] = useState(false)

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 20)
    window.addEventListener('scroll', onScroll, { passive: true })
    return () => window.removeEventListener('scroll', onScroll)
  }, [])

  useEffect(() => { setMenuOpen(false) }, [location])

  const links = [
    { label: 'EXPLORE',      path: '/'         },
    { label: 'ARCHITECTURE', path: '/about'    },
    { label: 'STUDIO',       path: '/generate', highlight: true },
  ]

  const isActive = (p: string) => location.pathname === p

  return (
    <>
      <nav
        className="navbar"
        style={{
          background: scrolled ? 'rgba(3,3,10,0.92)' : 'rgba(3,3,10,0.6)',
          backdropFilter: 'blur(20px) saturate(160%)',
          WebkitBackdropFilter: 'blur(20px) saturate(160%)',
          borderBottom: `1px solid ${scrolled ? 'rgba(99,102,241,0.18)' : 'rgba(255,255,255,0.05)'}`,
          boxShadow: scrolled ? '0 4px 30px rgba(0,0,0,0.6)' : 'none',
        }}
      >
        <div className="navbar-inner">
          <Link to="/" className="navbar-logo">
            <div className="navbar-logo-icon">
              <Sparkles size={15} color="#fff" />
            </div>
            <span className="navbar-logo-text">SENTRYEYE</span>
          </Link>

          {/* Desktop links */}
          <div className="navbar-links" style={{ display: 'flex', alignItems: 'center', gap: '36px' }}>
            {links.map(link => (
              <Link
                key={link.path}
                to={link.path}
                className={`nav-link${isActive(link.path) ? ' active' : ''} ${link.highlight ? 'nav-link-highlight' : ''}`}
              >
                {link.label}
                {isActive(link.path) && (
                  <motion.span layoutId="nav-bar" className="nav-link-bar" />
                )}
              </Link>
            ))}
          </div>

          {/* Hamburger */}
          <button
            className="hamburger"
            onClick={() => setMenuOpen(o => !o)}
            aria-label="Toggle menu"
          >
            <motion.span animate={{ rotate: menuOpen ? 45 : 0, y: menuOpen ? 7 : 0 }} />
            <motion.span animate={{ opacity: menuOpen ? 0 : 1 }} />
            <motion.span animate={{ rotate: menuOpen ? -45 : 0, y: menuOpen ? -7 : 0 }} />
          </button>
        </div>
      </nav>

      {/* Mobile menu */}
      <AnimatePresence>
        {menuOpen && (
          <motion.div
            key="mobile-menu"
            className="mobile-menu"
            initial={{ opacity: 0, x: 60 }}
            animate={{ opacity: 1, x: 0 }}
            exit={{ opacity: 0, x: 60 }}
            transition={{ duration: 0.35, ease: [0.23, 1, 0.32, 1] }}
            onClick={() => setMenuOpen(false)}
          >
            {links.map((link, i) => (
              <motion.div
                key={link.path}
                initial={{ opacity: 0, x: 24 }}
                animate={{ opacity: 1, x: 0 }}
                transition={{ delay: i * 0.07 }}
              >
                <Link
                  to={link.path}
                  className={`mobile-link${isActive(link.path) ? ' active' : ''}`}
                  onClick={e => e.stopPropagation()}
                >
                  {link.label}
                </Link>
              </motion.div>
            ))}
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ delay: 0.28 }}
              style={{ marginTop: 32 }}
            >
              <Link to="/generate" className="btn btn-primary" style={{ width: '100%', justifyContent: 'center' }}>
                OPEN STUDIO
              </Link>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </>
  )
}
