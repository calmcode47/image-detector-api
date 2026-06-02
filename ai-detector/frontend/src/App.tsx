import { Routes, Route, useLocation } from 'react-router-dom'
import { AnimatePresence, motion } from 'framer-motion'
import Landing  from '@/pages/Landing'
import About    from '@/pages/About'
import Generate from '@/pages/Generate'
import Navbar   from '@/components/Navbar'

function Page({ children }: { children: React.ReactNode }) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -6 }}
      transition={{ duration: 0.45, ease: 'easeOut' }}
    >
      {children}
    </motion.div>
  )
}

export default function App() {
  const location = useLocation()
  return (
    <>
      {/* Ambient background gradient mesh */}
      <div className="bg-mesh" />

      <Navbar />

      <AnimatePresence mode="wait">
        <Routes location={location} key={location.pathname}>
          <Route path="/"         element={<Page><Landing /></Page>}  />
          <Route path="/about"    element={<Page><About /></Page>}    />
          <Route path="/generate" element={<Page><Generate /></Page>} />
        </Routes>
      </AnimatePresence>
    </>
  )
}
