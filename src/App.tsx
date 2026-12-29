import { lazy, Suspense, useEffect, useState } from 'react';
import { useGuide } from './state/guide';
import { useStore } from 'zustand';
import { createExperimentTabs } from './state/experimentSession';
import {WorkspaceBoundary} from './components/shell/WorkspaceBoundary';
import { Navigate, Route, Routes, useLocation } from 'react-router-dom';
import LandingPage from './features/landing/LandingPage';

// Route chunks share the engine with the lazy landing demonstration.
const ArchitectWorkspace = lazy(() => import('./features/architect/ArchitectWorkspace'));

// The Microscope shares the engine chunk shape but is its own route so both
// workspaces stay independently loadable.
const MicroscopeWorkspace = lazy(() => import('./features/microscope/MicroscopeWorkspace'));
const Library = lazy(() => import('./features/experiments/Library'));
const ExperimentWorkspace = lazy(() => import('./features/experiment/ExperimentWorkspace'));
const ImplementWorkspace = lazy(() => import('./features/implement/ImplementWorkspace'));

function WorkspaceFallback() {
  return (
    <div className="dw-route-fallback" role="status" aria-live="polite">
      <span className="dw-route-fallback-mark" aria-hidden="true" />
      Loading the laboratory…
    </div>
  );
}

export default function App() {
  const location=useLocation();
  useEffect(()=>{
    const path=location.pathname.slice(1);
    document.title=path?(path==='experiments'?'Library':path.charAt(0).toUpperCase()+path.slice(1))+' · Deep Within':'Deep Within — Deep learning, made visible.';
  },[location.pathname]);
  const [personal] = useState(createExperimentTabs);
  const tabs = useGuide(s=>s.active?.tabs) ?? personal;
  const mode = useStore(tabs.mode, state => state.active);
  useEffect(() => () => {
    personal.dispose();
    useGuide.getState().active?.tabs.dispose();
  }, [personal]);
  return (
    <WorkspaceBoundary key={location.pathname}><Routes>
      <Route path="/" element={<LandingPage />} />
      <Route
        path="/architect"
        element={
          <Suspense fallback={<WorkspaceFallback />}>
            <ArchitectWorkspace />
          </Suspense>
        }
      />
      <Route
        path="/microscope"
        element={
          <Suspense fallback={<WorkspaceFallback />}>
            <MicroscopeWorkspace />
          </Suspense>
        }
      />
      <Route path="/experiments" element={<Suspense fallback={<WorkspaceFallback />}><Library /></Suspense>} />
      <Route path="/experiment" element={<Suspense fallback={<WorkspaceFallback />}>
        <ExperimentWorkspace tabs={tabs} />
      </Suspense>} />
      <Route path="/implement" element={<Suspense fallback={<WorkspaceFallback />}>
        <ImplementWorkspace session={tabs.sessions[mode]} />
      </Suspense>} />
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes></WorkspaceBoundary>
  );
}
