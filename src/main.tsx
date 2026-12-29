import '@fontsource-variable/inter';
import '@fontsource-variable/fraunces';
import '@fontsource-variable/jetbrains-mono';
import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { BrowserRouter } from 'react-router-dom';
import App from './App';
import { initProjectPersistence } from './state/persistence';
import './styles/tokens.css';
import './styles/base.css';
import './components/ui/controls.css';

const container = document.getElementById('root');

if (!container) {
  throw new Error('Deep Within could not find the #root mount point.');
}

// Restore the locally saved project (if valid) and autosave future edits.
initProjectPersistence();

createRoot(container).render(
  <StrictMode>
    <BrowserRouter>
      <App />
    </BrowserRouter>
  </StrictMode>,
);
