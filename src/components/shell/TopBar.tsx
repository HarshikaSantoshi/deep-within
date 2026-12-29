import type { ExecutionView } from '../../hooks/useArchitectExecution';
import { useGuide } from '../../state/guide';
import { GuideBar } from '../../features/experiments/GuideBar';
import { Link, NavLink, useLocation } from 'react-router-dom';
import { useThemeStore } from '../../state/themeStore';
import { MoonIcon, SunIcon } from '../ui/icons';
import './TopBar.css';

const WORKSPACES: ReadonlyArray<{
  id: string;
  label: string;
  to?: string;
  note?: string;
}> = [
  { id: 'library', label: 'Library', to: '/experiments' },
  { id: 'architect', label: 'Architect', to: '/architect' },
  { id: 'microscope', label: 'Microscope', to: '/microscope' },
  { id: 'experiment', label: 'Experiment', to: '/experiment' },
  { id: 'implement', label: 'Implement', to: '/implement' },
];

export function TopBar({execution}:{execution?:ExecutionView|null}) {
  const guide=useGuide(s=>s.active);
  const location=useLocation();
  const theme = useThemeStore((state) => state.theme);
  const toggle = useThemeStore((state) => state.toggle);
  const nextTheme = theme === 'light' ? 'dark' : 'light';

  return (
    <><a className="skip-link" href="#workspace" onClick={e=>{
      e.preventDefault();
      const main=document.querySelector('main');
      if(main){main.tabIndex=-1;main.focus();main.scrollIntoView()}
    }}>Skip to workspace</a><header className="topbar">
      <Link to="/" className="topbar-brand" aria-label="Deep Within home">
        <span className="topbar-mark" aria-hidden="true" />
        <span className="topbar-brand-text">Deep Within</span>
      </Link>

      <nav className="topbar-nav" aria-label="Workspaces">
        {WORKSPACES.map((item) =>
          item.to ? (
            <NavLink
              key={item.id}
              to={item.to}
              onClick={()=>window.scrollTo(0,0)}
              className={({ isActive }) => `topbar-tab${isActive ? ' is-active' : ''}`}
            >
              {item.label}
            </NavLink>
          ) : (
            <span
              key={item.id}
              className="topbar-tab is-disabled"
              aria-disabled="true"
              title={`${item.label} arrives in ${item.note}`}
            >
              {item.label}
              <span className="topbar-soon">{item.note}</span>
            </span>
          ),
        )}
      </nav>

      <div className="topbar-right">
        <button
          type="button"
          className="icon-btn topbar-theme"
          onClick={toggle}
          aria-label={`Switch to ${nextTheme} theme`}
          title={`Switch to ${nextTheme} theme`}
        >
          {theme === 'light' ? <MoonIcon size={17} /> : <SunIcon size={17} />}
        </button>
      </div>
    </header>
    {guide&&location.pathname!=='/experiments'&&<GuideBar guide={guide} execution={execution}/>}</>
  );
}
