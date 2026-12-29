import { create } from 'zustand';
import { THEME_STORAGE_KEY, type ThemeName } from '../design/tokens';

function readInitialTheme(): ThemeName {
  if (typeof document !== 'undefined' && document.documentElement.dataset.theme === 'dark') {
    return 'dark';
  }
  return 'light';
}

interface ThemeState {
  theme: ThemeName;
  setTheme(theme: ThemeName): void;
  toggle(): void;
}

export const useThemeStore = create<ThemeState>((set, get) => ({
  theme: readInitialTheme(),
  setTheme(theme) {
    if (typeof document !== 'undefined') {
      document.documentElement.dataset.theme = theme;
    }
    try {
      localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // Storage may be unavailable (private mode / quota); theme still applies.
    }
    set({ theme });
  },
  toggle() {
    get().setTheme(get().theme === 'light' ? 'dark' : 'light');
  },
}));
