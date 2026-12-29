/// <reference types="vitest/config" />
import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

export default defineConfig({
  plugins: [react(), {
    name: 'social-image-url',
    transformIndexHtml(html) {
      const host = process.env.VERCEL_PROJECT_PRODUCTION_URL || process.env.VERCEL_URL;
      const origin = process.env.SITE_URL || (host ? 'https://' + host : '');
      return origin ? html.replace('content="/social-preview.png"', 'content="' + new URL('/social-preview.png', origin).href + '"') : html;
    },
  }],
  // Prebundle the lazy Implement editor before a live Experiment can be paused.
  optimizeDeps: { include: ['highlight.js/lib/core', 'highlight.js/lib/languages/python'] },
  server: {
    port: 5173,
  },
  build: {
    target: 'es2022',
    sourcemap: false,
  },
  test: {
    environment: 'jsdom',
    globals: true,
    css: true,
    // The suite spins up real TensorFlow.js runtimes (engine parity, workspace
    // integration); under parallel jsdom load the default 5 s is too tight.
    testTimeout: 10_000,
    setupFiles: ['./src/test/setup.ts'],
    include: ['src/**/*.test.{ts,tsx}'],
    coverage: {
      provider: 'v8',
      include: ['src/**/*.{ts,tsx}'],
      exclude: [
        'src/**/*.test.{ts,tsx}',
        'src/test/**',
        'src/main.tsx',
        'src/vite-env.d.ts',
        'src/types/**',
        'src/engine/testUtils.ts',
        'src/engine/reference/**',
      ],
    },
  },
});
