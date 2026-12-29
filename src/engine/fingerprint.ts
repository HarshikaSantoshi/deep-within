import type { Architecture } from '../types';

/**
 * Stable structural fingerprint of an architecture. Includes everything that
 * affects weights or computation (seed, layer ids, types and configs) and
 * excludes presentation metadata (names, description, timestamps).
 */

export function stableStringify(value: unknown): string {
  if (value === null || typeof value !== 'object') {
    return JSON.stringify(value) ?? 'null';
  }
  if (Array.isArray(value)) {
    return `[${value.map((item) => stableStringify(item)).join(',')}]`;
  }
  const record = value as Record<string, unknown>;
  const keys = Object.keys(record).sort();
  return `{${keys
    .map((key) => `${JSON.stringify(key)}:${stableStringify(record[key])}`)
    .join(',')}}`;
}

export function fnv1a32(text: string, seed = 0x811c9dc5): number {
  let hash = seed >>> 0;
  for (let i = 0; i < text.length; i++) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return hash >>> 0;
}

export function fingerprintArchitecture(architecture: Architecture): string {
  const payload = {
    seed: architecture.seed,
    layers: architecture.layers.map((layer) => ({
      id: layer.id,
      type: layer.type,
      config: layer.config,
    })),
  };
  const text = stableStringify(payload);
  const a = fnv1a32(text).toString(16).padStart(8, '0');
  const b = fnv1a32(text, 0x9e3779b9).toString(16).padStart(8, '0');
  return `dw1-${a}${b}`;
}
