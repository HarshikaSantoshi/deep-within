/**
 * Pure image utilities for Architect inputs: deterministic built-in sample
 * images, resampling and conversion into the network's input tensor
 * (height × width × channels, float32 in [0, 1], NHWC row-major).
 */

export interface RgbaImage {
  width: number;
  height: number;
  data: Uint8ClampedArray;
}

export const SAMPLE_SIZE = 96;

export type SampleId = 'rings' | 'checker' | 'blocks' | 'stripes' | 'gradient' | 'garden';

export const SAMPLE_IDS: readonly SampleId[] = [
  'rings',
  'checker',
  'blocks',
  'stripes',
  'gradient',
  'garden',
];

export const SAMPLE_INFO: Record<SampleId, { title: string; description: string }> = {
  rings: { title: 'Concentric rings', description: 'Curved edges and a warm disc — good for edge filters.' },
  checker: { title: 'Checkerboard', description: 'High-frequency corners behind a soft disc.' },
  blocks: { title: 'Colour blocks', description: 'Flat regions with strong colour boundaries.' },
  stripes: { title: 'Diagonal stripes', description: 'Orientation pattern with a brightness ramp.' },
  gradient: { title: 'Soft gradient', description: 'Smooth colour field with one bright highlight.' },
  garden: { title: 'Bokeh garden', description: 'Overlapping soft discs on a dark field.' },
};

type Rgb = [number, number, number];

function mix(a: Rgb, b: Rgb, t: number): Rgb {
  const clamped = Math.min(1, Math.max(0, t));
  return [
    a[0] + (b[0] - a[0]) * clamped,
    a[1] + (b[1] - a[1]) * clamped,
    a[2] + (b[2] - a[2]) * clamped,
  ];
}

function createImage(size: number, pixel: (u: number, v: number) => Rgb): RgbaImage {
  const data = new Uint8ClampedArray(size * size * 4);
  let offset = 0;
  for (let y = 0; y < size; y++) {
    const v = (y + 0.5) / size;
    for (let x = 0; x < size; x++) {
      const u = (x + 0.5) / size;
      const [r, g, b] = pixel(u, v);
      data[offset++] = Math.max(0, Math.min(255, Math.round(r)));
      data[offset++] = Math.max(0, Math.min(255, Math.round(g)));
      data[offset++] = Math.max(0, Math.min(255, Math.round(b)));
      data[offset++] = 255;
    }
  }
  return { width: size, height: size, data };
}

const IVORY: Rgb = [244, 238, 222];
const INDIGO: Rgb = [52, 66, 184];
const TEAL: Rgb = [20, 163, 160];
const AMBER: Rgb = [240, 180, 92];
const GRAPHITE: Rgb = [30, 34, 42];
const MIDNIGHT: Rgb = [16, 24, 52];

function ringsPixel(u: number, v: number): Rgb {
  const dx = u - 0.5;
  const dy = v - 0.5;
  const d = Math.hypot(dx, dy);
  const wave = Math.sin(d * 42 - 0.6);
  let color: Rgb = MIDNIGHT;
  if (wave > 0.3) {
    color = IVORY;
  } else if (wave > -0.25) {
    color = mix(TEAL, [87, 230, 216], Math.max(0, 1 - d * 1.3));
  }
  const sun = Math.hypot(u - 0.7, v - 0.3);
  if (sun < 0.075) {
    color = AMBER;
  } else if (sun < 0.1) {
    color = mix(color, AMBER, 0.55);
  }
  const vignette = 0.72 + 0.28 * (1 - Math.min(1, d * 1.35));
  return [color[0] * vignette, color[1] * vignette, color[2] * vignette];
}

function checkerPixel(u: number, v: number): Rgb {
  const cx = Math.floor(u * 8);
  const cy = Math.floor(v * 8);
  let color: Rgb = (cx + cy) % 2 === 0 ? IVORY : INDIGO;
  const d = Math.hypot(u - 0.5, v - 0.5);
  if (d < 0.24) {
    color = mix(TEAL, [87, 230, 216], (u + v) * 0.4);
  } else if (d < 0.275) {
    color = GRAPHITE;
  }
  return color;
}

function blocksPixel(u: number, v: number): Rgb {
  let color: Rgb = IVORY;
  if (u < 0.44 && v < 0.56) {
    color = mix(INDIGO, [86, 104, 232], v);
  } else if (u > 0.56 && v < 0.5) {
    color = mix(TEAL, [87, 230, 216], u - 0.56);
  } else if (u > 0.58 && v > 0.62 && u < 0.88 && v < 0.9) {
    color = GRAPHITE;
  }
  const disc = Math.hypot(u - 0.32, v - 0.76);
  if (disc < 0.17) {
    color = AMBER;
  } else if (disc < 0.2) {
    color = mix(color, GRAPHITE, 0.45);
  }
  return color;
}

function stripesPixel(u: number, v: number): Rgb {
  const palette: Rgb[] = [INDIGO, IVORY, TEAL, AMBER];
  const t = (u + v) * 4.5;
  const index = ((Math.floor(t) % palette.length) + palette.length) % palette.length;
  const color = palette[index] ?? IVORY;
  const brightness = 0.68 + 0.32 * v;
  return [color[0] * brightness, color[1] * brightness, color[2] * brightness];
}

function gradientPixel(u: number, v: number): Rgb {
  let color = mix(INDIGO, TEAL, u);
  color = mix(color, [12, 16, 34], v * 0.55);
  const sun = Math.hypot(u - 0.28, v - 0.3);
  if (sun < 0.1) {
    color = mix(IVORY, AMBER, sun / 0.1);
  } else if (sun < 0.16) {
    color = mix(color, AMBER, 0.35 * (1 - (sun - 0.1) / 0.06));
  }
  return color;
}

const GARDEN_DISCS: Array<{ x: number; y: number; r: number; color: Rgb }> = [
  { x: 0.27, y: 0.35, r: 0.27, color: INDIGO },
  { x: 0.68, y: 0.28, r: 0.21, color: TEAL },
  { x: 0.54, y: 0.68, r: 0.3, color: AMBER },
  { x: 0.82, y: 0.76, r: 0.17, color: [214, 86, 96] },
  { x: 0.14, y: 0.82, r: 0.16, color: [87, 230, 216] },
];

function gardenPixel(u: number, v: number): Rgb {
  let r = 14;
  let g = 18;
  let b = 30;
  for (const disc of GARDEN_DISCS) {
    const d = Math.hypot(u - disc.x, v - disc.y);
    if (d < disc.r) {
      const weight = (1 - d / disc.r) ** 2 * 0.92;
      r += disc.color[0] * weight;
      g += disc.color[1] * weight;
      b += disc.color[2] * weight;
    }
  }
  return [r, g, b];
}

const SAMPLE_PIXEL: Record<SampleId, (u: number, v: number) => Rgb> = {
  rings: ringsPixel,
  checker: checkerPixel,
  blocks: blocksPixel,
  stripes: stripesPixel,
  gradient: gradientPixel,
  garden: gardenPixel,
};

const sampleCache = new Map<string, RgbaImage>();

/** Deterministic built-in sample image (cached per id/size). */
export function getSampleImage(sampleId: SampleId, size = SAMPLE_SIZE): RgbaImage {
  const key = `${sampleId}:${size}`;
  const cached = sampleCache.get(key);
  if (cached) {
    return cached;
  }
  const image = createImage(size, SAMPLE_PIXEL[sampleId]);
  sampleCache.set(key, image);
  return image;
}

/**
 * Resize an RGBA image to `width × height`.
 * Downscales use an area (box) filter; pure upscales use bilinear sampling.
 */
export function resampleRgba(image: RgbaImage, width: number, height: number): RgbaImage {
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1) {
    throw new RangeError(`Invalid target size ${width}×${height}.`);
  }
  const sourceWidth = image.width;
  const sourceHeight = image.height;
  if (width === sourceWidth && height === sourceHeight) {
    return { width, height, data: new Uint8ClampedArray(image.data) };
  }
  const source = image.data;
  const out = new Uint8ClampedArray(width * height * 4);
  const upscale = width >= sourceWidth && height >= sourceHeight;

  if (upscale) {
    for (let y = 0; y < height; y++) {
      const sy = Math.min(sourceHeight - 1, Math.max(0, ((y + 0.5) * sourceHeight) / height - 0.5));
      const y0 = Math.floor(sy);
      const y1 = Math.min(sourceHeight - 1, y0 + 1);
      const fy = sy - y0;
      for (let x = 0; x < width; x++) {
        const sx = Math.min(sourceWidth - 1, Math.max(0, ((x + 0.5) * sourceWidth) / width - 0.5));
        const x0 = Math.floor(sx);
        const x1 = Math.min(sourceWidth - 1, x0 + 1);
        const fx = sx - x0;
        const p00 = (y0 * sourceWidth + x0) * 4;
        const p01 = (y0 * sourceWidth + x1) * 4;
        const p10 = (y1 * sourceWidth + x0) * 4;
        const p11 = (y1 * sourceWidth + x1) * 4;
        const o = (y * width + x) * 4;
        for (let c = 0; c < 4; c++) {
          const top = (source[p00 + c] ?? 0) * (1 - fx) + (source[p01 + c] ?? 0) * fx;
          const bottom = (source[p10 + c] ?? 0) * (1 - fx) + (source[p11 + c] ?? 0) * fx;
          out[o + c] = top * (1 - fy) + bottom * fy;
        }
      }
    }
    return { width, height, data: out };
  }

  // Area (box) filter — used when either axis is downscaled.
  for (let y = 0; y < height; y++) {
    const sy0 = (y * sourceHeight) / height;
    const sy1 = ((y + 1) * sourceHeight) / height;
    const iy0 = Math.max(0, Math.floor(sy0));
    const iy1 = Math.min(sourceHeight, Math.ceil(sy1));
    for (let x = 0; x < width; x++) {
      const sx0 = (x * sourceWidth) / width;
      const sx1 = ((x + 1) * sourceWidth) / width;
      const ix0 = Math.max(0, Math.floor(sx0));
      const ix1 = Math.min(sourceWidth, Math.ceil(sx1));
      let r = 0;
      let g = 0;
      let b = 0;
      let a = 0;
      let total = 0;
      for (let iy = iy0; iy < iy1; iy++) {
        const wy = Math.min(iy + 1, sy1) - Math.max(iy, sy0);
        if (wy <= 0) continue;
        for (let ix = ix0; ix < ix1; ix++) {
          const wx = Math.min(ix + 1, sx1) - Math.max(ix, sx0);
          if (wx <= 0) continue;
          const weight = wx * wy;
          const p = (iy * sourceWidth + ix) * 4;
          r += (source[p] ?? 0) * weight;
          g += (source[p + 1] ?? 0) * weight;
          b += (source[p + 2] ?? 0) * weight;
          a += (source[p + 3] ?? 0) * weight;
          total += weight;
        }
      }
      const o = (y * width + x) * 4;
      if (total > 0) {
        out[o] = r / total;
        out[o + 1] = g / total;
        out[o + 2] = b / total;
        out[o + 3] = a / total;
      }
    }
  }
  return { width, height, data: out };
}

/**
 * Convert an RGBA image into the network input tensor: resized to
 * `height × width`, channel-last, float32 in [0, 1]. Grayscale uses Rec. 709
 * luma (0.2126 R + 0.7152 G + 0.0722 B).
 */
export function rgbaToInputTensor(
  image: RgbaImage,
  height: number,
  width: number,
  channels: 1 | 3,
): Float32Array {
  const resized = resampleRgba(image, width, height);
  const pixels = width * height;
  const out = new Float32Array(pixels * channels);
  for (let i = 0; i < pixels; i++) {
    const r = (resized.data[i * 4] ?? 0) / 255;
    const g = (resized.data[i * 4 + 1] ?? 0) / 255;
    const b = (resized.data[i * 4 + 2] ?? 0) / 255;
    if (channels === 1) {
      out[i] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    } else {
      out[i * 3] = r;
      out[i * 3 + 1] = g;
      out[i * 3 + 2] = b;
    }
  }
  return out;
}
