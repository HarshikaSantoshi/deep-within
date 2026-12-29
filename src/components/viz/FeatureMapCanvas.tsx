import { useEffect, useRef } from 'react';
import { buildColormapLut, type Colormap } from '../../design/tokens';
import { get2dContext } from './canvas';
import './viz.css';

interface FeatureMapCanvasProps {
  /** Row-major values for one channel, length = width × height. */
  values: Float32Array;
  width: number;
  height: number;
  colormap: Colormap;
  className?: string;
  ariaLabel?: string;
  title?: string;
}

/**
 * Renders a real feature-map channel with a sequential colormap. Display
 * resolution is capped at 96 px on the longest side and sampled nearest-neighbour
 * so pixels stay crisp; the canvas aspect ratio is the channel's real H:W.
 */
export function FeatureMapCanvas({
  values,
  width,
  height,
  colormap,
  className,
  ariaLabel,
  title,
}: FeatureMapCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || width < 1 || height < 1 || values.length < width * height) {
      return;
    }
    const context = get2dContext(canvas);
    if (!context) {
      return;
    }

    const scale = Math.min(1, 96 / Math.max(width, height));
    const outWidth = Math.max(1, Math.round(width * scale));
    const outHeight = Math.max(1, Math.round(height * scale));
    canvas.width = outWidth;
    canvas.height = outHeight;

    let min = Number.POSITIVE_INFINITY;
    let max = Number.NEGATIVE_INFINITY;
    for (let i = 0; i < width * height; i++) {
      const value = values[i] ?? 0;
      if (value < min) min = value;
      if (value > max) max = value;
    }
    const range = max - min;
    const lut = buildColormapLut(colormap, 256);
    const image = context.createImageData(outWidth, outHeight);
    for (let oy = 0; oy < outHeight; oy++) {
      const sy = Math.min(height - 1, Math.floor(((oy + 0.5) * height) / outHeight));
      for (let ox = 0; ox < outWidth; ox++) {
        const sx = Math.min(width - 1, Math.floor(((ox + 0.5) * width) / outWidth));
        const value = values[sy * width + sx] ?? 0;
        const t = range > 1e-12 && Number.isFinite(range) ? (value - min) / range : 0.5;
        const index = Math.max(0, Math.min(255, Math.round(t * 255)));
        const p = (oy * outWidth + ox) * 4;
        image.data[p] = lut[index * 3] ?? 0;
        image.data[p + 1] = lut[index * 3 + 1] ?? 0;
        image.data[p + 2] = lut[index * 3 + 2] ?? 0;
        image.data[p + 3] = 255;
      }
    }
    context.putImageData(image, 0, 0);
  }, [values, width, height, colormap]);

  return (
    <canvas
      ref={canvasRef}
      className={`map-canvas${className ? ` ${className}` : ''}`}
      style={{ aspectRatio: `${width} / ${height}` }}
      role="img"
      aria-label={ariaLabel}
      title={title}
    />
  );
}
