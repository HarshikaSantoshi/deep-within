import { useEffect, useRef } from 'react';
import { get2dContext } from './canvas';
import './viz.css';

interface InputTensorCanvasProps {
  /** Float32 tensor values in [0, 1], row-major [height × width × channels]. */
  data: Float32Array;
  height: number;
  width: number;
  channels: 1 | 3;
  className?: string;
  ariaLabel?: string;
  title?: string;
}

/**
 * Draws the exact tensor the network receives: RGB for 3-channel inputs and
 * luminance for grayscale inputs, nearest-neighbour scaled at real H:W aspect.
 */
export function InputTensorCanvas({
  data,
  height,
  width,
  channels,
  className,
  ariaLabel,
  title,
}: InputTensorCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || width < 1 || height < 1 || data.length < width * height * channels) {
      return;
    }
    const context = get2dContext(canvas);
    if (!context) {
      return;
    }
    const scale = Math.min(1, 128 / Math.max(width, height));
    const outWidth = Math.max(1, Math.round(width * scale));
    const outHeight = Math.max(1, Math.round(height * scale));
    canvas.width = outWidth;
    canvas.height = outHeight;
    const image = context.createImageData(outWidth, outHeight);
    for (let oy = 0; oy < outHeight; oy++) {
      const sy = Math.min(height - 1, Math.floor(((oy + 0.5) * height) / outHeight));
      for (let ox = 0; ox < outWidth; ox++) {
        const sx = Math.min(width - 1, Math.floor(((ox + 0.5) * width) / outWidth));
        const p = (oy * outWidth + ox) * 4;
        if (channels === 1) {
          const v = Math.round(Math.max(0, Math.min(1, data[sy * width + sx] ?? 0)) * 255);
          image.data[p] = v;
          image.data[p + 1] = v;
          image.data[p + 2] = v;
        } else {
          const base = (sy * width + sx) * 3;
          image.data[p] = Math.round(Math.max(0, Math.min(1, data[base] ?? 0)) * 255);
          image.data[p + 1] = Math.round(Math.max(0, Math.min(1, data[base + 1] ?? 0)) * 255);
          image.data[p + 2] = Math.round(Math.max(0, Math.min(1, data[base + 2] ?? 0)) * 255);
        }
        image.data[p + 3] = 255;
      }
    }
    context.putImageData(image, 0, 0);
  }, [data, height, width, channels]);

  return (
    <canvas
      ref={canvasRef}
      className={`map-canvas input-canvas${className ? ` ${className}` : ''}`}
      style={{ aspectRatio: `${width} / ${height}` }}
      role="img"
      aria-label={ariaLabel}
      title={title}
    />
  );
}
