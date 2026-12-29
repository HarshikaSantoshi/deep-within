import type { ReceptiveFieldInfo } from '../types';

/**
 * Receptive-field tracking. See HANDOFF.md §6 for the formulas.
 *
 * For a spatial receptive field, `center` is the center (in input-image pixel
 * coordinates, possibly fractional) of the receptive field of output pixel
 * (0, 0); output pixel (y, x) is centered at
 * `center + (y * jumpY, x * jumpX)`. `size` is the receptive-field extent in
 * input pixels.
 */

export interface SpatialReceptiveField {
  scope: 'spatial';
  size: [number, number];
  jump: [number, number];
  center: [number, number];
}

export interface GlobalReceptiveField {
  scope: 'global';
  size: [number, number];
}

export interface PixelBounds {
  yStart: number;
  yEnd: number;
  xStart: number;
  xEnd: number;
}

export function initialReceptiveField(): SpatialReceptiveField {
  return { scope: 'spatial', size: [1, 1], jump: [1, 1], center: [0, 0] };
}

export function isSpatialReceptiveField(rf: ReceptiveFieldInfo): rf is SpatialReceptiveField {
  return rf.scope === 'spatial';
}

/**
 * Apply a convolution or pooling kernel to a spatial receptive field.
 * `padBefore` is the top/left padding computed by `computeSpatialPadding`.
 */
export function applyKernelReceptiveField(
  rf: ReceptiveFieldInfo,
  kernel: readonly [number, number],
  strides: readonly [number, number],
  padBefore: readonly [number, number],
): SpatialReceptiveField {
  if (rf.scope !== 'spatial') {
    throw new Error('Spatial kernels require a spatial receptive field.');
  }
  const [sizeH, sizeW] = rf.size;
  const [jumpH, jumpW] = rf.jump;
  const [centerH, centerW] = rf.center;
  const [kh, kw] = kernel;
  const [sh, sw] = strides;
  const [ph, pw] = padBefore;
  return {
    scope: 'spatial',
    size: [sizeH + (kh - 1) * jumpH, sizeW + (kw - 1) * jumpW],
    jump: [jumpH * sh, jumpW * sw],
    center: [
      centerH + ((kh - 1) / 2 - ph) * jumpH,
      centerW + ((kw - 1) / 2 - pw) * jumpW,
    ],
  };
}

export function globalReceptiveField(spatial: readonly [number, number]): GlobalReceptiveField {
  return { scope: 'global', size: [spatial[0], spatial[1]] };
}

/**
 * Inclusive integer pixel bounds (in input-image coordinates) of the receptive
 * field of output pixel (outY, outX). Bounds may extend past the image edges
 * at borders because of padding; callers clamp if they need in-image pixels.
 */
export function receptiveFieldPixelBounds(
  rf: SpatialReceptiveField,
  outY: number,
  outX: number,
): PixelBounds {
  const centerY = rf.center[0] + outY * rf.jump[0];
  const centerX = rf.center[1] + outX * rf.jump[1];
  const halfH = (rf.size[0] - 1) / 2;
  const halfW = (rf.size[1] - 1) / 2;
  return {
    yStart: Math.round(centerY - halfH),
    yEnd: Math.round(centerY + halfH),
    xStart: Math.round(centerX - halfW),
    xEnd: Math.round(centerX + halfW),
  };
}
