import type { PaddingMode } from '../types';

/**
 * Padding math — the single source of truth for spatial output sizes.
 *
 * `same` follows TensorFlow/Keras semantics:
 *   out       = ceil(in / stride)
 *   totalPad  = max((out - 1) * stride + kernel - in, 0)
 *   padBefore = floor(totalPad / 2)      (extra row/column at bottom/right)
 *   padAfter  = totalPad - padBefore
 *
 * `valid` requires kernel <= in:
 *   out = floor((in - kernel) / stride) + 1
 */

export interface AxisPadding {
  inSize: number;
  kernelSize: number;
  stride: number;
  outSize: number;
  padBefore: number;
  padAfter: number;
}

export function computeAxisPadding(
  inSize: number,
  kernelSize: number,
  stride: number,
  padding: PaddingMode,
): AxisPadding {
  assertPositiveInt(inSize, 'inSize');
  assertPositiveInt(kernelSize, 'kernelSize');
  assertPositiveInt(stride, 'stride');

  if (padding === 'valid') {
    if (kernelSize > inSize) {
      throw new RangeError(
        `Kernel size ${kernelSize} does not fit an input of size ${inSize} with valid padding.`,
      );
    }
    return {
      inSize,
      kernelSize,
      stride,
      outSize: Math.floor((inSize - kernelSize) / stride) + 1,
      padBefore: 0,
      padAfter: 0,
    };
  }

  const outSize = Math.ceil(inSize / stride);
  const totalPad = Math.max((outSize - 1) * stride + kernelSize - inSize, 0);
  const padBefore = Math.floor(totalPad / 2);
  return {
    inSize,
    kernelSize,
    stride,
    outSize,
    padBefore,
    padAfter: totalPad - padBefore,
  };
}

export interface SpatialPadding2D {
  outHeight: number;
  outWidth: number;
  padTop: number;
  padBottom: number;
  padLeft: number;
  padRight: number;
}

export function computeSpatialPadding(
  input: readonly [number, number],
  kernel: readonly [number, number],
  strides: readonly [number, number],
  padding: PaddingMode,
): SpatialPadding2D {
  const height = computeAxisPadding(input[0], kernel[0], strides[0], padding);
  const width = computeAxisPadding(input[1], kernel[1], strides[1], padding);
  return {
    outHeight: height.outSize,
    outWidth: width.outSize,
    padTop: height.padBefore,
    padBottom: height.padAfter,
    padLeft: width.padBefore,
    padRight: width.padAfter,
  };
}

function assertPositiveInt(value: number, label: string): void {
  if (!Number.isInteger(value) || value < 1) {
    throw new RangeError(`${label} must be a positive integer, received ${value}.`);
  }
}
