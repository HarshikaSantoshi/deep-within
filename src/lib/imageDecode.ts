import type { RgbaImage } from './imageInput';

export const MAX_UPLOAD_SIDE = 512;

/**
 * Decode a user-selected image file into RGBA pixels (browser only).
 * The image is capped at 512 px on its longest side before it reaches the
 * input pipeline; the pipeline then resizes it to the input layer shape.
 */
export async function decodeImageFile(file: File): Promise<RgbaImage> {
  if (file.type && !file.type.startsWith('image/')) {
    throw new Error('Please choose an image file (PNG, JPEG or WebP).');
  }
  if (file.size > 25 * 1024 * 1024) {
    throw new Error('That image is larger than 25 MB. Please choose a smaller file.');
  }

  let source: ImageBitmap | HTMLImageElement | null = null;
  let cleanup = () => {};
  let width = 0;
  let height = 0;

  if (typeof createImageBitmap === 'function') {
    try {
      const bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' });
      source = bitmap;
      width = bitmap.width;
      height = bitmap.height;
      cleanup = () => bitmap.close();
    } catch {
      source = null;
    }
  }

  if (!source) {
    const url = URL.createObjectURL(file);
    try {
      const element = await new Promise<HTMLImageElement>((resolve, reject) => {
        const image = new Image();
        image.onload = () => resolve(image);
        image.onerror = () => reject(new Error('The browser could not decode that image.'));
        image.src = url;
      });
      source = element;
      width = element.naturalWidth;
      height = element.naturalHeight;
      cleanup = () => URL.revokeObjectURL(url);
    } catch (error) {
      URL.revokeObjectURL(url);
      throw error;
    }
  }

  try {
    if (width < 1 || height < 1) {
      throw new Error('The image contains no pixels.');
    }
    const scale = Math.min(1, MAX_UPLOAD_SIDE / Math.max(width, height));
    const targetWidth = Math.max(1, Math.round(width * scale));
    const targetHeight = Math.max(1, Math.round(height * scale));
    const canvas = document.createElement('canvas');
    canvas.width = targetWidth;
    canvas.height = targetHeight;
    const context = canvas.getContext('2d', { willReadFrequently: true });
    if (!context) {
      throw new Error('2D canvas is unavailable in this browser.');
    }
    context.drawImage(source, 0, 0, targetWidth, targetHeight);
    const pixels = context.getImageData(0, 0, targetWidth, targetHeight);
    return {
      width: targetWidth,
      height: targetHeight,
      data: new Uint8ClampedArray(pixels.data),
    };
  } finally {
    cleanup();
  }
}
