/** Safe 2D canvas context lookup (returns null when canvas is unavailable). */
export function get2dContext(canvas: HTMLCanvasElement): CanvasRenderingContext2D | null {
  try {
    return canvas.getContext('2d');
  } catch {
    return null;
  }
}
