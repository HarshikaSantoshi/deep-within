/** Browser download / file-reading helpers used by Architect import & export. */

export function downloadText(filename: string, text: string, mimeType = 'text/plain'): void {
  const blob = new Blob([text], { type: mimeType });
  downloadBlob(filename, blob);
}

export function downloadBlob(filename:string, blob:Blob) {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  anchor.rel = 'noopener';
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export async function readFileAsText(file: File): Promise<string> {
  return file.text();
}
