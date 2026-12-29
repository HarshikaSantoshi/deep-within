import { useRef, useState, type PointerEvent } from 'react';
import type { DatasetSample } from '../../types';
import { prepareDrawing } from '../../training/mnist';
import { percent } from '../../lib/format';

export function DigitPad({ sample, predict, step }: {
  sample: DatasetSample;
  predict: (pixels: Float32Array) => number[];
  step: number;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [result, show] = useState<{ step: number; values: number[]; source: string }>();
  const [error, setError] = useState('');
  function stroke(event: PointerEvent<HTMLCanvasElement>) {
    const pad = event.currentTarget;
    const ctx = pad.getContext('2d');
    if (!ctx || !event.isPrimary) return;
    const rect = pad.getBoundingClientRect();
    const x = 280 * (event.clientX - rect.left) / rect.width;
    const y = 280 * (event.clientY - rect.top) / rect.height;
    if (event.type === 'pointerdown') {
      pad.setPointerCapture(event.pointerId);
      show(undefined);
      setError('');
      ctx.beginPath();
      ctx.moveTo(x,y);
    }
    if (!pad.hasPointerCapture(event.pointerId)) return;
    ctx.lineWidth = 21;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.lineTo(x,y);
    ctx.stroke();
  }
  function classify(example?: DatasetSample) {
    try {
      const pixels = example?.pixels ?? prepareDrawing(canvas.current!.getContext('2d')!.getImageData(0,0,280,280).data);
      if (!pixels) throw Error('Draw a digit first.');
      show({ values: predict(pixels), step, source: example ? 'Validation digit ' + example.label : 'Your drawing' });
      setError('');
    } catch (e) {
      show(undefined);
      setError(String(e));
    }
  }
  return <>
    <h2>Try a digit</h2>
    <p>Draw one digit. Ink is cropped, scaled to fit 20 × 20 and centered by mass on a black 28 × 28 input.</p>
    <div className="exp-draw">
      <canvas width={280} height={280} ref={canvas} aria-label="Draw a digit" onPointerDown={stroke}
        onPointerMove={stroke} onPointerUp={stroke} />
      <div>
        {result ? <>
          <strong>{result.source} → {result.values.indexOf(Math.max(...result.values))}</strong>
          <p>{result.step ? 'Trained · step ' + result.step : 'Untrained · seed only'}</p>
          {result.values.map((v,i) => <label key={i}>{i}<progress max="1" value={v} />{percent(v)}</label>)}
        </> : <p>Predict to see all ten softmax probabilities.</p>}
      </div>
    </div>
    <div className="exp-row">
      <button className="btn btn-primary" onClick={() => classify()}>Predict</button>
      <button className="btn" onClick={() => {
        canvas.current?.getContext('2d')?.clearRect(0,0,280,280);
        show(undefined);
        setError('');
      }}>Clear</button>
      <button className="btn" onClick={() => classify(sample)}>Try validation digit {sample.label}</button>
    </div>
    {error && <p role="alert">{error}</p>}
  </>;
}
