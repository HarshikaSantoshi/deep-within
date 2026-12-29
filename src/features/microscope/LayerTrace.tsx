import {Arithmetic,Distributions,type Steps} from './Arithmetic';
import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { NumberField } from '../../components/ui/controls';
import type { ThemeName } from '../../design/tokens';
import type { ModelRuntime } from '../../engine';
import type { LayerDetail, LayerNode, TensorSnapshot } from '../../types';
import { ReadoutGrid } from './TraceGrid';
import { TraceMap, type TraceRect } from './TraceMap';
import { channelValues } from './traceMath';
import {
  activationFormula, buildActivationTrace, buildBatchNormTrace, buildDenseTrace,
  buildDropoutTrace, buildFlattenTrace, buildPool2DTrace,
  buildSoftmaxTrace, denseWeightAt, flattenIndex, sampleActivationCurve,
  sampleDropoutMask, unflattenIndex, type ActivationTrace,
} from './layerTraceMath';

interface Props {
  node: Exclude<LayerNode, { type: 'conv2d' }>;
  runtime: ModelRuntime;
  input: TensorSnapshot;
  output: TensorSnapshot;
  detail?: LayerDetail;
  theme: ThemeName;
}

const fmt = (n: number) => String(Number(n.toPrecision(6)));

function Curve({ trace }: { trace: ActivationTrace }) {
  const { type, alpha, x, computed, inputMin, inputMax } = trace;
  const radius = Math.max(4, Math.abs(inputMin), Math.abs(inputMax));
  const points = sampleActivationCurve(type, alpha, -radius, radius, 193);
  const scale = type === 'sigmoid' || type === 'tanh' ? 1 : radius;
  const sx = (v: number) => 160 + 145 * v / radius;
  const sy = (v: number) => 90 - 75 * v / scale;
  return <>
    <svg viewBox="0 0 320 180" className="layer-chart" role="img" aria-label={activationFormula(type, alpha)}>
      <path d="M10 90H310 M160 8V172" stroke="currentColor" opacity=".35" />
      <polyline points={points.map(p => sx(p.x) + ',' + sy(p.y)).join(' ')}
        stroke="var(--color-accent)" strokeWidth="2" fill="none" />
      <path d={`M160 ${sy(computed)} H${sx(x)} V90`} stroke="currentColor" strokeDasharray="3 3" fill="none" />
      <g fontSize="10" fill="currentColor"><text x="9" y="103">−{fmt(radius)}</text><text x="310" y="103" textAnchor="end">{fmt(radius)}</text><text x="165" y="103">0</text><text x="165" y="14">{fmt(scale)}</text><text x="165" y="171">−{fmt(scale)}</text></g>
      <circle className="curve-dot" cx={sx(x)} cy={sy(computed)} r="4" fill="currentColor" />
    </svg>
    <span className="scope-panel-note">Horizontal x ±{fmt(radius)} · vertical f(x) ±{fmt(scale)}</span>
  </>;
}

function control(label: string, value: number, count: number, select: (n: number) => void) {
  return <label className="scope-control"><span className="scope-label">{label}</span>
    <NumberField ariaLabel={label} value={value} integer min={0} max={count - 1} onChange={select} />
  </label>;
}

// Keep large vectors navigable without mounting thousands of DOM cells.
function page(index: number, count: number) {
  const start = Math.floor(index / 12) * 12;
  return Array.from({ length: Math.min(12, count - start) }, (_, i) => start + i);
}

function strip(values: Float32Array, index: number, select: (i: number) => void, label: string) {
  return <ReadoutGrid cols={Math.min(4, values.length)} ariaLabel={label}
    cells={page(index, values.length).map(i => ({
      key: String(i), main: fmt(values[i]!), sub: '[' + i + ']',
      title: label + ' [' + i + '] = ' + values[i], isActive: i === index, onClick: () => select(i),
    }))} />;
}

export function LayerTrace({ node, runtime, input, output, detail, theme }: Props) {
  const [position, setPosition] = useState(0);
  const [unit, setUnit] = useState(0);
  const [playing, setPlaying] = useState(false);
  const dense = node.type === 'dense';
  const count = dense ? input.data.length : output.data.length;
  const index = Math.min(count - 1, position);
  const shape = node.type === 'flatten' || dense ? input.shape : output.shape;
  const [height = 1, width = 1, channels = 1] = shape;
  const { y, x, c } = unflattenIndex(index, width, channels);
  const select = (i: number) => {
    setPlaying(false);
    setPosition(i);
  };
  const pick = (col: number, row: number) => select(flattenIndex(row, col, c, width, channels));

  useEffect(() => {
    if (!playing) return;
    const timer = window.setInterval(() => setPosition(i => (i + 1) % count), 550);
    return () => window.clearInterval(timer);
  }, [playing, count]);

  const kernel = useMemo(() => dense ? runtime.weights.getValues(node.id, 'kernel') : null,
    [dense, runtime, node.id]);
  const pixel = { x0: x, y0: y, x1: x, y1: y };
  function map(snapshot: TensorSnapshot, label: string, rect: TraceRect, interactive = true) {
    return <TraceMap width={snapshot.shape[1]!} height={snapshot.shape[0]!} theme={theme}
      values={channelValues(snapshot, c)} rect={rect} rectVariant={interactive ? 'output' : 'patch'}
      onPick={interactive ? pick : undefined} label={label + ' · channel ' + c} ariaLabel={label} />;
  }

  let title: string;
  let visual: ReactNode;
  let explanation: string;
  let equation: string;
  let trace: { engine: number; delta: number; matchesEngine: boolean } | undefined;
  let windowRect: TraceRect | undefined;
  const spatial = shape.length === 3;
  const before = input.data[index]!;
  let steps:Steps=[['Pixel ['+[y,x,c].join(',')+']',before]];
  switch (node.type) {
    case 'input':
      title = 'Prepared input';
      explanation = 'Each pixel contains one value per channel. Select a pixel to inspect its value.';
      visual = strip(input.data, index, select, 'Input values');
      equation = `input[${y}, ${x}, ${c}] = ${fmt(before)}`;
      break;
    case 'relu':
    case 'leakyRelu':
    case 'sigmoid':
    case 'tanh': {
      const t = buildActivationTrace(input, output, node.type, node.type === 'leakyRelu' ? node.config.alpha : 0, index);
      trace = t;
      title = 'Activation curve';
      steps=[['Input',t.x],[node.name,t.computed]];
      visual = <Curve trace={t} />;
      explanation = 'Each element follows the same curve. The dot marks the selected input and its transformed value.';
      equation = `${activationFormula(t.type, t.alpha)} · f(${fmt(t.x)}) = ${fmt(t.computed)}`;
      break;
    }
    case 'maxPool2d':
    case 'avgPool2d': {
      const t = buildPool2DTrace(input, output, {
        ...node.config, kind: node.type === 'maxPool2d' ? 'max' : 'avg',
      }, { outY: y, outX: x, channel: c });
      trace = t;
      steps=t.argmax?[['Valid entries',t.validCount],['Maximum',t.computed]]:[['Window sum',t.sum],['÷ count',t.validCount],['Mean',t.computed]];
      const { x: x0, y: y0 } = t.windowOrigin;
      windowRect = { x0, y0, x1: x0 + t.poolWidth - 1, y1: y0 + t.poolHeight - 1 };
      title = `${t.poolHeight}×${t.poolWidth} window · stride ${node.config.strides.join('×')} · ${node.config.padding}`;
      visual = <div style={{ minWidth: t.poolWidth * 76 }}>
        <ReadoutGrid cols={t.poolWidth} ariaLabel="Pooling window" cells={t.cells.map((cell, i) => ({
          key: String(i), main: cell.isPadding ? 'pad' : fmt(cell.value),
          sub: cell.isPadding ? 'excluded' : `${cell.isWinner ? '★ ' : ''}[${cell.inputY}, ${cell.inputX}]`,
          title: cell.isPadding ? 'Padding' : String(cell.value),
          isActive: cell.isWinner, isPadding: cell.isPadding,
        }))} />
      </div>;
      explanation = `${t.validCount} valid cells · ${t.paddingCount} padding cells excluded. ` +
        (t.argmax ? 'The star marks the first maximum in row order.' : 'Only valid cells count toward the divisor.');
      equation = t.argmax
        ? `max = input[${t.argmax.inputY}, ${t.argmax.inputX}, ${c}] = ${fmt(t.computed)}`
        : `mean = Σx / N = ${fmt(t.sum)} / ${t.divisor} = ${fmt(t.computed)}`;
      break;
    }
    case 'batchNorm': {
      if (detail?.kind !== 'batchNorm') return <p role="alert">Missing normalization statistics.</p>;
      const { scale, center } = node.config;
      const t = buildBatchNormTrace(input, output, {
        ...detail, scale, center, flatIndex: index,
        gamma: scale ? runtime.weights.getValues(node.id, 'gamma') : null,
        beta: center ? runtime.weights.getValues(node.id, 'beta') : null,
      });
      trace = t;
      steps=[['Input',t.input],['Subtract μ',t.input-t.statMean],['Normalize',t.normalized],['Scale by γ',t.gamma*t.normalized],['Add β',t.computed]];
      title = 'Distributions · channel '+t.channel;
      visual = <>
        <Distributions trace={t} output={spatial?channelValues(output,t.channel):Float32Array.of(t.engine)}/>
        <strong>{t.source === 'batch' ? 'Batch statistics' : 'Moving statistics'}</strong>
        <code>μ = {fmt(t.statMean)} · σ² = {fmt(t.statVariance)} · ε = {fmt(t.epsilon)}</code>
        <code>γ = {fmt(t.gamma)} {!scale && '(fixed)'} · β = {fmt(t.beta)} {!center && '(fixed)'}</code>
      </>;
      explanation = 'Subtract the channel mean and divide by the stabilized standard deviation. Scale and shift the result.';
      equation = `z = (${fmt(t.input)} − μ) / √(σ² + ε) = ${fmt(t.normalized)} · output = γz + β = ${fmt(t.computed)}`;
      break;
    }
    case 'dropout': {
      if (detail?.kind !== 'dropout') return <p role="alert">Missing dropout details.</p>;
      const mask = sampleDropoutMask(detail, count);
      const t = buildDropoutTrace(input, output, { ...detail, mask, flatIndex: index });
      trace = t;
      steps=[['Input',t.input],['× multiplier',t.maskValue],['Output',t.computed]];
      title = mask ? 'Dropout mask · multipliers' : 'Identity · no mask';
      visual = mask ? <>
        {spatial && map({ ...input, data: mask }, 'Mask', pixel)}
        {strip(mask, index, select, 'Mask multipliers')}
        <code>{t.keptCount} kept · {t.droppedCount} dropped</code>
      </> : strip(input.data, index, select, 'Unchanged inputs');
      explanation = mask
        ? `Kept values are scaled by 1 / (1 − ${fmt(t.rate)}) = ${fmt(t.scale)} to preserve their expected value.`
        : t.mode === 'eval' ? 'Eval mode passes every value through unchanged. Enable Train-mode preview to inspect dropout.' : 'A zero drop rate leaves every value unchanged.';
      equation = `${fmt(t.input)} × ${fmt(t.maskValue)} = ${fmt(t.computed)}`;
      break;
    }
    case 'flatten': {
      const t = buildFlattenTrace(input, output, index);
      trace = t;
      title = `[${input.shape.join(', ')}] → [${t.total}]`;
      steps=[['Row × width',y*width],['+ column',y*width+x],['× channels',(y*width+x)*channels],['+ channel = index',index],['Copied value',t.input]];
      visual = strip(output.data, index, select, 'Flat output');
      explanation = 'Channels change fastest, then columns, then rows. Select a pixel or edit the flat index to trace either direction.';
      equation = `(${y} × ${width} + ${x}) × ${channels} + ${c} = ${index} · flat[${index}] = ${fmt(t.input)}`;
      break;
    }
    case 'dense': {
      const { units, useBias } = node.config;
      const bias = useBias ? runtime.weights.getValues(node.id, 'bias') : null;
      const t = buildDenseTrace(input, output, kernel!, bias, { inFeatures: count, units, useBias }, { unit, term: index });
      trace = t;
      steps=[['Input '+index,before],['× weight',denseWeightAt(kernel!,units,index,unit)],['Product',t.product],['Running sum',t.partialSum],['All terms + bias',t.computed]];
      title = `Unit ${unit} · ${count} terms`;
      visual = <>
        <table><thead><tr><th>Term</th><th>Input</th><th>Weight</th><th>Product</th></tr></thead>
          <tbody>{page(index, count).map(i => {
            const v = input.data[i]!;
            const w = denseWeightAt(kernel!, units, i, unit);
            return <tr key={i} aria-selected={index === i}>
              <td><button onClick={() => select(i)}>{i}</button></td>
              <td>{fmt(v)}</td><td>{fmt(w)}</td><td>{fmt(v * w)}</td>
            </tr>;
          })}</tbody>
        </table>
        <code>Sum through term {index} = {fmt(t.partialSum)}</code>
      </>;
      explanation = 'Each unit uses one column of the kernel. Multiply each input by its weight and add all products' +
        (useBias ? ' plus the unit bias.' : '. Bias is disabled.');
      equation = `Σ xᵢwᵢ + b = ${fmt(t.totalSum)} + ${fmt(t.bias)} = ${fmt(t.computed)}`;
      break;
    }
    case 'softmax': {
      const t = buildSoftmaxTrace(input, output, index);
      trace = t;
      steps=[['Logit',before],['− max',before-t.maxLogit],['Exponential',t.exps[t.classIndex]!],['÷ sum',t.normalizer],['Probability',t.engine]];
      const start = t.groupIndex * t.lastDim;
      title = `Last axis · ${t.lastDim} classes · max ${fmt(t.maxLogit)}`;
      visual = <>
        <table><thead><tr><th>Class</th><th>Logit</th><th>exp(z − max)</th><th>Probability</th></tr></thead>
          <tbody>{page(t.classIndex, t.lastDim).map(i => <tr key={i} aria-selected={i === t.classIndex}>
            <td><button onClick={() => select(start + i)}>{i}</button></td>
            <td>{fmt(t.logits[i]!)}</td><td>{fmt(t.exps[i]!)}</td>
            <td><meter min={0} max={1} value={output.data[start + i]!} aria-label={'Probability ' + i} /> {fmt(output.data[start + i]!)}</td>
          </tr>)}</tbody>
        </table>
        <code>Σ exp(z − max) = {fmt(t.normalizer)} · Σ p = {fmt(t.engineSum)}</code>
      </>;
      explanation = 'Subtracting the largest logit prevents overflow. Divide each exponential by the sum across this last axis.';
      equation = `p[${t.classIndex}] = ${fmt(t.exps[t.classIndex]!)} / ${fmt(t.normalizer)} ≈ ${fmt(t.computed)}`;
      break;
    }
  }

  return <div className="scope-trace">
    <div className="scope-controls layer-controls" role="group" aria-label="Trace controls">
      {dense && control('Unit', unit, output.data.length, n => { setPlaying(false); setUnit(n); })}
      {spatial && <>
        {control('Row', y, height, n => pick(x, n))}
        {control('Column', x, width, n => pick(n, y))}
        {control('Channel', c, channels, n => select(index - c + n))}
      </>}
      {control(dense ? 'Term' : 'Flat index', index, count, select)}
      <div className="scope-playback">
        <button className="btn" aria-label="Previous step" onClick={() => select((index + count - 1) % count)}>‹</button>
        <button className="btn" onClick={() => setPlaying(!playing)}>{playing ? 'Pause' : 'Play'}</button>
        <button className="btn" aria-label="Next step" onClick={() => select((index + 1) % count)}>›</button>
      </div>
      <label className="scope-control scope-scrub">
        <span className="scope-label">Step {index + 1} of {count}</span>
        <input className="scope-scrub-input" aria-label="Trace position" type="range" min={0}
          max={count - 1} value={index} onChange={event => select(event.target.valueAsNumber)} />
      </label>
    </div>
    <Arithmetic key={index+'-'+unit} steps={steps}/>
    <div className="layer-panels">
      {spatial && <section className="scope-panel scope-panel-map">
        <h3 className="scope-panel-title">{node.type === 'input' ? 'Input' : 'Tensor maps'}</h3>
        {map(input, 'Input', windowRect ?? pixel, !windowRect)}
        {output !== input && output.shape.length === 3 && map(output, 'Output', pixel)}
      </section>}
      <section className="scope-panel scope-panel-map">
        <h3 className="scope-panel-title">{title}</h3>
        <div className="layer-visual">{visual}</div>
        <p className="scope-panel-note">{explanation}</p>
      </section>
    </div>
    <div className="scope-equation">
      <code className="scope-eq-form">{equation}</code>
      {trace && <>
        <code className="scope-eq-engine">Engine [{dense ? unit : index}] = {fmt(trace.engine)} · Δ {fmt(trace.delta)}</code>
        <span className={`scope-match is-${trace.matchesEngine ? 'ok' : 'bad'}`}>
          {trace.matchesEngine ? 'matches engine' : 'outside tolerance'}
        </span>
      </>}
    </div>
  </div>;
}
