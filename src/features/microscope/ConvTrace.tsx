import {Arithmetic} from './Arithmetic';
import { useEffect, useMemo, useState } from 'react';
import type { ModelRuntime } from '../../engine';
import { isSpatialReceptiveField, receptiveFieldPixelBounds } from '../../engine/receptiveField';
import type { ArchitectureAnalysis } from '../../hooks/useShapeReport';
import type { LayerOfType, TensorSnapshot } from '../../types';
import { formatParam, formatReceptiveFieldShort, formatShapeCompact } from '../../lib/format';
import {
  summarizeWeightTraining,
  trainingStateDetail,
  type WeightTrainingSummary,
} from '../../lib/weightTraining';
import { useRuntimeStore } from '../../state/runtimeStore';
import type { ThemeName } from '../../design/tokens';
import { NumberField, SelectField } from '../../components/ui/controls';
import { ChevronLeftIcon, ChevronRightIcon, PauseIcon, PlayIcon } from '../../components/ui/icons';
import { InputTensorCanvas } from '../../components/viz/InputTensorCanvas';
import { ColorLegend } from './ColorLegend';
import { TraceMap, type TraceRect } from './TraceMap';
import { KernelGrid, ReadoutGrid, type ReadoutCell } from './TraceGrid';
import { featureColor, signedColor } from './colors';
import {
  buildConv2DTrace,
  channelValues,
  positionToStep,
  resolveOutputPosition,
  stepToPosition,
  valueRange,
  type Conv2DSelection,
  type Conv2DTraceConfig,
} from './traceMath';

const BASE_PLAY_INTERVAL_MS = 550;

const PLAYBACK_SPEEDS = [
  { value: '0.5', label: '0.5×' },
  { value: '1', label: '1×' },
  { value: '2', label: '2×' },
  { value: '4', label: '4×' },
];

interface ConvTraceProps {
  runtime: ModelRuntime;
  node: LayerOfType<'conv2d'>;
  analysis: ArchitectureAnalysis;
  /** Activations feeding this conv (the previous layer's output). */
  inputSnapshot: TensorSnapshot | null;
  /** The original input image (equals `inputSnapshot` for the first conv). */
  imageSnapshot: TensorSnapshot | null;
  /** This conv's own output activations. */
  outputSnapshot: TensorSnapshot | null;
  /** True when this conv reads the input image directly. */
  readsImage: boolean;
  theme: ThemeName;
}

function clampTo(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, Math.round(value)));
}

/**
 * The convolution trace workspace: a real sliding-window walk over one Conv2D
 * layer. Every displayed number comes from engine snapshots — the patch, the
 * elementwise products, the channel sums, the bias and the engine's own output
 * pixel are compared side by side so the arithmetic is verifiable.
 */
export function ConvTrace({
  runtime,
  node,
  analysis,
  inputSnapshot,
  imageSnapshot,
  outputSnapshot,
  readsImage,
  theme,
}: ConvTraceProps) {
  const [selection, setSelection] = useState<Conv2DSelection>({
    outY: 0,
    outX: 0,
    channel: 0,
    filter: 0,
  });
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);

  const weightsEpoch = useRuntimeStore((state) => state.weightsEpoch);

  const weightSummary = useMemo<WeightTrainingSummary | null>(() => {
    // weightsEpoch is an intentional revision counter: re-read after edits.
    void weightsEpoch;
    return summarizeWeightTraining(runtime.weights.list());
  }, [runtime, weightsEpoch]);

  const kernel = useMemo(() => {
    // weightsEpoch is an intentional revision counter: re-read after edits.
    void weightsEpoch;
    return runtime.weights.getValues(node.id, 'kernel');
  }, [runtime, node.id, weightsEpoch]);

  const bias = useMemo(() => {
    void weightsEpoch;
    if (!node.config.useBias) {
      return null;
    }
    return runtime.weights.getValues(node.id, 'bias');
  }, [runtime, node.id, node.config.useBias, weightsEpoch]);

  const config: Conv2DTraceConfig = useMemo(
    () => ({
      kernelSize: node.config.kernelSize,
      strides: node.config.strides,
      padding: node.config.padding,
      filters: node.config.filters,
      useBias: node.config.useBias,
    }),
    [node.config.kernelSize, node.config.strides, node.config.padding, node.config.filters, node.config.useBias],
  );

  const outHeight = outputSnapshot?.shape[0] ?? 0;
  const outWidth = outputSnapshot?.shape[1] ?? 0;

  const trace = useMemo(() => {
    if (!inputSnapshot || !outputSnapshot) {
      return null;
    }
    try {
      return buildConv2DTrace(inputSnapshot, outputSnapshot, kernel, bias, config, selection);
    } catch {
      // Snapshots and weights can be briefly out of step while the forward
      // pass re-runs after an edit; show the empty state instead of guessing.
      return null;
    }
  }, [inputSnapshot, outputSnapshot, kernel, bias, config, selection]);

  const steps = Math.max(1, outHeight * outWidth);
  const step = trace ? positionToStep(trace.selection.outY, trace.selection.outX, trace.outWidth) : 0;

  useEffect(() => {
    if (!playing || outHeight < 1 || outWidth < 1) {
      return;
    }
    const timer = window.setInterval(() => {
      setSelection((current) => {
        const y = clampTo(current.outY, 0, outHeight - 1);
        const x = clampTo(current.outX, 0, outWidth - 1);
        const next = (positionToStep(y, x, outWidth) + 1) % (outHeight * outWidth);
        const position = stepToPosition(next, outWidth);
        return { ...current, outY: position.outY, outX: position.outX };
      });
    }, BASE_PLAY_INTERVAL_MS / speed);
    return () => window.clearInterval(timer);
  }, [playing, outHeight, outWidth, speed]);

  const sel = trace?.selection ?? { outY: 0, outX: 0, channel: 0, filter: 0 };

  const filterOptions = useMemo(
    () =>
      Array.from({ length: trace?.filters ?? 0 }, (_, index) => ({
        value: String(index),
        label: `Filter ${index}`,
      })),
    [trace?.filters],
  );
  const channelOptions = useMemo(
    () =>
      Array.from({ length: trace?.inChannels ?? 0 }, (_, index) => ({
        value: String(index),
        label: `Channel ${index}`,
      })),
    [trace?.inChannels],
  );

  const inputValues = useMemo(
    () => (trace && inputSnapshot ? channelValues(inputSnapshot, sel.channel) : null),
    [trace, inputSnapshot, sel.channel],
  );
  const outputValues = useMemo(
    () => (trace && outputSnapshot ? channelValues(outputSnapshot, sel.filter) : null),
    [trace, outputSnapshot, sel.filter],
  );

  const channelRange = useMemo(
    () => (inputValues ? valueRange(inputValues) : { min: Number.NaN, max: Number.NaN }),
    [inputValues],
  );
  const productMaxAbs = useMemo(() => {
    if (!trace) {
      return 0;
    }
    let max = 0;
    for (const cell of trace.patch) {
      const magnitude = Math.abs(cell.product);
      if (magnitude > max) {
        max = magnitude;
      }
    }
    return max;
  }, [trace]);

  const layerInference = analysis.report.layers.find((entry) => entry.layerId === node.id);
  const rf = layerInference?.receptiveField ?? null;
  const spatialRf = rf && isSpatialReceptiveField(rf) ? rf : null;
  const rfBounds = spatialRf && trace ? receptiveFieldPixelBounds(spatialRf, sel.outY, sel.outX) : null;

  const commitWeight = (kernelIndex: number, value: number) => {
    try {
      const next = new Float32Array(kernel);
      next[kernelIndex] = value;
      runtime.weights.setValues(node.id, 'kernel', next);
      useRuntimeStore.getState().bumpWeights();
    } catch {
      // Values come from validated fields; ignore impossible validation failures.
    }
  };

  const moveTo = (outY: number, outX: number) => {
    setSelection((current) => ({
      ...current,
      outY: clampTo(outY, 0, Math.max(0, outHeight - 1)),
      outX: clampTo(outX, 0, Math.max(0, outWidth - 1)),
    }));
  };

  const stepBy = (delta: number) => {
    setPlaying(false);
    const current = trace ? positionToStep(sel.outY, sel.outX, trace.outWidth) : 0;
    const total = trace ? trace.outHeight * trace.outWidth : 1;
    const next = (current + delta + total) % total;
    const position = stepToPosition(next, trace?.outWidth ?? 1);
    moveTo(position.outY, position.outX);
  };

  if (!trace || !inputSnapshot || !outputSnapshot || !inputValues || !outputValues) {
    return (
      <div className="scope-empty" role="status">
        <p className="scope-empty-title">Trace unavailable</p>
        <p className="scope-empty-note">
          Waiting for this layer's activations. The trace appears once the forward pass has produced
          matching input and output tensors.
        </p>
      </div>
    );
  }

  const { kh, kw } = { kh: trace.kernelHeight, kw: trace.kernelWidth };
  const patchRect: TraceRect = {
    y0: trace.windowOrigin.y,
    x0: trace.windowOrigin.x,
    y1: trace.windowOrigin.y + kh - 1,
    x1: trace.windowOrigin.x + kw - 1,
  };
  const outputRect: TraceRect = { y0: sel.outY, x0: sel.outX, y1: sel.outY, x1: sel.outX };
  const rfRect: TraceRect | null = rfBounds
    ? { y0: rfBounds.yStart, x0: rfBounds.xStart, y1: rfBounds.yEnd, x1: rfBounds.xEnd }
    : null;

  const patchCells: ReadoutCell[] = trace.patch.map((cell) => {
    const color = cell.isPadding
      ? undefined
      : featureColor(cell.value, channelRange.min, channelRange.max, theme);
    return {
      key: `${cell.ky}:${cell.kx}`,
      main: formatParam(cell.value),
      sub: cell.isPadding ? 'pad' : `${cell.inputY},${cell.inputX}`,
      title: cell.isPadding
        ? `patch[${cell.ky}, ${cell.kx}] = zero padding (padded ${cell.paddedY}, ${cell.paddedX})`
        : `patch[${cell.ky}, ${cell.kx}] = input[${cell.inputY}, ${cell.inputX}, ${sel.channel}] = ${cell.value}`,
      isPadding: cell.isPadding,
      background: color?.background,
      color: color?.color,
    };
  });

  const productCells: ReadoutCell[] = trace.patch.map((cell) => {
    const color = cell.isPadding ? undefined : signedColor(cell.product, productMaxAbs, theme);
    return {
      key: `${cell.ky}:${cell.kx}`,
      main: formatParam(cell.product),
      sub: cell.isPadding ? 'pad' : `w=${formatParam(cell.weight)}`,
      title: `patch[${cell.ky}, ${cell.kx}] × w[${cell.ky}, ${cell.kx}] = ${cell.product}`,
      isPadding: cell.isPadding,
      background: color?.background,
      color: color?.color,
    };
  });

  const maxAbsSum = trace.channelSums.reduce((max, sum) => Math.max(max, Math.abs(sum)), 0) || 1;
  const imageChannels = imageSnapshot ? (imageSnapshot.shape[2] ?? 3) : 3;
  const patch = trace.padding;
  const rfShort = formatReceptiveFieldShort(spatialRf);

  return (
    <div className="scope-trace">
      <div className="scope-controls" role="group" aria-label="Trace controls">
        <div className="scope-control">
          <label className="scope-label" htmlFor="scope-filter">
            Filter
          </label>
          <SelectField
            id="scope-filter"
            value={String(sel.filter)}
            onChange={(value) => setSelection((current) => ({ ...current, filter: Number(value) }))}
            options={filterOptions}
            ariaLabel="Output filter"
          />
        </div>
        <div className="scope-control">
          <label className="scope-label" htmlFor="scope-channel">
            Channel
          </label>
          <SelectField
            id="scope-channel"
            value={String(sel.channel)}
            onChange={(value) => setSelection((current) => ({ ...current, channel: Number(value) }))}
            options={channelOptions}
            ariaLabel="Input channel"
          />
        </div>
        <div className="scope-control">
          <span className="scope-label" id="scope-position-label">
            Output pixel
          </span>
          <div className="scope-pos" role="group" aria-labelledby="scope-position-label">
            <NumberField
              value={sel.outY}
              onChange={(value) => moveTo(value, sel.outX)}
              min={0}
              max={Math.max(0, trace.outHeight - 1)}
              integer
              ariaLabel="Output row"
              id="scope-out-y"
            />
            <span className="scope-pos-sep" aria-hidden="true">
              ,
            </span>
            <NumberField
              value={sel.outX}
              onChange={(value) => moveTo(sel.outY, value)}
              min={0}
              max={Math.max(0, trace.outWidth - 1)}
              integer
              ariaLabel="Output column"
              id="scope-out-x"
            />
          </div>
        </div>
        <div className="scope-control">
          <span className="scope-label" id="scope-playback-label">
            Playback
          </span>
          <div className="scope-playback" role="group" aria-labelledby="scope-playback-label">
            <button
              type="button"
              className="btn scope-step-btn"
              onClick={() => stepBy(-1)}
              aria-label="Previous position"
              title="Previous position"
            >
              <ChevronLeftIcon size={15} />
            </button>
            <button
              type="button"
              className="btn scope-play-btn"
              onClick={() => setPlaying((current) => !current)}
              aria-label={playing ? 'Pause playback' : 'Play through output pixels'}
              title={playing ? 'Pause' : 'Play'}
            >
              {playing ? <PauseIcon size={15} /> : <PlayIcon size={15} />}
              {playing ? 'Pause' : 'Play'}
            </button>
            <button
              type="button"
              className="btn scope-step-btn"
              onClick={() => stepBy(1)}
              aria-label="Next position"
              title="Next position"
            >
              <ChevronRightIcon size={15} />
            </button>
          </div>
        </div>
        <div className="scope-control scope-speed-control">
          <label className="scope-label" htmlFor="scope-speed">
            Speed
          </label>
          <SelectField
            id="scope-speed"
            className="scope-speed-select"
            value={String(speed)}
            onChange={(value) => setSpeed(Number(value))}
            options={PLAYBACK_SPEEDS}
            ariaLabel="Playback speed"
          />
        </div>
        <div className="scope-control scope-scrub">
          <label className="scope-label" htmlFor="scope-scrub">
            Position
          </label>
          <div className="scope-scrub-row">
            <input
              id="scope-scrub"
              className="scope-scrub-input"
              type="range"
              min={0}
              max={steps - 1}
              value={step}
              aria-label="Trace position"
              onChange={(event) => {
                setPlaying(false);
                const position = stepToPosition(Number(event.target.value), trace.outWidth);
                moveTo(position.outY, position.outX);
              }}
            />
            <span className="scope-step-label" aria-hidden="true">
              step {step + 1} / {steps}
            </span>
          </div>
        </div>
      </div>

      <div className="scope-panels">
        <div className="scope-maps">
        <section className="scope-panel scope-panel-map" aria-label="Conv input map">
          <header className="scope-panel-head">
            <h3 className="scope-panel-title">
              {readsImage ? 'Input image' : 'Conv input'} · ch {sel.channel}
            </h3>
            <span className="scope-panel-meta">{formatShapeCompact(inputSnapshot.shape)}</span>
          </header>
          <TraceMap
            width={inputSnapshot.shape[1] ?? 1}
            height={inputSnapshot.shape[0] ?? 1}
            theme={theme}
            values={inputValues}
            rect={patchRect}
            rectVariant="patch"
            onPick={(x, y) => {
              const position = resolveOutputPosition(
                y,
                x,
                trace.padding,
                config.kernelSize,
                config.strides,
                trace.outHeight,
                trace.outWidth,
              );
              setPlaying(false);
              setSelection((current) => ({ ...current, outY: position.outY, outX: position.outX }));
            }}
            label={`Patch window · ch ${sel.channel}`}
            caption={
              readsImage
                ? 'window = receptive field'
                : `origin (${trace.windowOrigin.y}, ${trace.windowOrigin.x})`
            }
            ariaLabel={`Conv input channel ${sel.channel} with patch window overlay`}
          />
        </section>

        {!readsImage && imageSnapshot ? (
          <section className="scope-panel scope-panel-map" aria-label="Input image and receptive field">
            <header className="scope-panel-head">
              <h3 className="scope-panel-title">Image · receptive field</h3>
              <span className="scope-panel-meta">{rfShort}</span>
            </header>
            <TraceMap
              width={imageSnapshot.shape[1] ?? 1}
              height={imageSnapshot.shape[0] ?? 1}
              theme={theme}
              rect={rfRect}
              rectVariant="rf"
              onPick={
                spatialRf
                  ? (x, y) => {
                      const outY = clampTo(
                        (y - spatialRf.center[0]) / spatialRf.jump[0],
                        0,
                        Math.max(0, trace.outHeight - 1),
                      );
                      const outX = clampTo(
                        (x - spatialRf.center[1]) / spatialRf.jump[1],
                        0,
                        Math.max(0, trace.outWidth - 1),
                      );
                      setPlaying(false);
                      setSelection((current) => ({ ...current, outY, outX }));
                    }
                  : undefined
              }
              label="Receptive field"
              caption={
                rfBounds
                  ? `rows ${rfBounds.yStart}…${rfBounds.yEnd} · cols ${rfBounds.xStart}…${rfBounds.xEnd}`
                  : undefined
              }
              ariaLabel="Input image with receptive field overlay"
            >
              <InputTensorCanvas
                data={imageSnapshot.data}
                height={imageSnapshot.shape[0] ?? 1}
                width={imageSnapshot.shape[1] ?? 1}
                channels={imageChannels === 1 ? 1 : 3}
                ariaLabel="Input image"
                title="The exact tensor the network receives"
              />
            </TraceMap>
          </section>
        ) : null}

        <section className="scope-panel scope-panel-map" aria-label="Output map">
          <header className="scope-panel-head">
            <h3 className="scope-panel-title">
              Output · filter {sel.filter}
            </h3>
            <span className="scope-panel-meta">{formatShapeCompact(outputSnapshot.shape)}</span>
          </header>
          <TraceMap
            width={trace.outWidth}
            height={trace.outHeight}
            theme={theme}
            values={outputValues}
            rect={outputRect}
            rectVariant="output"
            onPick={(x, y) => {
              setPlaying(false);
              setSelection((current) => ({ ...current, outY: y, outX: x }));
            }}
            label={`Output pixel [${sel.outY}, ${sel.outX}, ${sel.filter}]`}
            caption="click to move the trace"
            ariaLabel={`Output map filter ${sel.filter} with selected pixel overlay`}
          />
        </section>
        </div>

        <div className="scope-readouts">
        <section className="scope-panel" aria-label="Patch values">
          <header className="scope-panel-head">
            <h3 className="scope-panel-title">Patch</h3>
            <span className="scope-panel-meta">
              {kh}×{kw} · ch {sel.channel}
            </span>
          </header>
          <ReadoutGrid cols={kw} cells={patchCells} ariaLabel={`Input patch for channel ${sel.channel}`} />
          <ColorLegend
            kind="sequential"
            min={channelRange.min}
            max={channelRange.max}
            label="Values"
          />
          <p className="scope-panel-note">
            Real activations
            {patch.padTop + patch.padLeft + patch.padBottom + patch.padRight > 0
              ? ` · pad T${patch.padTop} B${patch.padBottom} L${patch.padLeft} R${patch.padRight}`
              : ''}
          </p>
        </section>

        <section className="scope-panel" aria-label="Kernel weights">
          <header className="scope-panel-head">
            <h3 className="scope-panel-title">Kernel</h3>
            <span className="scope-panel-meta">
              ch {sel.channel} → f{sel.filter}
            </span>
          </header>
          <KernelGrid
            values={kernel}
            shape={[kh, kw, trace.inChannels, trace.filters]}
            channel={sel.channel}
            filter={sel.filter}
            theme={theme}
            ariaLabel={`Kernel weights for channel ${sel.channel} and filter ${sel.filter}`}
            onCommit={commitWeight}
          />
          <p className="scope-panel-note">Editable — edits re-run the network.</p>
        </section>

        <section className="scope-panel" aria-label="Elementwise products">
          <header className="scope-panel-head">
            <h3 className="scope-panel-title">Products</h3>
            <span className="scope-panel-meta">max |w·x| = {formatParam(productMaxAbs)}</span>
          </header>
          <ReadoutGrid
            cols={kw}
            cells={productCells}
            ariaLabel={`Elementwise products for channel ${sel.channel}`}
          />
          <ColorLegend
            kind="diverging"
            min={-productMaxAbs}
            max={productMaxAbs}
            label="Signed products"
          />
          <p className="scope-panel-note">
            patch × kernel · {kh * kw} terms on this channel
          </p>
        </section>

        <section className="scope-panel" aria-label="Summation">
          <header className="scope-panel-head">
            <h3 className="scope-panel-title">Summation</h3>
            <span className="scope-panel-meta">{trace.termCount} products</span>
          </header>
          <div className="scope-sum-bars" role="group" aria-label="Per-channel sums">
            {trace.channelSums.map((sum, index) => (
              <button
                key={index}
                type="button"
                className={`scope-sum-bar${index === sel.channel ? ' is-active' : ''}`}
                aria-label={`Input channel ${index} contributes ${formatParam(sum)}`}
                aria-pressed={index === sel.channel}
                title={`ch ${index} · Σ = ${formatParam(sum)}`}
                onClick={() => setSelection((current) => ({ ...current, channel: index }))}
              >
                <span
                  className="scope-sum-bar-fill"
                  style={{
                    height: `${(Math.abs(sum) / maxAbsSum) * 100}%`,
                    backgroundColor: signedColor(sum, maxAbsSum, theme).background,
                  }}
                />
              </button>
            ))}
          </div>
          <dl className="scope-sum-rows">
            <div>
              <dt>ch {sel.channel} Σ</dt>
              <dd>{formatParam(trace.channelSums[sel.channel] ?? 0)}</dd>
            </div>
            <div>
              <dt>Σ all channels</dt>
              <dd>{formatParam(trace.totalSum)}</dd>
            </div>
            <div>
              <dt>bias [{sel.filter}]</dt>
              <dd>{node.config.useBias ? formatParam(trace.bias) : '—'}</dd>
            </div>
            <div className="is-total">
              <dt>computed</dt>
              <dd>{formatParam(trace.computed)}</dd>
            </div>
            <div className="is-engine">
              <dt>engine</dt>
              <dd>{formatParam(trace.engine)}</dd>
            </div>
          </dl>
          <p className={`scope-match is-${trace.matchesEngine ? 'ok' : 'bad'}`}>
            Δ {formatParam(trace.delta)} · {trace.matchesEngine ? 'matches engine' : 'differs from engine'}
          </p>
        </section>
        </div>
      </div>

      <Arithmetic key={[sel.outY,sel.outX,sel.channel,sel.filter].join()} steps={[
        ['Channel '+sel.channel,trace.channelSums[sel.channel]??0],['All channels',trace.totalSum],
        ['+ bias',trace.bias],['Output',trace.computed]]}/>
      <div className="scope-equation" aria-label="Convolution equation for the selected pixel">
        <code className="scope-eq-form">
          out[{sel.outY}, {sel.outX}, {sel.filter}] = Σ<span className="scope-eq-sub">ky,kx,c</span>{' '}
          patch·w + b[{sel.filter}]
        </code>
        <code className="scope-eq-math">
          {formatParam(trace.totalSum)} + {node.config.useBias ? formatParam(trace.bias) : '0'} ={' '}
          {formatParam(trace.computed)}
        </code>
        <code className="scope-eq-engine">
          engine {formatParam(trace.engine)} · {trace.termCount} terms
        </code>
      </div>

      <div className="scope-notes">
        <p>
          {config.padding} padding · stride {config.strides[0]}×{config.strides[1]} · window origin (
          {trace.windowOrigin.y}, {trace.windowOrigin.x}) · output {trace.outHeight}×
          {trace.outWidth}×{trace.filters} · receptive field {rfShort}
        </p>
        <p>
          Every value on this page is read from the live forward pass. The sum re-derives the engine's
          output pixel from the patch, kernel and bias — if they ever disagree, the delta is shown
          instead of hidden.
        </p>
        {weightSummary ? (
          <p className={`scope-weight-note is-${weightSummary.state}`}>
            {trainingStateDetail(weightSummary)}
            {weightSummary.state === 'untrained' || weightSummary.state === 'partial'
              ? ' Trace values are real forward-pass outputs, not learned predictions.'
              : ''}
          </p>
        ) : null}
      </div>
    </div>
  );
}
