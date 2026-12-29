import { useMemo, useState } from 'react';
import {
  readableTextOn,
  sampleColormapRgb,
  WEIGHT_COLORMAP,
  type ThemeName,
} from '../../design/tokens';
import type { ParameterRecord } from '../../engine';
import type { ModelRuntime } from '../../engine';
import type { LayerType } from '../../types';
import { formatParam, formatShape } from '../../lib/format';
import { useRuntimeStore } from '../../state/runtimeStore';
import { ParamNumberField, SelectField } from '../../components/ui/controls';
import { RefreshIcon } from '../../components/ui/icons';

interface WeightEditorProps {
  runtime: ModelRuntime;
  layerId: string;
  layerType: LayerType;
  params: readonly ParameterRecord[];
  theme: ThemeName;
}

function cellStyle(value: number, maxAbs: number, theme: ThemeName) {
  const t = maxAbs > 1e-12 ? (value / maxAbs + 1) / 2 : 0.5;
  const rgb = sampleColormapRgb(WEIGHT_COLORMAP[theme], t);
  return {
    backgroundColor: `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`,
    color: readableTextOn(rgb),
    borderColor: 'transparent',
  };
}

function ConvKernelEditor({
  values,
  shape,
  theme,
  onCommit,
}: {
  values: Float32Array;
  shape: number[];
  theme: ThemeName;
  onCommit(next: Float32Array): void;
}) {
  const [kh, kw, inC, outF] = shape as [number, number, number, number];
  const [filter, setFilter] = useState(0);
  const [channel, setChannel] = useState(0);
  const f = Math.min(filter, outF - 1);
  const ci = Math.min(channel, inC - 1);

  let maxAbs = 0;
  for (const value of values) {
    const magnitude = Math.abs(value);
    if (magnitude > maxAbs) maxAbs = magnitude;
  }

  const filterOptions = useMemo(
    () => Array.from({ length: outF }, (_, index) => ({ value: String(index), label: `Filter ${index}` })),
    [outF],
  );
  const channelOptions = useMemo(
    () => Array.from({ length: inC }, (_, index) => ({ value: String(index), label: `In ${index}` })),
    [inC],
  );

  const commit = (index: number, value: number) => {
    const next = new Float32Array(values);
    next[index] = value;
    onCommit(next);
  };

  return (
    <div className="kernel-editor">
      <div className="kernel-selectors">
        <SelectField
          value={String(f)}
          onChange={(value) => setFilter(Number(value))}
          options={filterOptions}
          ariaLabel="Output filter"
        />
        <SelectField
          value={String(ci)}
          onChange={(value) => setChannel(Number(value))}
          options={channelOptions}
          ariaLabel="Input channel"
        />
      </div>
      <div
        className="kernel-grid"
        style={{ gridTemplateColumns: `repeat(${kw}, minmax(0, 1fr))` }}
        role="group"
        aria-label={`Kernel weights for filter ${f}, input channel ${ci}`}
      >
        {Array.from({ length: kh * kw }, (_, cell) => {
          const ky = Math.floor(cell / kw);
          const kx = cell % kw;
          const index = ((ky * kw + kx) * inC + ci) * outF + f;
          const value = values[index] ?? 0;
          return (
            <ParamNumberField
              key={cell}
              value={value}
              onCommit={(next) => commit(index, next)}
              ariaLabel={`Kernel weight row ${ky} column ${kx}, filter ${f}, input ${ci}`}
              title={`w[${ky}, ${kx}, in ${ci}, filter ${f}] = ${formatParam(value)}`}
              style={cellStyle(value, maxAbs, theme)}
            />
          );
        })}
      </div>
      <p className="param-note">
        Grid {kh}×{kw} · diverging colormap normalised by max |w| = {formatParam(maxAbs)}. Each edit
        updates the real kernel and re-runs the network.
      </p>
    </div>
  );
}

function DenseKernelEditor({
  values,
  shape,
  theme,
  onCommit,
}: {
  values: Float32Array;
  shape: number[];
  theme: ThemeName;
  onCommit(next: Float32Array): void;
}) {
  const [inFeatures, units] = shape as [number, number];
  const [unit, setUnit] = useState(0);
  const [page, setPage] = useState(0);
  const pageSize = 8;
  const pageCount = Math.max(1, Math.ceil(inFeatures / pageSize));
  const p = Math.min(page, pageCount - 1);
  const u = Math.min(unit, units - 1);
  const start = p * pageSize;
  const end = Math.min(inFeatures, start + pageSize);

  let maxAbs = 0;
  for (const value of values) {
    const magnitude = Math.abs(value);
    if (magnitude > maxAbs) maxAbs = magnitude;
  }

  const unitOptions = useMemo(
    () => Array.from({ length: units }, (_, index) => ({ value: String(index), label: `Unit ${index}` })),
    [units],
  );

  const commit = (index: number, value: number) => {
    const next = new Float32Array(values);
    next[index] = value;
    onCommit(next);
  };

  return (
    <div className="kernel-editor">
      <div className="kernel-selectors">
        <SelectField
          value={String(u)}
          onChange={(value) => setUnit(Number(value))}
          options={unitOptions}
          ariaLabel="Output unit"
        />
      </div>
      <div className="dense-rows" role="group" aria-label={`Dense weights for unit ${u}`}>
        {Array.from({ length: end - start }, (_, offset) => {
          const inputIndex = start + offset;
          const index = inputIndex * units + u;
          const value = values[index] ?? 0;
          return (
            <div key={inputIndex} className="dense-row">
              <span className="dense-row-label">in {inputIndex}</span>
              <ParamNumberField
                value={value}
                onCommit={(next) => commit(index, next)}
                ariaLabel={`Weight from input ${inputIndex} to unit ${u}`}
                title={`w[in ${inputIndex}, unit ${u}] = ${formatParam(value)}`}
                style={cellStyle(value, maxAbs, theme)}
              />
            </div>
          );
        })}
      </div>
      <div className="pager">
        <button
          type="button"
          className="btn btn-sm"
          disabled={p === 0}
          onClick={() => setPage(p - 1)}
          aria-label="Previous inputs"
        >
          Prev
        </button>
        <span className="pager-label">
          inputs {start + 1}–{end} of {inFeatures}
        </span>
        <button
          type="button"
          className="btn btn-sm"
          disabled={p >= pageCount - 1}
          onClick={() => setPage(p + 1)}
          aria-label="Next inputs"
        >
          Next
        </button>
      </div>
      <p className="param-note">
        Matrix {inFeatures}×{units} · showing column unit {u}. Diverging colormap normalised by max
        |w| = {formatParam(maxAbs)}.
      </p>
    </div>
  );
}

function VectorEditor({
  values,
  theme,
  name,
  onCommit,
}: {
  values: Float32Array;
  theme: ThemeName;
  name: string;
  onCommit(next: Float32Array): void;
}) {
  let maxAbs = 0;
  for (const value of values) {
    const magnitude = Math.abs(value);
    if (magnitude > maxAbs) maxAbs = magnitude;
  }
  const commit = (index: number, value: number) => {
    const next = new Float32Array(values);
    next[index] = value;
    onCommit(next);
  };
  return (
    <div className="vector-editor">
      {Array.from(values, (value, index) => (
        <ParamNumberField
          key={index}
          value={value}
          onCommit={(next) => commit(index, next)}
          ariaLabel={`${name} value ${index}`}
          title={`${name}[${index}] = ${formatParam(value)}`}
          style={cellStyle(value, maxAbs, theme)}
        />
      ))}
    </div>
  );
}

function ParamBlock({
  runtime,
  layerId,
  layerType,
  param,
  theme,
}: {
  runtime: ModelRuntime;
  layerId: string;
  layerType: LayerType;
  param: ParameterRecord;
  theme: ThemeName;
}) {
  const weightsEpoch = useRuntimeStore((state) => state.weightsEpoch);
  const values = useMemo(() => {
    // weightsEpoch is an intentional revision counter: re-read values after edits/re-seeding.
    void weightsEpoch;
    return runtime.weights.getValues(layerId, param.name);
  }, [runtime, layerId, param.name, weightsEpoch]);
  const origin = runtime.weights.getOrigin(layerId, param.name);

  const commit = (next: Float32Array) => {
    try {
      runtime.weights.setValues(layerId, param.name, next);
      useRuntimeStore.getState().bumpWeights();
    } catch {
      // Values come from validated fields; ignore impossible validation failures.
    }
  };

  const reset = () => {
    runtime.weights.reinitializeParam(layerId, param.name);
    useRuntimeStore.getState().bumpWeights();
  };

  const isConvKernel = layerType === 'conv2d' && param.kind === 'kernel';
  const isDenseKernel = layerType === 'dense' && param.kind === 'kernel';

  return (
    <div className="param-block" data-param={param.key}>
      <div className="param-head">
        <div className="param-title">
          <span className="param-name">{param.name}</span>
          <span className="param-shape">{formatShape(param.shape)}</span>
        </div>
        <span
          className={`origin-pill is-${origin}`}
          title={
            origin === 'initialized'
              ? 'Seeded initialization'
              : origin === 'manual'
                ? 'Edited by hand'
                : 'Updated by training'
          }
        >
          {origin === 'initialized' ? 'seeded' : origin}
        </span>
        <button
          type="button"
          className="btn btn-sm btn-ghost"
          onClick={reset}
          title={`Re-seed ${param.name} from the architecture seed`}
          aria-label={`Reinitialize ${param.name}`}
        >
          <RefreshIcon size={12} /> Reinitialize
        </button>
      </div>
      {isConvKernel ? (
        <ConvKernelEditor values={values} shape={param.shape} theme={theme} onCommit={commit} />
      ) : isDenseKernel ? (
        <DenseKernelEditor values={values} shape={param.shape} theme={theme} onCommit={commit} />
      ) : (
        <VectorEditor values={values} theme={theme} name={param.name} onCommit={commit} />
      )}
    </div>
  );
}

/** Editable weights for one layer, with provenance and seeded reinitialization. */
export function WeightEditor({ runtime, layerId, layerType, params, theme }: WeightEditorProps) {
  return (
    <div className="weights">
      {params.map((param) => (
        <ParamBlock
          key={param.key}
          runtime={runtime}
          layerId={layerId}
          layerType={layerType}
          param={param}
          theme={theme}
        />
      ))}
    </div>
  );
}
