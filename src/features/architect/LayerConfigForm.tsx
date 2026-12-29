import type { ReactNode } from 'react';
import type {
  BiasInitializer,
  KernelInitializer,
  LayerConfig,
  LayerNode,
  LayerOfType,
  LayerType,
} from '../../types';
import { useProjectStore } from '../../state/projectStore';
import { NumberField, Segmented, SelectField, Toggle, type SelectOption } from '../../components/ui/controls';
import { formatParam } from '../../lib/format';

const INITIALIZER_OPTIONS: readonly SelectOption[] = [
  { value: 'glorotUniform', label: 'Glorot uniform' },
  { value: 'glorotNormal', label: 'Glorot normal' },
  { value: 'heNormal', label: 'He normal' },
  { value: 'heUniform', label: 'He uniform' },
  { value: 'lecunNormal', label: 'LeCun normal' },
  { value: 'randomNormal', label: 'Random normal (σ 0.05)' },
];

const BIAS_OPTIONS: readonly SelectOption[] = [
  { value: 'zeros', label: 'Zeros' },
  { value: 'randomNormal', label: 'Random normal (σ 0.05)' },
];

const PADDING_OPTIONS = [
  { value: 'same' as const, label: 'Same', title: 'Output = ceil(input / stride); extra padding bottom/right' },
  { value: 'valid' as const, label: 'Valid', title: 'No padding; the kernel must fit the input' },
];

function Field({ label, children, wide = false }: { label: string; children: ReactNode; wide?: boolean }) {
  return (
    <div className={`field${wide ? ' field-wide' : ''}`}>
      <span className="field-label">{label}</span>
      {children}
    </div>
  );
}

function InputForm({
  node,
  onChange,
}: {
  node: LayerOfType<'input'>;
  onChange: (config: LayerOfType<'input'>['config']) => void;
}) {
  const config = node.config;
  return (
    <div className="form-grid">
      <div className="field-row">
        <Field label="Height">
          <NumberField
            value={config.height}
            min={1}
            max={512}
            integer
            onChange={(value) => onChange({ ...config, height: value })}
            ariaLabel="Input height"
          />
        </Field>
        <Field label="Width">
          <NumberField
            value={config.width}
            min={1}
            max={512}
            integer
            onChange={(value) => onChange({ ...config, width: value })}
            ariaLabel="Input width"
          />
        </Field>
      </div>
      <Field label="Channels">
        <Segmented
          options={[
            { value: '1', label: 'Grayscale', title: '1 channel · Rec. 709 luma' },
            { value: '3', label: 'RGB', title: '3 channels · red, green, blue' },
          ]}
          value={String(config.channels)}
          onChange={(value) => onChange({ ...config, channels: value === '3' ? 3 : 1 })}
          ariaLabel="Input channels"
        />
      </Field>
      <p className="form-note">
        Downstream shapes update live. Layers whose weight shapes change (Conv2D inputs, Dense inputs
        after Flatten) are re-seeded deterministically; other layers keep their weights.
      </p>
    </div>
  );
}

function ConvForm({
  node,
  onChange,
}: {
  node: LayerOfType<'conv2d'>;
  onChange: (config: LayerOfType<'conv2d'>['config']) => void;
}) {
  const config = node.config;
  const set = (patch: Partial<typeof config>) => onChange({ ...config, ...patch });
  return (
    <div className="form-grid">
      <div className="field-row">
        <Field label="Filters">
          <NumberField
            value={config.filters}
            min={1}
            max={512}
            integer
            onChange={(value) => set({ filters: value })}
            ariaLabel="Filters"
          />
        </Field>
        <Field label="Padding">
          <Segmented
            options={PADDING_OPTIONS}
            value={config.padding}
            onChange={(value) => set({ padding: value })}
            ariaLabel="Padding"
          />
        </Field>
      </div>
      <div className="field-row">
        <Field label="Kernel H">
          <NumberField
            value={config.kernelSize[0]}
            min={1}
            max={11}
            integer
            onChange={(value) => set({ kernelSize: [value, config.kernelSize[1]] })}
            ariaLabel="Kernel height"
          />
        </Field>
        <Field label="Kernel W">
          <NumberField
            value={config.kernelSize[1]}
            min={1}
            max={11}
            integer
            onChange={(value) => set({ kernelSize: [config.kernelSize[0], value] })}
            ariaLabel="Kernel width"
          />
        </Field>
      </div>
      <div className="field-row">
        <Field label="Stride H">
          <NumberField
            value={config.strides[0]}
            min={1}
            max={8}
            integer
            onChange={(value) => set({ strides: [value, config.strides[1]] })}
            ariaLabel="Stride height"
          />
        </Field>
        <Field label="Stride W">
          <NumberField
            value={config.strides[1]}
            min={1}
            max={8}
            integer
            onChange={(value) => set({ strides: [config.strides[0], value] })}
            ariaLabel="Stride width"
          />
        </Field>
      </div>
      <Field label="Kernel initializer">
        <SelectField
          value={config.kernelInitializer}
          onChange={(value) => set({ kernelInitializer: value as KernelInitializer })}
          options={INITIALIZER_OPTIONS}
          ariaLabel="Kernel initializer"
        />
      </Field>
      <div className="field-row field-row-center">
        <Toggle checked={config.useBias} onChange={(value) => set({ useBias: value })} label="Use bias" />
        <Field label="Bias initializer">
          <SelectField
            value={config.biasInitializer}
            onChange={(value) => set({ biasInitializer: value as BiasInitializer })}
            options={BIAS_OPTIONS}
            ariaLabel="Bias initializer"
            disabled={!config.useBias}
          />
        </Field>
      </div>
      <p className="form-note">
        Kernels are seeded from the architecture seed and layer id. Changing the initializer
        re-seeds this layer deterministically. Edit individual weights below.
      </p>
    </div>
  );
}

function LeakyReluForm({
  node,
  onChange,
}: {
  node: LayerOfType<'leakyRelu'>;
  onChange: (config: LayerOfType<'leakyRelu'>['config']) => void;
}) {
  const config = node.config;
  return (
    <div className="form-grid">
      <Field label="Negative slope α">
        <NumberField
          value={config.alpha}
          min={0}
          max={1}
          step={0.05}
          onChange={(value) => onChange({ ...config, alpha: value })}
          ariaLabel="Leaky ReLU alpha"
        />
      </Field>
      <p className="form-note">f(x) = x for x ≥ 0, α · x otherwise. α = 0 behaves like ReLU.</p>
    </div>
  );
}

function PoolForm({
  node,
  onChange,
}: {
  node: LayerOfType<'maxPool2d'> | LayerOfType<'avgPool2d'>;
  onChange: (config: LayerOfType<'maxPool2d'>['config']) => void;
}) {
  const config = node.config;
  const set = (patch: Partial<typeof config>) => onChange({ ...config, ...patch });
  return (
    <div className="form-grid">
      <div className="field-row">
        <Field label="Window H">
          <NumberField
            value={config.poolSize[0]}
            min={1}
            max={16}
            integer
            onChange={(value) => set({ poolSize: [value, config.poolSize[1]] })}
            ariaLabel="Pool window height"
          />
        </Field>
        <Field label="Window W">
          <NumberField
            value={config.poolSize[1]}
            min={1}
            max={16}
            integer
            onChange={(value) => set({ poolSize: [config.poolSize[0], value] })}
            ariaLabel="Pool window width"
          />
        </Field>
      </div>
      <div className="field-row">
        <Field label="Stride H">
          <NumberField
            value={config.strides[0]}
            min={1}
            max={16}
            integer
            onChange={(value) => set({ strides: [value, config.strides[1]] })}
            ariaLabel="Pool stride height"
          />
        </Field>
        <Field label="Stride W">
          <NumberField
            value={config.strides[1]}
            min={1}
            max={16}
            integer
            onChange={(value) => set({ strides: [config.strides[0], value] })}
            ariaLabel="Pool stride width"
          />
        </Field>
      </div>
      <Field label="Padding">
        <Segmented
          options={PADDING_OPTIONS}
          value={config.padding}
          onChange={(value) => set({ padding: value })}
          ariaLabel="Pooling padding"
        />
      </Field>
      <p className="form-note">
        {node.type === 'avgPool2d'
          ? 'Average pooling with Same padding divides by the number of valid cells; padded cells are excluded.'
          : 'Max pooling takes the largest value in each window; padded cells never win.'}
      </p>
    </div>
  );
}

function BatchNormForm({
  node,
  onChange,
}: {
  node: LayerOfType<'batchNorm'>;
  onChange: (config: LayerOfType<'batchNorm'>['config']) => void;
}) {
  const config = node.config;
  const set = (patch: Partial<typeof config>) => onChange({ ...config, ...patch });
  return (
    <div className="form-grid">
      <div className="field-row">
        <Field label="Momentum">
          <NumberField
            value={config.momentum}
            min={0}
            max={0.999}
            step={0.01}
            onChange={(value) => set({ momentum: value })}
            ariaLabel="Batch Norm momentum"
          />
        </Field>
        <Field label="Epsilon">
          <NumberField
            value={config.epsilon}
            min={1e-8}
            max={1e-2}
            step={0.0001}
            onChange={(value) => set({ epsilon: value })}
            ariaLabel="Batch Norm epsilon"
          />
        </Field>
      </div>
      <div className="field-row field-row-center">
        <Toggle checked={config.scale} onChange={(value) => set({ scale: value })} label="Scale (γ)" />
        <Toggle checked={config.center} onChange={(value) => set({ center: value })} label="Center (β)" />
      </div>
      <p className="form-note">
        Inference uses the stored moving statistics. In this workspace forward passes run in eval
        mode, so Batch Norm normalises with moving mean and variance (initially 0 and 1) — edit them
        under Weights or inspect batch statistics in Microscope later.
      </p>
    </div>
  );
}

function DropoutForm({
  node,
  onChange,
}: {
  node: LayerOfType<'dropout'>;
  onChange: (config: LayerOfType<'dropout'>['config']) => void;
}) {
  const config = node.config;
  return (
    <div className="form-grid">
      <Field label={`Rate · ${formatParam(config.rate)}`}>
        <input
          type="range"
          className="range"
          min={0}
          max={0.9}
          step={0.05}
          value={config.rate}
          aria-label="Dropout rate"
          onChange={(event) => onChange({ ...config, rate: Number(event.target.value) })}
        />
      </Field>
      <p className="form-note">
        Dropout is active only while training (inverted dropout, keeping probability 1 − rate). All
        forward passes in Architect run in eval mode, so this layer is the identity here.
      </p>
    </div>
  );
}

function DenseForm({
  node,
  onChange,
}: {
  node: LayerOfType<'dense'>;
  onChange: (config: LayerOfType<'dense'>['config']) => void;
}) {
  const config = node.config;
  const set = (patch: Partial<typeof config>) => onChange({ ...config, ...patch });
  return (
    <div className="form-grid">
      <div className="field-row field-row-center">
        <Field label="Units">
          <NumberField
            value={config.units}
            min={1}
            max={4096}
            integer
            onChange={(value) => set({ units: value })}
            ariaLabel="Units"
          />
        </Field>
        <Toggle checked={config.useBias} onChange={(value) => set({ useBias: value })} label="Use bias" />
      </div>
      <Field label="Kernel initializer">
        <SelectField
          value={config.kernelInitializer}
          onChange={(value) => set({ kernelInitializer: value as KernelInitializer })}
          options={INITIALIZER_OPTIONS}
          ariaLabel="Dense kernel initializer"
        />
      </Field>
      <Field label="Bias initializer">
        <SelectField
          value={config.biasInitializer}
          onChange={(value) => set({ biasInitializer: value as BiasInitializer })}
          options={BIAS_OPTIONS}
          ariaLabel="Dense bias initializer"
          disabled={!config.useBias}
        />
      </Field>
      <p className="form-note">
        Each unit computes a weighted sum of every input feature plus its bias. Changing the number
        of units re-seeds this layer.
      </p>
    </div>
  );
}

function StaticNote({ children }: { children: ReactNode }) {
  return <p className="form-note">{children}</p>;
}

/** Configuration editor for the selected layer. Commits each valid change immediately. */
export function LayerConfigForm({ node }: { node: LayerNode }) {
  const updateLayerConfig = useProjectStore((state) => state.updateLayerConfig);
  const onChange = (config: LayerConfig<LayerType>) => {
    updateLayerConfig(node.id, config);
  };

  switch (node.type) {
    case 'input':
      return <InputForm node={node} onChange={onChange} />;
    case 'conv2d':
      return <ConvForm node={node} onChange={onChange} />;
    case 'leakyRelu':
      return <LeakyReluForm node={node} onChange={onChange} />;
    case 'relu':
      return <StaticNote>ReLU zeroes negative values: f(x) = max(0, x). It adds no parameters.</StaticNote>;
    case 'sigmoid':
      return <StaticNote>Sigmoid squashes each value into (0, 1): f(x) = 1 / (1 + e⁻ˣ).</StaticNote>;
    case 'tanh':
      return <StaticNote>Tanh squashes each value into (−1, 1). It adds no parameters.</StaticNote>;
    case 'maxPool2d':
    case 'avgPool2d':
      return <PoolForm node={node} onChange={onChange} />;
    case 'batchNorm':
      return <BatchNormForm node={node} onChange={onChange} />;
    case 'dropout':
      return <DropoutForm node={node} onChange={onChange} />;
    case 'flatten':
      return (
        <StaticNote>
          Reshapes height × width × channels into one vector in NHWC row-major order (the channel
          index varies fastest).
        </StaticNote>
      );
    case 'dense':
      return <DenseForm node={node} onChange={onChange} />;
    case 'softmax':
      return (
        <StaticNote>
          Softmax turns the last-axis scores into probabilities that sum to 1. When Softmax is the
          final layer, training fuses it into the cross-entropy loss.
        </StaticNote>
      );
  }
}
