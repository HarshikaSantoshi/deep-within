import { useEffect, useRef, type ChangeEvent } from 'react';
import type { PreparedInput } from '../../hooks/usePreparedInput';
import { getSampleImage, SAMPLE_IDS, SAMPLE_INFO, type SampleId } from '../../lib/imageInput';
import { decodeImageFile } from '../../lib/imageDecode';
import { useInputStore } from '../../state/inputStore';
import { InputTensorCanvas } from '../../components/viz/InputTensorCanvas';
import { get2dContext } from '../../components/viz/canvas';
import { ImageIcon, UploadIcon } from '../../components/ui/icons';

function SampleThumbnail({ sampleId }: { sampleId: SampleId }) {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) {
      return;
    }
    const context = get2dContext(canvas);
    if (!context) {
      return;
    }
    const image = getSampleImage(sampleId, 48);
    canvas.width = image.width;
    canvas.height = image.height;
    const pixels = context.createImageData(image.width, image.height);
    pixels.data.set(image.data);
    context.putImageData(pixels, 0, 0);
  }, [sampleId]);
  return <canvas ref={ref} className="sample-thumb" aria-hidden="true" />;
}

interface InputPanelProps {
  prepared: PreparedInput | null;
}

export function InputPanel({ prepared }: InputPanelProps) {
  const source = useInputStore((state) => state.source);
  const error = useInputStore((state) => state.error);
  const setSample = useInputStore((state) => state.setSample);
  const setUpload = useInputStore((state) => state.setUpload);
  const setError = useInputStore((state) => state.setError);
  const fileRef = useRef<HTMLInputElement | null>(null);

  const handleFile = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) {
      return;
    }
    try {
      const image = await decodeImageFile(file);
      setUpload(file.name, image);
    } catch (uploadError) {
      setError(uploadError instanceof Error ? uploadError.message : 'Could not read that image.');
    }
  };

  return (
    <section className="panel input-panel" aria-labelledby="input-panel-title">
      <header className="panel-head">
        <div>
          <h2 id="input-panel-title" className="panel-title">
            Input
          </h2>
          <p className="panel-sub">What the network sees</p>
        </div>
        <span className="panel-icon" aria-hidden="true">
          <ImageIcon size={15} />
        </span>
      </header>

      <div className="input-preview-card">
        {prepared ? (
          <>
            <div className="input-preview-frame">
              <InputTensorCanvas
                data={prepared.tensor}
                height={prepared.height}
                width={prepared.width}
                channels={prepared.channels}
                ariaLabel={`Input tensor ${prepared.width} by ${prepared.height}, ${prepared.channels === 1 ? 'grayscale' : 'RGB'}`}
                title="The exact input tensor values in [0, 1]"
              />
            </div>
            <div className="input-meta">
              <span className="input-source" title={prepared.label}>
                {prepared.label}
              </span>
              <span className="input-dims">
                {prepared.width} × {prepared.height} × {prepared.channels} ·{' '}
                {prepared.channels === 1 ? 'grayscale' : 'RGB'} · [0, 1]
              </span>
            </div>
          </>
        ) : (
          <div className="tensor-empty">No input layer</div>
        )}
      </div>

      <div className="sample-grid" role="group" aria-label="Built-in sample images">
        {SAMPLE_IDS.map((id) => {
          const active = source.kind === 'sample' && source.sampleId === id;
          return (
            <button
              key={id}
              type="button"
              className={`sample-btn${active ? ' is-active' : ''}`}
              aria-pressed={active}
              aria-label={`Use sample image: ${SAMPLE_INFO[id].title}`}
              title={`${SAMPLE_INFO[id].title} — ${SAMPLE_INFO[id].description}`}
              onClick={() => setSample(id)}
            >
              <span className="sample-thumb-frame">
                <SampleThumbnail sampleId={id} />
              </span>
              <span className="sample-name">{SAMPLE_INFO[id].title}</span>
            </button>
          );
        })}
      </div>

      <div className="upload-row">
        <button type="button" className="btn btn-sm" onClick={() => fileRef.current?.click()}>
          <UploadIcon size={13} /> Upload image…
        </button>
        <input
          ref={fileRef}
          type="file"
          accept="image/png,image/jpeg,image/webp,image/*"
          className="visually-hidden"
          aria-label="Upload an image"
          onChange={(event) => void handleFile(event)}
        />
        {source.kind === 'upload' ? (
          <span className="upload-name" title={source.name}>
            {source.name}
          </span>
        ) : (
          <span className="upload-hint">PNG, JPEG or WebP</span>
        )}
      </div>

      {error ? (
        <p className="input-error" role="alert">
          {error}
        </p>
      ) : null}

      <p className="panel-note">
        Uploads are resized to the input shape and normalized to [0, 1]. Grayscale uses Rec. 709
        luma; RGB keeps three channels.
      </p>
    </section>
  );
}
