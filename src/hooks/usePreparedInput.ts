import { useMemo } from 'react';
import type { Architecture } from '../types';
import { getSampleImage, rgbaToInputTensor, SAMPLE_INFO } from '../lib/imageInput';
import { useInputStore } from '../state/inputStore';

export interface PreparedInput {
  /** Float32 tensor values for one sample: [height × width × channels], NHWC. */
  tensor: Float32Array;
  /** Stable identity of the source + target shape (used to key executions). */
  key: string;
  label: string;
  height: number;
  width: number;
  channels: 1 | 3;
}

/** Turns the selected input source into the exact tensor the network receives. */
export function usePreparedInput(architecture: Architecture): PreparedInput | null {
  const source = useInputStore((state) => state.source);
  const revision = useInputStore((state) => state.revision);
  const inputNode = architecture.layers[0];
  const config = inputNode && inputNode.type === 'input' ? inputNode.config : null;

  return useMemo(() => {
    if (!config) {
      return null;
    }
    const { height, width, channels } = config;
    if (source.kind === 'sample') {
      const image = getSampleImage(source.sampleId);
      return {
        tensor: rgbaToInputTensor(image, height, width, channels),
        key: `sample:${source.sampleId}:${height}x${width}x${channels}`,
        label: SAMPLE_INFO[source.sampleId].title,
        height,
        width,
        channels,
      };
    }
    return {
      tensor: source.image.height===height && source.image.width===width && source.prepared?.length===height*width*channels
        ? source.prepared : rgbaToInputTensor(source.image, height, width, channels),
      key: `upload:${source.name}:${revision}:${height}x${width}x${channels}`,
      label: source.name,
      height,
      width,
      channels,
    };
  }, [config, source, revision]);
}
