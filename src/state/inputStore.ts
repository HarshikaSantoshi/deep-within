import { create } from 'zustand';
import type { RgbaImage, SampleId } from '../lib/imageInput';

export type InputSource =
  | { kind: 'sample'; sampleId: SampleId }
  | { kind: 'upload'; name: string; image: RgbaImage; prepared?:Float32Array };

interface InputState {
  source: InputSource;
  revision: number;
  error: string | null;
  setSample(sampleId: SampleId): void;
  setUpload(name: string, image: RgbaImage, prepared?:Float32Array): void;
  setError(message: string | null): void;
}

export const useInputStore = create<InputState>((set) => ({
  source: { kind: 'sample', sampleId: 'rings' },
  revision: 0,
  error: null,
  setSample(sampleId) {
    set((state) => ({
      source: { kind: 'sample', sampleId },
      revision: state.revision + 1,
      error: null,
    }));
  },
  setUpload(name, image, prepared) {
    set((state) => ({
      source: { kind: 'upload', name, image, prepared },
      revision: state.revision + 1,
      error: null,
    }));
  },
  setError(error) {
    set({ error });
  },
}));
