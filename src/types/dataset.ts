import { z } from 'zod';

/**
 * Dataset identifiers and manifest format. Datasets are static assets bundled
 * with the app (no runtime network dependency). See HANDOFF.md for the MNIST
 * extraction pipeline and attribution.
 */

export const datasetIdSchema = z.enum(['mnist', 'fashion-mnist', 'cifar10', 'custom', 'xor-patches']);
export type DatasetId = z.infer<typeof datasetIdSchema>;

export const datasetSplitSchema = z.enum(['train', 'val', 'test']);
export type DatasetSplit = z.infer<typeof datasetSplitSchema>;

export const datasetFileSchema = z.strictObject({
  path: z.string().min(1),
  role: z.enum(['images', 'labels', 'manifest']),
  bytes: z.number().int().positive(),
  sha256: z.string().regex(/^[a-f0-9]{64}$/),
});

export const datasetManifestSchema = z.strictObject({
  id: datasetIdSchema,
  version: z.string().min(1),
  title: z.string().min(1),
  description: z.string().min(1),
  source: z.strictObject({
    name: z.string().min(1),
    url: z.string().url().optional(),
    citation: z.string().min(1),
  }),
  license: z.string().min(1),
  /** [height, width, channels] of one sample; values follow the applied preprocessing recipe. */
  imageShape: z.tuple([
    z.number().int().positive(),
    z.number().int().positive(),
    z.number().int().positive(),
  ]),
  numClasses: z.number().int().positive(),
  counts: z.strictObject({
    train: z.number().int().positive(),
    val: z.number().int().positive(),
    test: z.number().int().positive(),
  }),
  /** Seed used to build the fixed, reproducible split permutation. */
  splitSeed: z.number().int().min(0),
  files: z.array(datasetFileSchema),
  createdAt: z.iso.datetime(),
}).refine(m=>m.id==='custom'||m.id==='xor-patches'||m.files.length>0,'Bundled datasets require files.');
export type DatasetManifest = z.infer<typeof datasetManifestSchema>;

/** One labeled sample as seen by training code (dense pixel data). */
export interface DatasetSample {
  /** Flat, row-major pixel values after normalization, length = H * W * C. */
  pixels: Float32Array;
  label: number;
  index: number;
}

export interface DatasetBundle {
  manifest: DatasetManifest;
  splits: Record<DatasetSplit, DatasetSample[]>;
}
