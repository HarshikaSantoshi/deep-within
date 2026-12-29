import type { ShapeIssue } from '../types';

export type EngineErrorCode =
  | 'INVALID_ARCHITECTURE'
  | 'RESOURCE_LIMIT'
  | 'DISPOSED'
  | 'INPUT_DTYPE'
  | 'INPUT_RANK'
  | 'INPUT_SHAPE_MISMATCH'
  | 'SAMPLE_INDEX'
  | 'UNKNOWN_CAPTURE_LAYER'
  | 'MISSING_PARAM'
  | 'INVALID_PARAM_VALUES'
  | 'INVALID_SNAPSHOT'
  | 'LOSS_REQUIRES_FLAT_OUTPUT'
  | 'INVALID_LABELS'
  | 'NO_TRAINABLE_PARAMS'
  | 'FORWARD_FAILED';

export interface EngineErrorOptions {
  layerId?: string;
  issues?: readonly ShapeIssue[];
  cause?: unknown;
}

/** Error thrown by the Deep Within tensor engine with a stable machine code. */
export class EngineError extends Error {
  readonly code: EngineErrorCode;
  readonly layerId?: string;
  readonly issues?: readonly ShapeIssue[];
  readonly cause?: unknown;

  constructor(code: EngineErrorCode, message: string, options: EngineErrorOptions = {}) {
    super(message);
    this.name = 'EngineError';
    this.code = code;
    this.layerId = options.layerId;
    this.issues = options.issues;
    this.cause = options.cause;
  }
}

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
