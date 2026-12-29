import { useMemo } from 'react';
import {
  checkResourceLimits,
  fingerprintArchitecture,
  inferArchitecture,
  type ResourceCheckResult,
} from '../engine';
import type { Architecture, ShapeReport } from '../types';

export interface ArchitectureAnalysis {
  report: ShapeReport;
  guard: ResourceCheckResult;
  fingerprint: string;
}

/** Pure analysis shared by the workspace, status bar and inspector. */
export function analyzeArchitecture(architecture: Architecture): ArchitectureAnalysis {
  const report = inferArchitecture(architecture);
  const guard = checkResourceLimits(architecture, report, { batchSize: 1, training: false });
  return { report, guard, fingerprint: fingerprintArchitecture(architecture) };
}

export function useShapeReport(architecture: Architecture): ArchitectureAnalysis {
  return useMemo(() => analyzeArchitecture(architecture), [architecture]);
}
