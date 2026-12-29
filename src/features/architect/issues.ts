import type { ShapeIssue, ShapeReport } from '../../types';
import type { ResourceCheckResult } from '../../engine';

/**
 * Merge shape-inference issues with resource-guard issues for display.
 * `RESOURCE_INVALID_ARCHITECTURE` is dropped because the shape issues already
 * explain why the architecture is invalid.
 */
export function collectIssues(report: ShapeReport, guard: ResourceCheckResult): ShapeIssue[] {
  const extra = guard.issues.filter((issue) => issue.code !== 'RESOURCE_INVALID_ARCHITECTURE');
  const seen = new Set<string>();
  const out: ShapeIssue[] = [];
  for (const issue of [...report.issues, ...extra]) {
    const key = `${issue.severity}:${issue.code}:${issue.layerId ?? ''}:${issue.message}`;
    if (seen.has(key)) {
      continue;
    }
    seen.add(key);
    out.push(issue);
  }
  return out;
}

export function issuesForLayer(issues: readonly ShapeIssue[], layerId: string): ShapeIssue[] {
  return issues.filter((issue) => issue.layerId === layerId);
}

export function countSeverity(issues: readonly ShapeIssue[]): { errors: number; warnings: number } {
  let errors = 0;
  let warnings = 0;
  for (const issue of issues) {
    if (issue.severity === 'error') {
      errors += 1;
    } else {
      warnings += 1;
    }
  }
  return { errors, warnings };
}
