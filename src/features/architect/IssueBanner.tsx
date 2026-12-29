import type { ShapeIssue } from '../../types';
import { useProjectStore } from '../../state/projectStore';
import { ErrorIcon, WarningIcon } from '../../components/ui/icons';

interface IssueBannerProps {
  issues: readonly ShapeIssue[];
}

/** Lists validation errors and advisory warnings; layer chips select the layer. */
export function IssueBanner({ issues }: IssueBannerProps) {
  const architecture = useProjectStore((state) => state.project.architecture);
  const selectLayer = useProjectStore((state) => state.selectLayer);

  if (issues.length === 0) {
    return null;
  }
  const errors = issues.filter((issue) => issue.severity === 'error').length;
  const layerName = (layerId: string | null) =>
    layerId ? (architecture.layers.find((layer) => layer.id === layerId)?.name ?? layerId) : null;

  return (
    <section
      className={`issue-banner${errors > 0 ? ' has-errors' : ' has-warnings'}`}
      aria-label="Validation issues"
      role="status"
      aria-live="polite"
    >
      <div className="issue-banner-head">
        {errors > 0 ? <ErrorIcon size={15} /> : <WarningIcon size={15} />}
        <span>
          {errors > 0
            ? `${errors} ${errors === 1 ? 'issue' : 'issues'} to resolve before execution`
            : `${issues.length} advisory ${issues.length === 1 ? 'warning' : 'warnings'}`}
        </span>
      </div>
      <ul className="issue-list">
        {issues.map((issue, index) => {
          const name = layerName(issue.layerId);
          return (
            <li
              key={`${issue.code}-${issue.layerId ?? 'global'}-${index}`}
              className={`issue-item is-${issue.severity}`}
            >
              <span className="issue-code">{issue.code}</span>
              <span className="issue-message">{issue.message}</span>
              {name && issue.layerId ? (
                <button
                  type="button"
                  className="issue-layer"
                  onClick={() => selectLayer(issue.layerId)}
                  title={`Select ${name}`}
                >
                  {name}
                </button>
              ) : null}
            </li>
          );
        })}
      </ul>
    </section>
  );
}
