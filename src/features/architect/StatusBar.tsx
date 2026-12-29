import { useEffect, useMemo, useRef, useState, type ChangeEvent } from 'react';
import {
  ARCHITECTURE_FILE_KIND,
  ARCHITECTURE_SCHEMA_VERSION,
  architectureFileSchema,
  type ArchitectureFile,
} from '../../types';
import type { ArchitectureAnalysis } from '../../hooks/useShapeReport';
import type { ModelRuntime } from '../../engine';
import { ARCHITECTURE_PRESETS, matchPreset } from '../../lib/presets';
import { downloadText, readFileAsText } from '../../lib/download';
import { formatBytes, formatInt, slugify } from '../../lib/format';
import { useProjectStore } from '../../state/projectStore';
import { useRuntimeStore } from '../../state/runtimeStore';
import {
  CheckIcon,
  DownloadIcon,
  ErrorIcon,
  RefreshIcon,
  ResetIcon,
  UploadIcon,
  WarningIcon,
} from '../../components/ui/icons';
import { NumberField, SelectField } from '../../components/ui/controls';
import { collectIssues, countSeverity } from './issues';

interface StatusBarProps {
  analysis: ArchitectureAnalysis;
  runtime: ModelRuntime | null;
}

export function StatusBar({ analysis, runtime }: StatusBarProps) {
  const architecture = useProjectStore((state) => state.project.architecture);
  const renameArchitecture = useProjectStore((state) => state.renameArchitecture);
  const setSeed = useProjectStore((state) => state.setSeed);
  const replaceArchitecture = useProjectStore((state) => state.replaceArchitecture);
  const resetProject = useProjectStore((state) => state.resetProject);
  const backend = useRuntimeStore((state) => state.backend);
  const bumpWeights = useRuntimeStore((state) => state.bumpWeights);

  const [nameDraft, setNameDraft] = useState(architecture.name);
  const nameFocused = useRef(false);
  const [importError, setImportError] = useState<string | null>(null);
  const importInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!nameFocused.current) {
      setNameDraft(architecture.name);
    }
  }, [architecture.name]);

  const issues = useMemo(
    () => collectIssues(analysis.report, analysis.guard),
    [analysis.report, analysis.guard],
  );
  const { errors, warnings } = countSeverity(issues);
  const presetId = useMemo(() => matchPreset(architecture), [architecture]);
  const estimate = analysis.guard.estimate;

  const presetOptions = useMemo(
    () => [
      { value: '', label: presetId ? 'Custom architecture' : 'Custom (edited)' },
      ...ARCHITECTURE_PRESETS.map((preset) => ({ value: preset.id, label: preset.name })),
    ],
    [presetId],
  );

  const handlePresetChange = (id: string) => {
    const preset = ARCHITECTURE_PRESETS.find((entry) => entry.id === id);
    if (!preset) {
      return;
    }
    setImportError(null);
    replaceArchitecture(preset.build());
  };

  const handleExport = () => {
    const file: ArchitectureFile = {
      kind: ARCHITECTURE_FILE_KIND,
      schemaVersion: ARCHITECTURE_SCHEMA_VERSION,
      exportedAt: new Date().toISOString(),
      architecture,
    };
    downloadText(
      `${slugify(architecture.name)}.architecture.json`,
      JSON.stringify(file, null, 2),
      'application/json',
    );
  };

  const handleImportFile = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) {
      return;
    }
    try {
      const text = await readFileAsText(file);
      const parsed = architectureFileSchema.safeParse(JSON.parse(text) as unknown);
      if (!parsed.success) {
        setImportError(
          'That file is not a valid Deep Within architecture export (expected kind "deep-within.architecture", schemaVersion 1).',
        );
        return;
      }
      setImportError(null);
      replaceArchitecture(parsed.data.architecture);
    } catch {
      setImportError('Could not read that file as JSON.');
    }
  };

  const handleReinitializeAll = () => {
    if (!runtime) {
      return;
    }
    runtime.weights.reinitializeAll();
    bumpWeights();
  };

  const handleReset = () => {
    if (typeof window !== 'undefined' && typeof window.confirm === 'function') {
      const confirmed = window.confirm(
        'Reset to the Starter CNN architecture? Current edits in this project will be replaced.',
      );
      if (!confirmed) {
        return;
      }
    }
    setImportError(null);
    resetProject();
  };

  return (
    <div className="statusbar">
      <div className="statusbar-title">
        <label className="visually-hidden" htmlFor="arch-name">
          Architecture name
        </label>
        <input
          id="arch-name"
          className="arch-name-input"
          value={nameDraft}
          maxLength={80}
          spellCheck={false}
          onChange={(event) => setNameDraft(event.target.value)}
          onFocus={() => {
            nameFocused.current = true;
          }}
          onBlur={() => {
            nameFocused.current = false;
            renameArchitecture(nameDraft);
            setNameDraft(useProjectStore.getState().project.architecture.name);
          }}
          onKeyDown={(event) => {
            if (event.key === 'Enter') {
              (event.target as HTMLInputElement).blur();
            }
          }}
        />
        <span className="statusbar-kicker">Architecture</span>
      </div>

      <div className="statusbar-chips">
        {analysis.report.ok ? (
          <span className="arch-chip is-success">
            <CheckIcon size={12} /> Valid
          </span>
        ) : (
          <span className="arch-chip is-danger">
            <ErrorIcon size={12} /> {errors} {errors === 1 ? 'error' : 'errors'}
          </span>
        )}
        {warnings > 0 ? (
          <span className="arch-chip is-warning">
            <WarningIcon size={12} /> {warnings} {warnings === 1 ? 'warning' : 'warnings'}
          </span>
        ) : null}
        <span className="arch-chip">{architecture.layers.length} layers</span>
        <span
          className="arch-chip"
          title={`${formatInt(analysis.report.totals.trainable)} trainable · ${formatInt(analysis.report.totals.nonTrainable)} non-trainable parameters`}
        >
          {formatInt(analysis.report.totals.trainable + analysis.report.totals.nonTrainable)} params
        </span>
        {analysis.report.ok ? (
          <span
            className="arch-chip"
            title={`Heuristic estimates for batch 1: one activation up to ${formatBytes(estimate.activationBytesPerBatch)}; working set ≈ ${formatBytes(estimate.estimatedWorkingBytes)} (activations + im2col + parameters). Not a measurement.`}
          >
            ≈ {formatBytes(estimate.activationBytesPerBatch)} act · {formatBytes(estimate.estimatedWorkingBytes)} est.
          </span>
        ) : null}
        {backend ? (
          <span
            className={`arch-chip ${backend.backend === 'webgl' ? 'is-accent' : 'is-warning'}`}
            title={
              backend.fellBack
                ? 'WebGL could not be initialised — TensorFlow.js fell back to the CPU backend.'
                : `TensorFlow.js backend: ${backend.backend}`
            }
          >
            {backend.backend === 'webgl' ? 'WebGL' : backend.backend === 'cpu' ? 'CPU' : 'Backend?'}
            {backend.fellBack ? ' fallback' : ''}
          </span>
        ) : null}
      </div>

      <div className="statusbar-actions">
        <div className="field-inline statusbar-seed">
          <span className="field-label">Seed</span>
          <NumberField
            value={architecture.seed}
            min={0}
            max={2_147_483_647}
            integer
            onChange={setSeed}
            ariaLabel="Initialization seed"
            className="number-input is-narrow"
          />
          <button
            type="button"
            className="icon-btn"
            title="New random seed (re-seeds every layer)"
            aria-label="Randomize seed"
            onClick={() => setSeed(Math.floor(Math.random() * 2_147_483_647))}
          >
            <RefreshIcon size={14} />
          </button>
        </div>

        <SelectField
          value={presetId ?? ''}
          onChange={handlePresetChange}
          options={presetOptions}
          ariaLabel="Architecture preset"
          className="statusbar-preset"
        />

        <div className="statusbar-buttons">
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => importInputRef.current?.click()}
            title="Import an architecture JSON export"
          >
            <UploadIcon size={13} /> Import
          </button>
          <input
            ref={importInputRef}
            type="file"
            accept="application/json,.json"
            className="visually-hidden"
            aria-label="Import architecture JSON"
            onChange={(event) => void handleImportFile(event)}
          />
          <button
            type="button"
            className="btn btn-sm"
            onClick={handleExport}
            title="Download architecture JSON (architecture only — weights are not included)"
          >
            <DownloadIcon size={13} /> Export
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={handleReinitializeAll}
            disabled={!runtime}
            title="Re-seed every weight from the architecture seed"
          >
            <RefreshIcon size={13} /> Reinit weights
          </button>
          <button
            type="button"
            className="btn btn-sm btn-ghost"
            onClick={handleReset}
            title="Reset to the Starter CNN preset"
          >
            <ResetIcon size={13} /> Reset
          </button>
        </div>
      </div>

      {importError ? (
        <p className="statusbar-alert" role="alert">
          {importError}
        </p>
      ) : null}
    </div>
  );
}
