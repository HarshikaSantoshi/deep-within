import { Fragment, useMemo, type CSSProperties } from 'react';
import {
  closestCenter,
  DndContext,
  KeyboardSensor,
  PointerSensor,
  useSensor,
  useSensors,
  type DragEndEvent,
} from '@dnd-kit/core';
import {
  SortableContext,
  sortableKeyboardCoordinates,
  useSortable,
  verticalListSortingStrategy,
} from '@dnd-kit/sortable';
import { CSS } from '@dnd-kit/utilities';
import type {
  Architecture,
  LayerInference,
  LayerNode,
  ShapeIssue,
  TensorSnapshot,
  WeightOrigin,
} from '../../types';
import type { ThemeName } from '../../design/tokens';
import type { ArchitectureAnalysis } from '../../hooks/useShapeReport';
import type { ExecutionView } from '../../hooks/useArchitectExecution';
import type { PreparedInput } from '../../hooks/usePreparedInput';
import type { BackendInfo, EngineError, ModelRuntime } from '../../engine';
import { useProjectStore } from '../../state/projectStore';
import { useRuntimeStore } from '../../state/runtimeStore';
import { summarizeWeightTraining } from '../../lib/weightTraining';
import { LayerCard } from './LayerCard';
import { OutputPanel } from './OutputPanel';
import { GripIcon } from '../../components/ui/icons';


interface TensorStackProps {
  spatial?:boolean;
  architecture: Architecture;
  analysis: ArchitectureAnalysis;
  issues: readonly ShapeIssue[];
  runtime: ModelRuntime | null;
  runtimeError: EngineError | null;
  prepared: PreparedInput | null;
  execution: ExecutionView | null;
  executionError: string | null;
  pending: boolean;
  theme: ThemeName;
  backend: BackendInfo | null;
}

function FlowConnector({ live, delayIndex }: { live: boolean; delayIndex: number }) {
  const style = {
    '--flow-delay': `${(delayIndex % 4) * 0.32}s`,
  } as CSSProperties;
  return (
    <div className={`stack-flow${live ? ' is-live' : ''}`} aria-hidden="true" style={style}>
      <span className="flow-pulse" />
      <span className="flow-pulse flow-pulse-2" />
    </div>
  );
}

interface SortableLayerProps {
  layer: LayerNode;
  index: number;
  inference?: LayerInference;
  issues: readonly ShapeIssue[];
  snapshot?: TensorSnapshot | null;
  selected: boolean;
  onSelect(id: string): void;
  onDuplicate(id: string): void;
  onDelete(id: string): void;
  theme: ThemeName;
  weightOrigin: WeightOrigin | null;
}

function SortableLayer({
  layer,
  index,
  inference,
  issues,
  snapshot,
  selected,
  onSelect,
  onDuplicate,
  onDelete,
  theme,
  weightOrigin,
}: SortableLayerProps) {
  const { attributes, listeners, setNodeRef, transform, transition, isDragging } = useSortable({
    id: layer.id,
  });
  const style: CSSProperties = {
    transform: CSS.Transform.toString(transform),
    transition,
    zIndex: isDragging ? 30 : undefined,
    opacity: isDragging ? 0.88 : 1,
  };
  const handle = (
    <button
      type="button"
      className="layer-handle"
      aria-label={`Reorder ${layer.name}`}
      title="Drag to reorder — or focus and press Space, then arrow keys"
      {...attributes}
      {...listeners}
    >
      <GripIcon size={16} />
    </button>
  );
  return (
    <div
      ref={setNodeRef}
      style={style}
      className={`layer-sortable${isDragging ? ' is-dragging' : ''}`}
    >
      <LayerCard
        layer={layer}
        index={index}
        inference={inference}
        issues={issues}
        snapshot={snapshot}
        selected={selected}
        onSelect={onSelect}
        onDuplicate={onDuplicate}
        onDelete={onDelete}
        handle={handle}
        theme={theme}
        weightOrigin={weightOrigin}
      />
    </div>
  );
}

export function TensorStack({
  spatial,
  architecture,
  analysis,
  issues,
  runtime,
  runtimeError,
  prepared,
  execution,
  executionError,
  pending,
  theme,
  backend,
}: TensorStackProps) {
  const selectedLayerId = useProjectStore((state) => state.selectedLayerId);
  const selectLayer = useProjectStore((state) => state.selectLayer);
  const duplicateLayer = useProjectStore((state) => state.duplicateLayer);
  const removeLayer = useProjectStore((state) => state.removeLayer);
  const reorderLayers = useProjectStore((state) => state.reorderLayers);
  const weightsEpoch = useRuntimeStore((state) => state.weightsEpoch);

  const layers = architecture.layers;
  const inputLayer = layers[0];
  const nonInput = layers.slice(1);

  const inferenceById = useMemo(
    () => new Map(analysis.report.layers.map((layer) => [layer.layerId, layer])),
    [analysis.report],
  );
  const issuesByLayer = useMemo(() => {
    const map = new Map<string, ShapeIssue[]>();
    for (const issue of issues) {
      if (!issue.layerId) continue;
      const list = map.get(issue.layerId) ?? [];
      list.push(issue);
      map.set(issue.layerId, list);
    }
    return map;
  }, [issues]);

  const weightSummary = useMemo(() => {
    void weightsEpoch;
    return runtime ? summarizeWeightTraining(runtime.weights.list()) : null;
  }, [runtime, weightsEpoch]);

  const sensors = useSensors(
    useSensor(PointerSensor, { activationConstraint: { distance: 6 } }),
    useSensor(KeyboardSensor, { coordinateGetter: sortableKeyboardCoordinates }),
  );

  const handleDragEnd = (event: DragEndEvent) => {
    const { active, over } = event;
    if (over && active.id !== over.id) {
      reorderLayers(String(active.id), String(over.id));
    }
  };

  const layerOrigin = (layerId: string): WeightOrigin | null => {
    if (!runtime) {
      return null;
    }
    // `weightsEpoch` is read so origins refresh after manual edits / re-seeding.
    void weightsEpoch;
    const records = runtime.weights.listForLayer(layerId);
    if (records.length === 0) {
      return null;
    }
    if (records.some((record) => record.origin === 'trained')) {
      return 'trained';
    }
    if (records.some((record) => record.origin === 'manual')) {
      return 'manual';
    }
    return 'initialized';
  };

  const live = execution !== null;

  return (
    <div className="stack">
      {!spatial&&<>
      {inputLayer ? (
        <LayerCard
          layer={inputLayer}
          index={1}
          inference={inferenceById.get(inputLayer.id)}
          issues={issuesByLayer.get(inputLayer.id) ?? []}
          snapshot={execution?.snapshots.get(inputLayer.id) ?? null}
          selected={selectedLayerId === inputLayer.id}
          onSelect={selectLayer}
          prepared={prepared}
          theme={theme}
        />
      ) : null}

      <DndContext sensors={sensors} collisionDetection={closestCenter} onDragEnd={handleDragEnd}>
        <SortableContext
          items={nonInput.map((layer) => layer.id)}
          strategy={verticalListSortingStrategy}
        >
          {nonInput.map((layer, index) => (
            <Fragment key={layer.id}>
              <FlowConnector live={live} delayIndex={index} />
              <SortableLayer
                layer={layer}
                index={index + 2}
                inference={inferenceById.get(layer.id)}
                issues={issuesByLayer.get(layer.id) ?? []}
                snapshot={execution?.snapshots.get(layer.id) ?? null}
                selected={selectedLayerId === layer.id}
                onSelect={selectLayer}
                onDuplicate={duplicateLayer}
                onDelete={removeLayer}
                theme={theme}
                weightOrigin={layerOrigin(layer.id)}
              />
            </Fragment>
          ))}
        </SortableContext>
      </DndContext>

      {nonInput.length === 0 ? (
        <p className="stack-hint">Add layers from the palette to build the network.</p>
      ) : null}

      <FlowConnector live={live} delayIndex={nonInput.length} />

      </>}
      <OutputPanel
        architecture={architecture}
        execution={execution}
        executionError={executionError}
        runtimeError={runtimeError}
        pending={pending}
        prepared={prepared}
        theme={theme}
        backend={backend}
        weightSummary={weightSummary}
      />
    </div>
  );
}

