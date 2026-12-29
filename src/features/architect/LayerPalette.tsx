import { PALETTE_GROUPS, LAYER_META, categoryClass } from '../../lib/layerMeta';
import { useProjectStore } from '../../state/projectStore';
import { PlusIcon } from '../../components/ui/icons';

/** Palette of addable layers; new layers are inserted after the selection. */
export function LayerPalette() {
  const addLayer = useProjectStore((state) => state.addLayer);

  return (
    <section className="panel palette" aria-labelledby="palette-title">
      <header className="panel-head">
        <div>
          <h2 id="palette-title" className="panel-title">
            Add a layer
          </h2>
          <p className="panel-sub">Inserted after the selected layer</p>
        </div>
        <span className="panel-icon" aria-hidden="true">
          <PlusIcon size={15} />
        </span>
      </header>

      {PALETTE_GROUPS.map((group) => (
        <div key={group.label} className="palette-group">
          <h3 className="palette-group-title">{group.label}</h3>
          <div className="palette-grid">
            {group.types.map((type) => {
              const meta = LAYER_META[type];
              return (
                <button
                  key={type}
                  type="button"
                  className="palette-btn"
                  aria-label={`Add ${meta.label} layer`}
                  title={meta.description}
                  onClick={() => addLayer(type)}
                >
                  <span className={`type-badge ${categoryClass(type)}`}>{meta.short}</span>
                  <span className="palette-btn-label">{meta.label}</span>
                  <PlusIcon size={12} className="palette-btn-plus" />
                </button>
              );
            })}
          </div>
        </div>
      ))}
    </section>
  );
}
