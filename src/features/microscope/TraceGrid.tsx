import type { CSSProperties } from 'react';
import { ParamNumberField } from '../../components/ui/controls';
import { readableTextOn, sampleColormapRgb, WEIGHT_COLORMAP, type ThemeName } from '../../design/tokens';
import { ColorLegend } from './ColorLegend';

export interface ReadoutCell {
  key: string;
  /** Primary text (value or product). */
  main: string;
  /** Small secondary line (coords, channel index…). */
  sub?: string;
  title: string;
  isPadding?: boolean;
  /** Background colour as an `rgb()` string (colormap cells). */
  background?: string;
  /** Text colour to keep the value legible on `background`. */
  color?: string;
  isActive?: boolean;
  onClick?: () => void;
}

interface ReadoutGridProps {
  cols: number;
  cells: ReadoutCell[];
  ariaLabel: string;
  className?: string;
}

/**
 * A read-only (or click-selectable) cell grid for patch values, elementwise
 * products and other scalar readouts.
 */
export function ReadoutGrid({ cols, cells, ariaLabel, className }: ReadoutGridProps) {
  return (
    <div
      className={`trace-grid${className ? ` ${className}` : ''}`}
      role="group"
      aria-label={ariaLabel}
      style={{ '--trace-cols': cols } as CSSProperties}
    >
      {cells.map((cell) => {
        const style: CSSProperties | undefined = cell.background
          ? { backgroundColor: cell.background, color: cell.color }
          : undefined;
        const content = (
          <>
            <span className="trace-grid-main">{cell.main}</span>
            {cell.sub ? <span className="trace-grid-sub">{cell.sub}</span> : null}
          </>
        );
        if (cell.onClick) {
          return (
            <button
              key={cell.key}
              type="button"
              className={`trace-grid-cell is-button${cell.isActive ? ' is-active' : ''}`}
              style={style}
              title={cell.title}
              aria-label={cell.title}
              aria-pressed={cell.isActive}
              onClick={cell.onClick}
            >
              {content}
            </button>
          );
        }
        return (
          <div
            key={cell.key}
            className={`trace-grid-cell${cell.isPadding ? ' is-padding' : ''}${cell.isActive ? ' is-active' : ''}`}
            style={style}
            title={cell.title}
          >
            {content}
          </div>
        );
      })}
    </div>
  );
}

interface KernelGridProps {
  /** The full conv kernel (kh × kw × inC × outF, row-major). */
  values: Float32Array;
  shape: readonly [number, number, number, number];
  /** Slice shown and edited (shared with the trace selection). */
  channel: number;
  filter: number;
  theme: ThemeName;
  ariaLabel: string;
  /** Commits a single weight at its full-kernel flat index. */
  onCommit: (kernelIndex: number, value: number) => void;
}

/**
 * Editable kernel weight grid — one cell per (ky, kx) of the selected channel
 * and filter, colored with the diverging weight colormap. Edits write through
 * `onCommit` into the shared runtime store.
 */
export function KernelGrid({
  values,
  shape,
  channel,
  filter,
  theme,
  ariaLabel,
  onCommit,
}: KernelGridProps) {
  const [kh, kw, inC, outF] = shape;
  const ci = Math.min(channel, Math.max(0, inC - 1));
  const f = Math.min(filter, Math.max(0, outF - 1));

  let maxAbs = 0;
  for (const value of values) {
    const magnitude = Math.abs(value);
    if (magnitude > maxAbs) {
      maxAbs = magnitude;
    }
  }

  const cells: Array<{ index: number; ky: number; kx: number; value: number }> = [];
  for (let ky = 0; ky < kh; ky += 1) {
    for (let kx = 0; kx < kw; kx += 1) {
      const index = ((ky * kw + kx) * inC + ci) * outF + f;
      cells.push({ index, ky, kx, value: values[index] ?? 0 });
    }
  }

  return (
    <>
      <div
        className="trace-grid is-editable"
        role="group"
        aria-label={ariaLabel}
        style={{ '--trace-cols': kw } as CSSProperties}
      >
        {cells.map(({ index, ky, kx, value }) => {
          const t = maxAbs > 1e-12 ? (value / maxAbs + 1) / 2 : 0.5;
          const rgb = sampleColormapRgb(WEIGHT_COLORMAP[theme], t);
          return (
            <div key={`${ky}:${kx}`} className="trace-grid-cell trace-kernel-cell">
              <ParamNumberField
                value={value}
                onCommit={(next) => onCommit(index, next)}
                ariaLabel={`Kernel weight row ${ky} column ${kx}, channel ${ci}, filter ${f}`}
                title={`w[${ky}, ${kx}, in ${ci}, filter ${f}] = ${value}`}
                style={{
                  backgroundColor: `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`,
                  color: readableTextOn(rgb),
                }}
              />
            </div>
          );
        })}
      </div>
      <ColorLegend kind="diverging" min={-maxAbs} max={maxAbs} label="Kernel weights" />
    </>
  );
}
