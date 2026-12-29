import { useEffect, useRef, useState, type CSSProperties } from 'react';
import { formatParam } from '../../lib/format';
import './controls.css';

interface NumberFieldProps {
  value: number;
  onChange(value: number): void;
  min?: number;
  max?: number;
  step?: number;
  integer?: boolean;
  ariaLabel: string;
  className?: string;
  disabled?: boolean;
  id?: string;
}

/**
 * Bounded numeric input for layer configuration. Typing commits immediately
 * when the parsed value is valid; invalid drafts are restored on blur.
 */
export function NumberField({
  value,
  onChange,
  min,
  max,
  step,
  integer = false,
  ariaLabel,
  className,
  disabled,
  id,
}: NumberFieldProps) {
  const [draft, setDraft] = useState(() => String(value));
  const focusedRef = useRef(false);

  useEffect(() => {
    if (!focusedRef.current) {
      setDraft(String(value));
    }
  }, [value]);

  const parse = (text: string): number | null => {
    const trimmed = text.trim();
    if (trimmed === '') return null;
    const parsed = Number(trimmed);
    if (!Number.isFinite(parsed)) return null;
    if (integer && !Number.isInteger(parsed)) return null;
    if (min !== undefined && parsed < min) return null;
    if (max !== undefined && parsed > max) return null;
    return parsed;
  };

  return (
    <input
      id={id}
      type="number"
      className={`input number-input${className ? ` ${className}` : ''}`}
      value={draft}
      step={step ?? (integer ? 1 : 'any')}
      min={min}
      max={max}
      inputMode={integer ? 'numeric' : 'decimal'}
      disabled={disabled}
      aria-label={ariaLabel}
      onFocus={() => {
        focusedRef.current = true;
      }}
      onChange={(event) => {
        const text = event.target.value;
        setDraft(text);
        const parsed = parse(text);
        if (parsed !== null) {
          onChange(parsed);
        }
      }}
      onBlur={() => {
        focusedRef.current = false;
        const parsed = parse(draft);
        setDraft(parsed === null ? String(value) : String(parsed));
      }}
      onKeyDown={(event) => {
        if (event.key === 'Enter') {
          (event.target as HTMLInputElement).blur();
        }
      }}
    />
  );
}

interface ParamNumberFieldProps {
  value: number;
  onCommit(value: number): void;
  step?: number;
  ariaLabel: string;
  title?: string;
  style?: CSSProperties;
  className?: string;
}

/**
 * Unbounded float input for weight editing. Commits any finite number as it is
 * typed (so feature maps update live) and restores invalid drafts on blur.
 */
export function ParamNumberField({
  value,
  onCommit,
  step = 0.05,
  ariaLabel,
  title,
  style,
  className,
}: ParamNumberFieldProps) {
  const [draft, setDraft] = useState(() => formatParam(value));
  const focusedRef = useRef(false);

  useEffect(() => {
    if (!focusedRef.current) {
      setDraft(formatParam(value));
    }
  }, [value]);

  return (
    <input
      type="number"
      className={`input param-input${className ? ` ${className}` : ''}`}
      value={draft}
      step={step}
      style={style}
      title={title}
      aria-label={ariaLabel}
      onFocus={() => {
        focusedRef.current = true;
      }}
      onChange={(event) => {
        const text = event.target.value;
        setDraft(text);
        const parsed = Number(text);
        if (text.trim() !== '' && Number.isFinite(parsed)) {
          onCommit(parsed);
        }
      }}
      onBlur={() => {
        focusedRef.current = false;
        const parsed = Number(draft);
        if (draft.trim() === '' || !Number.isFinite(parsed)) {
          setDraft(formatParam(value));
        } else {
          setDraft(formatParam(parsed));
        }
      }}
      onKeyDown={(event) => {
        if (event.key === 'Enter') {
          (event.target as HTMLInputElement).blur();
        }
      }}
    />
  );
}

interface ToggleProps {
  checked: boolean;
  onChange(next: boolean): void;
  label?: string;
  ariaLabel?: string;
  disabled?: boolean;
}

export function Toggle({ checked, onChange, label, ariaLabel, disabled }: ToggleProps) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={ariaLabel ?? label}
      className={`toggle${checked ? ' is-on' : ''}`}
      disabled={disabled}
      onClick={() => onChange(!checked)}
    >
      <span className="toggle-track" aria-hidden="true">
        <span className="toggle-thumb" />
      </span>
      {label ? <span className="toggle-label">{label}</span> : null}
    </button>
  );
}

export interface SegmentedOption<T extends string> {
  value: T;
  label: string;
  title?: string;
}

interface SegmentedProps<T extends string> {
  options: readonly SegmentedOption<T>[];
  value: T;
  onChange(next: T): void;
  ariaLabel: string;
}

export function Segmented<T extends string>({
  options,
  value,
  onChange,
  ariaLabel,
}: SegmentedProps<T>) {
  return (
    <div className="segmented" role="group" aria-label={ariaLabel}>
      {options.map((option) => {
        const active = option.value === value;
        return (
          <button
            key={option.value}
            type="button"
            className={`segmented-btn${active ? ' is-active' : ''}`}
            aria-pressed={active}
            title={option.title}
            onClick={() => onChange(option.value)}
          >
            {option.label}
          </button>
        );
      })}
    </div>
  );
}

export interface SelectOption {
  value: string;
  label: string;
}

interface SelectFieldProps {
  value: string;
  onChange(value: string): void;
  options: readonly SelectOption[];
  ariaLabel: string;
  disabled?: boolean;
  id?: string;
  className?: string;
}

export function SelectField({
  value,
  onChange,
  options,
  ariaLabel,
  disabled,
  id,
  className,
}: SelectFieldProps) {
  return (
    <select
      id={id}
      className={`select${className ? ` ${className}` : ''}`}
      value={value}
      disabled={disabled}
      aria-label={ariaLabel}
      onChange={(event) => onChange(event.target.value)}
    >
      {options.map((option) => (
        <option key={option.value} value={option.value}>
          {option.label}
        </option>
      ))}
    </select>
  );
}
