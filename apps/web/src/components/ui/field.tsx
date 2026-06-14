"use client";

import { useId } from "react";
import type { InputHTMLAttributes, ReactNode, SelectHTMLAttributes, TextareaHTMLAttributes } from "react";
import clsx from "clsx";
import { CaretDown, ICON } from "@/components/ui/icon";

const fieldLabelClass = "text-xs font-medium text-muted";
// Placeholder uses --muted (not --subtle) so example text clears AA on the near-white field.
const controlClass =
  "focus-ring w-full min-w-0 rounded-[var(--radius-control)] border bg-background/72 text-sm text-foreground placeholder:text-muted transition-colors duration-150";

// One described-by wiring used by every field: the error id wins over the helper id so a
// screen reader hears the error when present, the helper otherwise.
function describedBy(base: string, error?: string, helper?: string): string | undefined {
  if (error) return `${base}-error`;
  if (helper) return `${base}-helper`;
  return undefined;
}

export function Field({
  label,
  helper,
  error,
  className,
  id,
  ...props
}: InputHTMLAttributes<HTMLInputElement> & { label: string; helper?: string; error?: string }) {
  const reactId = useId();
  const base = id ?? reactId;
  return (
    <label className={clsx("grid gap-1.5", className)} htmlFor={base}>
      <span className={fieldLabelClass}>{label}</span>
      <input
        id={base}
        aria-invalid={error ? true : undefined}
        aria-describedby={describedBy(base, error, helper)}
        className={clsx(
          controlClass,
          "h-10 px-3 leading-normal",
          error ? "border-negative/70" : "border-line focus:border-accent/70",
        )}
        {...props}
      />
      {error ? <span id={`${base}-error`} className="text-xs text-negative">{error}</span> : null}
      {!error && helper ? <span id={`${base}-helper`} className="text-xs leading-5 text-muted">{helper}</span> : null}
    </label>
  );
}

export function TextareaField({
  label,
  helper,
  error,
  className,
  id,
  ...props
}: TextareaHTMLAttributes<HTMLTextAreaElement> & { label: string; helper?: string; error?: string }) {
  const reactId = useId();
  const base = id ?? reactId;
  return (
    <label className={clsx("grid gap-1.5", className)} htmlFor={base}>
      <span className={fieldLabelClass}>{label}</span>
      <textarea
        id={base}
        aria-invalid={error ? true : undefined}
        aria-describedby={describedBy(base, error, helper)}
        className={clsx(
          controlClass,
          "min-h-24 resize-y px-3 py-2.5 leading-6",
          error ? "border-negative/70" : "border-line focus:border-accent/70",
        )}
        {...props}
      />
      {error ? <span id={`${base}-error`} className="text-xs text-negative">{error}</span> : null}
      {!error && helper ? <span id={`${base}-helper`} className="text-xs leading-5 text-muted">{helper}</span> : null}
    </label>
  );
}

export function SelectField({
  label,
  helper,
  error,
  className,
  children,
  id,
  ...props
}: SelectHTMLAttributes<HTMLSelectElement> & { label: string; helper?: string; error?: string; children: ReactNode }) {
  const reactId = useId();
  const base = id ?? reactId;
  return (
    <label className={clsx("grid gap-1.5", className)} htmlFor={base}>
      <span className={fieldLabelClass}>{label}</span>
      <span className="relative">
        <select
          id={base}
          aria-invalid={error ? true : undefined}
          aria-describedby={describedBy(base, error, helper)}
          className={clsx(
            controlClass,
            "h-10 appearance-none pl-3 pr-9",
            error ? "border-negative/70" : "border-line focus:border-accent/70",
          )}
          {...props}
        >
          {children}
        </select>
        <CaretDown size={ICON.sm} className="pointer-events-none absolute right-3 top-1/2 -translate-y-1/2 text-muted" />
      </span>
      {error ? <span id={`${base}-error`} className="text-xs text-negative">{error}</span> : null}
      {!error && helper ? <span id={`${base}-helper`} className="text-xs leading-5 text-muted">{helper}</span> : null}
    </label>
  );
}

export function Switch({
  checked,
  onChange,
  label,
  disabled = false,
}: {
  checked: boolean;
  onChange: (checked: boolean) => void;
  label: string;
  disabled?: boolean;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      disabled={disabled}
      onClick={() => {
        if (!disabled) onChange(!checked);
      }}
      className={clsx(
        "group grid min-w-0 grid-cols-[auto_1fr] items-center gap-3 text-left outline-none",
        disabled && "cursor-not-allowed opacity-[var(--disabled-opacity)]",
      )}
    >
      <span
        className={clsx(
          "relative h-5 w-9 rounded-full border transition-colors duration-150 group-focus-visible:outline group-focus-visible:outline-2 group-focus-visible:outline-offset-2 group-focus-visible:outline-accent",
          checked ? "border-accent bg-accent" : "border-line bg-panel-strong group-hover:border-accent/50",
        )}
      >
        <span
          className={clsx(
            "absolute top-1/2 flex h-4 w-4 -translate-y-1/2 items-center justify-center rounded-full transition-all duration-150",
            checked ? "left-[1.125rem] bg-on-accent" : "left-0.5 bg-muted",
          )}
        >
          <span className={clsx("h-1 w-1 rounded-full", checked ? "bg-accent" : "bg-transparent")} aria-hidden />
        </span>
      </span>
      <span className="text-xs font-medium text-foreground">{label}</span>
    </button>
  );
}
