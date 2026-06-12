"use client";

import type { InputHTMLAttributes, ReactNode, SelectHTMLAttributes, TextareaHTMLAttributes } from "react";
import clsx from "clsx";

const fieldLabelClass = "text-xs font-medium text-muted";
const controlClass = "focus-ring w-full min-w-0 rounded-md border bg-background/72 text-sm text-foreground placeholder:text-subtle transition duration-200";

export function Field({
  label,
  helper,
  error,
  className,
  ...props
}: InputHTMLAttributes<HTMLInputElement> & { label: string; helper?: string; error?: string }) {
  return (
    <label className={clsx("grid gap-1.5", className)}>
      <span className={fieldLabelClass}>{label}</span>
      <input
        aria-label={props["aria-label"] ?? label}
        className={clsx(
          controlClass,
          "h-10 px-3 leading-10",
          error ? "border-negative/70" : "border-line focus:border-accent/70",
        )}
        {...props}
      />
      {error ? <span className="text-xs text-negative">{error}</span> : null}
      {!error && helper ? <span className="text-xs leading-5 text-muted">{helper}</span> : null}
    </label>
  );
}

export function TextareaField({
  label,
  helper,
  error,
  className,
  ...props
}: TextareaHTMLAttributes<HTMLTextAreaElement> & { label: string; helper?: string; error?: string }) {
  return (
    <label className={clsx("grid gap-1.5", className)}>
      <span className={fieldLabelClass}>{label}</span>
      <textarea
        aria-label={props["aria-label"] ?? label}
        className={clsx(
          controlClass,
          "min-h-24 resize-y px-3 py-2.5 leading-6",
          error ? "border-negative/70" : "border-line focus:border-accent/70",
        )}
        {...props}
      />
      {error ? <span className="text-xs text-negative">{error}</span> : null}
      {!error && helper ? <span className="text-xs leading-5 text-muted">{helper}</span> : null}
    </label>
  );
}

export function SelectField({
  label,
  helper,
  className,
  children,
  ...props
}: SelectHTMLAttributes<HTMLSelectElement> & { label: string; helper?: string; children: ReactNode }) {
  return (
    <label className={clsx("grid gap-1.5", className)}>
      <span className={fieldLabelClass}>{label}</span>
      <select
        aria-label={props["aria-label"] ?? label}
        className={clsx(controlClass, "h-10 border-line px-3 focus:border-accent/70")}
        {...props}
      >
        {children}
      </select>
      {helper ? <span className="text-xs leading-5 text-muted">{helper}</span> : null}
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
      className={clsx("focus-ring grid min-w-0 grid-cols-[auto_1fr] items-center gap-3 text-left", disabled && "cursor-not-allowed opacity-55")}
    >
      <span
        className={clsx(
          "relative h-5 w-10 rounded-full border transition duration-200",
          checked ? "border-accent bg-accent-soft" : "border-line bg-panel-strong",
        )}
      >
        <span
          className={clsx(
            "absolute top-1 h-3 w-3 rounded-full transition duration-200",
            checked ? "left-6 bg-accent" : "left-1 bg-subtle",
          )}
        />
      </span>
      <span className="text-xs font-medium text-foreground">{label}</span>
    </button>
  );
}
