"use client";

import { useState, type ButtonHTMLAttributes, type ReactNode } from "react";
import clsx from "clsx";
import { motion, useReducedMotion } from "framer-motion";
import type { HTMLMotionProps } from "framer-motion";
import { Copy, ICON } from "@/components/ui/icon";

type ButtonVariant = "solid" | "quiet" | "outline" | "danger";
type ButtonSize = "default" | "minor";
type ButtonProps = Omit<HTMLMotionProps<"button">, "children"> & {
  children: ReactNode;
  variant?: ButtonVariant;
  size?: ButtonSize;
  busy?: boolean;
};

// Single in-button icon size, drawn from the shared scale. Button labels carry the emphasis
// (font-semibold), so leading/trailing glyphs share one neutral size across every view.
export const BUTTON_ICON = ICON.md;

// Disabled is a recessed treatment, not a dim of the live fill: a muted surface + subtle text
// behind a hairline so an inert CTA reads inert and never out-weights a live form. One token.
const DISABLED = "disabled:border-line disabled:bg-panel-strong disabled:text-subtle disabled:shadow-none disabled:opacity-[var(--disabled-opacity)]";

// Single source of truth for the button recipe so a link-as-button (e.g. the 404 CTA) shares
// the exact radius/height/variant/focus treatment instead of a hand-copied class string.
export function buttonClassName(variant: ButtonVariant = "solid", size: ButtonSize = "default", className?: string): string {
  return clsx(
    "focus-ring inline-flex min-w-0 max-w-full items-center justify-center gap-2 overflow-hidden rounded-[var(--radius-control)] text-center font-semibold whitespace-nowrap transition-colors duration-150",
    size === "default" && "h-9 px-3.5 text-xs",
    size === "minor" && "h-8 px-3 text-xs",
    // The one resting primary action carries the accent fill (AA-verified on-accent text).
    variant === "solid" && "bg-accent-strong text-on-accent shadow-[var(--shadow-1)] hover:bg-accent",
    variant === "quiet" && "border border-line bg-panel-strong text-foreground hover:border-accent/50 hover:bg-accent-soft hover:text-accent",
    variant === "outline" && "border border-line bg-transparent text-foreground hover:border-accent/70 hover:bg-accent-soft",
    variant === "danger" && "border border-negative/30 bg-negative/10 text-negative hover:bg-negative/15",
    DISABLED,
    className,
  );
}

export function Button({
  className,
  variant = "solid",
  size = "default",
  children,
  busy,
  disabled,
  ...props
}: ButtonProps) {
  const reduce = useReducedMotion();
  const isDisabled = disabled || busy;
  return (
    <motion.button
      whileTap={reduce || isDisabled ? undefined : { scale: 0.99 }}
      aria-busy={busy || undefined}
      className={buttonClassName(variant, size, className)}
      disabled={isDisabled}
      {...props}
    >
      {busy ? (
        <>
          <span className="h-3.5 w-3.5 shrink-0 rounded-full border-2 border-current border-r-transparent spin" aria-hidden="true" />
          <span className="sr-only">Loading</span>
        </>
      ) : null}
      {children}
    </motion.button>
  );
}

// Square minor control for a single glyph (refresh, theme, mobile nav). One height, radius,
// border, and quiet→accent hover so every icon-only affordance reads identically.
export function IconButton({
  className,
  children,
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & { children: ReactNode }) {
  return (
    <button
      type="button"
      className={clsx(
        "focus-ring flex h-9 w-9 shrink-0 items-center justify-center rounded-[var(--radius-control)] border border-line bg-panel text-muted transition-colors duration-150 hover:border-accent/50 hover:text-accent disabled:cursor-not-allowed disabled:opacity-[var(--disabled-opacity)]",
        className,
      )}
      {...props}
    >
      {children}
    </button>
  );
}

// One copy-to-clipboard control for every surface (keys, onboarding, MCP). Owns its own
// "copied" flash so two on a page never share a confirmation. Outline button by default;
// `minor` is the compact inline form that sits inside a command row at the minor-button height.
export function CopyButton({
  text,
  label = "Copy",
  copiedLabel = "Copied",
  minor = false,
  disabled = false,
  className,
}: {
  text: string;
  label?: string;
  copiedLabel?: string;
  minor?: boolean;
  disabled?: boolean;
  className?: string;
}) {
  const [copied, setCopied] = useState(false);
  const copy = () => {
    if (disabled) return;
    void navigator.clipboard?.writeText(text);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };
  if (minor) {
    return (
      <button
        type="button"
        onClick={copy}
        disabled={disabled}
        className={clsx(
          "focus-ring inline-flex h-8 shrink-0 items-center gap-1.5 rounded-[var(--radius-control)] border border-line bg-panel px-3 text-xs font-medium text-muted transition-colors duration-150 hover:border-accent/50 hover:text-accent disabled:cursor-not-allowed disabled:opacity-[var(--disabled-opacity)]",
          className,
        )}
      >
        <Copy size={BUTTON_ICON} />
        {copied ? copiedLabel : label}
      </button>
    );
  }
  return (
    <Button className={className} variant="outline" onClick={copy} disabled={disabled}>
      <Copy size={BUTTON_ICON} />
      {copied ? copiedLabel : label}
    </Button>
  );
}
