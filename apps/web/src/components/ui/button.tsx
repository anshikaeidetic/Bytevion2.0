"use client";

import { useState, type ButtonHTMLAttributes, type ReactNode } from "react";
import clsx from "clsx";
import { motion } from "framer-motion";
import type { HTMLMotionProps } from "framer-motion";
import { Copy } from "@/components/ui/icon";

type ButtonVariant = "solid" | "quiet" | "outline" | "danger";
type ButtonSize = "default" | "minor";
type ButtonProps = Omit<HTMLMotionProps<"button">, "children"> & {
  children: ReactNode;
  variant?: ButtonVariant;
  size?: ButtonSize;
  busy?: boolean;
};

// Single in-button icon size. Button labels carry the emphasis (font-semibold), so leading/
// trailing glyphs share one neutral size across every view — never the 13/16/18 spread.
export const BUTTON_ICON = 15;

export function Button({
  className,
  variant = "solid",
  size = "default",
  children,
  busy,
  ...props
}: ButtonProps) {
  return (
    <motion.button
      whileTap={{ scale: 0.99 }}
      className={clsx(
        "focus-ring inline-flex min-w-0 max-w-full items-center justify-center gap-2 overflow-hidden rounded-md text-center font-semibold whitespace-nowrap transition duration-200 disabled:opacity-45",
        size === "default" && "min-h-9 px-3.5 py-2 text-xs leading-5",
        size === "minor" && "min-h-8 px-3 py-1 text-xs leading-4",
        variant === "solid" && "bg-foreground text-background hover:bg-accent",
        variant === "quiet" && "border border-line bg-panel-strong text-foreground hover:border-accent/50 hover:bg-accent-soft hover:text-accent",
        variant === "outline" && "border border-line bg-transparent text-foreground hover:border-accent/70 hover:bg-accent-soft",
        variant === "danger" && "border border-negative/30 bg-negative/10 text-negative hover:bg-negative/15",
        className,
      )}
      disabled={props.disabled || busy}
      {...props}
    >
      {busy ? <span className="h-2 w-2 rounded-full bg-current breathe" aria-hidden="true" /> : null}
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
        "focus-ring flex h-9 w-9 shrink-0 items-center justify-center rounded-md border border-line bg-panel text-muted transition-colors duration-150 hover:border-accent/50 hover:text-accent disabled:cursor-not-allowed disabled:opacity-50",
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
// `minor` is the compact inline form that sits inside a command row.
export function CopyButton({
  text,
  label = "Copy",
  copiedLabel = "Copied",
  minor = false,
  className,
}: {
  text: string;
  label?: string;
  copiedLabel?: string;
  minor?: boolean;
  className?: string;
}) {
  const [copied, setCopied] = useState(false);
  const copy = () => {
    void navigator.clipboard?.writeText(text);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };
  if (minor) {
    return (
      <button
        type="button"
        onClick={copy}
        className={clsx(
          "focus-ring inline-flex shrink-0 items-center gap-1.5 rounded-md border border-line bg-panel px-2.5 py-1 text-xs font-medium text-muted transition-colors duration-150 hover:border-accent/50 hover:text-accent",
          className,
        )}
      >
        <Copy size={BUTTON_ICON} />
        {copied ? copiedLabel : label}
      </button>
    );
  }
  return (
    <Button className={className} variant="outline" onClick={copy}>
      <Copy size={BUTTON_ICON} />
      {copied ? copiedLabel : label}
    </Button>
  );
}
