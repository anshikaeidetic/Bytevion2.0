"use client";

import type { ReactNode } from "react";
import clsx from "clsx";
import { ArrowRight, ICON } from "@/components/ui/icon";

// One elevation ladder mapped to the shared shadow tokens. `base` is the resting card;
// `raised` lifts a secondary surface; `lead` carries the single focal panel per screen so
// importance is structural, not decorative. Radius nests via --radius-surface.
type PanelTier = "base" | "raised" | "lead";

const PANEL_TIER: Record<PanelTier, string> = {
  base: "bg-panel shadow-[var(--shadow-1)]",
  raised: "bg-panel shadow-[var(--shadow-2)]",
  lead: "bg-panel shadow-[var(--shadow-3)]",
};

export function Panel({
  id,
  title,
  eyebrow,
  action,
  className,
  density = "normal",
  tier = "base",
  children,
}: {
  id?: string;
  title?: string;
  eyebrow?: string;
  action?: ReactNode;
  className?: string;
  density?: "normal" | "compact" | "comfortable";
  tier?: PanelTier;
  children: ReactNode;
}) {
  return (
    <section
      id={id}
      className={clsx(
        "overflow-hidden rounded-[var(--radius-surface)] border border-line",
        PANEL_TIER[tier],
        density === "compact" && "p-3",
        density === "normal" && "p-4",
        density === "comfortable" && "p-5",
        className,
      )}
    >
      {(title || eyebrow || action) && (
        <div className="mb-4 flex flex-wrap items-start justify-between gap-3 border-b border-line/70 pb-3">
          <div className="min-w-0">
            {eyebrow ? <p className="eyebrow">{eyebrow}</p> : null}
            {title ? <h2 className="mt-1 text-sm font-semibold tracking-tighter text-foreground">{title}</h2> : null}
          </div>
          {action ? <div className="shrink-0">{action}</div> : null}
        </div>
      )}
      {children}
    </section>
  );
}

// Metric value stays neutral — color is reserved for status, not content. A status dot carries
// good/warn/bad so the number reads as data while the meaning sits beside it.
export function Metric({
  label,
  value,
  detail,
  tone = "neutral",
  compact = false,
}: {
  label: string;
  value: string;
  detail?: string;
  tone?: "neutral" | "good" | "warn" | "bad";
  compact?: boolean;
}) {
  return (
    <div className={clsx("overflow-hidden rounded-[var(--radius-control)] border border-line bg-background/50", compact ? "p-3" : "p-3.5")}>
      <p className="truncate text-xs text-muted">{label}</p>
      <div className="mt-1.5 flex items-center gap-1.5">
        {tone !== "neutral" ? (
          <span
            aria-hidden
            className={clsx(
              "h-1.5 w-1.5 shrink-0 rounded-full",
              tone === "good" && "bg-positive",
              tone === "warn" && "bg-caution",
              tone === "bad" && "bg-negative",
            )}
          />
        ) : null}
        <p className={clsx("truncate font-mono font-medium tabular text-foreground", compact ? "text-base" : "text-lg")}>{value}</p>
      </div>
      {detail ? <p className="mt-1 truncate text-xs leading-5 text-subtle">{detail}</p> : null}
    </div>
  );
}

// Teaching empty state: heading + the benefit + an optional primary action. Never a bare
// "No data" — every empty surface tells the operator what they'll see and how to get there.
export function EmptyState({
  title,
  body,
  action,
  icon,
}: {
  title: string;
  body: string;
  action?: ReactNode;
  icon?: ReactNode;
}) {
  return (
    <div className="overflow-hidden rounded-[var(--radius-surface)] border border-line bg-background/35 p-6">
      {icon ? <div className="mb-3 flex h-9 w-9 items-center justify-center rounded-[var(--radius-control)] border border-line bg-panel text-muted">{icon}</div> : null}
      <p className="text-sm font-semibold text-foreground">{title}</p>
      <p className="mt-1.5 max-w-[62ch] text-sm leading-6 text-muted">{body}</p>
      {action ? <div className="mt-4">{action}</div> : null}
    </div>
  );
}

export function CommandPanel({
  title,
  body,
  href,
}: {
  title: string;
  body: string;
  href: string;
}) {
  return (
    <a
      href={href}
      className="group block overflow-hidden rounded-[var(--radius-surface)] border border-line bg-panel p-5 transition-colors duration-150 hover:border-accent/40 hover:bg-panel-strong"
    >
      <div className="flex items-start justify-between gap-4">
        <div className="min-w-0">
          <h3 className="text-sm font-semibold tracking-tight text-foreground">{title}</h3>
          <p className="mt-1.5 text-sm leading-6 text-muted">{body}</p>
        </div>
        <ArrowRight className="mt-1 shrink-0 text-accent transition-transform duration-150 group-hover:translate-x-0.5" size={ICON.md} weight="bold" />
      </div>
    </a>
  );
}
