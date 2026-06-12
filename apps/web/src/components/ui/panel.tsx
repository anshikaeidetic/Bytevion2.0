"use client";

import type { ReactNode } from "react";
import clsx from "clsx";
import { ArrowRight } from "@phosphor-icons/react";

export function Panel({
  id,
  title,
  eyebrow,
  action,
  className,
  density = "normal",
  children,
}: {
  id?: string;
  title?: string;
  eyebrow?: string;
  action?: ReactNode;
  className?: string;
  density?: "normal" | "compact" | "comfortable";
  children: ReactNode;
}) {
  return (
    <section
      id={id}
      className={clsx(
        "surface-in overflow-hidden rounded-lg border border-line bg-panel/94 shadow-[0_24px_70px_-58px_hsl(var(--shadow-hue))] backdrop-blur-xl",
        density === "compact" && "p-4",
        density === "normal" && "p-5",
        density === "comfortable" && "p-6",
        className,
      )}
    >
      {(title || eyebrow || action) && (
        <div className="mb-4 flex flex-wrap items-start justify-between gap-3 border-b border-line/70 pb-3">
          <div className="min-w-0">
            {eyebrow ? <p className="eyebrow">{eyebrow}</p> : null}
            {title ? <h2 className="mt-1 text-sm font-semibold tracking-tight text-foreground">{title}</h2> : null}
          </div>
          {action ? <div className="shrink-0">{action}</div> : null}
        </div>
      )}
      {children}
    </section>
  );
}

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
    <div className={clsx("overflow-hidden rounded-md border border-line/80 bg-background/50", compact ? "p-3" : "p-3.5")}>
      <p className="truncate text-xs text-muted">{label}</p>
      <p
        className={clsx(
          "mt-1.5 truncate font-mono font-semibold tabular",
          compact ? "text-base" : "text-lg",
          tone === "good" && "text-positive",
          tone === "warn" && "text-caution",
          tone === "bad" && "text-negative",
          tone === "neutral" && "text-foreground",
        )}
      >
        {value}
      </p>
      {detail ? <p className="mt-1 truncate text-xs leading-5 text-subtle">{detail}</p> : null}
    </div>
  );
}

export function EmptyState({
  title,
  body,
  action,
}: {
  title: string;
  body: string;
  action?: ReactNode;
}) {
  return (
    <div className="overflow-hidden rounded-lg border border-dashed border-line bg-background/35 p-6">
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
      className="group block overflow-hidden rounded-lg border border-line bg-panel/90 p-5 transition duration-300 hover:-translate-y-0.5 hover:border-accent/60 hover:bg-panel-strong"
    >
      <div className="flex items-start justify-between gap-4">
        <div className="min-w-0">
          <h3 className="text-sm font-semibold tracking-tight text-foreground">{title}</h3>
          <p className="mt-1.5 text-sm leading-6 text-muted">{body}</p>
        </div>
        <ArrowRight className="mt-1 shrink-0 text-accent opacity-70 transition duration-200 group-hover:translate-x-1" size={18} weight="bold" />
      </div>
    </a>
  );
}
