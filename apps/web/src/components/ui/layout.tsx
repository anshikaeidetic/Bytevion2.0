"use client";

import type { ReactNode } from "react";
import clsx from "clsx";
import { CaretRight, CheckCircle, ICON } from "@/components/ui/icon";
import { StatusPill, type StatusValue } from "./status";

export function CommandBar({
  label,
  children,
  className,
}: {
  label: string;
  children: ReactNode;
  className?: string;
}) {
  return (
    <div className={clsx("mb-4 overflow-hidden rounded-[var(--radius-surface)] border border-line bg-panel p-2.5 shadow-[var(--shadow-1)]", className)}>
      <div className="flex flex-wrap items-center gap-2">
        <span className="mr-1 shrink-0 border-r border-line pr-3 eyebrow">{label}</span>
        {children}
      </div>
    </div>
  );
}

export function EvidenceRail({
  title = "Request evidence",
  status,
  children,
}: {
  title?: string;
  status?: StatusValue;
  children: ReactNode;
}) {
  return (
    <aside className="overflow-hidden rounded-[var(--radius-surface)] border border-line bg-panel shadow-[var(--shadow-1)] p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-line/70 pb-2">
        <p className="eyebrow">{title}</p>
        {status !== undefined ? <StatusPill status={status} /> : null}
      </div>
      {children}
    </aside>
  );
}

export function WorkbenchShell({
  sidebar,
  main,
  rail,
  command,
  className,
}: {
  sidebar?: ReactNode;
  main: ReactNode;
  rail?: ReactNode;
  command?: ReactNode;
  className?: string;
}) {
  const layoutClass =
    sidebar && rail
      ? "xl:grid-cols-[250px_minmax(0,1fr)_300px] 2xl:grid-cols-[260px_minmax(0,1fr)_320px]"
      : sidebar
        ? "xl:grid-cols-[260px_minmax(0,1fr)] 2xl:grid-cols-[280px_minmax(0,1fr)]"
        : rail
          ? "xl:grid-cols-[minmax(0,1fr)_320px]"
          : "grid-cols-1";

  return (
    <div className={clsx("grid gap-4", className)}>
      {command}
      <div className={clsx("grid gap-4", layoutClass)}>
        {sidebar ? <div className="min-w-0 xl:sticky xl:top-24 xl:self-start">{sidebar}</div> : null}
        <div className="min-w-0">{main}</div>
        {rail ? <div className="min-w-0 xl:sticky xl:top-24 xl:self-start">{rail}</div> : null}
      </div>
    </div>
  );
}

type StepState = "done" | "active" | "pending";

export function ReadinessStepper({
  steps,
}: {
  // `state` carries three honest milestones (done/active/pending); `complete` is kept as the
  // shorthand existing callers pass and maps to done/pending.
  steps: { label: string; detail: string; complete?: boolean; state?: StepState; href?: string }[];
}) {
  return (
    <div className="grid gap-0 border-y border-line">
      {steps.map((step, index) => {
        const state: StepState = step.state ?? (step.complete ? "done" : "pending");
        const content = (
          <>
            <span
              className={clsx(
                "mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full border text-xs tabular",
                state === "done" && "border-positive bg-positive/10 text-positive",
                state === "active" && "border-accent bg-accent-soft text-accent",
                state === "pending" && "border-line bg-background text-muted",
              )}
            >
              {state === "done" ? <CheckCircle size={ICON.sm} weight="fill" /> : index + 1}
            </span>
            <span className="min-w-0">
              <span className="block text-sm font-medium text-foreground">{step.label}</span>
              <span className="mt-0.5 block text-xs leading-5 text-muted">{step.detail}</span>
            </span>
            {step.href ? <CaretRight size={ICON.md} className="mt-0.5 shrink-0 self-center text-muted transition-transform duration-150 group-hover:translate-x-0.5 group-hover:text-accent" /> : null}
          </>
        );
        // Hover/cursor/chevron only when the step links somewhere; a non-link step is static
        // (no false affordance), while a real link is discoverable by cursor + caret + accent.
        const base = "grid items-start gap-3 border-b border-line/70 px-1 py-3 text-left last:border-b-0";
        return step.href ? (
          <a
            key={step.label}
            href={step.href}
            className={clsx(base, "group grid-cols-[auto_1fr_auto] cursor-pointer transition-colors duration-150 hover:bg-panel-strong")}
          >
            {content}
          </a>
        ) : (
          <div key={step.label} className={clsx(base, "grid-cols-[auto_1fr]")}>
            {content}
          </div>
        );
      })}
    </div>
  );
}
