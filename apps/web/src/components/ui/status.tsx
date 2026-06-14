"use client";

import clsx from "clsx";
import { CheckCircle, ICON, WarningCircle } from "@/components/ui/icon";

export type StatusValue = string | number | boolean | null | undefined | { status?: unknown; state?: unknown; ready?: unknown };

function statusText(status: StatusValue): string {
  if (typeof status === "boolean") return status ? "active" : "inactive";
  if (typeof status === "string" || typeof status === "number") {
    return String(status).replace(/[_-]+/g, " ").trim();
  }
  if (status && typeof status === "object") {
    if (typeof status.status === "string" || typeof status.status === "number") return String(status.status).replace(/[_-]+/g, " ");
    if (typeof status.state === "string" || typeof status.state === "number") return String(status.state).replace(/[_-]+/g, " ");
    if (typeof status.ready === "boolean") return status.ready ? "ready" : "not ready";
  }
  return "checking";
}

// Sentence-case the first letter only — acronyms (MCP, OK, p95) and multi-word domain phrases
// survive instead of being title-cased by a blanket CSS `capitalize`.
function sentenceCase(text: string): string {
  return text.length ? text[0].toUpperCase() + text.slice(1) : text;
}

// In-flight states (checking/pending/approving/syncing) read as calm NEUTRAL — a loading probe
// must not paint an alarming amber wall. Amber is reserved for real attention-needed states.
const NEUTRAL_STATES = ["checking", "pending", "approving", "syncing", "loading", "unknown", "idle"];
const WARN_STATES = ["unconfigured", "needs setup", "needs model", "did not report", "provider not reported", "degraded", "slow", "warning"];

export function StatusPill({ status }: { status: StatusValue }) {
  const text = statusText(status);
  const normalized = text.toLowerCase();
  const tone =
    normalized.includes("ready") || normalized.includes("active") || normalized.includes("success") || normalized === "ok"
      ? "good"
      : normalized.includes("error") || normalized.includes("failed") || normalized.includes("invalid")
        ? "bad"
        : NEUTRAL_STATES.some((s) => normalized.includes(s))
          ? "neutral"
          : WARN_STATES.some((s) => normalized.includes(s))
            ? "warn"
            : "neutral";
  return (
    <span
      className={clsx(
        "inline-flex max-w-full items-center gap-1.5 overflow-hidden rounded-[var(--radius-chip)] border px-2 py-1 text-left text-xs font-medium leading-4 whitespace-nowrap",
        tone === "good" && "border-positive/40 bg-positive/10 text-positive",
        tone === "bad" && "border-negative/40 bg-negative/10 text-negative",
        tone === "warn" && "border-caution/40 bg-caution/10 text-caution",
        tone === "neutral" && "border-line bg-panel-strong text-muted",
      )}
    >
      <span className={clsx("h-1.5 w-1.5 shrink-0 rounded-full", tone === "good" ? "bg-positive" : tone === "bad" ? "bg-negative" : tone === "warn" ? "bg-caution" : "bg-subtle")} />
      <span className="truncate">{sentenceCase(text)}</span>
    </span>
  );
}

export function InlineError({ message }: { message: string | null }) {
  if (!message) return null;
  return (
    <div role="alert" className="flex items-start gap-2 rounded-[var(--radius-control)] border border-negative/35 bg-negative/10 px-3 py-2 text-sm leading-6 text-negative">
      <WarningCircle className="mt-1 shrink-0" size={ICON.md} weight="bold" />
      <span>{message}</span>
    </div>
  );
}

export function SuccessNote({ message }: { message: string | null }) {
  if (!message) return null;
  return (
    <div role="status" className="flex items-start gap-2 rounded-[var(--radius-control)] border border-positive/35 bg-positive/10 px-3 py-2 text-sm leading-6 text-positive">
      <CheckCircle className="mt-1 shrink-0" size={ICON.md} weight="bold" />
      <span>{message}</span>
    </div>
  );
}
