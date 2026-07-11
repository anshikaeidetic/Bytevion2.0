"use client";

import { type ChangeEventHandler, ReactNode, useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import { ArrowLeft, ArrowRight, Cpu, FileText, Image as ImageIcon, Info, Lightning, MagnifyingGlass, Paperclip, Waveform } from "@/components/ui/icon";
import type { AttachmentRecord, JsonRecord, ProviderModel, RequestSummary } from "@/lib/types";
import { StatusPill, TraceTable, type TraceColumn } from "@/components/ui/primitives";
import { EMPTY, dateTime } from "@/lib/format";
import { displayState, isRecord, readNumber, readString } from "../runtime-records";
export * from "./compare-helpers";
export * from "./revenue-panels";

export type Settled<T> = PromiseSettledResult<T>;

export function valueOf<T>(result: Settled<T>, fallback: T): T {
  return result.status === "fulfilled" ? result.value : fallback;
}

// Mount-time data load with a liveness probe: state writes after unmount are skipped.
// The ref pins the mount-time loader so the effect can keep an empty dep list.
export function useLoadEffect(load: (alive: () => boolean) => Promise<void>): void {
  const loadRef = useRef(load);
  useEffect(() => {
    let cancelled = false;
    void loadRef.current(() => !cancelled);
    return () => {
      cancelled = true;
    };
  }, []);
}

// Live data: load on mount, refetch on an interval, and re-pull whenever the tab regains
// focus/visibility so a view left open never shows a stale snapshot. Tracks lastUpdated
// (epoch ms) and a loading flag, and exposes a manual refresh. The loader owns the state
// writes; the alive() probe drops writes after unmount. Interval ticks pause while hidden.
export function usePolledLoad(
  load: (alive: () => boolean) => Promise<void>,
  intervalMs = 20000,
): { lastUpdated: number | null; loading: boolean; refresh: () => void } {
  // Mount-time pin: the loader only closes over stable state setters + the API client, so the
  // first closure stays correct for every refresh (no ref write during render).
  const loadRef = useRef(load);
  const [lastUpdated, setLastUpdated] = useState<number | null>(null);
  const [loading, setLoading] = useState(true);

  const run = useCallback(async (alive: () => boolean) => {
    if (alive()) setLoading(true);
    try {
      await loadRef.current(alive);
      if (alive()) setLastUpdated(Date.now());
    } finally {
      if (alive()) setLoading(false);
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    const alive = () => !cancelled;
    const tick = () => {
      if (typeof document === "undefined" || document.visibilityState === "visible") void run(alive);
    };
    // Defer the first load out of the synchronous effect body so the loading flag is never set
    // during the effect (cascading-render lint); the interval + focus listeners drive refresh.
    queueMicrotask(tick);
    const interval = window.setInterval(tick, intervalMs);
    document.addEventListener("visibilitychange", tick);
    window.addEventListener("focus", tick);
    return () => {
      cancelled = true;
      window.clearInterval(interval);
      document.removeEventListener("visibilitychange", tick);
      window.removeEventListener("focus", tick);
    };
  }, [run, intervalMs]);

  const refresh = useCallback(() => void run(() => true), [run]);
  return { lastUpdated, loading, refresh };
}

export function pageTitle(title: string, body: string, action?: ReactNode) {
  return (
    <div className="mb-5 grid gap-3 border-b border-line pb-5 lg:grid-cols-[minmax(0,1fr)_auto] lg:items-end">
      <div className="min-w-0">
        <h1 className="max-w-3xl text-xl font-semibold leading-tight tracking-tight text-foreground sm:text-2xl sm:text-balance">
          {title}
        </h1>
        <p className="mt-2 max-w-[64ch] text-pretty text-sm leading-6 text-muted">{body}</p>
      </div>
      {action ? <div className="lg:justify-self-end">{action}</div> : null}
    </div>
  );
}

export function SectionGrid({ children, className }: { children: ReactNode; className?: string }) {
  return <div className={`grid grid-cols-1 gap-4 xl:grid-cols-12 ${className ?? ""}`}>{children}</div>;
}

export function attachmentIcon(kind: string | undefined) {
  const k = (kind || "").toLowerCase();
  if (k === "image") return <ImageIcon size={12} weight="duotone" />;
  if (k === "audio" || k === "video") return <Waveform size={12} weight="duotone" />;
  if (k === "document" || k === "text" || k === "pdf") return <FileText size={12} weight="duotone" />;
  return <Paperclip size={12} weight="duotone" />;
}

export function TraceNav({ rows, selected, onJump }: { rows: RequestSummary[]; selected: JsonRecord; onJump: (id: string) => void }) {
  const selectedId = readString(selected, "id");
  const index = rows.findIndex((row) => row.id === selectedId);
  const total = rows.length;
  const position = index >= 0 ? index + 1 : 0;
  const prevId = index > 0 ? rows[index - 1].id : null;
  const nextId = index >= 0 && index < total - 1 ? rows[index + 1].id : null;
  const requestId = selectedId || readString(selected, "request_id") || EMPTY;
  const createdAt = readString(selected, "created_at");
  const stamp = createdAt ? dateTime(createdAt) : "";
  const method = displayState(readString(selected, "method_family") || "");
  return (
    <div className="mb-4 grid gap-2 border-b border-line/70 pb-3">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <button
          type="button"
          disabled={!prevId}
          onClick={() => prevId && onJump(prevId)}
          className="focus-ring inline-flex items-center gap-1 rounded-md border border-line bg-panel px-2.5 py-1.5 text-xs font-medium text-foreground transition-colors duration-150 hover:bg-panel/70 disabled:cursor-not-allowed disabled:opacity-50"
        >
          <ArrowLeft size={14} />
          Previous
        </button>
        <span className="text-sm text-muted">
          {position > 0 ? <>Request <span className="font-medium text-foreground">{position}</span> of {total}</> : "No row context"}
        </span>
        <button
          type="button"
          disabled={!nextId}
          onClick={() => nextId && onJump(nextId)}
          className="focus-ring inline-flex items-center gap-1 rounded-md border border-line bg-panel px-2.5 py-1.5 text-xs font-medium text-foreground transition-colors duration-150 hover:bg-panel/70 disabled:cursor-not-allowed disabled:opacity-50"
        >
          Next
          <ArrowRight size={14} />
        </button>
      </div>
      <div className="flex flex-wrap items-center gap-x-2 text-sm text-muted">
        <span className="font-mono text-xs text-foreground">{requestId}</span>
        {stamp ? <><span aria-hidden>|</span><span>{stamp}</span></> : null}
        {method ? <><span aria-hidden>|</span><span>{method}</span></> : null}
      </div>
    </div>
  );
}
export function AttachmentChips({ items }: { items: AttachmentRecord[] }) {
  if (!items.length) return null;
  return (
    <div className="mb-2 flex flex-wrap gap-1.5">
      {items.map((item) => (
        <span
          key={item.id}
          title={item.filename}
          className="inline-flex max-w-[220px] items-center gap-1 rounded-md border border-line/70 bg-background/60 px-1.5 py-0.5 text-[10px] text-muted"
        >
          {attachmentIcon(item.file_kind)}
          <span className="truncate">{item.filename}</span>
        </span>
      ))}
    </div>
  );
}

export type PortalStatus = string | number | boolean | null | undefined | { status?: unknown; state?: unknown; ready?: unknown };

export function StatusRows({ rows }: { rows: { label: string; status: PortalStatus; detail?: string }[] }) {
  return (
    <div className="grid gap-px overflow-hidden rounded-lg border border-line bg-line">
      {rows.map((row) => (
        <div key={row.label} className="grid gap-2 bg-background/52 px-3.5 py-2.5 sm:grid-cols-[minmax(0,1fr)_auto] sm:items-center">
          <div className="min-w-0">
            <p className="text-sm font-medium text-foreground">{row.label}</p>
            {row.detail ? <p className="mt-0.5 text-xs leading-5 text-muted">{row.detail}</p> : null}
          </div>
          <div className="min-w-0 sm:justify-self-end">
            <StatusPill status={row.status} />
          </div>
        </div>
      ))}
    </div>
  );
}

export function getModelChoice(models: ProviderModel[]): string {
  return models.find((model) => model.enabled)?.byte_alias || models.find((model) => model.enabled)?.model_id || "byte-default";
}

export function modelRouteValue(model: ProviderModel): string {
  return model.byte_alias || model.model_id;
}

export function nativeModelName(model: ProviderModel): string {
  const modelId = model.model_id.trim();
  const label = model.display_label.trim();
  const normalized = label.toLowerCase();
  if (!label || (!modelId.startsWith("byte-") && (normalized.startsWith("byte ") || normalized.startsWith("byte-")))) {
    return modelId || label || "model";
  }
  return label;
}

export function InfoHint({ label, ariaLabel = "Show details" }: { label: string; ariaLabel?: string }) {
  const [open, setOpen] = useState(false);
  const tooltipId = useId();

  return (
    <span
      className="relative inline-flex"
      onKeyDown={(event) => {
        if (event.key === "Escape") {
          setOpen(false);
        }
      }}
    >
      <button
        type="button"
        className="inline-flex h-6 w-6 items-center justify-center rounded-sm border border-line bg-background/70 text-muted transition hover:border-accent/60 hover:text-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/35"
        aria-label={ariaLabel}
        aria-expanded={open}
        aria-describedby={open ? tooltipId : undefined}
        title={label}
        onClick={() => setOpen((value) => !value)}
      >
        <Info size={14} weight="bold" />
      </button>
      {open ? (
        <span
          id={tooltipId}
          role="tooltip"
          className="absolute right-0 top-8 z-30 w-[min(18rem,calc(100vw-2rem))] border border-line bg-panel-strong p-3 text-left text-xs leading-5 text-muted shadow-[0_18px_60px_rgba(0,0,0,0.22)]"
        >
          {label}
        </span>
      ) : null}
    </span>
  );
}

export function GatewayModeField({
  value,
  onChange,
  children,
}: {
  value: string;
  onChange: ChangeEventHandler<HTMLSelectElement>;
  children: ReactNode;
}) {
  const selectId = useId();

  return (
    <div className="grid min-w-0 gap-2 text-sm">
      <div className="flex min-w-0 items-center justify-between gap-2">
        <label htmlFor={selectId} className="truncate text-xs font-medium text-muted">
          Gateway mode
        </label>
        <InfoHint
          ariaLabel="Gateway mode details"
          label="byte_auto is recommended. Use byte_compatible for standard chat endpoints, byte_reasoning for reasoning-style APIs, byte_messages for message-style APIs, byte_generative for generative endpoints, and byte_private for a private gateway."
        />
      </div>
      <select
        id={selectId}
        aria-label="Gateway mode"
        value={value}
        onChange={onChange}
        className="focus-ring h-10 w-full min-w-0 rounded-md border border-line bg-background/72 px-3 text-sm text-foreground transition duration-200 focus:border-accent/70"
      >
        {children}
      </select>
      <span className="min-w-0 break-words text-xs leading-5 text-muted">Default: byte_auto. Change only when the provider contract requires a specific adapter path.</span>
    </div>
  );
}

export function PagedTable<T>({
  rows,
  columns,
  empty,
  searchText,
  placeholder,
  pageSize = 8,
}: {
  rows: T[];
  columns: TraceColumn<T>[];
  empty: string;
  searchText: (row: T) => string;
  placeholder: string;
  pageSize?: number;
}) {
  const [query, setQuery] = useState("");
  const [page, setPage] = useState(0);
  const trimmed = query.trim().toLowerCase();
  const filtered = useMemo(
    () => (trimmed ? rows.filter((row) => searchText(row).toLowerCase().includes(trimmed)) : rows),
    [rows, trimmed, searchText],
  );
  const pageCount = Math.max(1, Math.ceil(filtered.length / pageSize));
  const current = Math.min(page, pageCount - 1);
  const visible = filtered.slice(current * pageSize, current * pageSize + pageSize);
  return (
    <div className="grid min-w-0 gap-3">
      <div className="relative min-w-0">
        <MagnifyingGlass size={15} className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-subtle" />
        <input
          value={query}
          onChange={(event) => {
            setQuery(event.target.value);
            setPage(0);
          }}
          placeholder={placeholder}
          className="focus-ring h-9 w-full min-w-0 rounded-md border border-line bg-background/72 pl-9 pr-3 text-sm text-foreground placeholder:text-subtle transition duration-200 focus:border-accent/70"
        />
      </div>
      <TraceTable rows={visible} columns={columns} empty={trimmed ? "No models match this search." : empty} />
      {filtered.length > pageSize ? (
        <div className="flex min-w-0 flex-wrap items-center justify-between gap-3">
          <span className="text-xs text-muted">
            {current * pageSize + 1} to {Math.min(filtered.length, (current + 1) * pageSize)} of {filtered.length}
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setPage(current - 1)}
              disabled={current === 0}
              className="focus-ring rounded-md border border-line px-2.5 py-1 text-xs font-medium text-muted transition duration-200 hover:text-foreground disabled:cursor-not-allowed disabled:opacity-40"
            >
              Previous
            </button>
            <button
              type="button"
              onClick={() => setPage(current + 1)}
              disabled={current >= pageCount - 1}
              className="focus-ring rounded-md border border-line px-2.5 py-1 text-xs font-medium text-muted transition duration-200 hover:text-foreground disabled:cursor-not-allowed disabled:opacity-40"
            >
              Next
            </button>
          </div>
        </div>
      ) : null}
    </div>
  );
}

export function AnswerSource({ metrics }: { metrics: unknown }) {
  if (!isRecord(metrics) || Object.keys(metrics).length === 0) return null;
  const cached = readString(metrics, "cache_layer") === "hit" || readNumber(metrics, "provider_call_skipped") > 0;
  const model =
    readString(metrics, "selected_alias") ||
    readString(metrics, "byte_model_alias") ||
    readString(metrics, "model") ||
    "the model";
  return (
    <p className="mt-3 flex items-center gap-1.5 border-t border-line/60 pt-2 text-xs text-subtle">
      {cached ? <Lightning size={12} weight="fill" /> : <Cpu size={12} />}
      <span>{cached ? "Served from Byte internal cache" : `Generated by ${model}`}</span>
    </p>
  );
}
