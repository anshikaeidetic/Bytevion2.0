"use client";

import { type ChangeEventHandler, ReactNode, useEffect, useId, useMemo, useState } from "react";
import clsx from "clsx";
import { Coins, Cpu, FileText, Image as ImageIcon, Info, Lightning, MagnifyingGlass, Paperclip, Receipt, Waveform } from "@phosphor-icons/react";
import { ByteAPI } from "@/lib/api";
import type { AttachmentRecord, DashboardSummary, JsonRecord, MediaDominanceSummary, MediaProbeSummaryRow, OptimizationsResponse, ProviderModel, RequestSummary, RevenueBlock } from "@/lib/types";
import { EmptyState, InlineError, Metric, Panel, SignalRow, StatusPill, TraceTable, type TraceColumn } from "@/components/ui/primitives";
import { asText, compactNumber, currency, dateTime, friendlyByteCode, pricePerMtok, stringify, usd } from "@/lib/format";
import { displayState, isRecord, readNumber, readRecord, readString } from "../runtime-records";

export type Settled<T> = PromiseSettledResult<T>;

export function valueOf<T>(result: Settled<T>, fallback: T): T {
  return result.status === "fulfilled" ? result.value : fallback;
}

export type CompareMetricState = {
  direct?: JsonRecord;
  byte?: JsonRecord;
  latest?: JsonRecord;
};

export type OptimizationLayerState = OptimizationsResponse["layers"][number];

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

export function SectionGrid({ children }: { children: ReactNode }) {
  return <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">{children}</div>;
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
  const requestId = selectedId || readString(selected, "request_id") || "â€”";
  const createdAt = readString(selected, "created_at");
  const stamp = createdAt ? dateTime(createdAt) : "";
  const method = displayState(readString(selected, "method_family") || readString(selected, "triad_mode") || "");
  return (
    <div className="mb-4 grid gap-2 border-b border-line/70 pb-3">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <button
          type="button"
          disabled={!prevId}
          onClick={() => prevId && onJump(prevId)}
          className="focus-ring inline-flex items-center gap-1 rounded-md border border-line bg-panel px-2.5 py-1.5 text-xs font-medium text-foreground transition duration-200 hover:bg-panel/70 disabled:cursor-not-allowed disabled:opacity-50"
        >
          â† Previous
        </button>
        <span className="text-sm text-muted">
          {position > 0 ? <>Request <span className="font-medium text-foreground">{position}</span> of {total}</> : "No row context"}
        </span>
        <button
          type="button"
          disabled={!nextId}
          onClick={() => nextId && onJump(nextId)}
          className="focus-ring inline-flex items-center gap-1 rounded-md border border-line bg-panel px-2.5 py-1.5 text-xs font-medium text-foreground transition duration-200 hover:bg-panel/70 disabled:cursor-not-allowed disabled:opacity-50"
        >
          Next â†’
        </button>
      </div>
      <div className="flex flex-wrap items-center gap-x-2 text-sm text-muted">
        <span className="font-mono text-xs text-accent">{requestId}</span>
        {stamp ? <><span aria-hidden>Â·</span><span>{stamp}</span></> : null}
        {method ? <><span aria-hidden>Â·</span><span>{method}</span></> : null}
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

export function layerStatusLabel(status: string): string {
  const normalized = status.toLowerCase();
  if (normalized === "active") return "Active";
  if (normalized === "ready") return "Ready";
  if (normalized === "measured") return "Measured";
  if (normalized === "no-opportunity") return "No opportunity";
  if (normalized === "measuring") return "Waiting for eligible request";
  if (normalized === "needs_calibration" || normalized === "needs-calibration") return "Needs calibration";
  if (normalized === "needs_setup") return "Needs setup";
  if (normalized === "unavailable") return "Needs setup";
  if (normalized === "provider_not_reported") return "Provider did not report";
  if (normalized === "inactive" || normalized === "disabled") return "Disabled";
  if (normalized === "prepared") return "Prepared";
  if (normalized === "preserved") return "Preserved";
  return status;
}

export function layerDetail(layer: OptimizationLayerState): string {
  return layer.reason || layer.activation_condition || layer.plain_label || "Waiting for an eligible Byte request.";
}

export function layerEvidence(layer: OptimizationLayerState): string | null {
  const evidence = layer.last_evidence;
  if (!isRecord(evidence)) return null;
  const requestId = evidence.request_id;
  const createdAt = readString(evidence, "created_at");
  if (typeof requestId !== "number" && typeof requestId !== "string") return null;
  return createdAt ? `Last evidence request ${requestId} at ${dateTime(createdAt)}` : `Last evidence request ${requestId}`;
}

export function layerNeedsSetup(layer: OptimizationLayerState): boolean {
  const setup = layer.setup;
  const normalized = layer.status.toLowerCase();
  return normalized === "needs_setup" || normalized === "unavailable" || (isRecord(setup) && setup.required === true);
}

export function layerToggleBlocked(layer: OptimizationLayerState): boolean {
  const setup = layer.setup;
  return !layer.enabled && isRecord(setup) && setup.required === true;
}

export function layerSetupFields(layer: OptimizationLayerState): string[] {
  const setup = layer.setup;
  if (!isRecord(setup) || !Array.isArray(setup.fields)) return [];
  return setup.fields.filter((field): field is string => typeof field === "string" && field.length > 0);
}

export function layerSetupAction(layer: OptimizationLayerState): { label: string; href: string } {
  const fields = layerSetupFields(layer);
  if (fields.some((field) => ["api_key", "gateway_mode", "provider_base_url", "model_ref", "adapter_profile", "fallback_alias"].includes(field))) {
    return { label: "Setup access", href: "/setup" };
  }
  if (fields.includes("sandbox_url") || layer.key.includes("sandbox")) {
    return { label: "Setup execution", href: "/operations" };
  }
  if (layer.key.includes("batch") || layer.key.includes("slo")) {
    return { label: "Open operations", href: "/operations" };
  }
  if (layer.key.includes("routing") || layer.key.includes("cascade")) {
    return { label: "Manage models", href: "/models" };
  }
  return { label: "Setup", href: "/setup" };
}

export function layerHelp(layer: OptimizationLayerState): string {
  const fields = layerSetupFields(layer);
  const setupText = fields.length ? ` Needs: ${fields.map((field) => field.replaceAll("_", " ")).join(", ")}.` : "";
  return `${layer.help || layer.plain_label || layer.reason || "Runtime action."}${setupText}`;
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

export function parseDelta(data: unknown): { panel: string; delta: string; metrics?: JsonRecord; error?: string; started?: boolean; done?: boolean } {
  if (!isRecord(data)) return { panel: "byte", delta: String(data ?? "") };
  const panel = readString(data, "panel", readString(data, "side", readString(data, "role", "byte"))).toLowerCase();
  const metrics = isRecord(data.metrics) ? data.metrics : undefined;
  const error = readString(data, "error");
  const done = Boolean(data.done);
  const started = Boolean(data.started);
  const message = data.message;
  const raw =
    data.delta ??
    data.content ??
    data.text ??
    (typeof message === "string" ? message : undefined) ??
    (!done ? data.patch : undefined) ??
    (metrics || done || started || error ? "" : data);
  return {
    panel,
    delta: typeof raw === "string" ? raw : stringify(raw),
    metrics,
    error: error ? friendlyByteCode(error) : undefined,
    started,
    done,
  };
}

export function comparePanelKey(panel: string): keyof CompareMetricState {
  if (panel.includes("direct")) return "direct";
  if (panel.includes("byte")) return "byte";
  return "latest";
}

export function measuredNumber(record: JsonRecord, key: string): number | null {
  const value = record[key];
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

export function compareProofMetrics(state: CompareMetricState): JsonRecord | null {
  const summary = readRecord(state.byte, "compare_summary") ?? readRecord(state.direct, "compare_summary") ?? readRecord(state.latest, "compare_summary");
  if (summary) {
    const byte = state.byte ?? {};
    return {
      ...summary,
      method_family: readString(summary, "method_family") || readString(byte, "method_family"),
      opportunity_state: readString(summary, "opportunity_state") || readString(byte, "opportunity_state"),
      reasoning_budget_state: readString(summary, "reasoning_budget_state") || readString(byte, "reasoning_budget_state"),
    };
  }
  if (!state.direct && !state.byte && !state.latest) return null;

  const direct = state.direct ?? {};
  const byte = state.byte ?? state.latest ?? {};
  const directTokens = readNumber(direct, "tokens_in") + readNumber(direct, "tokens_out");
  const byteTokens = readNumber(byte, "tokens_in") + readNumber(byte, "tokens_out");
  // No third basis: when the direct lane reported no cost, the cost fields derived from it
  // render "not measured" instead of substituting the byte lane's raw_cost_usd as a baseline.
  const directCost = measuredNumber(direct, "cost_usd");
  const byteCost = readNumber(byte, "cost_usd", readNumber(byte, "byte_cost_usd"));
  const directLatency = readNumber(direct, "latency_ms", readNumber(byte, "latency_ms") + readNumber(byte, "latency_saved_ms"));
  const byteLatency = readNumber(byte, "latency_ms");
  const costMovement = measuredNumber(byte, "signed_cost_delta_usd") ?? (directCost === null ? null : byteCost - directCost);
  const latencySaved = readNumber(byte, "latency_saved_ms", directLatency - byteLatency);

  return {
    compare_pair_id: readString(byte, "compare_pair_id", readString(direct, "compare_pair_id")),
    compare_mode: readString(byte, "compare_mode", readString(direct, "compare_mode", "not measured")),
    direct_model_alias: readString(byte, "direct_model_alias", readString(direct, "direct_model_alias")),
    byte_model_alias: readString(byte, "byte_model_alias", readString(direct, "byte_model_alias")),
    direct_latency_ms: directLatency,
    byte_latency_ms: byteLatency,
    latency_saved_ms: latencySaved,
    latency_movement_ms: readNumber(byte, "signed_latency_delta_ms", byteLatency - directLatency),
    direct_cost_usd: directCost ?? "not measured",
    byte_cost_usd: byteCost,
    savings_usd: measuredNumber(byte, "savings_usd") ?? (directCost === null ? "not measured" : directCost - byteCost),
    cost_movement_usd: costMovement ?? "not measured",
    signed_cost_delta_usd: costMovement ?? "not measured",
    direct_tokens_total: directTokens,
    byte_tokens_total: byteTokens,
    budget_reduced_tokens: readNumber(byte, "budget_reduced_tokens", directTokens - byteTokens),
    compare_tokens_avoided: readNumber(byte, "compare_tokens_avoided", directTokens - byteTokens),
    verifier_state: readString(byte, "verifier_state", readString(byte, "quality_guard_state", "not measured")),
    dominance_status: readString(byte, "dominance_status", "not measured"),
    single_model_savings_usd: readNumber(byte, "single_model_savings_usd"),
    multi_model_savings_usd: readNumber(byte, "multi_model_savings_usd"),
    compression_savings_usd: readNumber(byte, "compression_savings_usd"),
    cache_savings_usd: readNumber(byte, "cache_savings_usd"),
    routing_savings_usd: readNumber(byte, "routing_savings_usd"),
    method_family: readString(byte, "method_family"),
    opportunity_state: readString(byte, "opportunity_state"),
  };
}

export function compareDiagnosticsValue(state: CompareMetricState, proof: JsonRecord | null): JsonRecord | null {
  if (!proof && !state.direct && !state.byte && !state.latest) return null;
  return {
    proof_metrics: proof ?? {},
    lane_metrics: {
      direct: state.direct ?? null,
      byte: state.byte ?? null,
    },
    byte_internal_deltas: state.byte
      ? {
          token_delta: readNumber(state.byte, "token_delta"),
          layer_deltas: readRecord(state.byte, "layer_deltas") ?? {},
          optimization_layers: readRecord(state.byte, "optimization_layers") ?? {},
        }
      : null,
  };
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

export const OPTIMIZATION_PRESETS = [
  {
    key: "maximum",
    title: "Maximum",
    body: "Every production-safe optimization on â€” full savings and quality on every request.",
    payload: {
      default_mode: "maximum",
      cache_mode: "hybrid",
      routing: true, multi_model_routing: true, provider_fallback: true, verified_reuse: true,
      context_distill: true,
      rag_budget_controller: true,
      tool_contract_gate: true,
      output_bound: true,
      repair_not_retry: true,
      savings_ledger: true,
      gateway_slo_scheduler: true,
      batch_offline: true,
      runtime_evidence: true,
      provider_payload_compiler: true,
      session_memory: true,
      verifier_receipts_v2: true,
      streaming_coalescing: true,
      tool_result_cache: true,
      adaptive_calibration: true,
      capability_route_planner: true,
      output_contract_compiler: true,
      reasoning_budget_gate: true,
      claim_level_cascade: true,
      prediction_prepared_tokens: true,
    },
  },
  {
    key: "balanced",
    title: "Balanced",
    body: "Policy routing, local splitter, guarded reuse.",
    payload: {
      default_mode: "balanced",
      cache_mode: "hybrid",
      routing: true, multi_model_routing: true, provider_fallback: true, verified_reuse: true,
      context_distill: true,
      rag_budget_controller: true,
      tool_contract_gate: true,
      output_bound: true,
      repair_not_retry: true,
      savings_ledger: true,
      gateway_slo_scheduler: true,
      batch_offline: true,
      runtime_evidence: true,
      provider_payload_compiler: true,
      session_memory: true,
      verifier_receipts_v2: true,
      streaming_coalescing: true,
      tool_result_cache: true,
      adaptive_calibration: true,
      capability_route_planner: true,
      output_contract_compiler: true,
      reasoning_budget_gate: false,
      claim_level_cascade: false,
      prediction_prepared_tokens: false,
    },
  },
  {
    key: "max_savings",
    title: "Max Savings",
    body: "Aggressive Byte methods with TTCA fallback.",
    payload: {
      default_mode: "max_savings",
      cache_mode: "hybrid",
      routing: true, multi_model_routing: true, provider_fallback: true, verified_reuse: true,
      context_distill: true,
      rag_budget_controller: true,
      tool_contract_gate: true,
      output_bound: true,
      repair_not_retry: true,
      savings_ledger: true,
      gateway_slo_scheduler: true,
      batch_offline: true,
      runtime_evidence: true,
      provider_payload_compiler: true,
      session_memory: true,
      verifier_receipts_v2: true,
      streaming_coalescing: true,
      tool_result_cache: true,
      adaptive_calibration: true,
      capability_route_planner: true,
      output_contract_compiler: true,
      reasoning_budget_gate: true,
      claim_level_cascade: true,
      prediction_prepared_tokens: true,
    },
  },
  {
    key: "lowest_latency",
    title: "Lowest Latency",
    body: "Fast route, cache, and output budgets first.",
    payload: {
      default_mode: "lowest_latency",
      cache_mode: "hybrid",
      routing: true, multi_model_routing: true, provider_fallback: true, verified_reuse: true,
      context_distill: false,
      rag_budget_controller: true,
      tool_contract_gate: true,
      output_bound: true,
      repair_not_retry: true,
      savings_ledger: true,
      gateway_slo_scheduler: true,
      batch_offline: true,
      runtime_evidence: true,
      provider_payload_compiler: true,
      session_memory: true,
      verifier_receipts_v2: true,
      streaming_coalescing: true,
      tool_result_cache: true,
      adaptive_calibration: true,
      capability_route_planner: true,
      output_contract_compiler: true,
      reasoning_budget_gate: false,
      claim_level_cascade: false,
      prediction_prepared_tokens: false,
    },
  },
  {
    key: "reliability_first",
    title: "Reliability First",
    body: "Accuracy guard first, shaping conservative.",
    payload: {
      default_mode: "reliability_first",
      cache_mode: "normal",
      routing: true, multi_model_routing: true, provider_fallback: true, verified_reuse: true,
      context_distill: false,
      rag_budget_controller: true,
      tool_contract_gate: true,
      output_bound: false,
      repair_not_retry: true,
      savings_ledger: true,
      gateway_slo_scheduler: true,
      batch_offline: true,
      runtime_evidence: true,
      provider_payload_compiler: true,
      session_memory: true,
      verifier_receipts_v2: true,
      streaming_coalescing: true,
      tool_result_cache: true,
      adaptive_calibration: true,
      capability_route_planner: true,
      output_contract_compiler: true,
      reasoning_budget_gate: false,
      claim_level_cascade: false,
      prediction_prepared_tokens: false,
    },
  },
] satisfies { key: string; title: string; body: string; payload: JsonRecord }[];


export function activePreset(settings: JsonRecord | undefined | null): string {
  return readString(settings, "default_mode", "balanced");
}

// Read a revenue figure with a 0 default, accepting either the contract spelling
// (bcu_fee_usd / platform_fee_usd) or the rollup spelling (bcu_usd / platform_usd) so the
// panel renders correctly whichever the server emits. Never throws on an older payload.
export function readRevenue(block: RevenueBlock | undefined, ...keys: string[]): number {
  if (!block) return 0;
  for (const key of keys) {
    const value = block[key];
    if (typeof value === "number" && Number.isFinite(value)) return value;
  }
  return 0;
}

export type ConfidenceSplit = { verified: number; sampled: number; estimated: number };

export function ConfidenceSplitBar({ split }: { split: ConfidenceSplit }) {
  const total = Math.max(0, split.verified) + Math.max(0, split.sampled) + Math.max(0, split.estimated);
  const segments = [
    { key: "verified", label: "Verified", count: Math.max(0, split.verified), tone: "bg-positive", text: "text-positive" },
    { key: "sampled", label: "Sampled", count: Math.max(0, split.sampled), tone: "bg-accent", text: "text-accent" },
    { key: "estimated", label: "Estimated", count: Math.max(0, split.estimated), tone: "bg-caution", text: "text-caution" },
  ] as const;
  return (
    <div className="rounded-md border border-line/80 bg-background/50 p-3.5">
      <div className="flex items-center justify-between gap-2">
        <p className="text-xs text-muted">Savings confidence</p>
        <p className="font-mono text-xs text-subtle tabular">{compactNumber(total)} proofs</p>
      </div>
      <div className="mt-2.5 flex h-2 w-full overflow-hidden rounded-full bg-line">
        {total > 0 ? (
          segments.map((segment) =>
            segment.count > 0 ? (
              <span
                key={segment.key}
                className={clsx("h-full", segment.tone)}
                style={{ width: `${(segment.count / total) * 100}%` }}
                aria-label={`${segment.label} ${segment.count}`}
              />
            ) : null,
          )
        ) : (
          <span className="h-full w-full bg-subtle/40" aria-label="No graded savings yet" />
        )}
      </div>
      <div className="mt-3 grid grid-cols-3 gap-2">
        {segments.map((segment) => (
          <div key={segment.key} className="min-w-0">
            <div className="flex items-center gap-1.5">
              <span className={clsx("h-1.5 w-1.5 shrink-0 rounded-full", segment.tone)} />
              <span className="truncate text-[11px] text-muted">{segment.label}</span>
            </div>
            <p className={clsx("mt-0.5 font-mono text-sm font-semibold tabular", segment.text)}>{compactNumber(segment.count)}</p>
          </div>
        ))}
      </div>
    </div>
  );
}

export function RevenuePanel({ summary }: { summary: DashboardSummary | null }) {
  const revenue = summary?.revenue;
  const grossBillings = readRevenue(revenue, "gross_billings_usd");
  const netRevenue = readRevenue(revenue, "net_revenue_usd");
  const bcuFee = readRevenue(revenue, "bcu_fee_usd", "bcu_usd");
  const passThrough = readRevenue(revenue, "pass_through_usd");
  const platformFee = readRevenue(revenue, "platform_fee_usd", "platform_usd");
  const premium = readRevenue(revenue, "premium_usd");
  const valueShare = readRevenue(revenue, "value_share_usd");
  const customerBill = readRevenue(revenue, "customer_bill_usd");
  const summaryRecord = summary as unknown as JsonRecord | undefined;
  const totalTokens = readNumber(summaryRecord, "total_tokens_in") + readNumber(summaryRecord, "total_tokens_out");
  const effectivePrice = readNumber(summaryRecord, "effective_price_per_mtok");
  const split: ConfidenceSplit = {
    verified: readNumber(summaryRecord, "verified_savings_requests"),
    sampled: readNumber(summaryRecord, "sampled_savings_requests"),
    estimated: readNumber(summaryRecord, "estimated_savings_requests"),
  };

  return (
    <Panel className="xl:col-span-8" title="Revenue and BCUs" eyebrow="Billing meter" action={<StatusPill status="accrued" />}>
      <div className="grid gap-4">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div className="overflow-hidden rounded-md border border-accent/35 bg-accent-soft/40 p-4">
            <div className="flex items-center gap-2">
              <Coins size={16} weight="duotone" className="text-accent" />
              <p className="truncate text-xs text-muted">Byte Compute Units billed</p>
            </div>
            <p className="mt-1.5 truncate font-mono text-2xl font-semibold tabular text-foreground">{usd(bcuFee)}</p>
            <p className="mt-1 truncate text-xs leading-5 text-subtle">Metered BCU fee this period. The headline meter.</p>
          </div>
          <div className="overflow-hidden rounded-md border border-line/80 bg-background/50 p-4">
            <div className="flex items-center gap-2">
              <Receipt size={16} weight="duotone" className="text-muted" />
              <p className="truncate text-xs text-muted">Customer bill</p>
            </div>
            <p className="mt-1.5 truncate font-mono text-2xl font-semibold tabular text-foreground">{usd(customerBill)}</p>
            <p className="mt-1 truncate text-xs leading-5 text-subtle">Pass-through + BCU + premium + value share.</p>
          </div>
        </div>

        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
          <Metric label="Gross billings" value={usd(grossBillings)} detail="All revenue components" />
          <Metric label="Net revenue" value={usd(netRevenue)} detail="Gross minus pass-through" tone="good" />
          <Metric label="$/MTok" value={pricePerMtok(effectivePrice, totalTokens)} detail="Effective customer price" />
          <Metric label="Pass-through" value={usd(passThrough)} detail="Provider cost relayed" />
          <Metric label="Platform fee" value={usd(platformFee)} detail="Recurring subscription" />
          <Metric label="Premium + value share" value={usd(premium + valueShare)} detail="Spread + savings rider" />
        </div>

        <ConfidenceSplitBar split={split} />
      </div>
    </Panel>
  );
}



export function _formatSignedUsd(value: number | null | undefined): string {
  if (value === null || value === undefined) return "â€”";
  const formatted = currency(Math.abs(value));
  if (value > 0) return `+${formatted}`;
  if (value < 0) return `-${formatted}`;
  return formatted;
}

export function _winRatePill(rate: number | null): string {
  if (rate === null) return "no data";
  return `${(rate * 100).toFixed(0)}%`;
}

export function MediaDominancePanel() {
  const [summary, setSummary] = useState<MediaDominanceSummary | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    const load = async () => {
      try {
        const result = await ByteAPI.media.dominanceSummary();
        if (!cancelled) {
          setSummary(result as unknown as MediaDominanceSummary);
          setError(null);
        }
      } catch (err) {
        if (!cancelled) setError(asText(err));
      }
    };
    void load();
    return () => {
      cancelled = true;
    };
  }, []);

  const columns: TraceColumn<MediaProbeSummaryRow>[] = [
    { key: "modality", header: "Modality", render: (row) => <span className="text-foreground">{row.modality || "â€”"}</span> },
    { key: "qclass", header: "Question", render: (row) => <span className="text-xs text-muted">{row.qclass || "â€”"}</span> },
    { key: "provider", header: "Provider", render: (row) => <span className="font-mono text-xs">{row.provider_chosen || "â€”"}</span> },
    { key: "single", header: "Single-model Î”$", render: (row) => <span className="font-mono text-xs">{_formatSignedUsd(row.single_model_signed_cost_delta)}</span>, align: "right" },
    { key: "multi", header: "Multi-model Î”$", render: (row) => <span className="font-mono text-xs">{_formatSignedUsd(row.multi_model_signed_cost_delta)}</span>, align: "right" },
    { key: "status", header: "Outcome", render: (row) => <StatusPill status={row.dominance_status} /> },
  ];

  return (
    <Panel className="xl:col-span-12" title="Media dominance" eyebrow="Byte vs direct provider â€” both sides">
      <InlineError message={error} />
      {summary && summary.total_probes === 0 ? (
        <EmptyState title="No media probes yet" body="Once the media pipeline runs sampled shadow comparisons, paired single-model and multi-model deltas will appear here." />
      ) : (
        <div className="grid gap-4">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <SignalRow label="Single-model win rate" value={_winRatePill(summary?.single_model_win_rate ?? null)} detail="Same model on both sides â€” Byte's pre/post-processing is the only difference." />
            <SignalRow label="Multi-model win rate" value={_winRatePill(summary?.multi_model_win_rate ?? null)} detail="Byte's cascade vs the user's one-model default." />
            <SignalRow label="Both-sides win rate" value={_winRatePill(summary?.both_sides_win_rate ?? null)} detail="Headline. Requires both baselines to lose." />
          </div>
          <TraceTable
            rows={summary?.recent ?? []}
            columns={columns}
            empty="No probes captured yet. Run an audio or video request with media optimizations enabled."
          />
        </div>
      )}
    </Panel>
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
            {current * pageSize + 1}â€“{Math.min(filtered.length, (current + 1) * pageSize)} of {filtered.length}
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

export function makeOptimizationActions({
  update,
  reload,
  setBusy,
  setError,
}: {
  update: (body: JsonRecord) => Promise<unknown>;
  reload: () => Promise<void>;
  setBusy: (value: string | null) => void;
  setError: (value: string | null) => void;
}) {
  const run = async (busyKey: string, payload: JsonRecord) => {
    setBusy(busyKey);
    try {
      await update(payload);
      await reload();
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };
  return {
    applyPreset: (preset: (typeof OPTIMIZATION_PRESETS)[number]) => run(preset.key, preset.payload),
    updateLayer: (key: string, enabled: boolean) => run(key, { [key]: enabled }),
  };
}
