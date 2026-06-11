"use client";

import { type ChangeEventHandler, FormEvent, ReactNode, useEffect, useId, useMemo, useRef, useState } from "react";
import clsx from "clsx";
import {
  ArrowRight,
  Coins,
  Copy,
  Cpu,
  FileText,
  FloppyDisk,
  GitBranch,
  Image as ImageIcon,
  Info,
  Key,
  Lightning,
  MagnifyingGlass,
  Paperclip,
  Receipt,
  ShieldCheck,
  SlidersHorizontal,
  Trash,
  Waveform,
} from "@phosphor-icons/react";
import { ByteAPI, getToken, streamSSE } from "@/lib/api";
import type {
  ApiKeyRecord,
  AttachmentRecord,
  BatchJob,
  ChatMessage,
  ChatSession,
  CodeFile,
  CompareStreamRequest,
  CompareTurnMessage,
  DashboardSummary,
  HealthResponse,
  JsonRecord,
  MediaDominanceSummary,
  MediaOptimizationsResponse,
  MediaProbeSummaryRow,
  MetricsSummary,
  ModelConnection,
  OptimizationsResponse,
  ProviderModel,
  RequestListResponse,
  RequestSummary,
  RevenueBlock,
  RuntimeResponse,
  SandboxRun,
  SandboxRuntime,
} from "@/lib/types";
import { AttachmentBar } from "./attachment-bar";
import {
  Button,
  CommandBar,
  CommandPanel,
  DataTable,
  EmptyState,
  EvidenceRail,
  Field,
  InlineError,
  Metric,
  Panel,
  ReadinessStepper,
  RichText,
  SelectField,
  SignalRow,
  StatusPill,
  StreamPane,
  SuccessNote,
  Switch,
  TextareaField,
  TraceTable,
  type TraceColumn,
  WorkbenchShell,
} from "@/components/ui/primitives";
import { asText, compactNumber, currency, dateTime, friendlyByteCode, ms, pricePerMtok, runtimeStatus, stringify, usd } from "@/lib/format";
import { ByteProofPanel, Diagnostics, RequestMetricsSection, proofStatusLabel } from "./runtime-evidence-panel";
import { displayState, isRecord, readNumber, readRecord, readString } from "./runtime-records";

type Settled<T> = PromiseSettledResult<T>;

function valueOf<T>(result: Settled<T>, fallback: T): T {
  return result.status === "fulfilled" ? result.value : fallback;
}

type CompareMetricState = {
  direct?: JsonRecord;
  byte?: JsonRecord;
  latest?: JsonRecord;
};

type OptimizationLayerState = OptimizationsResponse["layers"][number];

function pageTitle(title: string, body: string, action?: ReactNode) {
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

function SectionGrid({ children }: { children: ReactNode }) {
  return <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">{children}</div>;
}

function attachmentIcon(kind: string | undefined) {
  const k = (kind || "").toLowerCase();
  if (k === "image") return <ImageIcon size={12} weight="duotone" />;
  if (k === "audio" || k === "video") return <Waveform size={12} weight="duotone" />;
  if (k === "document" || k === "text" || k === "pdf") return <FileText size={12} weight="duotone" />;
  return <Paperclip size={12} weight="duotone" />;
}

function TraceNav({ rows, selected, onJump }: { rows: RequestSummary[]; selected: JsonRecord; onJump: (id: string) => void }) {
  const selectedId = readString(selected, "id");
  const index = rows.findIndex((row) => row.id === selectedId);
  const total = rows.length;
  const position = index >= 0 ? index + 1 : 0;
  const prevId = index > 0 ? rows[index - 1].id : null;
  const nextId = index >= 0 && index < total - 1 ? rows[index + 1].id : null;
  const requestId = selectedId || readString(selected, "request_id") || "—";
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
          ← Previous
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
          Next →
        </button>
      </div>
      <div className="flex flex-wrap items-center gap-x-2 text-sm text-muted">
        <span className="font-mono text-xs text-accent">{requestId}</span>
        {stamp ? <><span aria-hidden>·</span><span>{stamp}</span></> : null}
        {method ? <><span aria-hidden>·</span><span>{method}</span></> : null}
      </div>
    </div>
  );
}

function AttachmentChips({ items }: { items: AttachmentRecord[] }) {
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

type PortalStatus = string | number | boolean | null | undefined | { status?: unknown; state?: unknown; ready?: unknown };

function StatusRows({ rows }: { rows: { label: string; status: PortalStatus; detail?: string }[] }) {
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

function layerStatusLabel(status: string): string {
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

function layerDetail(layer: OptimizationLayerState): string {
  return layer.reason || layer.activation_condition || layer.plain_label || "Waiting for an eligible Byte request.";
}

function layerEvidence(layer: OptimizationLayerState): string | null {
  const evidence = layer.last_evidence;
  if (!isRecord(evidence)) return null;
  const requestId = evidence.request_id;
  const createdAt = readString(evidence, "created_at");
  if (typeof requestId !== "number" && typeof requestId !== "string") return null;
  return createdAt ? `Last evidence request ${requestId} at ${dateTime(createdAt)}` : `Last evidence request ${requestId}`;
}

function layerNeedsSetup(layer: OptimizationLayerState): boolean {
  const setup = layer.setup;
  const normalized = layer.status.toLowerCase();
  return normalized === "needs_setup" || normalized === "unavailable" || (isRecord(setup) && setup.required === true);
}

function layerToggleBlocked(layer: OptimizationLayerState): boolean {
  const setup = layer.setup;
  return !layer.enabled && isRecord(setup) && setup.required === true;
}

function layerSetupFields(layer: OptimizationLayerState): string[] {
  const setup = layer.setup;
  if (!isRecord(setup) || !Array.isArray(setup.fields)) return [];
  return setup.fields.filter((field): field is string => typeof field === "string" && field.length > 0);
}

function layerSetupAction(layer: OptimizationLayerState): { label: string; href: string } {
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

function layerHelp(layer: OptimizationLayerState): string {
  const fields = layerSetupFields(layer);
  const setupText = fields.length ? ` Needs: ${fields.map((field) => field.replaceAll("_", " ")).join(", ")}.` : "";
  return `${layer.help || layer.plain_label || layer.reason || "Runtime action."}${setupText}`;
}

function getModelChoice(models: ProviderModel[]): string {
  return models.find((model) => model.enabled)?.byte_alias || models.find((model) => model.enabled)?.model_id || "byte-default";
}

function modelRouteValue(model: ProviderModel): string {
  return model.byte_alias || model.model_id;
}

function nativeModelName(model: ProviderModel): string {
  const modelId = model.model_id.trim();
  const label = model.display_label.trim();
  const normalized = label.toLowerCase();
  if (!label || (!modelId.startsWith("byte-") && (normalized.startsWith("byte ") || normalized.startsWith("byte-")))) {
    return modelId || label || "model";
  }
  return label;
}

function parseDelta(data: unknown): { panel: string; delta: string; metrics?: JsonRecord; error?: string; started?: boolean; done?: boolean } {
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

function comparePanelKey(panel: string): keyof CompareMetricState {
  if (panel.includes("direct")) return "direct";
  if (panel.includes("byte")) return "byte";
  return "latest";
}

function measuredNumber(record: JsonRecord, key: string): number | null {
  const value = record[key];
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function compareProofMetrics(state: CompareMetricState): JsonRecord | null {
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

function compareDiagnosticsValue(state: CompareMetricState, proof: JsonRecord | null): JsonRecord | null {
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

function InfoHint({ label, ariaLabel = "Show details" }: { label: string; ariaLabel?: string }) {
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

function GatewayModeField({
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

const OPTIMIZATION_PRESETS = [
  {
    key: "maximum",
    title: "Maximum",
    body: "Every production-safe optimization on — full savings and quality on every request.",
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

function enabledLayerCount(layers: { enabled?: boolean }[] | undefined): string {
  const items = layers ?? [];
  return `${items.filter((layer) => layer.enabled).length}/${items.length}`;
}

function activePreset(settings: JsonRecord | undefined | null): string {
  return readString(settings, "default_mode", "balanced");
}

// Read a revenue figure with a 0 default, accepting either the contract spelling
// (bcu_fee_usd / platform_fee_usd) or the rollup spelling (bcu_usd / platform_usd) so the
// panel renders correctly whichever the server emits. Never throws on an older payload.
function readRevenue(block: RevenueBlock | undefined, ...keys: string[]): number {
  if (!block) return 0;
  for (const key of keys) {
    const value = block[key];
    if (typeof value === "number" && Number.isFinite(value)) return value;
  }
  return 0;
}

type ConfidenceSplit = { verified: number; sampled: number; estimated: number };

function ConfidenceSplitBar({ split }: { split: ConfidenceSplit }) {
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

function RevenuePanel({ summary }: { summary: DashboardSummary | null }) {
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

export function DashboardView() {
  const [summary, setSummary] = useState<DashboardSummary | null>(null);
  const [metrics, setMetrics] = useState<MetricsSummary | null>(null);
  const [costs, setCosts] = useState<JsonRecord | null>(null);
  const [routing, setRouting] = useState<JsonRecord | null>(null);
  const [models, setModels] = useState<ProviderModel[]>([]);
  const [connections, setConnections] = useState<ModelConnection[]>([]);
  const [keys, setKeys] = useState<ApiKeyRecord[]>([]);
  const [optimizations, setOptimizations] = useState<OptimizationsResponse | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    const load = async () => {
      const [summaryResult, metricsResult, costsResult, routingResult, modelsResult, connectionsResult, keysResult, optimizationsResult, healthResult] =
        await Promise.allSettled([
          ByteAPI.dashboard.summary(),
          ByteAPI.health.metrics(),
          ByteAPI.dashboard.costs(),
          ByteAPI.dashboard.routing(),
          ByteAPI.models.list(),
          ByteAPI.modelConnections.list(),
          ByteAPI.keys.list(),
          ByteAPI.optimizations.overview(),
          ByteAPI.health.check(),
        ]);
      if (cancelled) return;
      setSummary(valueOf(summaryResult, null));
      setMetrics(valueOf(metricsResult, null));
      setCosts(valueOf(costsResult, null));
      setRouting(valueOf(routingResult, null));
      setModels(valueOf(modelsResult, []));
      setConnections(valueOf(connectionsResult, []));
      setKeys(valueOf(keysResult, []));
      setOptimizations(valueOf(optimizationsResult, null));
      setHealth(valueOf(healthResult, null));
      const rejected = [summaryResult, metricsResult, costsResult, routingResult, modelsResult, connectionsResult, keysResult, optimizationsResult, healthResult].find(
        (result) => result.status === "rejected",
      ) as PromiseRejectedResult | undefined;
      setError(rejected ? asText(rejected.reason) : null);
    };
    void load();
    return () => {
      cancelled = true;
    };
  }, []);

  const enabledModels = models.filter((model) => model.enabled).length;
  const activeKeys = keys.filter((key) => key.active).length;
  const activeLayers = optimizations?.layers.filter((layer) => layer.status === "active").length ?? 0;
  const activatedActionCount = readNumber(optimizations?.summary as JsonRecord | undefined, "activated_actions_recorded");
  const actionRouterRequests = readNumber(optimizations?.summary as JsonRecord | undefined, "action_router_requests");
  const nextAction =
    connections.length === 0
      ? { label: "Connect model access", href: "/setup", detail: "Add a native provider source before running traffic." }
      : enabledModels === 0
        ? { label: "Enable models", href: "/models", detail: "Choose the models Byte can route and compare." }
        : activeKeys === 0
          ? { label: "Create Byte key", href: "/keys", detail: "Generate the client key for compatible API calls." }
          : { label: "Run compare", href: "/compare", detail: "Measure direct-vs-Byte cost, latency, and quality." };

  return (
    <div>
      {pageTitle(
        "Runtime cockpit",
        "Build access, operate traffic, verify value.",
        <Button onClick={() => (window.location.href = nextAction.href)}>
          {nextAction.label}
          <ArrowRight size={18} weight="bold" />
        </Button>,
      )}
      <CommandBar label="Next action">
        <a href={nextAction.href} className="text-sm font-medium text-foreground hover:text-accent">{nextAction.label}</a>
        <span className="text-xs text-muted">{nextAction.detail}</span>
      </CommandBar>
      <InlineError message={error} />
      <SectionGrid>
        <Panel className="xl:col-span-4" title="Build" eyebrow="Workspace path">
          <ReadinessStepper
            steps={[
              { label: "Model access", detail: `${connections.length} source${connections.length === 1 ? "" : "s"} configured`, complete: connections.length > 0, href: "/setup" },
              { label: "Enabled models", detail: `${enabledModels} enabled for workbench traffic`, complete: enabledModels > 0, href: "/models" },
              { label: "Client key", detail: `${activeKeys} active key${activeKeys === 1 ? "" : "s"}`, complete: activeKeys > 0, href: "/keys" },
            ]}
          />
        </Panel>

        <Panel className="xl:col-span-4" title="Operate" eyebrow="Runtime state">
          <div className="grid gap-1">
            <SignalRow label="API health" status={health?.status ?? "checking"} detail="Gateway and persistence readiness." />
            <SignalRow label="Requests" value={compactNumber(summary?.total_requests)} detail="Total routed traffic." />
            <SignalRow label="Average latency" value={ms(summary?.avg_latency_ms)} detail={`p95 ${ms(metrics?.p95_latency_ms)}`} />
            <SignalRow label="Runtime actions" value={compactNumber(activeLayers)} detail="Active canonical controls." />
            <SignalRow label="Activated actions" value={compactNumber(activatedActionCount)} detail={`${compactNumber(actionRouterRequests)} routed requests`} />
          </div>
        </Panel>

        <Panel className="xl:col-span-4" title="Client workflow" eyebrow="First run">
          <div className="grid gap-3">
            <CommandPanel title="Connect model access" body="Fetch inventory and choose aliases." href="/setup" />
            <CommandPanel title="Create Byte key" body="Client key for compatible routes." href="/keys" />
            <CommandPanel title="Run compare" body="Baseline and Byte deltas." href="/compare" />
          </div>
        </Panel>

        <RevenuePanel summary={summary} />

        <Panel className="xl:col-span-4" title="Signed savings" eyebrow="Confidence-labeled proof">
          <div className="grid gap-1">
            <SignalRow label="Signed savings" value={currency(summary?.total_savings_usd)} status={(summary?.total_savings_usd ?? 0) >= 0 ? "measured" : "higher cost"} detail="Direct baseline counterfactual. Proof only, never billed." />
            <SignalRow label="Quality state" status={displayState(readString(optimizations?.summary as JsonRecord | undefined, "quality_guard_state", "not measured"))} detail="Verifier status from recent traffic." />
            <SignalRow label="Dominance gate" status={displayState(readString(optimizations?.summary as JsonRecord | undefined, "dominance_gate_status", "not measured"))} detail="Same-model and multi-model proof gate." />
            <SignalRow label="No opportunity" value={compactNumber(readNumber(optimizations?.summary as JsonRecord | undefined, "triad_no_opportunity"))} detail="Passthrough cases with no savings claim." />
            <SignalRow label="Tokens avoided" value={compactNumber(readNumber(optimizations?.summary as JsonRecord | undefined, "triad_tokens_saved"))} detail="Measured work avoided." />
          </div>
        </Panel>

        <Panel className="xl:col-span-12" title="Cost movement" eyebrow="Unit economics">
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
            <Metric label="Raw cost" value={currency(readNumber(costs, "total_raw_usd", readNumber(costs, "raw_cost_usd")))} detail="Without Byte" />
            <Metric label="Byte cost" value={currency(readNumber(costs, "total_byte_usd", readNumber(costs, "byte_cost_usd")))} detail="Actual paid" />
            <Metric label="Total savings" value={currency(readNumber(costs, "total_savings_usd"))} detail={`${readNumber(costs, "savings_pct").toFixed(1)}% reduction`} tone={readNumber(costs, "total_savings_usd") >= 0 ? "good" : "bad"} />
            <Metric label="Optimization" value={currency(readNumber(readRecord(costs, "breakdown"), "compression_savings_usd") + readNumber(readRecord(costs, "breakdown"), "cache_savings_usd"))} detail="Compression + cache" tone="good" />
            <Metric label="Routing" value={currency(readNumber(readRecord(costs, "breakdown"), "routing_savings_usd"))} detail="Model arbitrage" />
            <Metric label="Projected monthly" value={currency(readNumber(costs, "monthly_projection_usd", readNumber(costs, "monthly_projection")))} detail="At current rate" />
          </div>
          <div className="mt-4 rounded-md border border-line bg-background/45 p-4">
            <p className="eyebrow">Routing distribution</p>
            <div className="mt-3">
              <Diagnostics value={routing ?? { models: [], total_routes: 0 }} />
            </div>
          </div>
        </Panel>

        <MediaDominancePanel />
      </SectionGrid>
    </div>
  );
}

function _formatSignedUsd(value: number | null | undefined): string {
  if (value === null || value === undefined) return "—";
  const formatted = currency(Math.abs(value));
  if (value > 0) return `+${formatted}`;
  if (value < 0) return `-${formatted}`;
  return formatted;
}

function _winRatePill(rate: number | null): string {
  if (rate === null) return "no data";
  return `${(rate * 100).toFixed(0)}%`;
}

function MediaDominancePanel() {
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
    { key: "modality", header: "Modality", render: (row) => <span className="text-foreground">{row.modality || "—"}</span> },
    { key: "qclass", header: "Question", render: (row) => <span className="text-xs text-muted">{row.qclass || "—"}</span> },
    { key: "provider", header: "Provider", render: (row) => <span className="font-mono text-xs">{row.provider_chosen || "—"}</span> },
    { key: "single", header: "Single-model Δ$", render: (row) => <span className="font-mono text-xs">{_formatSignedUsd(row.single_model_signed_cost_delta)}</span>, align: "right" },
    { key: "multi", header: "Multi-model Δ$", render: (row) => <span className="font-mono text-xs">{_formatSignedUsd(row.multi_model_signed_cost_delta)}</span>, align: "right" },
    { key: "status", header: "Outcome", render: (row) => <StatusPill status={row.dominance_status} /> },
  ];

  return (
    <Panel className="xl:col-span-12" title="Media dominance" eyebrow="Byte vs direct provider — both sides">
      <InlineError message={error} />
      {summary && summary.total_probes === 0 ? (
        <EmptyState title="No media probes yet" body="Once the media pipeline runs sampled shadow comparisons, paired single-model and multi-model deltas will appear here." />
      ) : (
        <div className="grid gap-4">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <SignalRow label="Single-model win rate" value={_winRatePill(summary?.single_model_win_rate ?? null)} detail="Same model on both sides — Byte's pre/post-processing is the only difference." />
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

function PagedTable<T>({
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
            {current * pageSize + 1}–{Math.min(filtered.length, (current + 1) * pageSize)} of {filtered.length}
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

export function SetupView() {
  const [connections, setConnections] = useState<ModelConnection[]>([]);
  const [models, setModels] = useState<ProviderModel[]>([]);
  const [endpoints, setEndpoints] = useState<JsonRecord[]>([]);
  const [aliases, setAliases] = useState<JsonRecord[]>([]);
  const [label, setLabel] = useState("Byte model source");
  const [gatewayMode, setGatewayMode] = useState("byte_auto");
  const [apiKey, setApiKey] = useState("");
  const [baseUrl, setBaseUrl] = useState("");
  const [adapterMode, setAdapterMode] = useState("");
  const [endpointUrl, setEndpointUrl] = useState("http://127.0.0.1:8011/model-gateway");
  const [endpointSecret, setEndpointSecret] = useState("");
  const [aliasName, setAliasName] = useState("byte-default");
  const [aliasModel, setAliasModel] = useState("byte-default");
  const [endpointId, setEndpointId] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<string | null>(null);

  const reload = async () => {
    const [connectionsResult, modelsResult, endpointsResult, aliasesResult] = await Promise.allSettled([
      ByteAPI.modelConnections.list(),
      ByteAPI.models.list(),
      ByteAPI.endpoints.list(),
      ByteAPI.aliases.list(),
    ]);
    setConnections(valueOf(connectionsResult, []));
    setModels(valueOf(modelsResult, []));
    setEndpoints(valueOf(endpointsResult, []));
    setAliases(valueOf(aliasesResult, []));
    const firstEndpoint = valueOf(endpointsResult, [])[0];
    if (firstEndpoint && !endpointId) setEndpointId(String(firstEndpoint.id ?? ""));
  };

  useEffect(() => {
    let cancelled = false;
    const load = async () => {
      try {
        const [connectionsResult, modelsResult, endpointsResult, aliasesResult] = await Promise.allSettled([
          ByteAPI.modelConnections.list(),
          ByteAPI.models.list(),
          ByteAPI.endpoints.list(),
          ByteAPI.aliases.list(),
        ]);
        if (cancelled) return;
        const endpointItems = valueOf(endpointsResult, []);
        setConnections(valueOf(connectionsResult, []));
        setModels(valueOf(modelsResult, []));
        setEndpoints(endpointItems);
        setAliases(valueOf(aliasesResult, []));
        const firstEndpoint = endpointItems[0];
        if (firstEndpoint) setEndpointId((current) => current || String(firstEndpoint.id ?? ""));
        if (!cancelled) setError(null);
      } catch (err) {
        if (!cancelled) setError(asText(err));
      }
    };
    void load();
    return () => {
      cancelled = true;
    };
  }, []);

  const createConnection = async (event: FormEvent) => {
    event.preventDefault();
    setBusy("connection");
    setError(null);
    setSuccess(null);
    try {
      await ByteAPI.modelConnections.create({
        api_key: apiKey,
        gateway_mode: gatewayMode,
        label,
        base_url: baseUrl || undefined,
        adapter_mode: adapterMode || undefined,
        auto_fetch: true,
      });
      setApiKey("");
      await reload();
      setSuccess("Model connection saved and fetch requested.");
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };

  const fetchModels = async (id: string) => {
    setBusy(id);
    try {
      await ByteAPI.modelConnections.fetchModels(id);
      await reload();
      setSuccess("Models refreshed for this connection.");
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };

  const removeConnection = async (id: string, label: string) => {
    if (!window.confirm(`Delete the saved key for "${label}"? This also removes every model imported from this provider.`)) return;
    setBusy(`delete:${id}`);
    setError(null);
    setSuccess(null);
    try {
      await ByteAPI.modelConnections.remove(id);
      await reload();
      setSuccess("Connection deleted. Imported models for this provider were removed.");
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };

  const createEndpoint = async (event: FormEvent) => {
    event.preventDefault();
    setBusy("endpoint");
    setError(null);
    try {
      const item = await ByteAPI.endpoints.create({
        label: endpointUrl.includes("127.0.0.1") ? "Local gateway" : "Client gateway",
        endpoint_url: endpointUrl,
        secret_key: endpointSecret,
        adapter_profile: adapterMode || "byte_auto",
      });
      await reload();
      setEndpointId(String(item.id ?? ""));
      setSuccess("Compatible endpoint saved.");
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };

  const createAlias = async (event: FormEvent) => {
    event.preventDefault();
    setBusy("alias");
    setError(null);
    try {
      await ByteAPI.aliases.create({
        endpoint_id: Number(endpointId),
        alias: aliasName,
        model_ref: aliasModel,
        input_price_per_million: 0,
        output_price_per_million: 0,
      });
      await reload();
      setSuccess("Alias mapped to the selected endpoint.");
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };
  const enabledFetchedModels = models.filter((model) => model.enabled).length;

  return (
    <div>
      {pageTitle("Gateway setup", "Guided model access, inventory, and client route setup.")}
      <CommandBar label="Setup path">
        <a href="#model-intake" className="text-xs font-medium text-foreground hover:text-accent">Model intake</a>
        <a href="#connection-inventory" className="text-xs font-medium text-foreground hover:text-accent">Inventory</a>
        <a href="#client-surface" className="text-xs font-medium text-foreground hover:text-accent">Client surface</a>
      </CommandBar>
      <SectionGrid>
        <Panel className="xl:col-span-4" title="Readiness" eyebrow="setup status">
          <ReadinessStepper
            steps={[
              { label: "Access source", detail: `${connections.length} connection${connections.length === 1 ? "" : "s"} saved`, complete: connections.length > 0, href: "#model-intake" },
              { label: "Fetch inventory", detail: `${models.length} native model${models.length === 1 ? "" : "s"} discovered`, complete: models.length > 0, href: "#connection-inventory" },
              { label: "Enable route", detail: `${enabledFetchedModels} enabled model${enabledFetchedModels === 1 ? "" : "s"}`, complete: enabledFetchedModels > 0, href: "/models" },
              { label: "Client route", detail: `${aliases.length} alias${aliases.length === 1 ? "" : "es"} mapped`, complete: aliases.length > 0, href: "#client-surface" },
            ]}
          />
        </Panel>

        <Panel id="model-intake" className="xl:col-span-8" title="Model intake" eyebrow="connection">
          <form onSubmit={createConnection} className="grid gap-4">
            <div className="grid min-w-0 gap-4">
              <div className="grid min-w-0 gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(18rem,0.78fr)]">
                <Field label="Connection label" value={label} onChange={(event) => setLabel(event.target.value)} helper="Name for this saved native API connection." />
                <GatewayModeField value={gatewayMode} onChange={(event) => setGatewayMode(event.target.value)}>
                  {["byte_auto", "byte_compatible", "byte_reasoning", "byte_messages", "byte_generative", "byte_private"].map((mode) => (
                    <option key={mode} value={mode}>
                      {mode}
                    </option>
                  ))}
                </GatewayModeField>
              </div>
              <div className="grid min-w-0 gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(16rem,0.62fr)]">
                <Field label="Model API key" type="password" value={apiKey} onChange={(event) => setApiKey(event.target.value)} helper="Stored server-side by the API." />
                <Field label="Adapter mode" value={adapterMode} onChange={(event) => setAdapterMode(event.target.value)} placeholder="byte_auto" helper="Keep byte_auto unless this provider needs a custom adapter profile." />
              </div>
              <Field
                label="Provider base URL"
                value={baseUrl}
                onChange={(event) => setBaseUrl(event.target.value)}
                inputMode="url"
                placeholder="https://api.provider.com/v1"
                helper="Optional. Leave blank when the selected gateway mode already knows the provider endpoint."
              />
            </div>
            <Button type="submit" busy={busy === "connection"} disabled={!apiKey || !label}>
              Save and fetch models
            </Button>
          </form>
        </Panel>

        <Panel id="connection-inventory" className="xl:col-span-12" title="Connections" eyebrow="inventory">
          <TraceTable
            rows={connections}
            empty="Connect model access to fetch models and build Byte aliases."
            columns={[
              { key: "label", header: "Label", render: (row) => <span className="text-foreground">{row.label}</span> },
              { key: "mode", header: "Mode", render: (row) => <span className="font-mono text-xs">{row.gateway_mode}</span> },
              { key: "status", header: "Status", render: (row) => <StatusPill status={row.status} /> },
              { key: "models", header: "Models", render: (row) => compactNumber(row.models_fetched ?? 0) },
              {
                key: "action",
                header: "Action",
                render: (row) => (
                  <div className="flex flex-wrap items-center gap-2">
                    <Button variant="outline" busy={busy === row.id} onClick={() => void fetchModels(row.id)}>
                      Fetch models
                    </Button>
                    <Button variant="danger" busy={busy === `delete:${row.id}`} onClick={() => void removeConnection(row.id, row.label)}>
                      Delete
                    </Button>
                  </div>
                ),
              },
            ]}
          />
        </Panel>

        <Panel className="xl:col-span-6" title="Compatible endpoint" eyebrow="advanced">
          <form onSubmit={createEndpoint} className="grid gap-4">
            <Field label="Endpoint URL" value={endpointUrl} onChange={(event) => setEndpointUrl(event.target.value)} />
            <Field label="Endpoint secret" type="password" value={endpointSecret} onChange={(event) => setEndpointSecret(event.target.value)} />
            <Button type="submit" variant="outline" busy={busy === "endpoint"} disabled={!endpointUrl || !endpointSecret}>
              Save endpoint
            </Button>
          </form>
        </Panel>

        <Panel className="xl:col-span-6" title="Alias mapping" eyebrow="client model name">
          <form onSubmit={createAlias} className="grid gap-4">
            <SelectField label="Endpoint" value={endpointId} onChange={(event) => setEndpointId(event.target.value)}>
              <option value="">Select endpoint</option>
              {endpoints.map((item) => (
                <option key={String(item.id)} value={String(item.id)}>
                  {readString(item, "label", `endpoint ${String(item.id)}`)}
                </option>
              ))}
            </SelectField>
            <Field label="Byte alias" value={aliasName} onChange={(event) => setAliasName(event.target.value)} />
            <Field label="Model reference" value={aliasModel} onChange={(event) => setAliasModel(event.target.value)} />
            <Button type="submit" variant="outline" busy={busy === "alias"} disabled={!endpointId || !aliasName || !aliasModel}>
              Map alias
            </Button>
          </form>
        </Panel>

        <Panel id="client-surface" className="xl:col-span-12" title="Fetched models and aliases" eyebrow="client surface">
          <div className="grid min-w-0 gap-5 lg:grid-cols-2">
            <PagedTable
              rows={models}
              searchText={(row) => `${nativeModelName(row)} ${row.model_id} ${row.byte_alias ?? ""}`}
              placeholder="Search fetched models"
              empty="Models appear here after a fetch."
              pageSize={6}
              columns={[
                { key: "label", header: "Model", render: (row) => <span className="text-foreground">{nativeModelName(row)}</span> },
                { key: "alias", header: "Route", render: (row) => <span className="font-mono text-xs">{row.byte_alias ?? "unmapped"}</span> },
                { key: "enabled", header: "Enabled", render: (row) => <StatusPill status={row.enabled} /> },
              ]}
            />
            <TraceTable
              rows={aliases.slice(0, 8)}
              empty="Create an alias to expose a Byte model name."
              columns={[
                { key: "alias", header: "Alias", render: (row) => <span className="font-mono text-xs text-foreground">{readString(row, "alias")}</span> },
                { key: "model", header: "Model", render: (row) => readString(row, "model_ref") },
                { key: "endpoint", header: "Endpoint", render: (row) => String(row.endpoint_id ?? "") },
              ]}
            />
          </div>
        </Panel>
      </SectionGrid>
      <div className="mt-5 grid gap-3">
        <InlineError message={error} />
        <SuccessNote message={success} />
      </div>
    </div>
  );
}

export function ModelsView() {
  const [models, setModels] = useState<ProviderModel[]>([]);
  const [connections, setConnections] = useState<ModelConnection[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);

  const load = async () => {
    const [modelResult, connectionResult] = await Promise.allSettled([ByteAPI.models.list(), ByteAPI.modelConnections.list()]);
    setModels(valueOf(modelResult, []));
    setConnections(valueOf(connectionResult, []));
  };

  useEffect(() => {
    let cancelled = false;
    const run = async () => {
      try {
        await load();
        if (!cancelled) setError(null);
      } catch (err) {
        if (!cancelled) setError(asText(err));
      }
    };
    void run();
    return () => {
      cancelled = true;
    };
  }, []);

  const patch = async (model: ProviderModel, body: Partial<ProviderModel>) => {
    setBusy(model.id);
    try {
      const updated = await ByteAPI.models.patch(model.id, body);
      setModels((items) => items.map((item) => (item.id === model.id ? updated : item)));
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };

  return (
    <div>
      {pageTitle("Model inventory", "Native models, pricing, compare eligibility.", <Button variant="outline" onClick={() => void ByteAPI.models.refreshPricing().then(load).catch((err) => setError(asText(err)))}>Refresh pricing</Button>)}
      <SectionGrid>
        <Panel className="xl:col-span-4" title="Connection coverage" eyebrow="sources">
          <SignalRow label="Connections" value={compactNumber(connections.length)} detail="Configured model sources." />
          <SignalRow label="Models" value={compactNumber(models.length)} detail="Fetched provider inventory." />
          <SignalRow label="Compare ready" value={compactNumber(models.filter((model) => model.compare_enabled).length)} detail="Eligible for direct-vs-Byte runs." />
        </Panel>
        <Panel className="xl:col-span-8" title="Models" eyebrow="routing candidates">
          <PagedTable
            rows={models}
            searchText={(row) => `${nativeModelName(row)} ${row.model_id} ${row.byte_alias ?? ""}`}
            placeholder="Search models by name, provider ID, or route"
            empty="Fetch models from setup before enabling the client route."
            columns={[
              { key: "label", header: "Model", render: (row) => <span className="font-medium text-foreground">{nativeModelName(row)}</span> },
              { key: "model", header: "Provider ID", render: (row) => <span className="font-mono text-xs">{row.model_id}</span> },
              { key: "alias", header: "Route ID", render: (row) => <span className="font-mono text-xs text-accent">{row.byte_alias ?? "not assigned"}</span> },
              {
                key: "enabled",
                header: "Enabled",
                render: (row) => <Switch checked={row.enabled} label="" onChange={(checked) => void patch(row, { enabled: checked })} />,
              },
              {
                key: "compare",
                header: "Compare",
                render: (row) => <Switch checked={row.compare_enabled} label="" onChange={(checked) => void patch(row, { compare_enabled: checked })} />,
              },
              { key: "price", header: "Pricing", render: (row) => <StatusPill status={row.pricing_status ?? "pricing pending"} /> },
              { key: "busy", header: "State", render: (row) => (busy === row.id ? <StatusPill status="saving" /> : <StatusPill status="ready" />) },
            ]}
          />
          <InlineError message={error} />
        </Panel>
      </SectionGrid>
    </div>
  );
}

export function KeysView() {
  const [keys, setKeys] = useState<ApiKeyRecord[]>([]);
  const [name, setName] = useState("production client");
  const [revealed, setRevealed] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    const items = await ByteAPI.keys.list();
    setKeys(items);
  };

  useEffect(() => {
    let cancelled = false;
    const run = async () => {
      try {
        const items = await ByteAPI.keys.list();
        if (!cancelled) setKeys(items);
      } catch (err) {
        if (!cancelled) setError(asText(err));
      }
    };
    void run();
    return () => {
      cancelled = true;
    };
  }, []);

  const create = async (event: FormEvent) => {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const response = await ByteAPI.keys.create(name);
      setRevealed(response.key);
      await load();
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(false);
    }
  };

  const copyKey = async () => {
    if (!revealed) return;
    await navigator.clipboard.writeText(revealed);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  const remove = async (id: string) => {
    if (!window.confirm("Remove this key? Any application using it will immediately stop working.")) return;
    setError(null);
    try {
      await ByteAPI.keys.remove(id);
      setKeys((items) => items.filter((item) => item.id !== id));
    } catch (err) {
      setError(asText(err));
    }
  };

  return (
    <div>
      {pageTitle("Byte keys.", "Client-facing access, source secrets hidden.")}
      <SectionGrid>
        <Panel className="xl:col-span-5" title="Create key" eyebrow="one-time reveal">
          <form onSubmit={create} className="grid gap-4">
            <Field label="Key name" value={name} onChange={(event) => setName(event.target.value)} />
            <Button type="submit" busy={busy} disabled={!name}>
              Create key
              <Key size={18} weight="bold" />
            </Button>
          </form>
          {revealed ? (
            <div className="mt-5 border border-accent/40 bg-accent-soft p-3">
              <p className="text-xs font-semibold text-accent">Copy now</p>
              <code className="mt-3 block break-all border border-line bg-background/70 p-3 font-mono text-sm text-foreground">{revealed}</code>
              <Button className="mt-3" variant="outline" onClick={() => void copyKey()}>
                <Copy size={18} />
                {copied ? "Copied" : "Copy key"}
              </Button>
            </div>
          ) : null}
          <InlineError message={error} />
        </Panel>
        <Panel className="xl:col-span-7" title="Issued keys" eyebrow="client access">
          <DataTable
            rows={keys}
            empty="Create a key before wiring client applications."
            columns={[
              { key: "name", header: "Name", render: (row) => <span className="text-foreground">{row.name}</span> },
              { key: "prefix", header: "Prefix", render: (row) => <span className="font-mono text-xs">{row.key_prefix ?? row.id.slice(0, 8)}</span> },
              { key: "active", header: "Status", render: (row) => <StatusPill status={row.active} /> },
              { key: "last", header: "Last used", render: (row) => dateTime(row.last_used_at) },
              {
                key: "actions",
                header: "",
                render: (row) => (
                  <button
                    type="button"
                    onClick={() => void remove(row.id)}
                    aria-label={`Remove ${row.name}`}
                    className="focus-ring inline-flex items-center gap-1 rounded-md border border-line px-2 py-1 text-xs font-medium text-muted transition duration-200 hover:border-negative/50 hover:text-negative"
                  >
                    <Trash size={13} />
                    Remove
                  </button>
                ),
              },
            ]}
          />
        </Panel>
      </SectionGrid>
    </div>
  );
}

function AnswerSource({ metrics }: { metrics: unknown }) {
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

export function ChatView() {
  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [sessionId, setSessionId] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [models, setModels] = useState<ProviderModel[]>([]);
  const [model, setModel] = useState("byte-default");
  const [prompt, setPrompt] = useState("");
  const [attachments, setAttachments] = useState<AttachmentRecord[]>([]);
  const [attachmentsPending, setAttachmentsPending] = useState(false);
  const [streaming, setStreaming] = useState(false);
  const [historyBusy, setHistoryBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const loadedSessionRef = useRef<string>("");
  const latestProof = useMemo(() => {
    for (const message of [...messages].reverse()) {
      const metrics = message.byte_metrics;
      if (isRecord(metrics)) return metrics;
    }
    return null;
  }, [messages]);
  const sessionEvidence = useMemo(() => {
    const metrics = messages.map((message) => message.byte_metrics).filter(isRecord);
    const cacheHits = metrics.filter((item) => readString(item, "cache_layer") === "hit" || readNumber(item, "provider_call_skipped") > 0).length;
    const rawCost = metrics.reduce((sum, item) => sum + readNumber(item, "raw_cost_usd"), 0);
    const byteCost = metrics.reduce((sum, item) => sum + readNumber(item, "cost_usd", readNumber(item, "byte_cost_usd")), 0);
    const signedSavings = metrics.reduce((sum, item) => sum + readNumber(item, "savings_usd"), 0);
    return {
      requests: metrics.length,
      cacheHits,
      kvTokens: metrics.reduce((sum, item) => sum + readNumber(item, "kv_hit_tokens"), 0),
      contextSaved: metrics.reduce((sum, item) => sum + readNumber(item, "context_tokens_saved"), 0),
      rawCost,
      byteCost,
      signedSavings,
      savingsPct: rawCost > 0 ? (signedSavings / rawCost) * 100 : 0,
      totalTokensSaved: metrics.reduce((sum, item) => sum + readNumber(item, "prompt_tokens_saved") + readNumber(item, "context_tokens_saved") + readNumber(item, "output_tokens_avoided"), 0),
    };
  }, [messages]);

  useEffect(() => {
    let cancelled = false;
    const load = async () => {
      const [sessionResult, modelResult] = await Promise.allSettled([ByteAPI.chat.sessions(), ByteAPI.models.list(true)]);
      if (cancelled) return;
      const loadedSessions = valueOf(sessionResult, []);
      const loadedModels = valueOf(modelResult, []);
      setSessions(loadedSessions);
      setModels(loadedModels);
      setModel(getModelChoice(loadedModels));
      if (loadedSessions[0]) setSessionId(loadedSessions[0].id);
    };
    void load();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!sessionId || sessionId === loadedSessionRef.current) {
      return;
    }
    let cancelled = false;
    const load = async () => {
      try {
        const items = await ByteAPI.chat.messages(sessionId);
        if (!cancelled) {
          setMessages(items);
          loadedSessionRef.current = sessionId;
        }
      } catch {
        if (!cancelled) setMessages([]);
      }
    };
    void load();
    return () => {
      cancelled = true;
    };
  }, [sessionId]);

  const ensureSession = async () => {
    if (sessionId) return sessionId;
    const created = await ByteAPI.chat.createSession({ title: "Client chat", mode: "chat" });
    loadedSessionRef.current = created.id;
    setSessions((items) => [created, ...items]);
    setSessionId(created.id);
    return created.id;
  };

  const clearHistory = async () => {
    if (!window.confirm("Clear all chat sessions and stored chat evidence for this account?")) return;
    setHistoryBusy(true);
    setError(null);
    try {
      await ByteAPI.chat.clearHistory();
      setSessions([]);
      setSessionId("");
      setMessages([]);
    } catch (err) {
      setError(asText(err));
    } finally {
      setHistoryBusy(false);
    }
  };

  const send = async (event: FormEvent) => {
    event.preventDefault();
    if (!prompt.trim()) return;
    setStreaming(true);
    setError(null);
    const content = prompt;
    const readyAttachments = attachments.filter((item) => item.status === "ready");
    const attachmentIds = readyAttachments.map((item) => item.id);
    setPrompt("");
    setAttachments([]);
    try {
      const id = await ensureSession();
      setMessages((items) => [
        ...items,
        { id: crypto.randomUUID(), role: "user", content, created_at: new Date().toISOString(), attachments: readyAttachments },
        { id: crypto.randomUUID(), role: "assistant", content: "", created_at: new Date().toISOString() },
      ]);
      let assistant = "";
      let metrics: JsonRecord | undefined;
      for await (const eventItem of streamSSE(ByteAPI.chat.streamUrl(id), { content, model, context_kind: "chat", attachment_ids: attachmentIds }, getToken())) {
        const parsed = parseDelta(eventItem.data);
        if (parsed.error) {
          setError(parsed.error);
          continue;
        }
        if (parsed.metrics) metrics = parsed.metrics;
        if (parsed.delta) {
          assistant += parsed.delta;
          setMessages((items) => {
            const clone = [...items];
            const last = clone[clone.length - 1];
            clone[clone.length - 1] = { ...last, role: "assistant", content: assistant } as ChatMessage;
            return clone;
          });
        }
      }
      if (metrics) {
        setMessages((items) => {
          const clone = [...items];
          const last = clone[clone.length - 1];
          clone[clone.length - 1] = { ...last, byte_metrics: metrics };
          return clone;
        });
      }
    } catch (err) {
      setError(asText(err));
    } finally {
      setStreaming(false);
    }
  };

  return (
    <div>
      {pageTitle("Chat", "Prompt, output, request metrics.")}
      <WorkbenchShell
        sidebar={
          <Panel title="Session and route" eyebrow="input">
            <SelectField label="Model" value={model} onChange={(event) => setModel(event.target.value)}>
              <option value="byte-default">default route</option>
              {models.map((item) => (
                <option key={item.id} value={modelRouteValue(item)}>
                  {nativeModelName(item)}
                </option>
              ))}
            </SelectField>
            <div className="mt-3 grid gap-2">
              <Button
                className="w-full"
                variant="outline"
                onClick={() => void ByteAPI.chat.createSession({ title: "Client chat", mode: "chat" }).then((created) => { setSessions((items) => [created, ...items]); setSessionId(created.id); setMessages([]); })}
              >
                New session
              </Button>
              <Button className="w-full" variant="danger" onClick={() => void clearHistory()} busy={historyBusy} disabled={!sessions.length}>
                Clear history
              </Button>
              {sessions.map((session) => (
                <button
                  key={session.id}
                  type="button"
                  onClick={() => setSessionId(session.id)}
                  className={session.id === sessionId ? "border border-accent bg-accent-soft px-3 py-2 text-left text-xs font-medium text-accent" : "border border-line bg-background/45 px-3 py-2 text-left text-xs text-muted hover:border-accent/50 hover:text-foreground"}
                >
                  {session.title}
                </button>
              ))}
            </div>
            <div className="mt-4 border-t border-line pt-3">
              <p className="mb-2 eyebrow text-muted">Session evidence</p>
              <div className="grid gap-2">
                <SignalRow label="Requests" value={compactNumber(sessionEvidence.requests)} />
                <SignalRow label="Cache hits" value={compactNumber(sessionEvidence.cacheHits)} />
                <SignalRow label="Raw cost" value={currency(sessionEvidence.rawCost)} detail="without Byte" />
                <SignalRow label="Byte cost" value={currency(sessionEvidence.byteCost)} />
                <SignalRow label="Savings" value={currency(sessionEvidence.signedSavings)} detail={`${sessionEvidence.savingsPct.toFixed(1)}%`} />
                <SignalRow label="Tokens saved" value={compactNumber(sessionEvidence.kvTokens + sessionEvidence.contextSaved)} />
              </div>
            </div>
          </Panel>
        }
        main={
          <Panel title="Chat workbench" eyebrow="conversation">
            <div className="mb-3 flex min-w-0 flex-wrap items-center justify-between gap-2 border-b border-line/70 pb-2">
              <span className="eyebrow text-muted">Run state</span>
              <StatusPill status={streaming ? "running" : "ready"} />
            </div>
            <div className="mb-4 max-h-[64dvh] min-h-[34rem] overflow-auto border-y border-line bg-background/35 p-3 scrollbar-thin">
              {messages.length === 0 ? (
                <EmptyState title="No messages" body="Send a prompt to inspect output and request metrics." />
              ) : (
                <div className="grid gap-4">
                  {messages.map((message) => (
                    <div
                      key={message.id}
                      className={
                        message.role === "user"
                          ? "ml-auto min-w-0 max-w-[94%] overflow-hidden border-l-2 border-accent bg-accent-soft/55 px-4 py-3 text-foreground"
                          : "min-w-0 max-w-full overflow-hidden border-l-2 border-line bg-panel/85 px-4 py-3 text-foreground"
                      }
                    >
                      <p className="mb-3 border-b border-line/60 pb-2 eyebrow text-muted">{message.role === "user" ? "Input" : "Output"}</p>
                      {message.role === "user" && message.attachments?.length ? <AttachmentChips items={message.attachments} /> : null}
                      <RichText content={message.content} />
                      {message.role === "assistant" ? <AnswerSource metrics={message.byte_metrics} /> : null}
                    </div>
                  ))}
                </div>
              )}
            </div>
            <form onSubmit={send} className="sticky bottom-0 grid gap-3 border-t border-line bg-panel/95 pt-3">
              <TextareaField label="Prompt" value={prompt} onChange={(event) => setPrompt(event.target.value)} placeholder="Ask for an answer, code review, table, formula, or operational summary." />
              <AttachmentBar attachments={attachments} setAttachments={setAttachments} disabled={streaming} onPendingChange={setAttachmentsPending} />
              <Button type="submit" busy={streaming} disabled={!prompt.trim() || attachmentsPending} title={attachmentsPending ? "Wait for attachment upload to finish" : undefined}>
                Send
                <Lightning size={18} weight="bold" />
              </Button>
            </form>
            <InlineError message={error} />
            {latestProof ? (
              <div className="mt-4 grid min-w-0 gap-3 overflow-hidden border border-line bg-background/38 p-3">
                <div className="flex min-w-0 flex-wrap items-center justify-between gap-2 border-b border-line/70 pb-2">
                  <p className="eyebrow text-muted">Request metrics</p>
                  <StatusPill status={proofStatusLabel(latestProof)} />
                </div>
                <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
                  <Metric label="Without Byte" value={currency(sessionEvidence.rawCost)} detail="cumulative" />
                  <Metric label="Byte cost" value={currency(sessionEvidence.byteCost)} detail="cumulative" />
                  <Metric label="Savings" value={currency(sessionEvidence.signedSavings)} detail={`${sessionEvidence.savingsPct.toFixed(1)}% saved`} tone={sessionEvidence.signedSavings >= 0 ? "good" : "bad"} />
                  <Metric label="Tokens avoided" value={compactNumber(sessionEvidence.totalTokensSaved)} detail={`${sessionEvidence.requests} request${sessionEvidence.requests === 1 ? "" : "s"}`} />
                </div>
                <ByteProofPanel proof={latestProof} diagnostics={readRecord(latestProof, "triad_evidence") ?? latestProof} />
              </div>
            ) : null}
          </Panel>
        }
      />
    </div>
  );
}

export function CompareView() {
  const [models, setModels] = useState<ProviderModel[]>([]);
  const [model, setModel] = useState("byte-default");
  const [systemPrompt, setSystemPrompt] = useState("You are precise and concise.");
  const [prompt, setPrompt] = useState("");
  const [attachments, setAttachments] = useState<AttachmentRecord[]>([]);
  const [attachmentsPending, setAttachmentsPending] = useState(false);
  // Ready attachment ids accumulated across compare turns (newest first) so every send
  // grounds BOTH lanes on all documents uploaded this conversation, not just the latest.
  const [sessionAttachments, setSessionAttachments] = useState<string[]>([]);
  const [turns, setTurns] = useState<{ id: string; userContent: string; directContent: string; byteContent: string; attachments?: AttachmentRecord[] }[]>([]);
  const [compareMetrics, setCompareMetrics] = useState<CompareMetricState>({});
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [laneErrors, setLaneErrors] = useState<{ direct?: string; byte?: string }>({});
  const [laneRunning, setLaneRunning] = useState<{ direct: boolean; byte: boolean }>({ direct: false, byte: false });
  const proofMetrics = useMemo(() => compareProofMetrics(compareMetrics), [compareMetrics]);
  const compareDiagnostics = useMemo(() => compareDiagnosticsValue(compareMetrics, proofMetrics), [compareMetrics, proofMetrics]);
  const directScrollRef = useRef<HTMLDivElement>(null);
  const byteScrollRef = useRef<HTMLDivElement>(null);
  const [compareHealth, setCompareHealth] = useState<HealthResponse | null>(null);
  const [compareRuntime, setCompareRuntime] = useState<RuntimeResponse | null>(null);

  useEffect(() => {
    let c = false;
    ByteAPI.models.list(true).catch(() => []).then((items) => { if (!c) { setModels(items); setModel(getModelChoice(items)); } });
    Promise.allSettled([ByteAPI.health.check(), ByteAPI.health.runtime()]).then(([h, r]) => {
      if (c) return;
      if (h.status === "fulfilled") setCompareHealth(h.value);
      if (r.status === "fulfilled") setCompareRuntime(r.value);
    });
    return () => { c = true; };
  }, []);

  useEffect(() => {
    if (!running) return;
    const id = setInterval(() => { directScrollRef.current?.scrollTo({ top: directScrollRef.current.scrollHeight }); byteScrollRef.current?.scrollTo({ top: byteScrollRef.current.scrollHeight }); }, 200);
    return () => clearInterval(id);
  }, [running]);

  const run = async (event: FormEvent) => {
    event.preventDefault();
    if (!prompt.trim()) return;
    const content = prompt;
    const readyAttachments = attachments.filter((item) => item.status === "ready");
    // Session-scoped attachments: send the union of every ready id seen this conversation
    // (newest first, deduplicated), so a turn-2 question still carries the turn-1 document.
    const attachmentIds = [...readyAttachments.map((item) => item.id), ...sessionAttachments].filter((id, index, ids) => ids.indexOf(id) === index);
    setSessionAttachments(attachmentIds);
    setPrompt(""); setAttachments([]); setCompareMetrics({}); setLaneErrors({});
    setLaneRunning({ direct: true, byte: true }); setRunning(true); setError(null);
    const prevTurns = [...turns];
    setTurns((prev) => [...prev, { id: crypto.randomUUID(), userContent: content, directContent: "", byteContent: "", attachments: readyAttachments }]);
    // Per-lane transcripts: each lane replays its OWN prior answers (the other lane fills in
    // only when a lane produced nothing, e.g. it errored). `messages` stays the byte-flavored
    // transcript for servers without per-lane support.
    const laneHistory = (assistantText: (turn: (typeof prevTurns)[number]) => string): CompareTurnMessage[] => [
      { role: "system", content: systemPrompt },
      ...prevTurns.flatMap((t): CompareTurnMessage[] => [{ role: "user", content: t.userContent }, { role: "assistant", content: assistantText(t) }]),
      { role: "user", content },
    ];
    const byteMessages = laneHistory((t) => t.byteContent || t.directContent);
    const directMessages = laneHistory((t) => t.directContent || t.byteContent);
    const appendDelta = (field: "directContent" | "byteContent", delta: string) => setTurns((prev) => { const c = [...prev]; const l = c[c.length - 1]; c[c.length - 1] = { ...l, [field]: l[field] + delta }; return c; });
    try {
      const body = { model, messages: byteMessages, direct_messages: directMessages, byte_messages: byteMessages, attachment_ids: attachmentIds } satisfies CompareStreamRequest;
      for await (const item of streamSSE(ByteAPI.compare.streamUrl(), body, getToken())) {
        const parsed = parseDelta(item.data);
        const panelKey = comparePanelKey(parsed.panel);
        if (panelKey === "direct" || panelKey === "byte") {
          if (parsed.started) setLaneRunning((v) => ({ ...v, [panelKey]: true }));
          if (parsed.done) setLaneRunning((v) => ({ ...v, [panelKey]: false }));
        }
        if (parsed.metrics) {
          setCompareMetrics((v) => ({ ...v, latest: parsed.metrics, [panelKey]: parsed.metrics }));
          if (panelKey === "direct" || panelKey === "byte") setLaneRunning((v) => ({ ...v, [panelKey]: false }));
        }
        if (parsed.error) {
          setLaneErrors((v) => ({ ...v, [panelKey === "direct" ? "direct" : "byte"]: parsed.error }));
          if (panelKey === "direct" || panelKey === "byte") setLaneRunning((v) => ({ ...v, [panelKey]: false }));
          continue;
        }
        if (parsed.panel.includes("direct")) appendDelta("directContent", parsed.delta);
        else if (parsed.panel.includes("byte") || parsed.delta) appendDelta("byteContent", parsed.delta);
      }
    } catch (err) {
      setError(asText(err));
    } finally {
      setRunning(false); setLaneRunning({ direct: false, byte: false });
    }
  };

  const chatLane = (key: "direct" | "byte") => {
    const accent = key === "byte";
    return (
      <div className={`min-w-0 overflow-hidden border bg-background/72 ${accent ? "border-accent/35 shadow-[inset_2px_0_0_hsl(var(--accent))]" : "border-line shadow-[inset_2px_0_0_hsl(var(--muted))]"}`}>
        <div className="flex min-w-0 items-center justify-between gap-3 border-b border-line/70 bg-panel/78 px-3 py-2">
          <p className={`eyebrow ${accent ? "text-accent" : "text-muted"}`}>{accent ? "Byte" : "Direct"}</p>
          {laneRunning[key] ? <span className={`h-2 w-2 shrink-0 rounded-full breathe ${accent ? "bg-accent" : "bg-muted"}`} /> : null}
        </div>
        <div ref={accent ? byteScrollRef : directScrollRef} className="max-h-[56dvh] min-h-[34rem] overflow-auto p-3 scrollbar-thin">
          {turns.length === 0 ? <EmptyState title="No messages" body="Send a prompt to compare responses side by side." /> : (
            <div className="grid gap-4">
              {turns.map((turn) => (
                <div key={`${turn.id}-${key[0]}`} className="grid gap-3">
                  <div className={`ml-auto min-w-0 max-w-[94%] overflow-hidden border-l-2 px-4 py-3 ${accent ? "border-accent bg-accent-soft/55" : "border-muted bg-panel/55"}`}>
                    <p className="mb-3 border-b border-line/60 pb-2 eyebrow text-muted">Input</p>
                    {turn.attachments?.length ? <AttachmentChips items={turn.attachments} /> : null}
                    <RichText content={turn.userContent} />
                  </div>
                  <div className="min-w-0 max-w-full overflow-hidden border-l-2 border-line bg-panel/85 px-4 py-3">
                    <p className="mb-3 border-b border-line/60 pb-2 eyebrow text-muted">Output</p>
                    <RichText content={accent ? turn.byteContent : turn.directContent} placeholder="Generating response..." />
                  </div>
                </div>
              ))}
            </div>
          )}
          <InlineError message={laneErrors[key] ?? null} />
        </div>
      </div>
    );
  };

  return (
    <div>
      {pageTitle("Compare", "Side-by-side comparison with context.")}
      <div className="grid gap-4">
        <div className="grid min-w-0 gap-3 xl:grid-cols-[260px_minmax(0,1fr)] 2xl:grid-cols-[280px_minmax(0,1fr)]">
          <div className="min-w-0 xl:sticky xl:top-24 xl:self-start">
            <Panel title="Controls" eyebrow="setup">
              <div className="grid gap-4">
                <SelectField label="Model" helper="Auto uses the routed comparison path." value={model} onChange={(event) => setModel(event.target.value)}>
                  <option value="byte-router/auto">auto route</option>
                  {models.map((item) => <option key={item.id} value={modelRouteValue(item)}>{nativeModelName(item)}</option>)}
                </SelectField>
                <TextareaField label="System" value={systemPrompt} onChange={(event) => setSystemPrompt(event.target.value)} rows={3} />
                <Button variant="outline" className="w-full" onClick={() => { setTurns([]); setCompareMetrics({}); setLaneErrors({}); setError(null); setSessionAttachments([]); }} disabled={running || !turns.length}>
                  Clear conversation
                </Button>
              </div>
            </Panel>
            <section className="mt-3 border border-line bg-panel/90 p-3">
              <p className="mb-2 eyebrow text-muted">runtime</p>
              <div className="grid gap-2 text-sm">
                <div className="flex min-w-0 items-center justify-between gap-3"><span className="text-muted">database</span><StatusPill status={runtimeStatus(compareHealth?.database)} /></div>
                <div className="flex min-w-0 items-center justify-between gap-3"><span className="text-muted">gateway</span><StatusPill status={runtimeStatus(compareHealth?.gateway)} /></div>
                <div className="flex min-w-0 items-center justify-between gap-3"><span className="text-muted">execution</span><StatusPill status={runtimeStatus(compareHealth?.sandbox)} /></div>
                <div className="flex min-w-0 items-center justify-between gap-3"><span className="text-muted">cache</span><StatusPill status={runtimeStatus(compareHealth?.kv_cache)} /></div>
              </div>
            </section>
            {compareRuntime?.modules?.length ? (
              <section className="mt-3 border border-line bg-panel/90 p-3">
                <p className="mb-2 eyebrow text-muted">modules</p>
                <div className="flex flex-wrap gap-1.5">
                  {compareRuntime.modules.slice(0, 8).map((mod) => (
                    <span key={mod} className="border border-line bg-background/55 px-2 py-1 eyebrow text-muted">{mod}</span>
                  ))}
                </div>
              </section>
            ) : null}
          </div>
          <div className="min-w-0">
            <div className="mb-3 grid min-w-0 grid-cols-1 gap-3 md:grid-cols-2">
              {chatLane("direct")}
              {chatLane("byte")}
            </div>
            <form onSubmit={run} className="grid grid-cols-[minmax(0,1fr)_auto] items-end gap-3 border border-line bg-panel/95 p-3">
              <div className="col-span-2"><AttachmentBar attachments={attachments} setAttachments={setAttachments} disabled={running} onPendingChange={setAttachmentsPending} /></div>
              <TextareaField label="Prompt" value={prompt} onChange={(event) => setPrompt(event.target.value)} placeholder="Type a message to compare responses..." rows={2} />
              <Button type="submit" busy={running} disabled={!prompt.trim() || attachmentsPending} title={attachmentsPending ? "Wait for attachment upload to finish" : undefined}>
                Send
                <GitBranch size={18} weight="bold" />
              </Button>
            </form>
            <InlineError message={error} />
          </div>
        </div>
        <RequestMetricsSection proof={proofMetrics} diagnostics={compareDiagnostics} emptyBody="Send a prompt to inspect cost, latency, quality, and route metrics." />
      </div>
    </div>
  );
}

export function CodeView() {
  const [models, setModels] = useState<ProviderModel[]>([]);
  const [model, setModel] = useState("byte-default");
  const [fileName, setFileName] = useState("main.py");
  const [language, setLanguage] = useState("python");
  const [code, setCode] = useState("print('byte route ready')");
  const [task, setTask] = useState("Review this file and suggest the smallest production-safe improvement.");
  const [assistant, setAssistant] = useState("");
  const [executeResult, setExecuteResult] = useState<JsonRecord | null>(null);
  const [codeProof, setCodeProof] = useState<JsonRecord | null>(null);
  const [projects, setProjects] = useState<JsonRecord[]>([]);
  const [running, setRunning] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    const load = async () => {
      const [modelResult, projectResult] = await Promise.allSettled([ByteAPI.models.list(true), ByteAPI.code.projects()]);
      if (!cancelled) {
        const loadedModels = valueOf(modelResult, []);
        setModels(loadedModels);
        setModel(getModelChoice(loadedModels));
        setProjects(valueOf(projectResult, []));
      }
    };
    void load();
    return () => {
      cancelled = true;
    };
  }, []);

  const activePath = useMemo(() => fileName.trim() || (language === "python" ? "main.py" : "main.ts"), [fileName, language]);
  const sandboxFiles: CodeFile[] = useMemo(() => [{ name: activePath, content: code }], [activePath, code]);
  const workspaceFiles = useMemo<Record<string, string>>(() => ({ [activePath]: code }), [activePath, code]);
  const codeLineCount = useMemo(() => Math.max(1, code.replace(/\r\n/g, "\n").split("\n").length), [code]);
  const activeModelLabel = useMemo(() => {
    const selected = models.find((item) => modelRouteValue(item) === model || item.model_id === model || item.byte_alias === model);
    return selected ? nativeModelName(selected) : model;
  }, [model, models]);

  const assist = async () => {
    setAssistant("");
    setCodeProof(null);
    setRunning("assist");
    setError(null);
    try {
      for await (const item of streamSSE(
        ByteAPI.code.assistUrl(),
        {
          model,
          task,
          active_path: activePath,
          content: code,
          files: workspaceFiles,
          selected_paths: [activePath],
        },
        getToken(),
      )) {
        const parsed = parseDelta(item.data);
        if (parsed.error) {
          setError(parsed.error);
          continue;
        }
        if (parsed.metrics) {
          setCodeProof(parsed.metrics);
        }
        setAssistant((value) => value + parsed.delta);
      }
    } catch (err) {
      setError(asText(err));
    } finally {
      setRunning(null);
    }
  };

  const execute = async () => {
    setRunning("execute");
    setError(null);
    try {
      const result = await ByteAPI.code.execute({ language, files: sandboxFiles });
      setExecuteResult(result);
    } catch (err) {
      setError(asText(err));
    } finally {
      setRunning(null);
    }
  };

  const saveProject = async () => {
    setRunning("save");
    try {
      await ByteAPI.code.createProject({ name: activePath.replace(/\.[^.]+$/, ""), language, files: workspaceFiles, active_path: activePath });
      const items = await ByteAPI.code.projects();
      setProjects(items);
    } catch (err) {
      setError(asText(err));
    } finally {
      setRunning(null);
    }
  };

  return (
    <div>
      {pageTitle("Code assist", "Edit source, run assistance, inspect local execution.")}
      <CommandBar label="Workspace">
        <StatusPill status={running ?? (codeProof ? proofStatusLabel(codeProof) : executeResult ? "executed" : "ready")} />
        <span className="font-mono text-xs text-muted">{activePath}</span>
        <span className="font-mono text-xs text-muted">{language}</span>
        <span className="font-mono text-xs text-muted">{codeLineCount} lines</span>
        <span className="min-w-0 truncate text-xs text-muted">{activeModelLabel}</span>
      </CommandBar>
      <SectionGrid>
        <Panel className="xl:col-span-12" title="Command deck" eyebrow="task / route">
          <div className="grid min-w-0 gap-4 lg:grid-cols-[minmax(0,0.72fr)_minmax(0,0.55fr)_minmax(0,1fr)]">
            <Field label="File" value={fileName} onChange={(event) => setFileName(event.target.value)} />
            <Field label="Language" value={language} onChange={(event) => setLanguage(event.target.value)} />
            <SelectField label="Model" value={model} onChange={(event) => setModel(event.target.value)}>
              <option value="byte-default">default route</option>
              {models.map((item) => (
                <option key={item.id} value={modelRouteValue(item)}>
                  {nativeModelName(item)}
                </option>
              ))}
            </SelectField>
            <TextareaField className="lg:col-span-3" label="Task" value={task} onChange={(event) => setTask(event.target.value)} rows={3} />
          </div>
          <div className="mt-4 grid min-w-0 gap-2 sm:grid-cols-3">
            <Button onClick={() => void assist()} busy={running === "assist"} disabled={!task || !code}>
              Run assist
              <Lightning size={18} weight="bold" />
            </Button>
            <Button variant="outline" onClick={() => void execute()} busy={running === "execute"} disabled={!code}>
              Execute
              <ArrowRight size={18} weight="bold" />
            </Button>
            <Button variant="quiet" onClick={() => void saveProject()} busy={running === "save"} disabled={!code}>
              <FloppyDisk size={18} />
              Save project
            </Button>
          </div>
          <div className="mt-3 grid gap-2">
            <InlineError message={error} />
            {error?.toLowerCase().includes("execution needs") ? (
              <Button variant="outline" onClick={() => (window.location.href = "/operations")}>
                Open operations
              </Button>
            ) : null}
          </div>
        </Panel>

        <Panel className="xl:col-span-7" title="Editor" eyebrow="source">
          <div className="overflow-hidden border border-line bg-background/70 shadow-[inset_2px_0_0_hsl(var(--accent))]">
            <div className="flex min-w-0 flex-wrap items-center justify-between gap-2 border-b border-line bg-panel-strong px-3 py-2">
              <div className="flex min-w-0 flex-wrap items-center gap-2">
                <span className="truncate eyebrow text-accent">{activePath}</span>
                <StatusPill status={language} />
              </div>
              <div className="flex min-w-0 flex-wrap items-center justify-end gap-2 eyebrow text-muted">
                <span>{codeLineCount} lines</span>
                <span>{compactNumber(code.length)} chars</span>
              </div>
            </div>
            <textarea
              aria-label="Source"
              value={code}
              onChange={(event) => setCode(event.target.value)}
              spellCheck={false}
              className="focus-ring min-h-[28rem] w-full resize-y border-0 bg-transparent px-4 py-4 font-mono text-sm leading-6 text-foreground outline-none placeholder:text-subtle"
            />
          </div>
        </Panel>

        <Panel className="xl:col-span-5" title="Assistant output" eyebrow="result">
          <div className="grid min-w-0 gap-3">
            <StreamPane title="Assistant" content={assistant} placeholder="Run assist to generate review output." active={running === "assist"} compact accent="byte" />
          </div>
        </Panel>

        <Panel className="xl:col-span-5" title="Request metrics" eyebrow="runtime">
          {codeProof ? <ByteProofPanel proof={codeProof} diagnostics={codeProof} /> : <EmptyState title="No request metrics" body="Run assist to inspect route metrics and quality state." />}
        </Panel>

        <Panel className="xl:col-span-7" title="Local run" eyebrow="execution">
          {executeResult ? <Diagnostics value={executeResult} label="Execution result" /> : <EmptyState title="No execution result" body="Run the current file with the local Byte runner or a configured execution endpoint." />}
        </Panel>
      </SectionGrid>
      <Panel className="mt-4" title="Projects" eyebrow="workspace memory">
        <TraceTable
          rows={projects}
          empty="Saved code projects appear here."
          columns={[
            { key: "name", header: "Name", render: (row) => readString(row, "name") },
            { key: "language", header: "Language", render: (row) => readString(row, "language") },
            { key: "active", header: "Active file", render: (row) => readString(row, "active_path") },
            { key: "updated", header: "Updated", render: (row) => dateTime(readString(row, "updated_at")) },
          ]}
        />
      </Panel>
    </div>
  );
}

export function SandboxView() {
  const [runtimes, setRuntimes] = useState<SandboxRuntime[]>([]);
  const [runs, setRuns] = useState<SandboxRun[]>([]);
  const [profiles, setProfiles] = useState<JsonRecord[]>([]);
  const [language, setLanguage] = useState("python");
  const [version, setVersion] = useState("");
  const [code, setCode] = useState("print('Byte local runner ready')");
  const [stdin, setStdin] = useState("");
  const [args, setArgs] = useState("");
  const [result, setResult] = useState<JsonRecord | null>(null);
  const [profileName, setProfileName] = useState("Python local");
  const [profileSlug, setProfileSlug] = useState("python-local");
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const reload = async () => {
    const [runtimeResult, runResult, profileResult] = await Promise.allSettled([ByteAPI.sandbox.runtimes(), ByteAPI.sandbox.runs(), ByteAPI.sandbox.profiles()]);
    setRuntimes(valueOf(runtimeResult, []));
    setRuns(valueOf(runResult, []));
    setProfiles(valueOf(profileResult, []));
  };

  useEffect(() => {
    let cancelled = false;
    const load = async () => {
      try {
        const runtimeItems = await ByteAPI.sandbox.runtimes();
        if (!cancelled) {
          setRuntimes(runtimeItems);
          if (runtimeItems[0]) {
            setLanguage(runtimeItems[0].language);
            setVersion(runtimeItems[0].version);
          }
        }
        const [runItems, profileItems] = await Promise.all([ByteAPI.sandbox.runs(), ByteAPI.sandbox.profiles()]);
        if (!cancelled) {
          setRuns(runItems);
          setProfiles(profileItems);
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

  const execute = async () => {
    setBusy("execute");
    setError(null);
    try {
      const data = await ByteAPI.code.execute({
        language,
        version: version || undefined,
        files: [{ name: language === "javascript" ? "main.js" : "main.py", content: code }],
        stdin,
        args: args.split(" ").filter(Boolean),
      });
      setResult(data);
      await reload();
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };

  const createProfile = async (event: FormEvent) => {
    event.preventDefault();
    setBusy("profile");
    try {
      await ByteAPI.sandbox.createProfile({ slug: profileSlug, label: profileName, enabled: true });
      await reload();
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };

  return (
    <div>
      {pageTitle("Execution runs", "Local runner, managed endpoint, history.")}
      <SectionGrid>
        <Panel className="xl:col-span-7" title="Run code" eyebrow="execution">
          <div className="grid min-w-0 gap-4 md:grid-cols-2">
            <SelectField label="Language" value={language} onChange={(event) => setLanguage(event.target.value)}>
              {Array.from(new Set(runtimes.map((runtime) => runtime.language))).map((item) => (
                <option key={item} value={item}>{item}</option>
              ))}
              {runtimes.length === 0 ? <option value="python">python</option> : null}
            </SelectField>
            <Field label="Version" value={version} onChange={(event) => setVersion(event.target.value)} placeholder="default" />
          </div>
          <TextareaField className="mt-4" label="Code" value={code} onChange={(event) => setCode(event.target.value)} rows={14} />
          <div className="mt-4 grid min-w-0 gap-4 md:grid-cols-2">
            <Field label="stdin" value={stdin} onChange={(event) => setStdin(event.target.value)} />
            <Field label="args" value={args} onChange={(event) => setArgs(event.target.value)} helper="Space separated." />
          </div>
          <Button className="mt-4" onClick={() => void execute()} busy={busy === "execute"}>
            Execute code
          </Button>
          <InlineError message={error} />
        </Panel>
        <Panel className="xl:col-span-5" title="Output" eyebrow="result">
          {result ? <Diagnostics value={result} label="Run output" /> : <EmptyState title="No run output" body="Execute code to inspect the run result." />}
        </Panel>
        <Panel className="xl:col-span-5" title="Profile setup" eyebrow="operator">
          <form onSubmit={createProfile} className="grid gap-4">
            <Field label="Profile slug" value={profileSlug} onChange={(event) => setProfileSlug(event.target.value)} />
            <Field label="Profile name" value={profileName} onChange={(event) => setProfileName(event.target.value)} />
            <Button variant="outline" type="submit" busy={busy === "profile"}>Create profile</Button>
          </form>
        </Panel>
        <Panel className="xl:col-span-7" title="Run history" eyebrow="recent">
          <DataTable
            rows={runs}
            empty="Execution runs appear here after code is run."
            columns={[
              { key: "id", header: "Run", render: (row) => <span className="font-mono text-xs">{row.id.slice(0, 10)}</span> },
              { key: "language", header: "Runtime", render: (row) => `${row.language} ${row.version}` },
              { key: "status", header: "Status", render: (row) => <StatusPill status={row.status} /> },
              { key: "latency", header: "Latency", render: (row) => ms(row.latency_ms) },
            ]}
          />
        </Panel>
        <Panel className="xl:col-span-12" title="Available profiles" eyebrow="catalog">
          <Diagnostics value={{ runtimes, profiles }} />
        </Panel>
      </SectionGrid>
    </div>
  );
}

// Shared optimization actions for the views that expose preset/layer controls
// (OptimizationsView and SettingsView). Each action marks the control busy,
// patches the optimization settings, reloads the view, and surfaces errors.
function makeOptimizationActions({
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

export function OptimizationsView() {
  const [overview, setOverview] = useState<OptimizationsResponse | null>(null);
  const [benchmarks, setBenchmarks] = useState<JsonRecord[]>([]);
  const [profile, setProfile] = useState<JsonRecord | null>(null);
  const [benchmarkSuite, setBenchmarkSuite] = useState("client-evidence");
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const reload = async () => {
    const [overviewResult, benchmarkResult, profileResult] = await Promise.allSettled([
      ByteAPI.optimizations.overview(),
      ByteAPI.optimizations.benchmarks(),
      ByteAPI.optimizations.profile(),
    ]);
    setOverview(valueOf(overviewResult, null));
    setBenchmarks(valueOf(benchmarkResult, []));
    setProfile(valueOf(profileResult, null));
    const rejected = [overviewResult, benchmarkResult, profileResult].find((result) => result.status === "rejected") as PromiseRejectedResult | undefined;
    setError(rejected ? asText(rejected.reason) : null);
  };

  useEffect(() => {
    let cancelled = false;
    const load = async () => {
      try {
        const [overviewData, benchmarkData, profileData] = await Promise.all([
          ByteAPI.optimizations.overview(),
          ByteAPI.optimizations.benchmarks(),
          ByteAPI.optimizations.profile(),
        ]);
        if (!cancelled) {
          setOverview(overviewData);
          setBenchmarks(benchmarkData);
          setProfile(profileData);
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

  const { applyPreset, updateLayer } = makeOptimizationActions({
    update: ByteAPI.optimizations.update,
    reload,
    setBusy,
    setError,
  });

  const benchmark = async () => {
    setBusy("benchmark");
    try {
      await ByteAPI.optimizations.benchmark({ suite: benchmarkSuite, replicates: 3, sample_prompts: ["Summarize this customer request.", "Generate a code patch plan."] });
      await reload();
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };
  const summary = overview?.summary as JsonRecord | undefined;
  const presetModeGates = (Array.isArray(overview?.preset_mode_gates)
    ? overview?.preset_mode_gates
    : Array.isArray(summary?.preset_mode_gates)
      ? summary?.preset_mode_gates
      : []) as JsonRecord[];
  const byteMethods = (overview?.byte_methods || summary?.byte_methods || {}) as JsonRecord;

  return (
    <div>
      {pageTitle("Outcome controls.", "Canonical actions, evidence states, calibration.")}
      <SectionGrid>
        <Panel className="xl:col-span-12" title="Optimization preset" eyebrow="simple control">
          <div className="grid gap-4 lg:grid-cols-[1.2fr_0.8fr]">
            <div className="grid min-w-0 gap-3 md:grid-cols-2 xl:grid-cols-4">
              {OPTIMIZATION_PRESETS.map((preset) => {
                const selected = activePreset(overview?.settings) === preset.key;
                return (
                  <button
                    key={preset.key}
                    type="button"
                    onClick={() => void applyPreset(preset)}
                    className={`focus-ring min-w-0 overflow-hidden border p-3 text-left transition duration-200 active:translate-y-px ${selected ? "border-accent bg-accent-soft text-accent" : "border-line bg-background/45 text-foreground hover:border-accent/50"}`}
                  >
                    <div className="flex min-w-0 flex-wrap items-center justify-between gap-2">
                      <h3 className="min-w-0 break-words text-sm font-semibold">{preset.title}</h3>
                      <StatusPill status={busy === preset.key ? "saving" : selected ? "selected" : "available"} />
                    </div>
                    <p className="mt-3 min-w-0 break-words text-xs leading-5 text-muted">{preset.body}</p>
                  </button>
                );
              })}
            </div>
            <div className="grid gap-3 border border-line bg-background/45 p-3">
              <div className="flex items-center gap-2">
                <SlidersHorizontal size={18} className="text-accent" />
                <p className="text-sm font-semibold text-foreground">Current state</p>
              </div>
              <StatusRows rows={[{ label: "Preset", status: activePreset(overview?.settings) }, { label: "Cache mode", status: readString(overview?.settings, "cache_mode", "hybrid") }, { label: "Active runtime actions", status: compactNumber(readNumber(summary, "active_layers")) }, { label: "Needs setup", status: compactNumber(readNumber(summary, "needs_setup")) }, { label: "Dominance gate", status: displayState(readString(summary, "dominance_gate_status", "not measured")), detail: "Requires same-model and multi-model pass." }, { label: "Byte methods", status: compactNumber(readNumber(byteMethods, "total_methods")), detail: `${compactNumber(readNumber(byteMethods, "implemented_methods"))} implemented` }]} />
            </div>
          </div>
        </Panel>

        <Panel className="xl:col-span-8" title="Layer readiness" eyebrow="status">
          <div className="grid gap-4">
            {(overview?.groups?.length ? overview.groups : [{ key: "all", title: "All", layers: overview?.layers ?? [] }]).map((group) => (
              <div key={group.key} className="min-w-0 overflow-hidden border border-line bg-background/45 p-3">
                <div className="mb-3 flex min-w-0 flex-wrap items-center justify-between gap-2">
                  <h3 className="min-w-0 break-words text-sm font-semibold text-foreground">{group.title}</h3>
                  <StatusPill status={`${enabledLayerCount(group.layers)} on`} />
                </div>
                <StatusRows rows={group.layers.map((layer) => ({ label: layer.title, status: layerStatusLabel(layer.status), detail: layerDetail(layer) }))} />
              </div>
            ))}
            {!overview ? <EmptyState title="Runtime data unavailable" body="Start the API and reload to inspect configured runtime controls." /> : null}
            <details className="border border-line bg-background/45 p-3">
              <summary className="cursor-pointer eyebrow">Advanced runtime controls</summary>
              <div className="mt-3 grid gap-2">
                {(overview?.layers ?? []).map((layer) => {
                  const setupAction = layerSetupAction(layer);
                  return (
                    <div key={layer.key} className="grid gap-3 border border-line bg-panel px-3 py-3 md:grid-cols-[1fr_auto] md:items-center">
                      <div>
                        <div className="flex flex-wrap items-center gap-2">
                          <h4 className="font-medium text-foreground">{layer.title}</h4>
                          <StatusPill status={layerStatusLabel(layer.status)} />
                          <InfoHint label={layerHelp(layer)} />
                        </div>
                        <p className="mt-1 text-xs leading-5 text-muted">{layerDetail(layer)}</p>
                        {layerEvidence(layer) ? <p className="mt-1 text-xs leading-5 text-subtle">{layerEvidence(layer)}</p> : null}
                      </div>
                      <div className="flex flex-wrap items-center justify-end gap-3">
                        {busy === layer.key ? <StatusPill status="saving" /> : null}
                        {layerNeedsSetup(layer) ? (
                          <Button variant="outline" onClick={() => (window.location.href = setupAction.href)}>
                            {setupAction.label}
                          </Button>
                        ) : null}
                        {layer.managed_by === "platform" ? (
                          <span className="rounded-full border border-line bg-panel px-2.5 py-1 text-[11px] font-medium text-muted">Platform managed</span>
                        ) : (
                          <Switch checked={layer.enabled} disabled={layerToggleBlocked(layer)} label={layer.enabled ? "on" : "off"} onChange={(checked) => void updateLayer(layer.key, checked)} />
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            </details>
          </div>
          <InlineError message={error} />
        </Panel>

        <Panel className="xl:col-span-4" title="Benchmark run" eyebrow="measurement">
          <div className="grid gap-4">
            <Field label="Benchmark name" value={benchmarkSuite} onChange={(event) => setBenchmarkSuite(event.target.value)} helper="Runs against the enabled workspace route." />
            <Button onClick={() => void benchmark()} busy={busy === "benchmark"}>
              Run benchmark
              <ShieldCheck size={18} weight="bold" />
            </Button>
            <StatusRows rows={[{ label: "Auto pair", status: overview?.auto_pair ?? "checking", detail: "Ready means two priced models are available for routed comparison." }, { label: "Quality guard", status: displayState(readString(summary, "quality_guard_state", "not measured")) }, { label: "Dominance gate", status: displayState(readString(summary, "dominance_gate_status", "not measured")), detail: `same ${readString(summary, "same_model_gate_passed", "false") === "true" ? "passed" : "not passed"} / multi ${readString(summary, "multi_model_gate_passed", "false") === "true" ? "passed" : "not passed"}` }, { label: "Targets", status: `${readNumber(summary, "dominance_gate_cost_reduction_pct").toFixed(1)}% cost / ${readNumber(summary, "dominance_gate_latency_reduction_pct").toFixed(1)}% latency / ${readNumber(summary, "dominance_gate_accuracy_lift_pct").toFixed(1)}% accuracy` }]} />
          </div>
        </Panel>

        <Panel className="xl:col-span-4" title="Preset gates" eyebrow="same + routed">
          {presetModeGates.length ? (
            <StatusRows
              rows={presetModeGates.map((gate) => ({
                label: `${displayState(readString(gate, "preset", "preset"))} / ${displayState(readString(gate, "execution_mode", "mode"))}`,
                status: displayState(readString(gate, "status", readString(gate, "passed") === "true" ? "passed" : "failed")),
                detail: `${readNumber(gate, "cost_reduction_pct").toFixed(1)}% cost, ${readNumber(gate, "latency_reduction_pct").toFixed(1)}% latency, ${readNumber(gate, "accuracy_lift_pct").toFixed(1)}% accuracy`,
              }))}
            />
          ) : (
            <EmptyState title="No preset gate yet" body="Run the benchmark to see pass/fail for balanced, max savings, and lowest latency in same-model and routed modes." />
          )}
        </Panel>

        <Panel className="xl:col-span-6" title="Work reuse" eyebrow="measurements">
          {profile ? (
            <StatusRows
              rows={[
                { label: "Work reused", status: compactNumber(readNumber(profile, "claims_reused")), detail: "Verified claims reused across requests." },
                { label: "Work regenerated", status: compactNumber(readNumber(profile, "claims_generated")), detail: "Claims generated for fresh or invalidated work." },
                { label: "Verifier state", status: readString(profile, "verification_status", "not measured") },
                { label: "Triad wins", status: compactNumber(readNumber(profile, "triad_wins")), detail: "Requests where accuracy held, cost moved down, and latency moved down." },
                { label: "No opportunity", status: compactNumber(readNumber(profile, "triad_no_opportunity")), detail: "Requests Byte passed through without claiming savings." },
              ]}
            />
          ) : (
            <EmptyState title="Profile unavailable" body="Run traffic or a benchmark to populate this view." />
          )}
          {profile ? <div className="mt-4"><Diagnostics value={profile} label="Profile diagnostics" /></div> : null}
        </Panel>
        <Panel className="xl:col-span-6" title="Benchmarks" eyebrow="history">
          <DataTable
            rows={benchmarks}
            empty="Benchmark runs appear here."
            columns={[
              { key: "suite", header: "Suite", render: (row) => readString(row, "suite") },
              { key: "status", header: "Status", render: (row) => <StatusPill status={readString(row, "status", "checking")} /> },
              { key: "samples", header: "Samples", render: (row) => compactNumber(readNumber(row, "sample_count")) },
              { key: "gate", header: "Gate", render: (row) => `${readNumber(readRecord(row, "metrics") ?? undefined, "cost_reduction_pct").toFixed(1)} / ${readNumber(readRecord(row, "metrics") ?? undefined, "latency_reduction_pct").toFixed(1)} / ${readNumber(readRecord(row, "metrics") ?? undefined, "accuracy_lift_pct").toFixed(1)}%` },
              { key: "created", header: "Created", render: (row) => dateTime(readString(row, "created_at")) },
            ]}
          />
        </Panel>
      </SectionGrid>
    </div>
  );
}

export function SettingsView() {
  const [account, setAccount] = useState<JsonRecord | null>(null);
  const [connections, setConnections] = useState<ModelConnection[]>([]);
  const [models, setModels] = useState<ProviderModel[]>([]);
  const [keys, setKeys] = useState<ApiKeyRecord[]>([]);
  const [overview, setOverview] = useState<OptimizationsResponse | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [mediaOptions, setMediaOptions] = useState<MediaOptimizationsResponse | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [members, setMembers] = useState<JsonRecord[]>([]);
  const [sessions, setSessions] = useState<JsonRecord[]>([]);
  const [mfa, setMfa] = useState<{ secret: string; otpauth_uri: string } | null>(null);
  const [mfaCode, setMfaCode] = useState("");
  const [retention, setRetention] = useState("");

  const reloadSecurity = async () => {
    const [memberResult, sessionResult] = await Promise.allSettled([ByteAPI.users.list(), ByteAPI.security.sessions()]);
    setMembers(valueOf(memberResult, []) as unknown as JsonRecord[]);
    setSessions(valueOf(sessionResult, []) as unknown as JsonRecord[]);
  };

  const reload = async () => {
    const [accountResult, connectionResult, modelResult, keyResult, optimizationResult, healthResult, mediaResult] = await Promise.allSettled([
      ByteAPI.auth.me(),
      ByteAPI.modelConnections.list(),
      ByteAPI.models.list(),
      ByteAPI.keys.list(),
      ByteAPI.optimizations.overview(),
      ByteAPI.health.check(),
      ByteAPI.media.optimizations(),
    ]);
    setAccount(valueOf(accountResult, null) as unknown as JsonRecord | null);
    setConnections(valueOf(connectionResult, []));
    setModels(valueOf(modelResult, []));
    setKeys(valueOf(keyResult, []));
    setOverview(valueOf(optimizationResult, null));
    setHealth(valueOf(healthResult, null));
    setMediaOptions(valueOf(mediaResult, null) as unknown as MediaOptimizationsResponse | null);
    const rejected = [accountResult, connectionResult, modelResult, keyResult, optimizationResult, healthResult, mediaResult].find((result) => result.status === "rejected") as PromiseRejectedResult | undefined;
    setError(rejected ? asText(rejected.reason) : null);
  };

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void reload();
      void reloadSecurity();
    }, 0);
    return () => window.clearTimeout(timer);
  }, []);

  const { applyPreset, updateLayer } = makeOptimizationActions({
    update: ByteAPI.optimizations.update,
    reload,
    setBusy,
    setError,
  });

  const clearChatHistory = async () => {
    if (!window.confirm("Clear every chat session and stored chat evidence for this account?")) return;
    setBusy("clear-chat-history");
    setError(null);
    try {
      await ByteAPI.chat.clearHistory();
      await reload();
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };

  const clearMemory = async () => {
    if (!window.confirm("Clear persisted session memory for this account? Chat sessions and request history stay available.")) return;
    setBusy("clear-session-memory");
    setError(null);
    try {
      await ByteAPI.account.clearMemory();
      await reload();
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };

  const resetWorkspace = async () => {
    if (!window.confirm("Reset local workspace data for this account? Sign-in stays active, but requests, cache, keys, model setup, jobs, projects, and chat history are cleared.")) return;
    setBusy("reset-workspace");
    setError(null);
    try {
      await ByteAPI.account.reset();
      await reload();
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };

  const updateMediaPipeline = async (enabled: boolean) => {
    setBusy("media-pipeline");
    setError(null);
    try {
      // Opt-out is sticky ("off"); opt-in returns to the default "unset" so
      // the org follows whatever the global kill switch says (currently on).
      const desired = enabled ? "unset" : "off";
      await ByteAPI.media.updateOptimizations({ media_pipeline_override: desired });
      await reload();
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };

  const runSecurity = async (id: string, action: () => Promise<unknown>, refresh = true) => {
    setBusy(id);
    setError(null);
    try {
      await action();
      if (refresh) await reloadSecurity();
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };

  const changeMemberRole = (memberId: string, role: string) =>
    runSecurity(`role-${memberId}`, () => ByteAPI.users.setRole(memberId, role));

  const revokeOneSession = (sessionId: string) =>
    runSecurity(`session-${sessionId}`, () => ByteAPI.security.revokeSession(sessionId));

  const enrollMfa = () =>
    runSecurity("mfa-enroll", async () => setMfa(await ByteAPI.security.mfaEnroll()), false);

  const verifyMfa = () =>
    runSecurity("mfa-verify", async () => {
      await ByteAPI.security.mfaVerify(mfaCode.trim());
      setMfa(null);
      setMfaCode("");
    }, false);

  const saveRetention = () =>
    runSecurity("retention", () => ByteAPI.security.setRetention(Math.max(0, Number.parseInt(retention || "0", 10) || 0)), false);

  const exportAccount = () =>
    runSecurity("export", async () => {
      const data = await ByteAPI.security.exportData();
      const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = "byte-account-export.json";
      anchor.click();
      URL.revokeObjectURL(url);
    }, false);

  const org = isRecord(account?.["org"]) ? account["org"] : null;
  const user = isRecord(account?.["user"]) ? account["user"] : null;
  const currentRole = readString(user, "role", "member");
  const isOwner = currentRole === "owner";
  const isManager = currentRole === "owner" || currentRole === "admin";
  const roleOptions = isOwner ? ["owner", "admin", "member", "billing", "viewer"] : ["admin", "member", "billing", "viewer"];
  const enabledModels = models.filter((item) => item.enabled).length;
  const pricedModels = models.filter((item) => item.pricing_status === "verified").length;
  const activeKeys = keys.filter((item) => item.active).length;
  const settingsSummary = overview?.summary as JsonRecord | undefined;
  const settingsPresetModeGates = (Array.isArray(overview?.preset_mode_gates)
    ? overview?.preset_mode_gates
    : Array.isArray(settingsSummary?.preset_mode_gates)
      ? settingsSummary?.preset_mode_gates
      : []) as JsonRecord[];

  return (
    <div>
      {pageTitle("Settings", "Workspace, access, keys, controls.")}
      <CommandBar label="Quick access">
        <a href="/setup" className="text-xs font-medium text-foreground hover:text-accent">Setup access</a>
        <a href="/models" className="text-xs font-medium text-foreground hover:text-accent">Manage models</a>
        <a href="/operations" className="text-xs font-medium text-foreground hover:text-accent">Operations</a>
      </CommandBar>
      <SectionGrid>
        <Panel className="xl:col-span-4" title="Workspace" eyebrow="account">
          <SignalRow label="Workspace" value={readString(org, "name", "local workspace")} detail={readString(user, "email", "")} />
          <SignalRow label="Plan" value={readString(org, "plan", "free")} />
          <SignalRow label="API readiness" status={health?.status ?? "checking"} detail="Optional modules report their own status in Operations." />
        </Panel>

        <Panel className="xl:col-span-4" title="Model access" eyebrow="connections">
          <SignalRow label="Connections" value={compactNumber(connections.length)} detail={connections.length ? "Provider access is configured." : "Add model access in Setup."} />
          <SignalRow label="Enabled models" value={compactNumber(enabledModels)} detail={`${pricedModels} priced models available`} />
          <SignalRow label="Compare mode" status={enabledModels > 1 && pricedModels > 1 ? "routed ready" : enabledModels > 0 ? "same-model ready" : "needs setup"} />
          <div className="mt-4 flex flex-wrap gap-3">
            <Button variant="outline" onClick={() => (window.location.href = "/setup")}>Setup access</Button>
            <Button variant="quiet" onClick={() => (window.location.href = "/models")}>Manage models</Button>
          </div>
        </Panel>

        <Panel className="xl:col-span-4" title="Byte key" eyebrow="client access">
          <SignalRow label="Active keys" value={compactNumber(activeKeys)} detail={activeKeys ? "Client key is ready." : "Create a Byte key before external API calls."} />
          <SignalRow label="Last key count" value={compactNumber(keys.length)} />
          <Button className="mt-4" variant="outline" onClick={() => (window.location.href = "/keys")}>
            <Key size={18} />
            Open keys
          </Button>
        </Panel>

        <Panel className="xl:col-span-12" title="Data controls" eyebrow="local account">
          <div className="grid min-w-0 gap-3 lg:grid-cols-[minmax(0,1fr)_auto_auto_auto] lg:items-center">
            <div className="min-w-0">
              <SignalRow label="Local reset" value="available" detail="Clear chat history, session memory, or all workspace data without leaving Settings." />
            </div>
            <Button variant="outline" onClick={() => void clearChatHistory()} busy={busy === "clear-chat-history"}>
              Clear chat history
            </Button>
            <Button variant="outline" onClick={() => void clearMemory()} busy={busy === "clear-session-memory"}>
              Clear memory
            </Button>
            <Button variant="danger" onClick={() => void resetWorkspace()} busy={busy === "reset-workspace"}>
              Reset workspace
            </Button>
          </div>
        </Panel>

        <Panel className="xl:col-span-6" title="Team" eyebrow="members & roles">
          {members.length === 0 ? (
            <EmptyState
              title={isManager ? "Just you so far" : "Members are managed by an admin"}
              body={isManager ? "Teammates who sign in appear here. Assign each a role." : "Ask an owner or admin to change roles."}
            />
          ) : (
            <div className="grid gap-2">
              {members.map((member) => {
                const memberId = readString(member, "id", "");
                const memberRole = readString(member, "role", "member");
                return (
                  <div key={memberId} className="grid min-w-0 grid-cols-[minmax(0,1fr)_auto] items-center gap-3 border border-line bg-background/45 px-3 py-2.5">
                    <div className="min-w-0">
                      <p className="truncate text-sm font-medium text-foreground">{readString(member, "email", memberId)}</p>
                      <p className="text-xs text-muted">
                        {Boolean(member["google_linked"]) ? "Google · " : ""}
                        {Boolean(member["mfa_enabled"]) ? "MFA on" : "MFA off"}
                      </p>
                    </div>
                    {isManager ? (
                      <select
                        aria-label={`Role for ${readString(member, "email", memberId)}`}
                        value={memberRole}
                        disabled={busy === `role-${memberId}`}
                        onChange={(event) => void changeMemberRole(memberId, event.target.value)}
                        className="focus-ring h-9 border border-line bg-background/72 px-2 text-xs text-foreground"
                      >
                        {roleOptions.map((option) => (
                          <option key={option} value={option}>
                            {option}
                          </option>
                        ))}
                      </select>
                    ) : (
                      <span className="text-xs font-medium text-muted">{memberRole}</span>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </Panel>

        <Panel className="xl:col-span-6" title="Security" eyebrow="MFA & sessions">
          <SignalRow label="Two-factor (TOTP)" value={mfa ? "enrolling" : "manage"} detail="Add an authenticator app for a second factor." />
          {mfa ? (
            <div className="mt-3 border border-accent/40 bg-accent-soft p-3">
              <p className="text-xs text-muted">Add this secret to your authenticator, then enter the 6-digit code.</p>
              <code className="mt-2 block break-all font-mono text-sm text-foreground">{mfa.secret}</code>
              <div className="mt-3 flex flex-wrap items-end gap-2">
                <Field label="Code" value={mfaCode} onChange={(event) => setMfaCode(event.target.value)} placeholder="123456" inputMode="numeric" />
                <Button onClick={() => void verifyMfa()} busy={busy === "mfa-verify"} disabled={mfaCode.trim().length < 6}>
                  Verify
                </Button>
              </div>
            </div>
          ) : (
            <Button className="mt-3" variant="outline" onClick={() => void enrollMfa()} busy={busy === "mfa-enroll"}>
              <ShieldCheck size={18} />
              Set up two-factor
            </Button>
          )}
          <div className="mt-5">
            <SignalRow label="Active sessions" value={compactNumber(sessions.length)} detail="Sign-in sessions for this account." />
            <div className="mt-2 grid gap-2">
              {sessions.map((session) => {
                const sessionId = readString(session, "id", "");
                return (
                  <div key={sessionId} className="grid min-w-0 grid-cols-[minmax(0,1fr)_auto] items-center gap-3 border border-line bg-background/45 px-3 py-2">
                    <div className="min-w-0">
                      <p className="truncate text-xs text-foreground">{readString(session, "client_name", "") || readString(session, "user_agent", "session")}</p>
                      <p className="truncate text-xs text-muted">{readString(session, "ip_address", "—")}</p>
                    </div>
                    <Button variant="quiet" onClick={() => void revokeOneSession(sessionId)} busy={busy === `session-${sessionId}`}>
                      Revoke
                    </Button>
                  </div>
                );
              })}
            </div>
          </div>
        </Panel>

        <Panel className="xl:col-span-12" title="Data & privacy" eyebrow="GDPR">
          <div className="grid min-w-0 gap-3 lg:grid-cols-[minmax(0,1fr)_auto_auto] lg:items-center">
            <div className="min-w-0">
              <SignalRow label="Export your data" value="JSON" detail="Download your profile, workspace, and chat history." />
            </div>
            {isManager ? (
              <div className="flex items-end gap-2">
                <Field label="Retention (days, 0 = keep)" value={retention} onChange={(event) => setRetention(event.target.value)} placeholder="0" inputMode="numeric" />
                <Button variant="outline" onClick={() => void saveRetention()} busy={busy === "retention"}>
                  Save
                </Button>
              </div>
            ) : null}
            <Button variant="outline" onClick={() => void exportAccount()} busy={busy === "export"}>
              <FileText size={18} />
              Export
            </Button>
          </div>
        </Panel>

        <Panel className="xl:col-span-12" title="Media pipeline" eyebrow="audio + video">
          <div className="grid min-w-0 gap-3 lg:grid-cols-[minmax(0,1fr)_auto] lg:items-center">
            <div className="min-w-0">
              <SignalRow
                label="Audio + video routing"
                status={mediaOptions ? (mediaOptions.media_pipeline_override === "off" ? "off" : "on") : "loading"}
                detail="Byte routes audio and video through your wired native providers with silence-gating, fingerprint caching, scene segmentation, and dominance probes. Turn off to use the legacy local Whisper path for transcription."
              />
            </div>
            <Switch
              checked={mediaOptions ? mediaOptions.media_pipeline_override !== "off" : true}
              disabled={busy === "media-pipeline" || mediaOptions === null}
              label={mediaOptions && mediaOptions.media_pipeline_override !== "off" ? "on" : "off"}
              onChange={(checked) => void updateMediaPipeline(checked)}
            />
          </div>
        </Panel>

        <Panel className="xl:col-span-12" title="Optimization preset" eyebrow="default behavior">
          <div className="grid min-w-0 gap-3 md:grid-cols-2 xl:grid-cols-4">
            {OPTIMIZATION_PRESETS.map((preset) => {
              const selected = activePreset(overview?.settings) === preset.key;
              return (
                <button
                  key={preset.key}
                  type="button"
                  onClick={() => void applyPreset(preset)}
                  className={`focus-ring min-w-0 overflow-hidden border p-3 text-left transition duration-200 active:translate-y-px ${selected ? "border-accent bg-accent-soft text-accent" : "border-line bg-background/45 text-foreground hover:border-accent/50"}`}
                >
                  <div className="flex min-w-0 flex-wrap items-center justify-between gap-2">
                    <h3 className="min-w-0 break-words text-sm font-semibold">{preset.title}</h3>
                    <StatusPill status={busy === preset.key ? "saving" : selected ? "selected" : "available"} />
                  </div>
                  <p className="mt-3 min-w-0 break-words text-xs leading-5 text-muted">{preset.body}</p>
                </button>
              );
            })}
          </div>
          <div className="mt-4">
            {settingsPresetModeGates.length ? (
              <StatusRows
                rows={settingsPresetModeGates.map((gate) => ({
                  label: `${displayState(readString(gate, "preset", "preset"))} / ${displayState(readString(gate, "execution_mode", "mode"))}`,
                  status: displayState(readString(gate, "status", readString(gate, "passed") === "true" ? "passed" : "failed")),
                  detail: `${readNumber(gate, "cost_reduction_pct").toFixed(1)}% cost, ${readNumber(gate, "latency_reduction_pct").toFixed(1)}% latency, ${readNumber(gate, "accuracy_lift_pct").toFixed(1)}% accuracy`,
                }))}
              />
            ) : (
              <EmptyState title="No preset gate yet" body="Run the optimization benchmark to show same-model and routed pass/fail here." />
            )}
          </div>
        </Panel>

        <Panel className="xl:col-span-12" title="Advanced controls" eyebrow="runtime">
          <details className="border border-line bg-background/45 p-3">
            <summary className="cursor-pointer eyebrow">Show wired runtime controls</summary>
            <div className="mt-3 grid min-w-0 gap-3 lg:grid-cols-2">
              {(overview?.layers ?? []).map((layer) => {
                const setupAction = layerSetupAction(layer);
                return (
                  <div key={layer.key} className="grid min-w-0 gap-3 border border-line bg-panel px-3 py-3 sm:grid-cols-[minmax(0,1fr)_auto] sm:items-center">
                    <div className="min-w-0">
                      <div className="flex min-w-0 flex-wrap items-center gap-2">
                        <h4 className="min-w-0 break-words text-sm font-semibold text-foreground">{layer.title}</h4>
                        <StatusPill status={layerStatusLabel(layer.status)} />
                        <InfoHint label={layerHelp(layer)} />
                      </div>
                      <p className="mt-1 text-xs leading-5 text-muted">{layerDetail(layer)}</p>
                      {layerEvidence(layer) ? <p className="mt-1 text-xs leading-5 text-subtle">{layerEvidence(layer)}</p> : null}
                    </div>
                    <div className="flex flex-wrap items-center justify-end gap-3">
                      {layerNeedsSetup(layer) ? (
                        <Button variant="outline" onClick={() => (window.location.href = setupAction.href)}>
                          {setupAction.label}
                        </Button>
                      ) : null}
                      {layer.managed_by === "platform" ? (
                        <span className="rounded-full border border-line bg-panel px-2.5 py-1 text-[11px] font-medium text-muted">Platform managed</span>
                      ) : (
                        <Switch checked={layer.enabled} disabled={layerToggleBlocked(layer)} label={layer.enabled ? "on" : "off"} onChange={(checked) => void updateLayer(layer.key, checked)} />
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </details>
          <InlineError message={error} />
        </Panel>
      </SectionGrid>
    </div>
  );
}

export function RequestsView() {
  const [data, setData] = useState<RequestListResponse | null>(null);
  const [selected, setSelected] = useState<JsonRecord | null>(null);
  const [status, setStatus] = useState("");
  const [model, setModel] = useState("");
  const [page, setPage] = useState(1);
  const [error, setError] = useState<string | null>(null);

  const load = async (nextPage = page) => {
    const params: Record<string, string> = { page: String(nextPage), limit: "20" };
    if (status) params.status = status;
    if (model) params.model = model;
    try {
      const response = await ByteAPI.requests.list(params);
      setData(response);
      setPage(nextPage);
      setError(null);
    } catch (err) {
      setError(asText(err));
    }
  };

  useEffect(() => {
    let cancelled = false;
    const run = async () => {
      try {
        const response = await ByteAPI.requests.list({ page: "1", limit: "20" });
        if (!cancelled) setData(response);
      } catch (err) {
        if (!cancelled) setError(asText(err));
      }
    };
    void run();
    return () => {
      cancelled = true;
    };
  }, []);

  const detail = async (id: string) => {
    try {
      const response = await ByteAPI.requests.detail(id);
      setSelected(response);
    } catch (err) {
      setError(asText(err));
    }
  };

  const rows = data?.requests ?? [];

  return (
    <div>
      {pageTitle("Request log", "Traffic, payloads, runtime states.")}
      <CommandBar label="Trace explorer">
        <span className="text-xs font-medium text-foreground">{compactNumber(data?.total ?? 0)} requests</span>
        <span className="text-xs text-muted">Select a row to inspect route evidence and diagnostics.</span>
      </CommandBar>
      <SectionGrid>
        <Panel className="xl:col-span-3" title="Filters" eyebrow="request log">
          <div className="grid gap-4">
            <SelectField label="Status" value={status} onChange={(event) => setStatus(event.target.value)}>
              <option value="">all</option>
              {["pending", "running", "success", "error", "timeout"].map((item) => <option key={item} value={item}>{item}</option>)}
            </SelectField>
            <Field label="Model contains" value={model} onChange={(event) => setModel(event.target.value)} />
            <Button onClick={() => void load(1)}>
              Apply filters
              <MagnifyingGlass size={18} weight="bold" />
            </Button>
            <InlineError message={error} />
          </div>
        </Panel>
        <Panel className="xl:col-span-9" title="Requests" eyebrow={`${data?.total ?? 0} total`}>
          <TraceTable
            rows={rows}
            empty="Traffic appears after chat, compare, code, or compatible API requests run."
            rowKey={(row) => row.id}
            selectedKey={readString(selected, "id")}
            onRowClick={(row) => void detail(row.id)}
            columns={[
              { key: "id", header: "ID", render: (row: RequestSummary) => <button className="font-mono text-xs text-accent" onClick={() => void detail(row.id)}>{row.id.slice(0, 12)}</button> },
              { key: "status", header: "Status", render: (row) => <StatusPill status={row.status} /> },
              { key: "model", header: "Model", render: (row) => row.model ?? "not recorded" },
              { key: "proof", header: "Evidence", render: (row) => <StatusPill status={row.opportunity_state || (row.triad_win ? "Won" : row.triad_state || "not measured")} /> },
              { key: "method", header: "Method", render: (row) => row.method_family ? displayState(row.method_family) : "not measured" },
              { key: "latency", header: "Latency", align: "right", render: (row) => ms(row.latency_ms) },
              { key: "cost", header: "Cost", align: "right", render: (row) => currency(row.cost_usd) },
              { key: "time", header: "Time", render: (row) => dateTime(row.created_at) },
            ]}
          />
          <div className="mt-4 flex gap-3">
            <Button variant="outline" disabled={page <= 1} onClick={() => void load(page - 1)}>Previous</Button>
            <Button variant="outline" disabled={page * 20 >= (data?.total ?? 0)} onClick={() => void load(page + 1)}>Next</Button>
          </div>
        </Panel>
        <Panel className="xl:col-span-12" title="Selected request" eyebrow="trace">
          {selected ? (
            <>
              <TraceNav rows={rows} selected={selected} onJump={(id) => void detail(id)} />
              {(() => {
                const cost = (selected.cost ?? {}) as JsonRecord;
                const tokens = (selected.tokens ?? {}) as JsonRecord;
                const latency = (selected.latency ?? {}) as JsonRecord;
                const layers = Array.isArray(selected.layers) ? (selected.layers as JsonRecord[]) : [];
                return (
                  <div className="mb-4 grid gap-3">
                    <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                      <Metric label="Savings" value={`${readNumber(cost, "savings_pct").toFixed(1)}%`} detail={`${currency(readNumber(cost, "raw_usd"))} → ${currency(readNumber(cost, "byte_usd"))}`} />
                      <Metric label="Tokens" value={compactNumber(readNumber(tokens, "total"))} detail={`${readNumber(tokens, "in")} in / ${readNumber(tokens, "out")} out`} />
                      <Metric label="Latency" value={ms(readNumber(latency, "total_ms"))} detail={readNumber(latency, "saved_ms") ? `saved ${ms(readNumber(latency, "saved_ms"))}` : `ttft ${ms(readNumber(latency, "ttft_ms"))}`} />
                      <Metric label="Verdict" value={readString(selected, "dominance_status") || "—"} detail={readString(selected, "quality_gate_state") || readString(selected, "routed_model")} />
                    </div>
                    {layers.length ? (
                      <div className="flex flex-wrap gap-2">
                        {layers.map((layer, index) => (
                          <span key={`${readString(layer, "layer")}-${index}`} className="border border-line bg-background/60 px-2 py-1 text-xs text-muted">
                            {readString(layer, "layer")} <span className="font-mono text-foreground">{currency(readNumber(layer, "savings_usd"))}</span>
                          </span>
                        ))}
                      </div>
                    ) : null}
                  </div>
                );
              })()}
              <div className="grid gap-4 xl:grid-cols-[0.7fr_1.3fr]">
                <EvidenceRail title="Request metrics" status={proofStatusLabel(selected)}>
                  <ByteProofPanel proof={selected} diagnostics={selected} />
                </EvidenceRail>
                <Diagnostics value={selected} label="Raw trace" />
              </div>
            </>
          ) : (
            <EmptyState title="Select a request" body="Open a request to inspect evidence, verification state, and diagnostics." />
          )}
        </Panel>
      </SectionGrid>
    </div>
  );
}

export function OperationsView() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [runtime, setRuntime] = useState<RuntimeResponse | null>(null);
  const [overview, setOverview] = useState<OptimizationsResponse | null>(null);
  const [profile, setProfile] = useState<JsonRecord | null>(null);
  const [engine, setEngine] = useState<JsonRecord | null>(null);
  const [engineProfiles, setEngineProfiles] = useState<JsonRecord[]>([]);
  const [routerHealth, setRouterHealth] = useState<JsonRecord | null>(null);
  const [routerProfiles, setRouterProfiles] = useState<JsonRecord[]>([]);
  const [cacheStats, setCacheStats] = useState<JsonRecord | null>(null);
  const [cachePolicies, setCachePolicies] = useState<JsonRecord[]>([]);
  const [kvHealth, setKvHealth] = useState<JsonRecord | null>(null);
  const [kvEvents, setKvEvents] = useState<JsonRecord[]>([]);
  const [adaptivePolicy, setAdaptivePolicy] = useState<JsonRecord | null>(null);
  const [capabilities, setCapabilities] = useState<JsonRecord | null>(null);
  const [brandScan, setBrandScan] = useState<JsonRecord | null>(null);
  const [batchJobs, setBatchJobs] = useState<BatchJob[]>([]);
  const [batchPrompt, setBatchPrompt] = useState("Summarize the last support handoff and list follow-up actions.");
  const [batchModel, setBatchModel] = useState("byte-router/auto");
  const [decisionPrompt, setDecisionPrompt] = useState("Classify this support request and choose the cheaper model if quality is safe.");
  const [decision, setDecision] = useState<JsonRecord | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<"readiness" | "optimization" | "execution" | "batch" | "diagnostics">("readiness");

  const reload = async () => {
    const [
      healthResult,
      runtimeResult,
      overviewResult,
      profileResult,
      engineResult,
      engineProfilesResult,
      routerHealthResult,
      routerProfilesResult,
      cacheStatsResult,
      cachePoliciesResult,
      kvHealthResult,
      kvEventsResult,
      policyResult,
      capabilitiesResult,
      brandScanResult,
      batchJobsResult,
    ] = await Promise.allSettled([
      ByteAPI.health.check(),
      ByteAPI.health.runtime(),
      ByteAPI.optimizations.overview(),
      ByteAPI.optimizations.profile(),
      ByteAPI.engine.status(),
      ByteAPI.engine.profiles(),
      ByteAPI.router.health(),
      ByteAPI.router.profiles(),
      ByteAPI.cache.stats(),
      ByteAPI.cache.policies(),
      ByteAPI.kv.health(),
      ByteAPI.kv.events(),
      ByteAPI.optimizations.policy(),
      ByteAPI.models.capabilities(),
      ByteAPI.router.brandScan(),
      ByteAPI.batch.list(),
    ]);
    setHealth(valueOf(healthResult, null));
    setRuntime(valueOf(runtimeResult, null));
    setOverview(valueOf(overviewResult, null));
    setProfile(valueOf(profileResult, null));
    setEngine(valueOf(engineResult, null));
    setEngineProfiles(valueOf(engineProfilesResult, []));
    setRouterHealth(valueOf(routerHealthResult, null));
    setRouterProfiles(valueOf(routerProfilesResult, []));
    setCacheStats(valueOf(cacheStatsResult, null));
    setCachePolicies(valueOf(cachePoliciesResult, []));
    setKvHealth(valueOf(kvHealthResult, null));
    setKvEvents(valueOf(kvEventsResult, []));
    setAdaptivePolicy(valueOf(policyResult, null));
    setCapabilities(valueOf(capabilitiesResult, null));
    setBrandScan(valueOf(brandScanResult, null));
    setBatchJobs(valueOf(batchJobsResult, []));
  };

  useEffect(() => {
    let cancelled = false;
    const load = async () => {
      try {
        await reload();
        if (!cancelled) setError(null);
      } catch (err) {
        if (!cancelled) setError(asText(err));
      }
    };
    void load();
    return () => {
      cancelled = true;
    };
  }, []);

  const engineAction = async (action: "start" | "stop") => {
    setBusy(action);
    try {
      await (action === "start" ? ByteAPI.engine.start() : ByteAPI.engine.stop());
      await reload();
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };

  const decide = async () => {
    setBusy("decide");
    try {
      const result = await ByteAPI.router.decide({ messages: [{ role: "user", content: decisionPrompt }] });
      setDecision(result);
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };

  const submitBatch = async (autoStart = false) => {
    setBusy(autoStart ? "batch-run-now" : "batch-create");
    try {
      await ByteAPI.batch.create({
        model: batchModel,
        messages: [{ role: "user", content: batchPrompt }],
        metadata: { context_kind: "chat", source: "operations" },
        auto_start: autoStart,
      });
      await reload();
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };

  const batchAction = async (job: BatchJob, action: "run" | "cancel") => {
    setBusy(`${action}-${job.id}`);
    try {
      await (action === "run" ? ByteAPI.batch.run(job.id) : ByteAPI.batch.cancel(job.id));
      await reload();
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };
  const healthKeys = ["status", "database", "gateway", "engine_status", "sandbox_status", "kv_cache_status"];
  const engineState = readString(engine, "status", readString(health, "engine_status", "checking")), engineNeedsModel = engineState === "needs_model" || readString(engine, "last_error", "") === "BYTE_MODEL_ACCESS_REQUIRED";
  const healthIssues = healthKeys.filter((key) => {
    const value = readString(health ?? {}, key, "checking").toLowerCase();
    return !(value.includes("ready") || value.includes("ok"));
  }).length;
  const queuedJobs = batchJobs.filter((job) => job.status === "queued").length;
  const failedJobs = batchJobs.filter((job) => job.status === "failed").length;
  const completedJobs = batchJobs.filter((job) => job.status === "completed").length;
  const layer = (key: string) => (overview?.layers ?? []).find((item) => item.key === key);
  return (
    <div>
      {pageTitle("Operations", "Queues, runtime, SLO, batch, diagnostics.")}
      <CommandBar label="Command board">
        {[
          ["readiness", "Readiness"],
          ["optimization", "Optimization"],
          ["execution", "Execution"],
          ["batch", "Batch"],
          ["diagnostics", "Diagnostics"],
        ].map(([key, label]) => (
          <button
            key={key}
            type="button"
            onClick={() => setActiveTab(key as typeof activeTab)}
            className={`focus-ring border px-3 py-2 eyebrow transition ${activeTab === key ? "border-accent bg-accent-soft text-accent" : "border-line bg-background/55 text-muted hover:text-foreground"}`}
          >
            {label}
          </button>
        ))}
      </CommandBar>
      <SectionGrid>
        <Panel className="xl:col-span-3" title="Priority" eyebrow="blockers">
          <SignalRow label="Health issues" value={compactNumber(healthIssues)} status={healthIssues ? "review" : "ready"} detail="Non-ready API/runtime checks." />
          <SignalRow label="Failed batch jobs" value={compactNumber(failedJobs)} status={failedJobs ? "failed" : "clear"} detail="Jobs requiring operator action." />
        </Panel>
        <Panel className="xl:col-span-3" title="SLO lane" eyebrow="latency">
          <SignalRow label="Queue wait" value={ms(readNumber(profile, "queue_wait_ms"))} detail="Observed scheduler wait." />
          <SignalRow label="Coalesced" value={compactNumber(readNumber(profile, "coalesced_requests"))} detail="Requests merged by SLO class." />
        </Panel>
        <Panel className="xl:col-span-3" title="Batch lane" eyebrow="offline">
          <SignalRow label="Queued" value={compactNumber(queuedJobs)} status={queuedJobs ? "pending" : "clear"} detail="Ready for offline run." />
          <SignalRow label="Completed" value={compactNumber(completedJobs)} status="ready" detail={`${compactNumber(batchJobs.length)} total jobs.`} />
        </Panel>
        <Panel className="xl:col-span-3" title="Diagnostics" eyebrow="signals">
          <SignalRow label="Brand gate" status={readString(brandScan, "status", brandScan ? "ready" : "checking")} detail="Product naming scan." />
          <SignalRow label="Runtime modules" value={compactNumber((runtime?.modules ?? []).length)} detail="Loaded module inventory." />
        </Panel>
      </SectionGrid>
      <div className="mt-4" />
      {activeTab === "readiness" ? (
        <SectionGrid>
          <Panel className="xl:col-span-4" title="System health" eyebrow="readiness">
            <StatusRows
              rows={["status", "database", "gateway", "engine_status", "sandbox_status", "kv_cache_status"].map((key) => ({
                label: key === "sandbox_status" ? "execution" : key.replace("_status", "").replace("_", " "),
                status: readString(health ?? {}, key, "checking"),
              }))}
            />
          </Panel>
          <Panel className="xl:col-span-4" title="Live evidence" eyebrow="summary">
            <div className="grid grid-cols-2 gap-3">
              <Metric label="Active runtime actions" value={compactNumber(readNumber(overview?.summary as JsonRecord | undefined, "active_layers"))} />
              <Metric label="Activated actions" value={compactNumber(readNumber(overview?.summary as JsonRecord | undefined, "activated_actions_recorded"))} />
              <Metric label="Triad wins" value={compactNumber(readNumber(overview?.summary as JsonRecord | undefined, "triad_wins"))} />
              <Metric label="No opportunity" value={compactNumber(readNumber(overview?.summary as JsonRecord | undefined, "triad_no_opportunity"))} />
            </div>
          </Panel>
          <Panel className="xl:col-span-4" title="Runtime modules" eyebrow="modules">
            <div className="flex flex-wrap gap-2">
              {(runtime?.modules ?? []).slice(0, 12).map((module) => (
                <span key={module} className="border border-line bg-background/45 px-2 py-1 eyebrow text-muted">{module}</span>
              ))}
            </div>
          </Panel>
        </SectionGrid>
      ) : null}
      {activeTab === "optimization" ? (
        <SectionGrid>
          <Panel className="xl:col-span-8" title="Evidence groups" eyebrow="byte path">
            <div className="grid gap-3">
              {(overview?.groups ?? []).map((group) => (
                <div key={group.key} className="border border-line bg-background/45 p-3">
                  <h3 className="mb-3 text-sm font-semibold text-foreground">{group.title}</h3>
                  <StatusRows rows={group.layers.map((layer) => ({ label: layer.title, status: layerStatusLabel(layer.status), detail: layerDetail(layer) }))} />
                </div>
              ))}
              {!overview ? <EmptyState title="Evidence data unavailable" body="Start the API and reload this page." /> : null}
            </div>
          </Panel>
          <Panel className="xl:col-span-4" title="Cache and reuse" eyebrow="state">
            <StatusRows
              rows={[
                { label: "Response cache", status: readString(cacheStats, "status", "checking") },
                { label: "Context cache", status: readString(kvHealth, "status", "checking") },
                { label: "Recent events", status: compactNumber(kvEvents.length) },
              ]}
            />
          </Panel>
        </SectionGrid>
      ) : null}
      {activeTab === "execution" ? (
        <SectionGrid>
          <Panel className="xl:col-span-6" title="Engine" eyebrow="runtime">
            <StatusRows rows={[{ label: "State", status: engineState }, { label: "Profiles", status: compactNumber(engineProfiles.length) }]} />
            <div className="mt-4 flex flex-wrap gap-3">
              {engineNeedsModel ? <Button onClick={() => (window.location.href = "/setup")}>Setup access</Button> : <Button onClick={() => void engineAction("start")} busy={busy === "start"}>Start</Button>}
              {engineNeedsModel ? null : <Button variant="outline" onClick={() => void engineAction("stop")} busy={busy === "stop"}>Stop</Button>}
            </div>
          </Panel>
          <Panel className="xl:col-span-6" title="Runtime compiler" eyebrow="request path">
            <StatusRows
              rows={[
                { label: "Provider payload", status: layerStatusLabel(layer("provider_payload_compiler")?.status ?? "ready"), detail: layerDetail(layer("provider_payload_compiler") ?? ({ reason: "Minimal request body compiler." } as OptimizationLayerState)) },
                { label: "Output contract", status: layerStatusLabel(layer("output_contract_compiler")?.status ?? "ready"), detail: layerDetail(layer("output_contract_compiler") ?? ({ reason: "Concise response contract compiler." } as OptimizationLayerState)) },
                { label: "Session memory", status: layerStatusLabel(layer("session_memory")?.status ?? "ready"), detail: layerDetail(layer("session_memory") ?? ({ reason: "Stable context store." } as OptimizationLayerState)) },
                { label: "Tool results", status: layerStatusLabel(layer("tool_result_cache")?.status ?? "ready"), detail: layerDetail(layer("tool_result_cache") ?? ({ reason: "Deterministic tool result reuse." } as OptimizationLayerState)) },
              ]}
            />
          </Panel>
          <Panel className="xl:col-span-12" title="Router decision" eyebrow="routing">
            <TextareaField label="Prompt" value={decisionPrompt} onChange={(event) => setDecisionPrompt(event.target.value)} rows={4} />
            <Button className="mt-4" onClick={() => void decide()} busy={busy === "decide"}>Run decision</Button>
            <div className="mt-4">
              {decision ? <Diagnostics value={decision} /> : <StatusRows rows={[{ label: "Router", status: readString(routerHealth, "status", "checking") }, { label: "Profiles", status: compactNumber(routerProfiles.length) }]} />}
            </div>
          </Panel>
        </SectionGrid>
      ) : null}
      {activeTab === "batch" ? (
        <SectionGrid>
          <Panel className="xl:col-span-4" title="Submit batch" eyebrow="offline">
            <Field label="Model" value={batchModel} onChange={(event) => setBatchModel(event.target.value)} />
            <TextareaField label="Prompt" value={batchPrompt} onChange={(event) => setBatchPrompt(event.target.value)} rows={6} />
            <div className="mt-4 flex flex-wrap gap-3">
              <Button variant="outline" onClick={() => void submitBatch(false)} busy={busy === "batch-create"}>Queue</Button>
              <Button onClick={() => void submitBatch(true)} busy={busy === "batch-run-now"}>Run now</Button>
            </div>
          </Panel>
          <Panel className="xl:col-span-8" title="Batch jobs" eyebrow="same ledger path">
            <DataTable
              rows={batchJobs}
              empty="Queued batch jobs appear here."
              columns={[
                { key: "id", header: "Job", render: (row) => <span className="font-mono text-xs">{row.id.slice(0, 10)}</span> },
                { key: "status", header: "Status", render: (row) => <StatusPill status={row.status} /> },
                { key: "model", header: "Model", render: (row) => row.model },
                { key: "request", header: "Request", render: (row) => row.request_id ? <span className="font-mono text-xs">{String(row.request_id)}</span> : "pending" },
                { key: "latency", header: "Latency", render: (row) => ms(readNumber(row.metrics as JsonRecord | undefined, "latency_ms")) },
                {
                  key: "actions",
                  header: "Actions",
                  render: (row) => (
                    <div className="flex flex-wrap gap-2">
                      {row.status === "queued" || row.status === "failed" ? <Button className="min-h-8 px-3 py-1 text-xs" variant="outline" onClick={() => void batchAction(row, "run")} busy={busy === `run-${row.id}`}>Run</Button> : null}
                      {row.status === "queued" || row.status === "failed" ? <Button className="min-h-8 px-3 py-1 text-xs" variant="quiet" onClick={() => void batchAction(row, "cancel")} busy={busy === `cancel-${row.id}`}>Cancel</Button> : null}
                    </div>
                  ),
                },
              ]}
            />
          </Panel>
          <Panel className="xl:col-span-12" title="SLO and batch evidence" eyebrow="operations">
            <div className="grid min-w-0 gap-4 md:grid-cols-2 2xl:grid-cols-4">
              <Metric label="Jobs" value={compactNumber(batchJobs.length)} />
              <Metric label="Completed" value={compactNumber(batchJobs.filter((job) => job.status === "completed").length)} />
              <Metric label="Queue wait" value={ms(readNumber(profile, "queue_wait_ms"))} />
              <Metric label="Coalesced" value={compactNumber(readNumber(profile, "coalesced_requests"))} />
              <Metric label="Preflight" value={ms(readNumber(profile, "shared_preflight_ms"))} />
              <Metric label="Router overhead" value={ms(readNumber(profile, "routed_action_overhead_ms"))} />
            </div>
          </Panel>
        </SectionGrid>
      ) : null}
      {activeTab === "diagnostics" ? (
        <SectionGrid>
          <Panel className="xl:col-span-4" title="Brand gate" eyebrow="scan">
            <StatusRows rows={[{ label: "Scan", status: readString(brandScan, "status", brandScan ? "ready" : "checking") }]} />
            {brandScan ? <div className="mt-4"><Diagnostics value={brandScan} /></div> : null}
          </Panel>
          <Panel className="xl:col-span-4" title="Policies" eyebrow="cache">
            <StatusRows rows={[{ label: "Cache policies", status: compactNumber(cachePolicies.length) }, { label: "Adaptive policies", status: compactNumber(Array.isArray((adaptivePolicy?.policy as JsonRecord | undefined)?.items) ? ((adaptivePolicy?.policy as JsonRecord).items as unknown[]).length : 0) }, { label: "Events", status: compactNumber(kvEvents.length) }]} />
            <div className="mt-4"><Diagnostics value={{ cacheStats, cachePolicies, adaptivePolicy, kvHealth, kvEvents: kvEvents.slice(0, 8) }} /></div>
          </Panel>
          <Panel className="xl:col-span-4" title="Profiles" eyebrow="runtime">
            <StatusRows rows={[{ label: "Engine profiles", status: compactNumber(engineProfiles.length) }, { label: "Router profiles", status: compactNumber(routerProfiles.length) }, { label: "Model observations", status: compactNumber(Array.isArray(capabilities?.capabilities) ? capabilities.capabilities.length : 0) }]} />
            <div className="mt-4"><Diagnostics value={{ engineProfiles, routerProfiles, capabilities, runtime }} /></div>
          </Panel>
        </SectionGrid>
      ) : null}
      <InlineError message={error} />
    </div>
  );
}

