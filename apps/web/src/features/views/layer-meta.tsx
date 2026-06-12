"use client";

import type { JsonRecord, OptimizationsResponse } from "@/lib/types";
import { asText, dateTime } from "@/lib/format";
import { isRecord, readString } from "../runtime-records";
export type OptimizationLayerState = OptimizationsResponse["layers"][number];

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
