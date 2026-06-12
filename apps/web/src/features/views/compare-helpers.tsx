"use client";

import type { JsonRecord } from "@/lib/types";
import { friendlyByteCode, stringify } from "@/lib/format";
import { isRecord, readNumber, readRecord, readString } from "../runtime-records";
export type CompareMetricState = {
  direct?: JsonRecord;
  byte?: JsonRecord;
  latest?: JsonRecord;
};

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
