"use client";

import { friendlyByteCode, stringify } from "@/lib/format";
import type { JsonRecord } from "@/lib/types";
import { isRecord, readNumber, readRecord, readString } from "../runtime-records";

export type CompareMetricState = {
  direct?: JsonRecord;
  byte?: JsonRecord;
  latest?: JsonRecord;
};

export function parseDelta(data: unknown): {
  panel: string;
  delta: string;
  metrics?: JsonRecord;
  error?: string;
  started?: boolean;
  done?: boolean;
} {
  if (!isRecord(data)) return { panel: "byte", delta: String(data ?? "") };
  const panel = readString(data, "panel", readString(data, "side", "byte")).toLowerCase();
  const metrics = isRecord(data.metrics) ? data.metrics : undefined;
  const error = readString(data, "error");
  const raw = data.delta ?? data.content ?? data.text ?? (metrics || data.done || data.started || error ? "" : data);
  return {
    panel,
    delta: typeof raw === "string" ? raw : stringify(raw),
    metrics,
    error: error ? friendlyByteCode(error) : undefined,
    started: Boolean(data.started),
    done: Boolean(data.done),
  };
}

export function comparePanelKey(panel: string): keyof CompareMetricState {
  if (panel.includes("direct")) return "direct";
  if (panel.includes("byte")) return "byte";
  return "latest";
}

export function compareProofMetrics(state: CompareMetricState): JsonRecord | null {
  const summary =
    readRecord(state.byte, "compare_summary") ??
    readRecord(state.direct, "compare_summary") ??
    readRecord(state.latest, "compare_summary");
  if (summary) return summary;
  if (!state.direct && !state.byte && !state.latest) return null;

  const direct = state.direct ?? {};
  const byte = state.byte ?? state.latest ?? {};
  const directCost = readNumber(direct, "cost_usd");
  const byteCost = readNumber(byte, "cost_usd", readNumber(byte, "byte_cost_usd"));
  const directLatency = readNumber(direct, "latency_ms");
  const byteLatency = readNumber(byte, "latency_ms");
  return {
    compare_pair_id: readString(byte, "compare_pair_id", readString(direct, "compare_pair_id")),
    compare_mode: "exact_endpoint",
    direct_cost_usd: directCost,
    byte_cost_usd: byteCost,
    savings_usd: directCost - byteCost,
    cost_movement_usd: byteCost - directCost,
    direct_latency_ms: directLatency,
    byte_latency_ms: byteLatency,
    latency_movement_ms: byteLatency - directLatency,
    direct_ttft_ms: readNumber(direct, "ttft_ms"),
    byte_ttft_ms: readNumber(byte, "ttft_ms"),
    measurement_basis: readString(byte, "measurement_basis", "none"),
    quality_result: readString(byte, "quality_result", readString(byte, "quality_guard_state", "not measured")),
    method_family: "exact_endpoint",
    opportunity_state: readString(byte, "opportunity_state", "no_safe_opportunity"),
    endpoint_identity_match: byte.endpoint_identity_match !== false,
  };
}

export function compareDiagnosticsValue(
  state: CompareMetricState,
  proof: JsonRecord | null,
): JsonRecord | null {
  if (!proof && !state.direct && !state.byte && !state.latest) return null;
  return {
    proof_metrics: proof ?? {},
    lane_metrics: {
      direct: state.direct ?? null,
      byte: state.byte ?? null,
    },
  };
}
