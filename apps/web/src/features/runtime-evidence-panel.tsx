"use client";

import { EmptyState, StatusPill } from "@/components/ui/primitives";
import { compactNumber, currencyOr, ms, stringify } from "@/lib/format";
import type { JsonRecord } from "@/lib/types";
import { displayState, readNumber, readRecord, readString } from "./runtime-records";

export function proofStatusLabel(value: JsonRecord | null | undefined): string {
  if (!value) return "Not measured";
  if (value.endpoint_identity_match === false) return "Endpoint mismatch";
  const quality = readString(value, "quality_result", readString(value, "quality_gate_state"));
  if (quality === "failed" || quality === "failed_verification") return "Quality failed";
  const state = readString(value, "opportunity_state");
  if (state === "optimized" || state === "eligible") return "Optimized";
  if (state === "no_safe_opportunity") return "No safe opportunity";
  if (readString(value, "status") === "error") return "Error";
  return displayState(state || quality || readString(value, "measurement_basis", "not measured"));
}

export function Diagnostics({ value, label = "Diagnostics" }: { value: unknown; label?: string }) {
  return (
    <details className="min-w-0 overflow-hidden rounded-md border border-line bg-background/45 p-3">
      <summary className="cursor-pointer break-words eyebrow">{label}</summary>
      <pre className="mt-3 max-h-72 overflow-auto whitespace-pre-wrap break-words rounded-md border border-line bg-panel p-3 font-mono text-xs leading-5 text-muted scrollbar-thin">
        {stringify(value)}
      </pre>
    </details>
  );
}

function EvidenceTile({
  label,
  value,
  detail,
  tone = "neutral",
}: {
  label: string;
  value: string;
  detail?: string;
  tone?: "good" | "warn" | "neutral";
}) {
  const toneClass =
    tone === "good"
      ? "border-positive/30 bg-positive/5 text-positive"
      : tone === "warn"
        ? "border-caution/35 bg-caution/5 text-caution"
        : "border-line bg-panel/72 text-foreground";
  return (
    <div className={`min-w-0 overflow-hidden rounded-md border px-3 py-2.5 ${toneClass}`}>
      <p className="truncate eyebrow">{label}</p>
      <p className="mt-1 min-w-0 break-words font-mono text-base font-semibold leading-6">{value}</p>
      {detail ? <p className="mt-1 min-w-0 break-words text-xs leading-5 text-muted">{detail}</p> : null}
    </div>
  );
}

function EvidenceRows({ rows }: { rows: { label: string; value: string }[] }) {
  return (
    <div className="overflow-hidden border-y border-line/70">
      {rows.map((row) => (
        <div key={row.label} className="flex min-w-0 flex-col gap-1 border-b border-line/60 py-2 last:border-b-0 sm:flex-row sm:items-baseline sm:justify-between sm:gap-3">
          <span className="shrink-0 eyebrow">{row.label}</span>
          <span className="min-w-0 break-words text-sm leading-5 text-foreground sm:text-right">{row.value}</span>
        </div>
      ))}
    </div>
  );
}

function stringList(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((item): item is string => typeof item === "string") : [];
}

export function ByteProofPanel({ proof, diagnostics }: { proof: JsonRecord | null | undefined; diagnostics?: unknown }) {
  if (!proof) return null;
  const cost = readRecord(proof, "cost");
  const tokens = readRecord(proof, "tokens");
  const latency = readRecord(proof, "latency");
  const directCost = readNumber(cost, "raw_usd", readNumber(proof, "direct_cost_usd", readNumber(proof, "raw_cost_usd")));
  const byteCost = readNumber(cost, "byte_usd", readNumber(proof, "byte_cost_usd", readNumber(proof, "cost_usd")));
  const savings = readNumber(cost, "savings_usd", readNumber(proof, "savings_usd", directCost - byteCost));
  const directLatency = readNumber(proof, "direct_latency_ms");
  const byteLatency = readNumber(proof, "byte_latency_ms", readNumber(latency, "total_ms", readNumber(proof, "latency_ms")));
  const latencyDelta = readNumber(proof, "latency_movement_ms", byteLatency - directLatency);
  const endpointMatch = proof.endpoint_identity_match !== false;
  const quality = displayState(
    readString(proof, "quality_result", readString(proof, "quality_gate_state", readString(proof, "verifier_state", "not measured"))),
  );
  const methods = stringList(proof.method_ids);
  const measurement = displayState(readString(cost, "measurement_basis", readString(proof, "measurement_basis", "none")));
  const usage = displayState(readString(proof, "usage_source", readString(proof, "usage_state", "not measured")));
  const physical = readNumber(tokens, "physical_input_removed", readNumber(proof, "physical_input_tokens_removed"));
  const cacheSkipped = readNumber(tokens, "cache_skipped_input", readNumber(proof, "cache_skipped_input_tokens"));
  const providerRead = readNumber(tokens, "provider_cached_input", readNumber(proof, "provider_cached_input_tokens"));
  const providerWrite = readNumber(tokens, "provider_cache_write_input", readNumber(proof, "provider_cache_write_input_tokens"));
  const reason = readString(proof, "no_opportunity_reason") || readString(proof, "error_code") || proofStatusLabel(proof);
  const endpointIdentity = readString(proof, "endpoint_identity");

  return (
    <div className="grid min-w-0 gap-3 overflow-hidden border-t border-line/70 pt-3">
      <div className="grid min-w-0 gap-2 md:grid-cols-2 xl:grid-cols-4">
        <EvidenceTile label="Quality" value={quality} tone={quality === "Passed" || quality === "Quality held" ? "good" : "neutral"} />
        <EvidenceTile label="Cost movement" value={currencyOr(byteCost - directCost)} detail={`${currencyOr(directCost)} to ${currencyOr(byteCost)}`} tone={savings >= 0 ? "good" : "warn"} />
        <EvidenceTile label="Latency movement" value={ms(latencyDelta)} detail={`Byte ${ms(byteLatency)}`} tone={latencyDelta <= 0 ? "good" : "warn"} />
        <EvidenceTile label="Input movement" value={`${compactNumber(physical + cacheSkipped)} tokens`} detail={`${compactNumber(providerRead)} provider cache read`} tone={physical + cacheSkipped >= 0 ? "good" : "neutral"} />
      </div>

      <div className="grid min-w-0 gap-4 lg:grid-cols-2">
        <div className="min-w-0">
          <p className="mb-2 eyebrow">Measurement</p>
          <EvidenceRows rows={[
            { label: "Basis", value: measurement },
            { label: "Usage", value: usage },
            { label: "Endpoint", value: endpointMatch ? "Matched" : "Mismatch" },
            { label: "Methods", value: methods.length ? methods.map(displayState).join(", ") : "None" },
          ]} />
        </div>
        <div className="min-w-0">
          <p className="mb-2 eyebrow">Physical accounting</p>
          <EvidenceRows rows={[
            { label: "Compacted", value: `${compactNumber(physical)} tokens` },
            { label: "Call skipped", value: `${compactNumber(cacheSkipped)} input tokens` },
            { label: "Provider cache read", value: `${compactNumber(providerRead)} tokens` },
            { label: "Provider cache write", value: `${compactNumber(providerWrite)} tokens` },
          ]} />
        </div>
      </div>

      <div className="min-w-0 border-l-2 border-line pl-3">
        <p className="break-words text-xs leading-5 text-muted">{displayState(reason)}</p>
        {endpointIdentity ? <p className="mt-1 break-all font-mono text-[11px] leading-5 text-subtle">{endpointIdentity}</p> : null}
      </div>
      {diagnostics ? <Diagnostics value={diagnostics} label="Request telemetry" /> : null}
    </div>
  );
}

export function RequestMetricsSection({
  proof,
  diagnostics,
  emptyBody,
}: {
  proof: JsonRecord | null | undefined;
  diagnostics?: unknown;
  emptyBody: string;
}) {
  return (
    <div className="mt-4 grid min-w-0 gap-3 overflow-hidden rounded-md border border-line bg-background/38 p-3">
      <div className="flex min-w-0 flex-wrap items-center justify-between gap-2 border-b border-line/70 pb-2">
        <p className="eyebrow">Request metrics</p>
        <StatusPill status={proof ? proofStatusLabel(proof) : "waiting"} />
      </div>
      {proof ? <ByteProofPanel proof={proof} diagnostics={diagnostics} /> : <EmptyState title="No request metrics" body={emptyBody} />}
    </div>
  );
}
