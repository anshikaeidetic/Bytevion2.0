"use client";

import clsx from "clsx";
import type { JsonRecord } from "@/lib/types";
import { EmptyState, StatusPill } from "@/components/ui/primitives";
import { compactNumber, currency, ms, stringify } from "@/lib/format";
import { displayState, isRecord, readNumber, readRecord, readString } from "./runtime-records";

function usefulDetail(value: string): string | undefined {
  const normalized = value.trim().toLowerCase();
  if (!normalized || normalized === "not measured" || normalized === "unknown") return undefined;
  return displayState(value);
}

function proofActionLabels(record: JsonRecord | null | undefined, key: string): string[] {
  const value = record?.[key];
  if (!Array.isArray(value)) return [];
  return value
    .map((item) => {
      if (typeof item === "string") return item;
      if (typeof item === "object" && item !== null && !Array.isArray(item)) {
        const entry = item as JsonRecord;
        return readString(entry, "label", readString(entry, "name", readString(entry, "key")));
      }
      return "";
    })
    .filter((item): item is string => item.length > 0);
}

export function proofStatusLabel(value: JsonRecord | null | undefined): string {
  const state = readString(value, "triad_state", readString(value, "dominance_status", "not measured"));
  if (readString(value, "triad_win") === "true" || state === "won" || state === "dominant") return "Won";
  if (state === "no_opportunity") return "No opportunity";
  if (state === "passthrough" || state === "baseline") return "Passthrough";
  if (state === "fallback" || state === "regressed") return "Fallback";
  if (state === "needs_setup") return "Needs setup";
  if (state === "blocked" || state === "failed_verification" || state === "verification_blocked") return "Verification blocked";
  if (state === "needs_calibration" || state === "needs-calibration") return "Needs calibration";
  return state || "Not measured";
}

export function Diagnostics({ value, label = "Diagnostics" }: { value: unknown; label?: string }) {
  return (
    <details className="min-w-0 overflow-hidden rounded-[var(--radius-control)] border border-line bg-background/45 p-3">
      <summary className="cursor-pointer break-words eyebrow">{label}</summary>
      <pre className="mt-3 max-h-72 overflow-auto whitespace-pre-wrap break-words rounded-[var(--radius-control)] border border-line bg-panel p-3 font-mono text-xs leading-5 text-muted scrollbar-thin">
        {stringify(value)}
      </pre>
    </details>
  );
}

// Read a number only when it is genuinely present and finite — returns null otherwise so an
// unmeasured field renders an honest em dash instead of a fabricated 0 that reads as a win.
function measuredNumber(record: JsonRecord | null | undefined, ...keys: string[]): number | null {
  if (!record) return null;
  for (const key of keys) {
    const value = record[key];
    if (typeof value === "number" && Number.isFinite(value)) return value;
  }
  return null;
}

// Evidence tile: the surface and value stay NEUTRAL (a value is content, not status). Direction
// is conveyed by one small signed-delta chip — good only for a real improvement (< 0 cost/latency
// or > 0 tokens saved), never for an unmeasured 0. An absent reading shows the em-dash, untinted.
// `lead` lifts the headline delta (strong surface + accent edge) in place — no grid-span change,
// so the @container reflow in the narrow rail is untouched.
function EvidenceTile({
  label,
  value,
  detail,
  delta,
  lead = false,
}: {
  label: string;
  value: string;
  detail?: string;
  // direction: "good" | "bad" | null for the small signed indicator; absent when not applicable.
  delta?: { direction: "good" | "bad"; text: string } | null;
  lead?: boolean;
}) {
  return (
    <div className={clsx("min-w-0 overflow-hidden rounded-[var(--radius-control)] border border-line px-3 py-2.5", lead ? "border-l-2 border-l-accent bg-panel-strong" : "bg-panel/72")}>
      <div className="flex items-center justify-between gap-2">
        <p className="truncate eyebrow">{label}</p>
        {delta ? (
          <span className={clsx("shrink-0 font-mono text-[0.65rem] font-semibold tabular", delta.direction === "good" ? "text-positive" : "text-caution")}>
            {delta.text}
          </span>
        ) : null}
      </div>
      <p className={clsx("mt-1 min-w-0 truncate font-mono font-semibold text-foreground", lead ? "text-xl leading-7" : "text-lg leading-6")}>{value}</p>
      {detail ? <p className="mt-1 min-w-0 truncate text-xs leading-5 text-muted">{detail}</p> : null}
    </div>
  );
}

function EvidenceGroup({ title, description, rows }: { title: string; description?: string; rows: { label: string; value: string; detail?: string }[] }) {
  if (!rows.length) return null;
  return (
    <div className="min-w-0 border-t border-line/70 pt-3">
      <p className="eyebrow">{title}</p>
      {description ? <p className="mt-0.5 text-xs font-normal text-muted">{description}</p> : null}
      <div className="mt-2 overflow-hidden border-y border-line/70">
        {rows.map((row) => (
          // Stack label-over-value on narrow containers so a 30px-wide value
          // column can't trigger char-per-line wrapping. Once the row has at
          // least ~24rem of room (sm+), lay the value out on the right with a
          // shrink-to-fit label, no min-width on either side.
          <div key={`${title}-${row.label}`} className="flex min-w-0 flex-col gap-1 border-b border-line/60 py-2 last:border-b-0 sm:flex-row sm:items-baseline sm:justify-between sm:gap-x-3">
            <span className="min-w-0 shrink-0 whitespace-normal eyebrow">{row.label}</span>
            <span className="min-w-0 whitespace-normal text-sm leading-5 text-foreground [overflow-wrap:anywhere] sm:text-right">{row.value}</span>
            {row.detail ? <span className="min-w-0 whitespace-normal text-xs leading-5 text-muted [overflow-wrap:anywhere] sm:text-right">{row.detail}</span> : null}
          </div>
        ))}
      </div>
    </div>
  );
}

export function ByteProofPanel({ proof, diagnostics }: { proof: JsonRecord | null | undefined; diagnostics?: unknown }) {
  if (!proof) return null;
  const status = proofStatusLabel(proof);
  // Measured-aware reads for the headline tiles: null when the field is absent (renders an em
  // dash, no false win), the number when truly present. The non-null fallbacks below keep the
  // text-state derivations (cost_state / latency_state) working.
  const costMeasured = measuredNumber(proof, "actual_cost_delta_usd", "cost_movement_usd", "signed_cost_delta_usd");
  const latencyMeasured = measuredNumber(proof, "actual_latency_delta_ms", "latency_movement_ms", "signed_latency_delta_ms");
  const tokensMeasured = measuredNumber(proof, "actual_tokens_saved", "budget_reduced_tokens", "compare_tokens_avoided");
  const costMovement = costMeasured ?? 0;
  const latencyMovement = latencyMeasured ?? 0;
  const tokensSaved = tokensMeasured ?? 0;
  const reason =
    readString(proof, "discard_reason") ||
    readString(proof, "no_opportunity_reason") ||
    readString(proof, "triad_reason") ||
    readString(proof, "decision_reason") ||
    readString(proof, "dominance_status");
  const methodIds = proofActionLabels(proof, "method_ids");
  const methodFamily = displayState(readString(proof, "method_family", "not measured"));
  const opportunityState = displayState(readString(proof, "opportunity_state", "not measured"));
  const sameModelSavings = readNumber(proof, "single_model_savings_usd");
  const multiModelSavings = readNumber(proof, "multi_model_savings_usd");
  const activatedActions = proofActionLabels(proof, "activated_actions");
  const activatedDelta = readRecord(proof, "activated_cost_delta");
  const mode = displayState(readString(proof, "triad_mode", readString(proof, "compare_mode", "not measured")));
  const ledgerState = displayState(readString(proof, "savings_ledger_state", readString(proof, "triad_state", "measured")));
  const verifierState = usefulDetail(readString(proof, "verification_status", readString(proof, "quality_guard_state")));
  const costState = readString(proof, "cost_state", costMovement < 0 ? "lower vs direct" : costMovement === 0 ? "same as direct" : "higher vs direct");
  const latencyState = readString(proof, "latency_state", latencyMovement < 0 ? "lower vs direct" : latencyMovement === 0 ? "same as direct" : "higher vs direct");
  const reusedWork = readNumber(proof, "reused_work", readNumber(proof, "claims_reused"));
  const regeneratedWork = readNumber(proof, "regenerated_work", readNumber(proof, "claims_generated"));
  const actionRouterState = displayState(readString(proof, "action_router_state", "active"));
  const sharedPreflightMs = measuredNumber(proof, "shared_preflight_ms");
  const longContextPolicy = displayState(readString(proof, "long_context_policy", "passthrough"));
  const fastThoughtState = displayState(readString(proof, "fast_thought_state", "disabled"));
  const projectedTokens = readNumber(activatedDelta, "projected_tokens_saved");
  const projectedClaim = displayState(readString(activatedDelta, "claim_state", "no claim"));
  const chunksBefore = readNumber(proof, "retrieval_chunks_before");
  const chunksAfter = readNumber(proof, "retrieval_chunks_after");
  const retrievalTokensSaved = readNumber(proof, "retrieval_tokens_saved");
  const toolsBefore = readNumber(proof, "tools_before");
  const toolsAfter = readNumber(proof, "tools_after");
  const schemaTokensAvoided = readNumber(proof, "schema_tokens_avoided");
  const repairStatus = displayState(readString(proof, "repair_status", "not needed"));
  const repairAttempts = readNumber(proof, "repair_attempts");
  const sloClass = displayState(readString(proof, "slo_class", "interactive"));
  // Durations are measured-aware: an unreported wait/preflight renders the em dash via ms(null),
  // never a fabricated "0 ms"; counts (coalesced) stay 0 when none coalesced.
  const queueWaitMs = measuredNumber(proof, "queue_wait_ms");
  const coalescedRequests = readNumber(proof, "coalesced_requests");
  const streamSubscribers = readNumber(proof, "stream_coalesced_subscribers");
  const batchJobId = readString(proof, "batch_job_id");
  const payloadStatusRaw = readString(proof, "provider_payload_compiler_status");
  const payloadStatus = payloadStatusRaw ? displayState(payloadStatusRaw) : "";
  const payloadBytesAvoided = readNumber(proof, "payload_bytes_avoided");
  const payloadTokensAvoided = readNumber(proof, "payload_tokens_avoided");
  const memoryStatusRaw = readString(proof, "session_memory_status");
  const memoryStatus = memoryStatusRaw ? displayState(memoryStatusRaw) : "";
  const memoryFacts = readNumber(proof, "memory_facts_used");
  const memoryTokensSaved = readNumber(proof, "session_memory_tokens_saved");
  const toolCacheStatusRaw = readString(proof, "tool_result_cache_status");
  const toolCacheStatus = toolCacheStatusRaw ? displayState(toolCacheStatusRaw) : "";
  const toolCacheTokens = readNumber(proof, "tool_result_tokens_saved");
  const outputContractTokens = readNumber(proof, "output_contract_tokens_saved");
  const verifierReceiptStatusRaw = readString(proof, "verifier_receipt_status");
  const verifierReceiptStatus = verifierReceiptStatusRaw ? displayState(verifierReceiptStatusRaw) : "";
  const verifierReceiptCount = readNumber(proof, "verifier_receipt_count");
  const capabilityReasonRaw = readString(proof, "capability_route_reason");
  const capabilityReason = capabilityReasonRaw ? displayState(capabilityReasonRaw) : "";
  const capabilityScore = readNumber(proof, "capability_score");
  const calibrationVersion = readNumber(proof, "calibration_policy_version", 1);
  const governorStatusRaw = readString(proof, "single_model_governor_status");
  const governorStatus = governorStatusRaw ? displayState(governorStatusRaw) : "";
  const capabilityProfile = readRecord(proof, "model_capability_profile");
  const capabilityFamily = displayState(readString(capabilityProfile, "family"));
  const cacheablePrefixTokens = readNumber(proof, "cacheable_prefix_tokens");
  const reasoningBudgetState = displayState(readString(proof, "reasoning_budget_state"));
  const evidenceSketchStatusRaw = readString(proof, "evidence_sketch_status");
  const evidenceSketchStatus = evidenceSketchStatusRaw ? displayState(evidenceSketchStatusRaw) : "";
  const evidenceSketchCoverage = readNumber(proof, "evidence_sketch_coverage");
  const deterministicPreworkStatusRaw = readString(proof, "deterministic_prework_status");
  const deterministicPreworkStatus = deterministicPreworkStatusRaw ? displayState(deterministicPreworkStatusRaw) : "";
  const outputGovernorStatusRaw = readString(proof, "output_governor_status");
  const outputGovernorStatus = outputGovernorStatusRaw ? displayState(outputGovernorStatusRaw) : "";
  const earlyCloseStatusRaw = readString(proof, "early_close_status");
  const earlyCloseStatus = earlyCloseStatusRaw ? displayState(earlyCloseStatusRaw) : "";
  const cancelledOutputTokens = readNumber(proof, "cancelled_output_tokens");
  // Compare-pair honesty fields. They arrive on compare_summary payloads only; when a
  // server does not emit them they stay absent and nothing below renders.
  const savingsPct = typeof proof.savings_pct === "number" && Number.isFinite(proof.savings_pct) ? proof.savings_pct : null;
  const contentDivergenceRisk = proof.content_divergence_risk === true || proof.content_divergence_risk === "true";
  const laneAttachmentsUsed = (key: string): string | null => {
    const value = proof[key];
    if (!Array.isArray(value)) return null;
    const parts = value.filter(isRecord).map((item) => {
      const name = readString(item, "filename", readString(item, "id", "attachment"));
      const deliveredTokens = readNumber(item, "delivered_tokens", -1);
      return deliveredTokens >= 0 ? `${name} (${compactNumber(deliveredTokens)} tokens)` : name;
    });
    return parts.length ? parts.join(", ") : "none";
  };
  const directAttachmentsUsed = laneAttachmentsUsed("direct_attachments_used");
  const byteAttachmentsUsed = laneAttachmentsUsed("byte_attachments_used");
  const attachmentRows = [
    ...(directAttachmentsUsed === null ? [] : [{ label: "Direct lane", value: directAttachmentsUsed }]),
    ...(byteAttachmentsUsed === null ? [] : [{ label: "Byte lane", value: byteAttachmentsUsed }]),
  ];
  const workRows = [
    { label: "Byte method", value: methodFamily, detail: methodIds.length ? `${compactNumber(methodIds.length)} method ids` : undefined },
    { label: "Opportunity", value: opportunityState },
    { label: "Mode", value: mode },
    { label: "Ledger", value: ledgerState },
    ...(savingsPct === null ? [] : [{ label: "Savings", value: `${savingsPct.toFixed(1)}%`, detail: "vs direct" }]),
    { label: "Reused", value: compactNumber(reusedWork) },
    { label: "Regenerated", value: compactNumber(regeneratedWork) },
  ];
  const runtimeRows = [
    ...(governorStatus ? [{ label: "Single-model", value: governorStatus, detail: capabilityFamily ? `${capabilityFamily} capability map` : undefined }] : []),
    ...(cacheablePrefixTokens ? [{ label: "Prefix cache", value: `${compactNumber(cacheablePrefixTokens)} tokens`, detail: "stable context prepared" }] : []),
    { label: "SLO", value: sloClass, detail: `${ms(queueWaitMs)} queue wait${coalescedRequests ? `, ${compactNumber(coalescedRequests)} coalesced` : ""}` },
    ...(streamSubscribers ? [{ label: "Stream", value: `${compactNumber(streamSubscribers)} subscriber${streamSubscribers === 1 ? "" : "s"}`, detail: "coalesced before first commit" }] : []),
    ...(payloadStatus ? [{ label: "Payload", value: payloadStatus, detail: `${compactNumber(payloadBytesAvoided)} bytes, ${compactNumber(payloadTokensAvoided)} tokens avoided` }] : []),
    ...(activatedActions.length || sharedPreflightMs ? [{ label: "Router", value: actionRouterState, detail: `${compactNumber(activatedActions.length)} actions, ${ms(sharedPreflightMs)} preflight` }] : []),
    ...(batchJobId ? [{ label: "Batch", value: batchJobId }] : []),
  ];
  const controlRows = [
    ...(memoryStatus ? [{ label: "Memory", value: memoryStatus, detail: `${compactNumber(memoryFacts)} facts, ${compactNumber(memoryTokensSaved)} tokens saved` }] : []),
    ...(toolCacheStatus ? [{ label: "Tool results", value: toolCacheStatus, detail: `${compactNumber(toolCacheTokens)} tokens saved` }] : []),
    ...(verifierReceiptStatus ? [{ label: "Verifier receipt", value: verifierReceiptStatus, detail: `${compactNumber(verifierReceiptCount)} check${verifierReceiptCount === 1 ? "" : "s"}` }] : []),
    ...(outputContractTokens ? [{ label: "Output contract", value: `${compactNumber(outputContractTokens)} tokens`, detail: "bounded without clipping full artifacts" }] : []),
    ...(sameModelSavings || multiModelSavings ? [{ label: "Savings split", value: `${currency(sameModelSavings)} same`, detail: `${currency(multiModelSavings)} routed` }] : []),
    ...(capabilityReason ? [{ label: "Capability", value: capabilityReason, detail: capabilityScore ? `${Math.round(capabilityScore * 100)} score` : undefined }] : []),
    ...(calibrationVersion > 1 ? [{ label: "Calibration", value: `v${compactNumber(calibrationVersion)}`, detail: "adaptive policy applied" }] : []),
    ...(reasoningBudgetState ? [{ label: "Reasoning", value: reasoningBudgetState }] : []),
    ...(evidenceSketchStatus ? [{ label: "Evidence sketch", value: evidenceSketchStatus, detail: evidenceSketchCoverage ? `${Math.round(evidenceSketchCoverage * 100)}% coverage` : undefined }] : []),
    ...(deterministicPreworkStatus ? [{ label: "Prework", value: deterministicPreworkStatus }] : []),
    ...(outputGovernorStatus ? [{ label: "Output governor", value: outputGovernorStatus }] : []),
    ...(earlyCloseStatus ? [{ label: "Early close", value: earlyCloseStatus, detail: cancelledOutputTokens ? `${compactNumber(cancelledOutputTokens)} tokens cancelled` : undefined }] : []),
    ...(longContextPolicy !== "passthrough" ? [{ label: "Context", value: longContextPolicy }] : []),
    ...(fastThoughtState !== "disabled" && !reasoningBudgetState ? [{ label: "Reasoning", value: fastThoughtState }] : []),
    ...(projectedTokens || projectedClaim !== "no claim" ? [{ label: "Budget", value: `${compactNumber(projectedTokens)} tokens`, detail: projectedClaim }] : []),
    ...(chunksBefore || chunksAfter || retrievalTokensSaved ? [{ label: "RAG", value: `${compactNumber(chunksAfter)}/${compactNumber(chunksBefore)} chunks`, detail: `${compactNumber(retrievalTokensSaved)} tokens avoided` }] : []),
    ...(toolsBefore || toolsAfter || schemaTokensAvoided ? [{ label: "Tools", value: `${compactNumber(toolsAfter)}/${compactNumber(toolsBefore)} tools`, detail: `${compactNumber(schemaTokensAvoided)} schema tokens avoided` }] : []),
    ...(repairAttempts || repairStatus !== "not needed" ? [{ label: "Repair", value: repairStatus, detail: `${compactNumber(repairAttempts)} attempt${repairAttempts === 1 ? "" : "s"}` }] : []),
  ];
  // Signed-delta chips: a real improvement reads green (cost/latency down, tokens saved up), a
  // real regression reads in the attention tone; an unmeasured 0 gets no chip (no false win).
  const costDelta =
    costMeasured === null || costMeasured === 0 ? null : { direction: costMeasured < 0 ? "good" : "bad", text: costMeasured < 0 ? "lower" : "higher" } as const;
  const latencyDelta =
    latencyMeasured === null || latencyMeasured === 0 ? null : { direction: latencyMeasured < 0 ? "good" : "bad", text: latencyMeasured < 0 ? "faster" : "slower" } as const;
  const tokensDelta = tokensMeasured && tokensMeasured > 0 ? ({ direction: "good", text: "saved" } as const) : null;
  // @container so the tile/group grids reflow to the WIDTH OF THE PANEL, not the viewport — inside
  // the 320px workbench rail they stack single-column instead of crushing values into ~60px cells.
  return (
    <div className="@container grid gap-3 overflow-hidden border-t border-line/70 bg-background/20 pt-3">
      <div className="grid min-w-0 gap-2 border-b border-line/70 pb-3">
        <div className="min-w-0">
          <p className="eyebrow">Outcome</p>
          <p className="mt-1 max-w-[72ch] break-words text-xs leading-5 text-muted">{reason ? displayState(reason) : status}</p>
        </div>
      </div>
      {contentDivergenceRisk ? (
        <p className="min-w-0 break-words rounded-[var(--radius-control)] border border-caution/35 bg-caution/5 px-3 py-2 text-xs font-medium leading-5 text-caution">
          Lanes saw different content — savings withheld for this pair
        </p>
      ) : null}
      {activatedActions.length ? (
        // Read-only evidence labels stay neutral — blue is reserved for actionable elements only.
        <div className="flex min-w-0 flex-wrap gap-2">
          {activatedActions.slice(0, 8).map((action) => (
            <span key={action} className="max-w-full rounded-[var(--radius-chip)] border border-line bg-panel-strong px-2 py-1 text-xs font-medium leading-4 text-muted">
              {displayState(action)}
            </span>
          ))}
        </div>
      ) : null}
      <div className="grid min-w-0 gap-2 @md:grid-cols-2 @3xl:grid-cols-4">
        <EvidenceTile label="Quality" value={displayState(readString(proof, "accuracy_state", readString(proof, "verifier_state", "not measured")))} detail={verifierState} />
        <EvidenceTile lead label="Cost delta" value={costMeasured === null ? "—" : currency(costMovement)} detail={costMeasured === null ? "Not measured" : displayState(costState)} delta={costDelta} />
        <EvidenceTile label="Latency delta" value={latencyMeasured === null ? "—" : ms(latencyMovement)} detail={latencyMeasured === null ? "Not measured" : displayState(latencyState)} delta={latencyDelta} />
        <EvidenceTile label="Tokens" value={tokensMeasured === null ? "—" : `${compactNumber(tokensSaved)} avoided`} detail={tokensMeasured === null ? "Not measured" : `${compactNumber(readNumber(proof, "reused_output_tokens"))} reused output`} delta={tokensDelta} />
      </div>
      <div className="grid min-w-0 gap-3 @2xl:grid-cols-3">
        <EvidenceGroup
          title="Work"
          description="Optimization strategy selected for this request"
          rows={workRows}
        />
        <EvidenceGroup
          title="Runtime"
          description="Execution mode, SLO class, and single-model governor state"
          rows={runtimeRows}
        />
        <EvidenceGroup
          title="Controls"
          description="Memory, tool-use, and guard configuration"
          rows={controlRows.length ? controlRows : [{ label: "State", value: "No active control changes" }]}
        />
      </div>
      <EvidenceGroup title="Attachments" description="Content delivered to each lane" rows={attachmentRows} />
      {diagnostics ? <Diagnostics value={diagnostics} label="Decision trace" /> : null}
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
    <div className="mt-4 grid min-w-0 gap-3 overflow-hidden rounded-[var(--radius-surface)] border border-line bg-background/38 p-3">
      <div className="flex min-w-0 flex-wrap items-center justify-between gap-2 border-b border-line/70 pb-2">
        <p className="eyebrow">Request metrics</p>
        <StatusPill status={proof ? proofStatusLabel(proof) : "waiting"} />
      </div>
      {proof ? <ByteProofPanel proof={proof} diagnostics={diagnostics} /> : <EmptyState title="No request metrics" body={emptyBody} />}
    </div>
  );
}
