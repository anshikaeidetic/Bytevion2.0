"use client";

import { FormEvent, useEffect, useMemo, useRef, useState } from "react";
import { GitBranch } from "@/components/ui/icon";
import { ByteAPI, getToken, streamSSE } from "@/lib/api";
import type { AttachmentRecord, CompareStreamRequest, CompareTurnMessage, HealthResponse, JsonRecord, ProviderModel, RuntimeResponse } from "@/lib/types";
import { AttachmentBar } from "../attachment-bar";
import { BUTTON_ICON, Button, InlineError, Panel, RichText, SelectField, SignalRow, TextareaField } from "@/components/ui/primitives";
import { asText, compactNumber, currency, ms, runtimeStatus } from "@/lib/format";
import { RequestMetricsSection } from "../runtime-evidence-panel";
import { displayState, readString } from "../runtime-records";
import { AttachmentChips, compareDiagnosticsValue, comparePanelKey, compareProofMetrics, getModelChoice, modelRouteValue, nativeModelName, pageTitle, parseDelta } from "./shared";
import type { CompareMetricState } from "./shared";

const COMPARE_EXAMPLES = [
  "Draft a precise one-paragraph release note for a latency fix.",
  "Extract the three key risks from this contract clause.",
  "Rewrite this paragraph to be 30% shorter without losing meaning.",
];

// A finite measured number or null — proof fields arrive as "not measured" strings until a
// pair completes, so the delta header reads them honestly (em dash) rather than as 0.
function measured(record: JsonRecord | null, key: string): number | null {
  const value = record?.[key];
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

// Structure-matched typing affordance shown inside a running lane before the first token, so a
// slow first delta reads as "working" in place rather than a hung blank box. The shimmer is
// gated behind prefers-reduced-motion globally, where it falls back to a static muted bar.
function LaneTypingSkeleton() {
  return (
    <div className="grid gap-2" aria-hidden>
      <span className="block h-3.5 w-[92%] rounded-[var(--radius-chip)] shimmer" />
      <span className="block h-3.5 w-[78%] rounded-[var(--radius-chip)] shimmer" />
      <span className="block h-3.5 w-[60%] rounded-[var(--radius-chip)] shimmer" />
    </div>
  );
}

// Delta value stays neutral; tone goes green/red by the sign only (lower cost/latency = good),
// 0/absent neutral. `numeric` = mono+tabular; word values (e.g. verifier label) use the sans body
// face. `lead` is the focal Cost tile: panel-strong surface + accent edge + a larger figure.
function DeltaTile({
  label,
  value,
  tone,
  hint,
  numeric = true,
  loading = false,
  lead = false,
}: {
  label: string;
  value: string;
  tone: "neutral" | "good" | "bad";
  hint: string;
  numeric?: boolean;
  loading?: boolean;
  lead?: boolean;
}) {
  const valueClass =
    tone === "good"
      ? "text-positive"
      : tone === "bad"
        ? "text-negative"
        : value === "—"
          ? "text-subtle"
          : "text-foreground";
  return (
    <div
      className={`min-w-0 rounded-[var(--radius-control)] border px-3 py-2.5 ${
        lead ? "border-l-2 border-l-accent border-y-line border-r-line bg-panel-strong" : "border-line bg-background/50"
      }`}
    >
      <p className="truncate text-xs text-muted">{label}</p>
      {loading ? (
        <span className={`mt-1.5 block ${lead ? "h-8 w-24" : "h-7 w-20"} rounded-[var(--radius-chip)] shimmer`} />
      ) : (
        <p className={`mt-1 truncate font-semibold tracking-tight ${lead ? "text-[2rem] leading-none" : "text-2xl"} ${numeric ? "font-mono tabular" : ""} ${valueClass}`}>{value}</p>
      )}
      <p className={`truncate text-[0.7rem] leading-4 text-subtle ${lead ? "mt-1" : "mt-0.5"}`}>{hint}</p>
    </div>
  );
}

export function CompareView() {
  const [models, setModels] = useState<ProviderModel[]>([]);
  // Initialize to a value that is always rendered as an <option> (the auto-route sentinel),
  // so the select's first paint matches an option before models load and getModelChoice runs.
  const [model, setModel] = useState("byte-router/auto");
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
  const [modulesOpen, setModulesOpen] = useState(false);
  const proofMetrics = useMemo(() => compareProofMetrics(compareMetrics), [compareMetrics]);
  const compareDiagnostics = useMemo(() => compareDiagnosticsValue(compareMetrics, proofMetrics), [compareMetrics, proofMetrics]);
  const directScrollRef = useRef<HTMLDivElement>(null);
  const byteScrollRef = useRef<HTMLDivElement>(null);
  const [compareHealth, setCompareHealth] = useState<HealthResponse | null>(null);
  const [compareRuntime, setCompareRuntime] = useState<RuntimeResponse | null>(null);

  // Signed deltas for the lane header. Negative cost/latency = Byte was cheaper/faster (good).
  const costDelta = measured(proofMetrics, "cost_movement_usd");
  const latencyDelta = measured(proofMetrics, "latency_movement_ms");
  const qualityState = proofMetrics ? displayState(readString(proofMetrics, "verifier_state", "not measured")) : "not measured";
  const qualityMeasured = qualityState !== "not measured";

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

  // Follow the stream only while the reader is already pinned to the bottom, and jump with
  // behavior:auto so the tick never animates or fights a user who has scrolled up to read.
  useEffect(() => {
    if (!running) return;
    const pinToBottom = (el: HTMLDivElement | null) => {
      if (!el) return;
      const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 48;
      if (atBottom) el.scrollTo({ top: el.scrollHeight, behavior: "auto" });
    };
    const id = setInterval(() => { pinToBottom(directScrollRef.current); pinToBottom(byteScrollRef.current); }, 200);
    return () => clearInterval(id);
  }, [running]);

  const run = async (event?: FormEvent) => {
    event?.preventDefault();
    if (!prompt.trim() || running) return;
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
    const isByte = key === "byte";
    const empty = turns.length === 0;
    // Both lanes are neutral at rest so color never biases the comparison before a result: lane
    // identity is carried by the eyebrow, and a single NEUTRAL activity dot marks the running
    // lane. The positive win indicator only appears after a measured pair completes (header tiles).
    return (
      <div className="min-w-0 overflow-hidden rounded-[var(--radius-surface)] border border-line bg-background/60">
        <div className="flex min-w-0 items-center justify-between gap-3 border-b border-line/70 bg-panel/80 px-3 py-2">
          <p className="eyebrow">{isByte ? "Byte" : "Direct"}</p>
          {laneRunning[key] ? <span className="h-1.5 w-1.5 shrink-0 rounded-full breathe bg-accent" /> : null}
        </div>
        <div ref={isByte ? byteScrollRef : directScrollRef} className={`flex flex-col overflow-auto p-3 scrollbar-thin ${empty ? "max-h-[56dvh] min-h-[16rem]" : "max-h-[56dvh] min-h-[34rem]"}`}>
          {empty ? (
            <div className="flex flex-1 flex-col items-start justify-start gap-3 px-1 py-2">
              <div>
                <p className="text-sm font-semibold text-foreground">{isByte ? "Byte lane" : "Direct lane"}</p>
                <p className="mt-1.5 max-w-[34ch] text-sm leading-6 text-muted">
                  {isByte ? "The same prompt, optimized by Byte — compare cost, latency, and quality against the baseline." : "The provider baseline, unoptimized — the reference both lanes are measured against."}
                </p>
              </div>
              {/* Seed prompts on the left (read-first) lane only — both lanes share one prompt, so
                  duplicating the chips would add noise. The chips set the same prompt for both. */}
              {!isByte ? (
                <div className="grid w-full max-w-md gap-2">
                  {COMPARE_EXAMPLES.map((example) => (
                    <button
                      key={example}
                      type="button"
                      onClick={() => setPrompt(example)}
                      className="focus-ring rounded-[var(--radius-control)] border border-line bg-panel px-3.5 py-2.5 text-left text-xs leading-5 text-muted transition-colors duration-150 hover:border-accent/40 hover:bg-panel-strong hover:text-foreground"
                    >
                      {example}
                    </button>
                  ))}
                </div>
              ) : null}
            </div>
          ) : (
            <div className="grid gap-4">
              {turns.map((turn, index) => {
                const output = isByte ? turn.byteContent : turn.directContent;
                const isLast = index === turns.length - 1;
                const awaiting = isLast && laneRunning[key] && output.length === 0;
                return (
                  <div key={`${turn.id}-${key[0]}`} className="grid gap-3">
                    <div className="ml-auto min-w-0 max-w-[88%] overflow-hidden rounded-[var(--radius-surface)] border border-line bg-panel-strong px-4 py-3">
                      <p className="mb-2 eyebrow">Input</p>
                      {turn.attachments?.length ? <AttachmentChips items={turn.attachments} /> : null}
                      <RichText content={turn.userContent} />
                    </div>
                    <div className="min-w-0 max-w-full overflow-hidden rounded-[var(--radius-surface)] border border-line/70 bg-panel/70 px-4 py-3">
                      <p className="mb-2 eyebrow">Output</p>
                      {awaiting ? <LaneTypingSkeleton /> : <RichText content={output} placeholder="Generating response..." />}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
          <InlineError message={laneErrors[key] ?? null} />
        </div>
      </div>
    );
  };

  const modules = compareRuntime?.modules ?? [];

  return (
    <div>
      {pageTitle("Compare", "Side-by-side comparison with context.")}
      <div className="grid gap-4">
        <div className="grid min-w-0 gap-3 xl:grid-cols-[260px_minmax(0,1fr)] 2xl:grid-cols-[280px_minmax(0,1fr)]">
          <div className="grid min-w-0 gap-3 xl:sticky xl:top-24 xl:self-start">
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
            <Panel title="Runtime" eyebrow="state">
              <div className="grid gap-1">
                <SignalRow label="Database" status={runtimeStatus(compareHealth?.database)} />
                <SignalRow label="Gateway" status={runtimeStatus(compareHealth?.gateway)} />
                <SignalRow label="Execution" status={runtimeStatus(compareHealth?.engine)} />
                <SignalRow label="Cache" status={runtimeStatus(compareHealth?.kv_cache)} />
                {modules.length ? (
                  <SignalRow
                    label="Modules"
                    value={compactNumber(modules.length)}
                    mono
                    detail="optimization modules wired"
                    action={
                      <button
                        type="button"
                        onClick={() => setModulesOpen((open) => !open)}
                        aria-expanded={modulesOpen}
                        className="focus-ring rounded-[var(--radius-control)] border border-line px-2 py-1 text-xs font-medium text-muted transition-colors duration-150 hover:border-accent/40 hover:text-accent"
                      >
                        {modulesOpen ? "Hide" : "View"}
                      </button>
                    }
                  />
                ) : null}
                {modules.length && modulesOpen ? (
                  <div className="flex flex-wrap gap-1.5 px-1 pt-2">
                    {modules.map((mod) => (
                      <span key={mod} className="rounded-[var(--radius-chip)] border border-line bg-background/55 px-2 py-1 text-[0.7rem] leading-4 text-muted">{mod}</span>
                    ))}
                  </div>
                ) : null}
              </div>
            </Panel>
          </div>
          <div className="min-w-0">
            {/* Cost Δ is the headline delta (Byte's core claim) — it leads wide; latency + quality
                demote to the narrower companion column. */}
            <div className="mb-3 grid min-w-0 gap-3 sm:grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)_minmax(0,1fr)]">
              <DeltaTile
                lead
                label="Cost Δ"
                value={costDelta === null ? "—" : currency(costDelta)}
                tone={costDelta === null || costDelta === 0 ? "neutral" : costDelta < 0 ? "good" : "bad"}
                hint={costDelta === null ? "no pair yet" : costDelta <= 0 ? "vs direct" : "above direct"}
              />
              <DeltaTile
                label="Latency Δ"
                value={latencyDelta === null ? "—" : ms(latencyDelta)}
                tone={latencyDelta === null || latencyDelta === 0 ? "neutral" : latencyDelta < 0 ? "good" : "bad"}
                hint={latencyDelta === null ? "no pair yet" : latencyDelta <= 0 ? "vs direct" : "above direct"}
              />
              <DeltaTile
                label="Quality"
                value={qualityMeasured ? qualityState : "—"}
                tone="neutral"
                numeric={false}
                hint={qualityMeasured ? "verifier state" : "no pair yet"}
              />
            </div>
            <div className="mb-3 grid min-w-0 grid-cols-1 gap-3 md:grid-cols-2">
              {chatLane("direct")}
              {chatLane("byte")}
            </div>
            <form onSubmit={run} className="grid gap-3 rounded-[var(--radius-surface)] border border-line bg-panel/95 p-3 shadow-[var(--shadow-1)]">
              <AttachmentBar attachments={attachments} setAttachments={setAttachments} disabled={running} onPendingChange={setAttachmentsPending} />
              <TextareaField
                label="Prompt"
                value={prompt}
                onChange={(event) => setPrompt(event.target.value)}
                onKeyDown={(event) => {
                  // Enter submits; Shift+Enter inserts a newline. Mirrors the Send button's exact
                  // disabled guards so the keyboard path never bypasses an in-flight attachment.
                  if (event.key === "Enter" && !event.shiftKey && prompt.trim() && !running && !attachmentsPending) {
                    event.preventDefault();
                    void run();
                  }
                }}
                placeholder="Type a message to compare responses…  (Enter to send, Shift+Enter for a new line)"
                rows={2}
              />
              <Button type="submit" className="w-full" busy={running} disabled={!prompt.trim() || attachmentsPending} title={attachmentsPending ? "Wait for attachment upload to finish" : undefined}>
                Send
                <GitBranch size={BUTTON_ICON} />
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
