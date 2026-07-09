"use client";

import { FormEvent, useEffect, useMemo, useRef, useState } from "react";
import { GitBranch } from "@/components/ui/icon";
import { ByteAPI, getToken, streamSSE } from "@/lib/api";
import type { AttachmentRecord, CompareStreamRequest, CompareTurnMessage, HealthResponse, JsonRecord, ProviderModel, RuntimeResponse } from "@/lib/types";
import { AttachmentBar } from "../attachment-bar";
import { BUTTON_ICON, Button, InlineError, Panel, RichText, SelectField, SignalRow, TextareaField } from "@/components/ui/primitives";
import { EMPTY, asText, currency, ms, runtimeStatus } from "@/lib/format";
import { RequestMetricsSection } from "../runtime-evidence-panel";
import { displayState, readString } from "../runtime-records";
import { OPTIMIZATION_PRESETS } from "./layer-meta";
import { AttachmentChips, compareDiagnosticsValue, comparePanelKey, compareProofMetrics, getModelChoice, modelRouteValue, nativeModelName, pageTitle, parseDelta } from "./shared";
import type { CompareMetricState } from "./shared";

// A finite measured number or null. Proof fields arrive as "not measured" strings until a
// pair completes, so the delta header reads them honestly (placeholder) rather than as 0.
function measured(record: JsonRecord | null, key: string): number | null {
  const value = record?.[key];
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

// A signed delta tile: value is neutral foreground; tone lifts to green/red ONLY by the
// meaning of the sign (lower cost/latency is good). Placeholder when the pair has no number yet.
function DeltaTile({ label, value, tone, hint }: { label: string; value: string; tone: "neutral" | "good" | "bad"; hint: string }) {
  const valueClass =
    tone === "good"
      ? "text-positive"
      : tone === "bad"
        ? "text-negative"
        : value === EMPTY
          ? "text-subtle"
          : "text-foreground";
  return (
    <div className="min-w-0 rounded-md border border-line bg-background/50 px-3 py-2.5">
      <p className="truncate text-xs text-muted">{label}</p>
      <p className={`mt-1 truncate font-mono text-base font-semibold tabular ${valueClass}`}>{value}</p>
      <p className="mt-0.5 truncate text-[0.7rem] leading-4 text-subtle">{hint}</p>
    </div>
  );
}

export function CompareView() {
  const [models, setModels] = useState<ProviderModel[]>([]);
  // Initialize to a value that is always rendered as an <option> (the auto-route sentinel),
  // so the select's first paint matches an option before models load and getModelChoice runs.
  const [model, setModel] = useState("byte-router/auto");
  const [preset, setPreset] = useState("");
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
      const body = {
        model,
        messages: byteMessages,
        direct_messages: directMessages,
        byte_messages: byteMessages,
        attachment_ids: attachmentIds,
        ...(preset ? { optimization_overrides: { preset } } : {}),
      } satisfies CompareStreamRequest;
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
    return (
      <div className={`min-w-0 overflow-hidden rounded-lg border ${isByte ? "border-positive/30 bg-positive/[0.03]" : "border-line bg-background/60"}`}>
        <div className="flex min-w-0 items-center justify-between gap-3 border-b border-line/70 bg-panel/80 px-3 py-2">
          <p className="eyebrow">{isByte ? "Byte" : "Direct"}</p>
          {laneRunning[key] ? <span className={`h-1.5 w-1.5 shrink-0 rounded-full breathe ${isByte ? "bg-positive" : "bg-subtle"}`} /> : null}
        </div>
        <div ref={isByte ? byteScrollRef : directScrollRef} className="flex max-h-[56dvh] min-h-[34rem] flex-col overflow-auto p-3 scrollbar-thin">
          {turns.length === 0 ? (
            <div className="flex flex-1 flex-col items-center justify-center px-4 py-10 text-center">
              <p className="text-sm font-semibold text-foreground">{isByte ? "Byte lane" : "Direct lane"}</p>
              <p className="mt-1.5 max-w-[34ch] text-sm leading-6 text-muted">
                {isByte ? "Byte-optimized output with the same prompt." : "The provider baseline, unoptimized."}
              </p>
            </div>
          ) : (
            <div className="grid gap-4">
              {turns.map((turn) => (
                <div key={`${turn.id}-${key[0]}`} className="grid gap-3">
                  <div className="ml-auto min-w-0 max-w-[88%] overflow-hidden rounded-lg border border-line bg-panel-strong px-4 py-3">
                    <p className="mb-2 eyebrow">Input</p>
                    {turn.attachments?.length ? <AttachmentChips items={turn.attachments} /> : null}
                    <RichText content={turn.userContent} />
                  </div>
                  <div className="min-w-0 max-w-full overflow-hidden rounded-lg border border-line/70 bg-panel/70 px-4 py-3">
                    <p className="mb-2 eyebrow">Output</p>
                    <RichText content={isByte ? turn.byteContent : turn.directContent} placeholder="Generating response..." />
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
                <SelectField label="Preset" helper="Workspace default uses the saved optimization preset." value={preset} onChange={(event) => setPreset(event.target.value)}>
                  <option value="">Workspace default</option>
                  {OPTIMIZATION_PRESETS.map((item) => <option key={item.key} value={item.key}>{item.title}</option>)}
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
                    status={`${modules.length} active`}
                    action={
                      <button
                        type="button"
                        onClick={() => setModulesOpen((open) => !open)}
                        aria-expanded={modulesOpen}
                        className="focus-ring rounded-md border border-line px-2 py-1 text-xs font-medium text-muted transition-colors duration-150 hover:border-accent/40 hover:text-accent"
                      >
                        {modulesOpen ? "Hide" : "View"}
                      </button>
                    }
                  />
                ) : null}
                {modules.length && modulesOpen ? (
                  <div className="flex flex-wrap gap-1.5 px-1 pt-2">
                    {modules.map((mod) => (
                      <span key={mod} className="rounded-md border border-line bg-background/55 px-2 py-1 text-[0.7rem] leading-4 text-muted">{mod}</span>
                    ))}
                  </div>
                ) : null}
              </div>
            </Panel>
          </div>
          <div className="min-w-0">
            <div className="mb-3 grid grid-cols-3 gap-3">
              <DeltaTile
                label="Cost Δ"
                value={costDelta === null ? EMPTY : currency(costDelta)}
                tone={costDelta === null || costDelta === 0 ? "neutral" : costDelta < 0 ? "good" : "bad"}
                hint={costDelta === null ? "no pair yet" : costDelta <= 0 ? "vs direct" : "above direct"}
              />
              <DeltaTile
                label="Latency Δ"
                value={latencyDelta === null ? EMPTY : ms(latencyDelta)}
                tone={latencyDelta === null || latencyDelta === 0 ? "neutral" : latencyDelta < 0 ? "good" : "bad"}
                hint={latencyDelta === null ? "no pair yet" : latencyDelta <= 0 ? "vs direct" : "above direct"}
              />
              <DeltaTile
                label="Quality"
                value={qualityMeasured ? qualityState : EMPTY}
                tone="neutral"
                hint={qualityMeasured ? "verifier state" : "no pair yet"}
              />
            </div>
            <div className="mb-3 grid min-w-0 grid-cols-1 gap-3 md:grid-cols-2">
              {chatLane("direct")}
              {chatLane("byte")}
            </div>
            <form onSubmit={run} className="grid grid-cols-[minmax(0,1fr)_auto] items-end gap-3 rounded-lg border border-line bg-panel/95 p-3 shadow-sm">
              <div className="col-span-2"><AttachmentBar attachments={attachments} setAttachments={setAttachments} disabled={running} onPendingChange={setAttachmentsPending} /></div>
              <TextareaField label="Prompt" value={prompt} onChange={(event) => setPrompt(event.target.value)} placeholder="Type a message to compare responses..." rows={2} />
              <Button type="submit" busy={running} disabled={!prompt.trim() || attachmentsPending} title={attachmentsPending ? "Wait for attachment upload to finish" : undefined}>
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
