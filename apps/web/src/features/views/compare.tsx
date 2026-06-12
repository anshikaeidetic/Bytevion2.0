"use client";

import { FormEvent, useEffect, useMemo, useRef, useState } from "react";
import { GitBranch } from "@phosphor-icons/react";
import { ByteAPI, getToken, streamSSE } from "@/lib/api";
import type { AttachmentRecord, CompareStreamRequest, CompareTurnMessage, HealthResponse, ProviderModel, RuntimeResponse } from "@/lib/types";
import { AttachmentBar } from "../attachment-bar";
import { Button, EmptyState, InlineError, Panel, RichText, SelectField, StatusPill, TextareaField } from "@/components/ui/primitives";
import { asText, runtimeStatus } from "@/lib/format";
import { RequestMetricsSection } from "../runtime-evidence-panel";
import { AttachmentChips, compareDiagnosticsValue, comparePanelKey, compareProofMetrics, getModelChoice, modelRouteValue, nativeModelName, pageTitle, parseDelta } from "./shared";
import type { CompareMetricState } from "./shared";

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
