"use client";

import { FormEvent, useEffect, useMemo, useRef, useState } from "react";
import { ICON, Lightning, ShieldCheck } from "@/components/ui/icon";
import { ByteAPI, getToken, streamSSE } from "@/lib/api";
import type { AttachmentRecord, ChatMessage, ChatSession, JsonRecord, ProviderModel } from "@/lib/types";
import { AttachmentBar } from "../attachment-bar";
import { BUTTON_ICON, Button, InlineError, Metric, Panel, RichText, SelectField, StatusPill, TextareaField, WorkbenchShell, useConfirm } from "@/components/ui/primitives";
import { asText, compactNumber, currency } from "@/lib/format";
import { ByteProofPanel, proofStatusLabel } from "../runtime-evidence-panel";
import { isRecord, readNumber, readRecord, readString } from "../runtime-records";
import { AnswerSource, AttachmentChips, getModelChoice, modelRouteValue, nativeModelName, pageTitle, parseDelta, valueOf } from "./shared";

const EXAMPLE_PROMPTS = [
  "Summarize this quarter's support tickets into three themes with counts.",
  "Review this function for correctness and suggest a tighter version.",
  "Turn these requirements into a normalized table with types and constraints.",
];

// Compact rail KPI: muted label over a neutral tabular figure. Values stay foreground —
// a measurement is not a status — and an absent figure reads as an em dash, never $0.00. An
// optional secondary sub-line holds a companion figure (e.g. the savings percent) so each tile
// keeps one primary figure instead of cramming two into a single truncating cell.
function RailStat({ label, value, sub, empty }: { label: string; value: string; sub?: string; empty: boolean }) {
  return (
    <div className="min-w-0 rounded-[var(--radius-control)] border border-line bg-background/50 px-2.5 py-2">
      <p className="truncate text-[0.7rem] font-medium text-muted">{label}</p>
      <p className={empty ? "mt-0.5 truncate font-mono text-sm tabular text-subtle" : "mt-0.5 truncate font-mono text-sm font-semibold tabular text-foreground"}>
        {empty ? "—" : value}
      </p>
      {!empty && sub ? <p className="mt-0.5 truncate font-mono text-[0.7rem] leading-4 tabular text-subtle">{sub}</p> : null}
    </div>
  );
}

export function ChatView() {
  const { confirm, dialog } = useConfirm();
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
  // Only lead with a money headline once there is a real saving to claim — never a $0.00.
  const hasProof = sessionEvidence.requests > 0;
  const savingsShown = sessionEvidence.signedSavings > 0;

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
    if (!(await confirm({ title: "Clear chat history?", body: "Removes all chat sessions and stored chat evidence for this account. This cannot be undone.", confirmLabel: "Clear history", tone: "danger" }))) return;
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

  const applyExample = (text: string) => {
    setPrompt(text);
    if (typeof document !== "undefined") {
      (document.getElementById("chat-prompt") as HTMLTextAreaElement | null)?.focus();
    }
  };

  const send = async (event?: FormEvent) => {
    event?.preventDefault();
    if (!prompt.trim() || streaming) return;
    // Don't silently drop attachments still being distilled -- wait for them.
    if (attachments.some((item) => item.status === "extracting")) {
      setError("An attachment is still being processed. Send once it's ready.");
      return;
    }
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
      {dialog}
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
            </div>
            {/* Bounded + scrollable: the session list can grow without limit, so cap its height so it
                never pushes Session evidence below the fold and the sticky rail stays usable. */}
            {sessions.length ? (
              <div className="mt-2 grid max-h-64 gap-2 overflow-auto scrollbar-thin pr-1">
                {sessions.map((session) => (
                  <button
                    key={session.id}
                    type="button"
                    onClick={() => setSessionId(session.id)}
                    className={
                      session.id === sessionId
                        ? "focus-ring rounded-[var(--radius-control)] border border-accent bg-accent-soft px-3 py-2 text-left text-xs font-medium text-accent transition-colors duration-150"
                        : "focus-ring rounded-[var(--radius-control)] border border-line bg-background/45 px-3 py-2 text-left text-xs text-muted transition-colors duration-150 hover:border-accent/40 hover:text-foreground"
                    }
                  >
                    {session.title}
                  </button>
                ))}
              </div>
            ) : null}
            <div className="mt-4 border-t border-line pt-3">
              <p className="mb-2 eyebrow">Session evidence</p>
              <div className="grid grid-cols-2 gap-2">
                <RailStat label="Requests" value={compactNumber(sessionEvidence.requests)} empty={!hasProof} />
                <RailStat label="Cache hits" value={compactNumber(sessionEvidence.cacheHits)} empty={!hasProof} />
                <RailStat label="Raw cost" value={currency(sessionEvidence.rawCost, 2)} empty={!hasProof} />
                <RailStat label="Byte cost" value={currency(sessionEvidence.byteCost, 2)} empty={!hasProof} />
                <RailStat label="Savings" value={currency(sessionEvidence.signedSavings, 2)} sub={`${sessionEvidence.savingsPct.toFixed(1)}% saved`} empty={!hasProof} />
                <RailStat label="Tokens saved" value={compactNumber(sessionEvidence.kvTokens + sessionEvidence.contextSaved)} empty={!hasProof} />
              </div>
            </div>
          </Panel>
        }
        main={
          <Panel title="Chat workbench" eyebrow="conversation">
            <div className="mb-3 flex min-w-0 flex-wrap items-center justify-between gap-2 border-b border-line/70 pb-2">
              <span className="eyebrow">Run state</span>
              <StatusPill status={streaming ? "running" : "ready"} />
            </div>
            {savingsShown ? (
              <div className="mb-3 flex flex-wrap items-center gap-2">
                <span className="inline-flex items-center gap-1.5 rounded-full bg-positive-soft px-2.5 py-1 text-xs font-semibold text-positive">
                  <ShieldCheck size={ICON.sm} weight="fill" />
                  Saved {currency(sessionEvidence.signedSavings)} ({sessionEvidence.savingsPct.toFixed(1)}%)
                </span>
                <span className="text-xs text-subtle">across {sessionEvidence.requests} request{sessionEvidence.requests === 1 ? "" : "s"} this session</span>
              </div>
            ) : null}
            <div className={`mb-4 flex max-h-[64dvh] flex-col overflow-auto rounded-[var(--radius-surface)] border border-line bg-background/35 p-3 scrollbar-thin ${messages.length === 0 ? "min-h-[22rem]" : "min-h-[34rem]"}`}>
              {messages.length === 0 ? (
                // Top-anchored teaching state: heading + benefit + seed prompts, so the empty
                // workbench reads as a starting point rather than a tall hollow box.
                <div className="flex flex-col items-start justify-start gap-3 px-1 py-2">
                  <div>
                    <p className="text-sm font-semibold text-foreground">Start a conversation</p>
                    <p className="mt-1.5 max-w-[46ch] text-sm leading-6 text-muted">Send a prompt to inspect output and per-request cost, latency, and savings.</p>
                  </div>
                  <div className="grid w-full max-w-md gap-2">
                    {EXAMPLE_PROMPTS.map((example) => (
                      <button
                        key={example}
                        type="button"
                        onClick={() => applyExample(example)}
                        className="focus-ring rounded-[var(--radius-control)] border border-line bg-panel px-3.5 py-2.5 text-left text-xs leading-5 text-muted transition-colors duration-150 hover:border-accent/40 hover:bg-panel-strong hover:text-foreground"
                      >
                        {example}
                      </button>
                    ))}
                  </div>
                </div>
              ) : (
                <div className="grid gap-4">
                  {messages.map((message) => (
                    <div
                      key={message.id}
                      className={
                        message.role === "user"
                          ? "ml-auto min-w-0 max-w-[88%] overflow-hidden rounded-[var(--radius-surface)] border border-line bg-panel-strong px-4 py-3 text-foreground"
                          : "min-w-0 max-w-full overflow-hidden rounded-[var(--radius-surface)] border border-line/70 bg-panel/70 px-4 py-3 text-foreground"
                      }
                    >
                      <p className="mb-2 eyebrow">{message.role === "user" ? "Input" : "Output"}</p>
                      {message.role === "user" && message.attachments?.length ? <AttachmentChips items={message.attachments} /> : null}
                      <RichText content={message.content} placeholder={message.role === "assistant" ? "Generating response…" : undefined} />
                      {message.role === "assistant" ? <AnswerSource metrics={message.byte_metrics} /> : null}
                    </div>
                  ))}
                </div>
              )}
            </div>
            <form onSubmit={send} className="sticky bottom-0 grid gap-3 border-t border-line bg-panel/95 pt-3">
              <TextareaField
                id="chat-prompt"
                label="Prompt"
                value={prompt}
                onChange={(event) => setPrompt(event.target.value)}
                onKeyDown={(event) => {
                  // Enter submits; Shift+Enter inserts a newline. Mirrors the Send button's exact
                  // disabled guards so the keyboard path never bypasses an in-flight attachment.
                  if (event.key === "Enter" && !event.shiftKey && prompt.trim() && !streaming && !attachmentsPending) {
                    event.preventDefault();
                    void send();
                  }
                }}
                placeholder="Ask for an answer, code review, table, formula, or operational summary.  (Enter to send, Shift+Enter for a new line)"
              />
              <AttachmentBar attachments={attachments} setAttachments={setAttachments} disabled={streaming} onPendingChange={setAttachmentsPending} />
              <Button type="submit" busy={streaming} disabled={!prompt.trim() || attachmentsPending} title={attachmentsPending ? "Wait for attachment upload to finish" : undefined}>
                Send
                <Lightning size={BUTTON_ICON} />
              </Button>
            </form>
            <InlineError message={error} />
            {latestProof ? (
              <div className="mt-4 grid min-w-0 gap-3 overflow-hidden rounded-[var(--radius-surface)] border border-line bg-background/38 p-3">
                <div className="flex min-w-0 flex-wrap items-center justify-between gap-2 border-b border-line/70 pb-2">
                  <p className="eyebrow">Request metrics</p>
                  <StatusPill status={proofStatusLabel(latestProof)} />
                </div>
                <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
                  <Metric label="Without Byte" value={currency(sessionEvidence.rawCost)} detail="cumulative" />
                  <Metric label="Byte cost" value={currency(sessionEvidence.byteCost)} detail="cumulative" />
                  <Metric label="Savings" value={currency(sessionEvidence.signedSavings)} detail={`${sessionEvidence.savingsPct.toFixed(1)}% saved`} tone={sessionEvidence.signedSavings > 0 ? "good" : sessionEvidence.signedSavings < 0 ? "bad" : "neutral"} />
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
