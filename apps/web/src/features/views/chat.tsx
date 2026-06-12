"use client";

import { FormEvent, useEffect, useMemo, useRef, useState } from "react";
import { Lightning } from "@phosphor-icons/react";
import { ByteAPI, getToken, streamSSE } from "@/lib/api";
import type { AttachmentRecord, ChatMessage, ChatSession, JsonRecord, ProviderModel } from "@/lib/types";
import { AttachmentBar } from "../attachment-bar";
import { Button, EmptyState, InlineError, Metric, Panel, RichText, SelectField, SignalRow, StatusPill, TextareaField, WorkbenchShell } from "@/components/ui/primitives";
import { asText, compactNumber, currency } from "@/lib/format";
import { ByteProofPanel, proofStatusLabel } from "../runtime-evidence-panel";
import { isRecord, readNumber, readRecord, readString } from "../runtime-records";
import { AnswerSource, AttachmentChips, getModelChoice, modelRouteValue, nativeModelName, pageTitle, parseDelta, valueOf } from "./shared";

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
