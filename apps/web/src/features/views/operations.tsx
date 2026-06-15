"use client";

import { useState } from "react";
import clsx from "clsx";
import { Lightning, Receipt, WarningCircle } from "@/components/ui/icon";
import { ByteAPI } from "@/lib/api";
import type { BatchJob, HealthResponse, JsonRecord, OptimizationsResponse, RuntimeResponse } from "@/lib/types";
import { Button, DataTable, EmptyState, Field, InlineError, Metric, Panel, StatusPill, TextareaField } from "@/components/ui/primitives";
import { EMPTY, asText, compactNumber, ms } from "@/lib/format";
import { Diagnostics } from "../runtime-evidence-panel";
import { readNumber, readString } from "../runtime-records";
import { LiveBadge, RefreshButton, StatTile } from "./dashboard-parts";
import { SectionGrid, StatusRows, layerDetail, layerStatusLabel, pageTitle, usePolledLoad, valueOf } from "./shared";
import type { OptimizationLayerState } from "./shared";

type OperationsTab = "readiness" | "optimization" | "execution" | "batch" | "diagnostics";

const TABS: [OperationsTab, string][] = [
  ["readiness", "Readiness"],
  ["optimization", "Optimization"],
  ["execution", "Execution"],
  ["batch", "Batch"],
  ["diagnostics", "Diagnostics"],
];

export function OperationsView() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [runtime, setRuntime] = useState<RuntimeResponse | null>(null);
  const [overview, setOverview] = useState<OptimizationsResponse | null>(null);
  const [profile, setProfile] = useState<JsonRecord | null>(null);
  const [engine, setEngine] = useState<JsonRecord | null>(null);
  const [engineProfiles, setEngineProfiles] = useState<JsonRecord[]>([]);
  const [routerHealth, setRouterHealth] = useState<JsonRecord | null>(null);
  const [routerProfiles, setRouterProfiles] = useState<JsonRecord[]>([]);
  const [cacheStats, setCacheStats] = useState<JsonRecord | null>(null);
  const [cachePolicies, setCachePolicies] = useState<JsonRecord[]>([]);
  const [kvHealth, setKvHealth] = useState<JsonRecord | null>(null);
  const [kvEvents, setKvEvents] = useState<JsonRecord[]>([]);
  const [adaptivePolicy, setAdaptivePolicy] = useState<JsonRecord | null>(null);
  const [capabilities, setCapabilities] = useState<JsonRecord | null>(null);
  const [brandScan, setBrandScan] = useState<JsonRecord | null>(null);
  const [batchJobs, setBatchJobs] = useState<BatchJob[]>([]);
  const [batchPrompt, setBatchPrompt] = useState("Summarize the last support handoff and list follow-up actions.");
  const [batchModel, setBatchModel] = useState("byte-router/auto");
  const [decisionPrompt, setDecisionPrompt] = useState("Classify this support request and choose the cheaper model if quality is safe.");
  const [decision, setDecision] = useState<JsonRecord | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<OperationsTab>("readiness");

  const reload = async () => {
    const [
      healthResult,
      runtimeResult,
      overviewResult,
      profileResult,
      engineResult,
      engineProfilesResult,
      routerHealthResult,
      routerProfilesResult,
      cacheStatsResult,
      cachePoliciesResult,
      kvHealthResult,
      kvEventsResult,
      policyResult,
      capabilitiesResult,
      brandScanResult,
      batchJobsResult,
    ] = await Promise.allSettled([
      ByteAPI.health.check(),
      ByteAPI.health.runtime(),
      ByteAPI.optimizations.overview(),
      ByteAPI.optimizations.profile(),
      ByteAPI.engine.status(),
      ByteAPI.engine.profiles(),
      ByteAPI.router.health(),
      ByteAPI.router.profiles(),
      ByteAPI.cache.stats(),
      ByteAPI.cache.policies(),
      ByteAPI.kv.health(),
      ByteAPI.kv.events(),
      ByteAPI.optimizations.policy(),
      ByteAPI.models.capabilities(),
      ByteAPI.router.brandScan(),
      ByteAPI.batch.list(),
    ]);
    setHealth(valueOf(healthResult, null));
    setRuntime(valueOf(runtimeResult, null));
    setOverview(valueOf(overviewResult, null));
    setProfile(valueOf(profileResult, null));
    setEngine(valueOf(engineResult, null));
    setEngineProfiles(valueOf(engineProfilesResult, []));
    setRouterHealth(valueOf(routerHealthResult, null));
    setRouterProfiles(valueOf(routerProfilesResult, []));
    setCacheStats(valueOf(cacheStatsResult, null));
    setCachePolicies(valueOf(cachePoliciesResult, []));
    setKvHealth(valueOf(kvHealthResult, null));
    setKvEvents(valueOf(kvEventsResult, []));
    setAdaptivePolicy(valueOf(policyResult, null));
    setCapabilities(valueOf(capabilitiesResult, null));
    setBrandScan(valueOf(brandScanResult, null));
    setBatchJobs(valueOf(batchJobsResult, []));
  };

  // Live monitoring view: poll + refetch on focus so queues, batch status, health, and the brand
  // gate update without a manual reload (was mount-only useLoadEffect, the "not updating" report).
  const { lastUpdated, loading, refresh } = usePolledLoad(async (alive) => {
    try {
      await reload();
      if (alive()) setError(null);
    } catch (err) {
      if (alive()) setError(asText(err));
    }
  });

  const engineAction = async (action: "start" | "stop") => {
    setBusy(action);
    try {
      await (action === "start" ? ByteAPI.engine.start() : ByteAPI.engine.stop());
      await reload();
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };

  const decide = async () => {
    setBusy("decide");
    try {
      const result = await ByteAPI.router.decide({ messages: [{ role: "user", content: decisionPrompt }] });
      setDecision(result);
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };

  const submitBatch = async (autoStart = false) => {
    setBusy(autoStart ? "batch-run-now" : "batch-create");
    try {
      await ByteAPI.batch.create({
        model: batchModel,
        messages: [{ role: "user", content: batchPrompt }],
        metadata: { context_kind: "chat", source: "operations" },
        auto_start: autoStart,
      });
      await reload();
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };

  const batchAction = async (job: BatchJob, action: "run" | "cancel") => {
    setBusy(`${action}-${job.id}`);
    try {
      await (action === "run" ? ByteAPI.batch.run(job.id) : ByteAPI.batch.cancel(job.id));
      await reload();
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };
  const healthKeys = ["status", "database", "gateway", "engine_status", "kv_cache_status"];
  const engineState = readString(engine, "status", readString(health, "engine_status", "checking")), engineNeedsModel = engineState === "needs_model" || readString(engine, "last_error", "") === "BYTE_MODEL_ACCESS_REQUIRED";
  const healthIssues = healthKeys.filter((key) => {
    const value = readString(health ?? {}, key, "checking").toLowerCase();
    return !(value.includes("ready") || value.includes("ok"));
  }).length;
  const queuedJobs = batchJobs.filter((job) => job.status === "queued").length;
  const failedJobs = batchJobs.filter((job) => job.status === "failed").length;
  const completedJobs = batchJobs.filter((job) => job.status === "completed").length;
  // The brand-scan route returns {ok, findings} and cache/stats returns hit-rate/mode. Neither has
  // a `status` field, so the old readString(... "status") stuck on "checking"/"ready" falsely.
  const brandStatus = !brandScan ? "checking" : brandScan.ok === false ? "review" : "ready";
  const cacheReady = cacheStats ? "ready" : "checking";
  const layer = (key: string) => (overview?.layers ?? []).find((item) => item.key === key);

  // First load only: skeletons until the first poll lands, so re-polls never flash placeholders
  // over real readings. Health checks read "checking" until health arrives.
  const initialLoading = loading && lastUpdated === null;
  const settled = lastUpdated !== null;
  const summaryRec = overview?.summary as JsonRecord | undefined;
  // Verdict line: blockers are the non-ready checks plus any failed batch job. While the first
  // poll is in flight we say "Checking" with a neutral dot, not a premature all-clear.
  const blockers = healthIssues + failedJobs;
  const verdict = !settled ? "Checking system" : blockers === 0 ? "System ready" : `${blockers} blocker${blockers === 1 ? "" : "s"}`;
  const verdictTone = !settled ? "neutral" : blockers === 0 ? "good" : "warn";
  // Live-evidence figures stay empty until the overview lands, never a misleading 0.
  const evidence = (key: string) => (summaryRec ? compactNumber(readNumber(summaryRec, key)) : EMPTY);
  // Batch profile figures default to 0 via readNumber; render EMPTY when the key is absent so an
  // unreported metric is not shown as a measured zero. A real 0 still formats.
  const profileHas = (key: string) => typeof profile?.[key] === "number" && Number.isFinite(profile[key] as number);
  const profileMs = (key: string) => (profileHas(key) ? ms(readNumber(profile, key)) : EMPTY);
  const profileNum = (key: string) => (profileHas(key) ? compactNumber(readNumber(profile, key)) : EMPTY);

  return (
    <div>
      {pageTitle(
        "Operations",
        "Runtime health, the optimization path, batch lane, and live diagnostics, refreshed live.",
        <div className="flex items-center gap-2">
          <LiveBadge lastUpdated={lastUpdated} loading={loading} />
          <RefreshButton onClick={refresh} loading={loading} />
        </div>,
      )}
      <InlineError message={error} />

      {/* Status hero: one neutral verdict line with a small status dot, never a blue card. The
          dot is the only color and it is semantic (green ready / amber blockers / quiet checking). */}
      <section className="surface-in rounded-2xl border border-line bg-panel p-6 shadow-sm sm:p-7">
        <div className="grid gap-6 lg:grid-cols-[minmax(0,0.85fr)_minmax(0,1fr)] lg:items-center lg:gap-10">
          <div className="min-w-0">
            <p className="eyebrow">System status</p>
            <div className="mt-2 flex items-center gap-3">
              <span
                className={clsx(
                  "h-2.5 w-2.5 shrink-0 rounded-full",
                  verdictTone === "good" && "bg-positive",
                  verdictTone === "warn" && "bg-caution breathe",
                  verdictTone === "neutral" && "bg-subtle breathe",
                )}
              />
              {initialLoading ? (
                <div className="h-9 w-56 rounded-md shimmer" />
              ) : (
                <p className="truncate text-3xl font-semibold leading-none tracking-tight text-foreground sm:text-4xl">{verdict}</p>
              )}
            </div>
            <p className="mt-4 max-w-[46ch] text-sm leading-6 text-muted">
              {!settled
                ? "Reading runtime health, batch lane, and the brand gate."
                : blockers === 0
                  ? "All API and runtime checks are ready and no batch job needs operator action."
                  : "Open the lanes below to clear non-ready checks and any failed batch jobs."}
            </p>
          </div>

          <div className="grid min-w-0 grid-cols-2 gap-3">
            <StatTile icon={WarningCircle} label="Health issues" value={settled ? compactNumber(healthIssues) : EMPTY} sub="Non-ready checks" tone={healthIssues ? "warn" : "good"} loading={initialLoading} />
            <StatTile icon={WarningCircle} label="Failed jobs" value={settled ? compactNumber(failedJobs) : EMPTY} sub="Need operator action" tone={failedJobs ? "bad" : "neutral"} loading={initialLoading} />
            <StatTile icon={Receipt} label="Queued" value={settled ? compactNumber(queuedJobs) : EMPTY} sub={`${compactNumber(batchJobs.length)} total jobs`} tone={queuedJobs ? "warn" : "neutral"} loading={initialLoading} />
            <StatTile icon={Lightning} label="Runtime modules" value={settled ? compactNumber((runtime?.modules ?? []).length) : EMPTY} sub="Loaded inventory" loading={initialLoading} />
          </div>
        </div>
      </section>

      {/* Calm segmented control: the active tab lifts on the panel-strong surface, never a blue
          fill. Inactive tabs are quiet muted text that warm to foreground on hover. */}
      <div className="mt-4 inline-flex max-w-full flex-wrap gap-1 rounded-lg border border-line bg-panel p-1 shadow-sm">
        {TABS.map(([key, label]) => (
          <button
            key={key}
            type="button"
            onClick={() => setActiveTab(key)}
            aria-pressed={activeTab === key}
            className={clsx(
              "focus-ring rounded-md px-3.5 py-1.5 text-sm font-medium transition-colors duration-150",
              activeTab === key ? "bg-panel-strong text-foreground shadow-sm" : "text-muted hover:text-foreground",
            )}
          >
            {label}
          </button>
        ))}
      </div>

      <div className="mt-4">
      {activeTab === "readiness" ? (
        <SectionGrid>
          <Panel className="xl:col-span-4" title="System health" eyebrow="Readiness">
            <StatusRows
              rows={["status", "database", "gateway", "engine_status", "kv_cache_status"].map((key) => ({
                label: key === "engine_status" ? "execution" : key.replace("_status", "").replace("_", " "),
                status: readString(health ?? {}, key, "checking"),
              }))}
            />
          </Panel>
          <Panel className="xl:col-span-4" title="Live evidence" eyebrow="From recent traffic">
            <div className="grid grid-cols-2 gap-3">
              <Metric label="Active runtime actions" value={evidence("active_layers")} />
              <Metric label="Activated actions" value={evidence("activated_actions_recorded")} />
              <Metric label="Triad wins" value={evidence("triad_wins")} tone={summaryRec && readNumber(summaryRec, "triad_wins") > 0 ? "good" : "neutral"} />
              <Metric label="No opportunity" value={evidence("triad_no_opportunity")} />
            </div>
          </Panel>
          <Panel className="xl:col-span-4" title="Runtime modules" eyebrow="Loaded inventory">
            {(runtime?.modules ?? []).length ? (
              <div className="flex flex-wrap gap-1.5">
                {(runtime?.modules ?? []).slice(0, 12).map((module) => (
                  <span key={module} className="rounded-md border border-line bg-panel-strong px-2 py-1 text-xs font-medium text-muted">{module}</span>
                ))}
              </div>
            ) : (
              <EmptyState title={settled ? "No modules reported" : "Loading modules"} body="The runtime module inventory appears here once the gateway reports it." />
            )}
          </Panel>
        </SectionGrid>
      ) : null}
      {activeTab === "optimization" ? (
        <SectionGrid>
          <Panel className="xl:col-span-8" title="Evidence groups" eyebrow="Byte path">
            <div className="grid gap-3">
              {(overview?.groups ?? []).map((group) => (
                <div key={group.key} className="rounded-lg border border-line bg-background/45 p-4">
                  <h3 className="mb-3 text-sm font-semibold tracking-tight text-foreground">{group.title}</h3>
                  <StatusRows rows={group.layers.map((layer) => ({ label: layer.title, status: layerStatusLabel(layer.status), detail: layerDetail(layer) }))} />
                </div>
              ))}
              {!overview ? <EmptyState title={settled ? "Evidence data unavailable" : "Loading evidence"} body="The optimization evidence groups appear here once the overview loads." /> : null}
            </div>
          </Panel>
          <Panel className="xl:col-span-4" title="Cache and reuse" eyebrow="State">
            <StatusRows
              rows={[
                { label: "Response cache", status: cacheReady },
                { label: "Context cache", status: readString(kvHealth, "status", "checking") },
                { label: "Recent events", status: compactNumber(kvEvents.length) },
              ]}
            />
          </Panel>
        </SectionGrid>
      ) : null}
      {activeTab === "execution" ? (
        <SectionGrid>
          <Panel className="xl:col-span-6" title="Engine" eyebrow="Runtime">
            <StatusRows rows={[{ label: "State", status: engineState }, { label: "Profiles", status: compactNumber(engineProfiles.length) }]} />
            <div className="mt-4 flex flex-wrap gap-3">
              {engineNeedsModel ? <Button onClick={() => (window.location.href = "/setup")}>Setup access</Button> : <Button onClick={() => void engineAction("start")} busy={busy === "start"}>Start</Button>}
              {engineNeedsModel ? null : <Button variant="outline" onClick={() => void engineAction("stop")} busy={busy === "stop"}>Stop</Button>}
            </div>
          </Panel>
          <Panel className="xl:col-span-6" title="Runtime compiler" eyebrow="Request path">
            <StatusRows
              rows={[
                { label: "Provider payload", status: layerStatusLabel(layer("provider_payload_compiler")?.status ?? "ready"), detail: layerDetail(layer("provider_payload_compiler") ?? ({ reason: "Minimal request body compiler." } as OptimizationLayerState)) },
                { label: "Output contract", status: layerStatusLabel(layer("output_contract_compiler")?.status ?? "ready"), detail: layerDetail(layer("output_contract_compiler") ?? ({ reason: "Concise response contract compiler." } as OptimizationLayerState)) },
                { label: "Session memory", status: layerStatusLabel(layer("session_memory")?.status ?? "ready"), detail: layerDetail(layer("session_memory") ?? ({ reason: "Stable context store." } as OptimizationLayerState)) },
                { label: "Tool results", status: layerStatusLabel(layer("tool_result_cache")?.status ?? "ready"), detail: layerDetail(layer("tool_result_cache") ?? ({ reason: "Deterministic tool result reuse." } as OptimizationLayerState)) },
              ]}
            />
          </Panel>
          <Panel className="xl:col-span-12" title="Router decision" eyebrow="Routing">
            <TextareaField label="Prompt" value={decisionPrompt} onChange={(event) => setDecisionPrompt(event.target.value)} rows={4} />
            <Button className="mt-4" onClick={() => void decide()} busy={busy === "decide"}>Run decision</Button>
            <div className="mt-4">
              {decision ? <Diagnostics value={decision} /> : <StatusRows rows={[{ label: "Router", status: readString(routerHealth, "status", "checking") }, { label: "Profiles", status: compactNumber(routerProfiles.length) }]} />}
            </div>
          </Panel>
        </SectionGrid>
      ) : null}
      {activeTab === "batch" ? (
        <SectionGrid>
          <Panel className="xl:col-span-4" title="Submit batch" eyebrow="Offline">
            <Field label="Model" value={batchModel} onChange={(event) => setBatchModel(event.target.value)} />
            <TextareaField label="Prompt" value={batchPrompt} onChange={(event) => setBatchPrompt(event.target.value)} rows={6} />
            <div className="mt-4 flex flex-wrap gap-3">
              <Button variant="outline" onClick={() => void submitBatch(false)} busy={busy === "batch-create"}>Queue</Button>
              <Button onClick={() => void submitBatch(true)} busy={busy === "batch-run-now"}>Run now</Button>
            </div>
          </Panel>
          <Panel className="xl:col-span-8" title="Batch jobs" eyebrow="Same ledger path">
            <DataTable
              rows={batchJobs}
              empty="Queued batch jobs appear here."
              columns={[
                { key: "id", header: "Job", render: (row) => <span className="font-mono text-xs text-foreground">{row.id.slice(0, 10)}</span> },
                { key: "status", header: "Status", render: (row) => <StatusPill status={row.status} /> },
                { key: "model", header: "Model", render: (row) => <span className="font-mono text-xs text-muted">{row.model}</span> },
                { key: "request", header: "Request", render: (row) => row.request_id ? <span className="font-mono text-xs text-muted">{String(row.request_id)}</span> : "pending" },
                { key: "latency", header: "Latency", render: (row) => ms(readNumber(row.metrics as JsonRecord | undefined, "latency_ms")) },
                {
                  key: "actions",
                  header: "Actions",
                  render: (row) => (
                    <div className="flex flex-wrap gap-2">
                      {row.status === "queued" || row.status === "failed" ? <Button size="minor" variant="outline" onClick={() => void batchAction(row, "run")} busy={busy === `run-${row.id}`}>Run</Button> : null}
                      {row.status === "queued" || row.status === "failed" ? <Button size="minor" variant="quiet" onClick={() => void batchAction(row, "cancel")} busy={busy === `cancel-${row.id}`}>Cancel</Button> : null}
                    </div>
                  ),
                },
              ]}
            />
          </Panel>
          <Panel className="xl:col-span-12" title="SLO and batch evidence" eyebrow="Operations">
            <div className="grid min-w-0 gap-3 md:grid-cols-2 2xl:grid-cols-4">
              <Metric label="Jobs" value={compactNumber(batchJobs.length)} />
              <Metric label="Completed" value={compactNumber(completedJobs)} tone={completedJobs ? "good" : "neutral"} />
              <Metric label="Queue wait" value={profileMs("queue_wait_ms")} />
              <Metric label="Coalesced" value={profileNum("coalesced_requests")} />
              <Metric label="Preflight" value={profileMs("shared_preflight_ms")} />
              <Metric label="Router overhead" value={profileMs("routed_action_overhead_ms")} />
            </div>
          </Panel>
        </SectionGrid>
      ) : null}
      {activeTab === "diagnostics" ? (
        <SectionGrid>
          <Panel className="xl:col-span-4" title="Brand gate" eyebrow="Scan">
            <StatusRows rows={[{ label: "Scan", status: brandStatus }]} />
            {brandScan ? <div className="mt-4"><Diagnostics value={brandScan} /></div> : null}
          </Panel>
          <Panel className="xl:col-span-4" title="Policies" eyebrow="Cache">
            <StatusRows rows={[{ label: "Cache policies", status: compactNumber(cachePolicies.length) }, { label: "Adaptive policies", status: compactNumber(Array.isArray((adaptivePolicy?.policy as JsonRecord | undefined)?.items) ? ((adaptivePolicy?.policy as JsonRecord).items as unknown[]).length : 0) }, { label: "Events", status: compactNumber(kvEvents.length) }]} />
            <div className="mt-4"><Diagnostics value={{ cacheStats, cachePolicies, adaptivePolicy, kvHealth, kvEvents: kvEvents.slice(0, 8) }} /></div>
          </Panel>
          <Panel className="xl:col-span-4" title="Profiles" eyebrow="Runtime">
            <StatusRows rows={[{ label: "Engine profiles", status: compactNumber(engineProfiles.length) }, { label: "Router profiles", status: compactNumber(routerProfiles.length) }, { label: "Model observations", status: compactNumber(Array.isArray(capabilities?.capabilities) ? capabilities.capabilities.length : 0) }]} />
            <div className="mt-4"><Diagnostics value={{ engineProfiles, routerProfiles, capabilities, runtime }} /></div>
          </Panel>
        </SectionGrid>
      ) : null}
      </div>
    </div>
  );
}
