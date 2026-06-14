"use client";

import { type KeyboardEvent, useRef, useState } from "react";
import clsx from "clsx";
import { Lightning, Receipt, WarningCircle } from "@/components/ui/icon";
import { ByteAPI } from "@/lib/api";
import type { BatchJob, HealthResponse, JsonRecord, OptimizationsResponse, RuntimeResponse } from "@/lib/types";
import { Button, DataTable, EmptyState, Field, Metric, Panel, SignalRow, StatusPill, TextareaField } from "@/components/ui/primitives";
import { asText, compactNumber, ms } from "@/lib/format";
import { Diagnostics } from "../runtime-evidence-panel";
import { measuredNumber, readNumber, readString } from "../runtime-records";
import { CockpitHero, ErrorRetry, LeadStat, LiveBadge, MetricSkeleton, RefreshButton, StatTile } from "./dashboard-parts";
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
  const tabRefs = useRef<(HTMLButtonElement | null)[]>([]);

  // Arrow-key roving focus across the tablist (ARIA tabs pattern): Left/Right move and select,
  // Home/End jump to the ends, and focus follows selection.
  const onTabKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const index = TABS.findIndex(([key]) => key === activeTab);
    let next = index;
    if (event.key === "ArrowRight" || event.key === "ArrowDown") next = (index + 1) % TABS.length;
    else if (event.key === "ArrowLeft" || event.key === "ArrowUp") next = (index - 1 + TABS.length) % TABS.length;
    else if (event.key === "Home") next = 0;
    else if (event.key === "End") next = TABS.length - 1;
    else return;
    event.preventDefault();
    setActiveTab(TABS[next][0]);
    tabRefs.current[next]?.focus();
  };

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
  // gate update without a manual reload (was mount-only useLoadEffect — the "not updating" report).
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
  // The brand-scan route returns {ok, findings} and cache/stats returns hit-rate/mode — neither has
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
  // poll is in flight we say "Checking" with a neutral dot — honest, not a premature all-clear.
  const blockers = healthIssues + failedJobs;
  const verdict = !settled ? "Checking system" : blockers === 0 ? "System ready" : `${blockers} blocker${blockers === 1 ? "" : "s"}`;
  const verdictTone = !settled ? "neutral" : blockers === 0 ? "good" : "warn";
  // Live-evidence figures honest-empty to "—" until the overview lands, never a misleading 0.
  const evidence = (key: string) => (summaryRec ? compactNumber(readNumber(summaryRec, key)) : "—");

  return (
    <div>
      {pageTitle(
        "Operations",
        "Runtime health, the optimization path, batch lane, and live diagnostics — refreshed live.",
        <div className="flex items-center gap-2">
          <LiveBadge lastUpdated={lastUpdated} loading={loading} />
          <RefreshButton onClick={refresh} loading={loading} />
        </div>,
      )}
      <ErrorRetry message={error} onRetry={refresh} />

      {/* status hero: verdict line + semantic dot (green ready / amber blockers / checking) + 2x2 metrics */}
      <CockpitHero
        eyebrow="System status"
        lead={
          <>
            <div className="mt-2 flex items-center gap-3">
              <span
                aria-hidden
                className={clsx(
                  "h-2.5 w-2.5 shrink-0 rounded-full",
                  verdictTone === "good" && "bg-positive",
                  verdictTone === "warn" && "bg-caution",
                  verdictTone === "neutral" && "bg-subtle breathe",
                )}
              />
              {initialLoading ? (
                <div className="h-9 w-56 rounded-[var(--radius-control)] shimmer" />
              ) : (
                <p aria-live="polite" className="display truncate text-3xl font-semibold tracking-tight text-foreground sm:text-[2.5rem]">{verdict}</p>
              )}
            </div>
            <p className="mt-4 max-w-[46ch] text-sm leading-6 text-muted">
              {!settled
                ? "Reading runtime health, batch lane, and the brand gate."
                : blockers === 0
                  ? "All API and runtime checks are ready and no batch job needs operator action."
                  : "Open the lanes below to clear non-ready checks and any failed batch jobs."}
            </p>
          </>
        }
        aside={
          // Health issues leads the cluster (the blocker count the verdict summarizes); the other
          // three demote to a tighter column.
          <div className="grid min-w-0 gap-3 sm:grid-cols-[1.3fr_minmax(0,1fr)]">
            <LeadStat icon={WarningCircle} label="Health issues" value={settled ? compactNumber(healthIssues) : "—"} sub="Non-ready checks" tone={healthIssues ? "warn" : "good"} loading={initialLoading} />
            <div className="grid grid-cols-1 gap-3 min-[420px]:grid-cols-3 sm:grid-cols-1">
              <StatTile icon={WarningCircle} label="Failed jobs" value={settled ? compactNumber(failedJobs) : "—"} sub="Need operator action" tone={failedJobs ? "bad" : "neutral"} loading={initialLoading} />
              <StatTile icon={Receipt} label="Queued" value={settled ? compactNumber(queuedJobs) : "—"} sub={`${compactNumber(batchJobs.length)} total jobs`} tone={queuedJobs ? "warn" : "neutral"} loading={initialLoading} />
              <StatTile icon={Lightning} label="Runtime modules" value={settled ? compactNumber((runtime?.modules ?? []).length) : "—"} sub="Loaded inventory" loading={initialLoading} />
            </div>
          </div>
        }
      />

      {/* Real ARIA tablist: roving tabindex + arrow-key navigation, aria-selected on each tab, and
          each panel wired with role=tabpanel + aria-labelledby. The active tab reads as selected
          via surface + a 1px inset border (one elevation idiom — no stacked second shadow). */}
      <div
        role="tablist"
        aria-label="Operations sections"
        className="mt-4 inline-flex max-w-full flex-wrap gap-1 rounded-[var(--radius-control)] border border-line bg-panel p-1"
        onKeyDown={onTabKeyDown}
      >
        {TABS.map(([key, label], index) => (
          <button
            key={key}
            ref={(node) => { tabRefs.current[index] = node; }}
            id={`ops-tab-${key}`}
            type="button"
            role="tab"
            aria-selected={activeTab === key}
            aria-controls={`ops-panel-${key}`}
            tabIndex={activeTab === key ? 0 : -1}
            onClick={() => setActiveTab(key)}
            className={clsx(
              "focus-ring rounded-[var(--radius-chip)] px-3.5 py-1.5 text-sm font-medium transition-colors duration-150",
              activeTab === key ? "border border-line bg-panel-strong text-foreground" : "border border-transparent text-muted hover:text-foreground",
            )}
          >
            {label}
          </button>
        ))}
      </div>

      <div id={`ops-panel-${activeTab}`} role="tabpanel" aria-labelledby={`ops-tab-${activeTab}`} tabIndex={0} className="focus:outline-none mt-4">
      {activeTab === "readiness" ? (
        <SectionGrid>
          {/* System health leads readiness (the verdict derives from it): raised + the widest track;
              live evidence and the module inventory demote to the narrower columns. */}
          <Panel tier="raised" className="lg:col-span-7 xl:col-span-5" title="System health" eyebrow="Readiness">
            <StatusRows
              rows={["status", "database", "gateway", "engine_status", "kv_cache_status"].map((key) => ({
                label: key === "engine_status" ? "execution" : key.replace("_status", "").replace("_", " "),
                status: readString(health ?? {}, key, "checking"),
              }))}
            />
          </Panel>
          <Panel className="lg:col-span-5 xl:col-span-4" title="Live evidence" eyebrow="From recent traffic">
            {/* One loading vocabulary across the viewport: while the hero tiles shimmer, these
                metrics shimmer too (structure-matched) instead of showing a misleading dash/zero. */}
            <div className="grid grid-cols-2 gap-3">
              {initialLoading ? (
                <>
                  <MetricSkeleton />
                  <MetricSkeleton />
                  <MetricSkeleton />
                  <MetricSkeleton />
                </>
              ) : (
                <>
                  <Metric label="Active runtime actions" value={evidence("active_layers")} />
                  <Metric label="Activated actions" value={evidence("activated_actions_recorded")} />
                  <Metric label="Triad wins" value={evidence("triad_wins")} tone={summaryRec && readNumber(summaryRec, "triad_wins") > 0 ? "good" : "neutral"} />
                  <Metric label="No opportunity" value={evidence("triad_no_opportunity")} />
                </>
              )}
            </div>
          </Panel>
          <Panel className="lg:col-span-12 xl:col-span-3" title="Runtime modules" eyebrow="Loaded inventory">
            {initialLoading ? (
              // Chip skeletons match the loaded module chips — no dashed "Loading" empty state.
              <div className="flex flex-wrap gap-1.5">
                {[16, 24, 20, 28, 18, 22].map((w, i) => (
                  <span key={i} className="h-7 rounded-[var(--radius-chip)] shimmer" style={{ width: `${w * 4}px` }} />
                ))}
              </div>
            ) : (runtime?.modules ?? []).length ? (
              <div className="flex flex-wrap gap-1.5">
                {(runtime?.modules ?? []).slice(0, 12).map((module) => (
                  <span key={module} className="rounded-[var(--radius-chip)] border border-line bg-panel-strong px-2 py-1 text-xs font-medium text-muted">{module}</span>
                ))}
              </div>
            ) : (
              <EmptyState title="No modules reported" body="The runtime module inventory appears here once the gateway reports it." />
            )}
          </Panel>
        </SectionGrid>
      ) : null}
      {activeTab === "optimization" ? (
        <SectionGrid>
          <Panel tier="lead" className="lg:col-span-12 xl:col-span-8" title="Evidence groups" eyebrow="Byte path">
            <div className="grid gap-3">
              {(overview?.groups ?? []).map((group) => (
                <div key={group.key} className="rounded-[var(--radius-control)] border border-line bg-background/45 p-4">
                  <h3 className="mb-3 text-sm font-semibold tracking-tight text-foreground">{group.title}</h3>
                  <StatusRows rows={group.layers.map((layer) => ({ label: layer.title, status: layerStatusLabel(layer.status), detail: layerDetail(layer) }))} />
                </div>
              ))}
              {!overview ? <EmptyState title={settled ? "Evidence data unavailable" : "Loading evidence"} body="The optimization evidence groups appear here once the overview loads." /> : null}
            </div>
          </Panel>
          <Panel className="lg:col-span-6 xl:col-span-4" title="Cache and reuse" eyebrow="State">
            {/* Statuses read as pills; the event count reads as a tabular figure (a count is not
                a status) via SignalRow's value slot. */}
            <div className="grid gap-1">
              <SignalRow label="Response cache" status={cacheReady} />
              <SignalRow label="Context cache" status={readString(kvHealth, "status", "checking")} />
              <SignalRow label="Recent events" value={compactNumber(kvEvents.length)} mono />
            </div>
          </Panel>
        </SectionGrid>
      ) : null}
      {activeTab === "execution" ? (
        <SectionGrid>
          <Panel className="lg:col-span-6 xl:col-span-6" title="Engine" eyebrow="Runtime">
            <div className="grid gap-1">
              <SignalRow label="State" status={engineState} />
              <SignalRow label="Profiles" value={compactNumber(engineProfiles.length)} mono />
            </div>
            <div className="mt-4 flex flex-wrap gap-3">
              {/* A runtime state change must not be issued on top of an in-flight one: while either
                  engine mutation runs, both buttons disable so a Stop can't fire mid-Start. */}
              {engineNeedsModel ? <Button onClick={() => (window.location.href = "/setup")}>Setup access</Button> : <Button onClick={() => void engineAction("start")} busy={busy === "start"} disabled={busy === "start" || busy === "stop"}>Start</Button>}
              {engineNeedsModel ? null : <Button variant="outline" onClick={() => void engineAction("stop")} busy={busy === "stop"} disabled={busy === "start" || busy === "stop"}>Stop</Button>}
            </div>
          </Panel>
          <Panel className="lg:col-span-6 xl:col-span-6" title="Runtime compiler" eyebrow="Request path">
            <StatusRows
              rows={[
                { label: "Provider payload", status: layerStatusLabel(layer("provider_payload_compiler")?.status ?? "ready"), detail: layerDetail(layer("provider_payload_compiler") ?? ({ reason: "Minimal request body compiler." } as OptimizationLayerState)) },
                { label: "Output contract", status: layerStatusLabel(layer("output_contract_compiler")?.status ?? "ready"), detail: layerDetail(layer("output_contract_compiler") ?? ({ reason: "Concise response contract compiler." } as OptimizationLayerState)) },
                { label: "Session memory", status: layerStatusLabel(layer("session_memory")?.status ?? "ready"), detail: layerDetail(layer("session_memory") ?? ({ reason: "Stable context store." } as OptimizationLayerState)) },
                { label: "Tool results", status: layerStatusLabel(layer("tool_result_cache")?.status ?? "ready"), detail: layerDetail(layer("tool_result_cache") ?? ({ reason: "Deterministic tool result reuse." } as OptimizationLayerState)) },
              ]}
            />
          </Panel>
          <Panel className="lg:col-span-12 xl:col-span-12" title="Router decision" eyebrow="Routing">
            <TextareaField label="Prompt" value={decisionPrompt} onChange={(event) => setDecisionPrompt(event.target.value)} rows={4} />
            <Button className="mt-4" onClick={() => void decide()} busy={busy === "decide"}>Run decision</Button>
            <div className="mt-4">
              {decision ? (
                <Diagnostics value={decision} />
              ) : (
                <div className="grid gap-1">
                  <SignalRow label="Router" status={readString(routerHealth, "status", "checking")} />
                  <SignalRow label="Profiles" value={compactNumber(routerProfiles.length)} mono />
                </div>
              )}
            </div>
          </Panel>
        </SectionGrid>
      ) : null}
      {activeTab === "batch" ? (
        <SectionGrid>
          <Panel className="lg:col-span-6 xl:col-span-4" title="Submit batch" eyebrow="Offline">
            <Field label="Model" value={batchModel} onChange={(event) => setBatchModel(event.target.value)} />
            <TextareaField label="Prompt" value={batchPrompt} onChange={(event) => setBatchPrompt(event.target.value)} rows={6} />
            <div className="mt-4 flex flex-wrap gap-3">
              <Button variant="outline" onClick={() => void submitBatch(false)} busy={busy === "batch-create"}>Queue</Button>
              <Button onClick={() => void submitBatch(true)} busy={busy === "batch-run-now"}>Run now</Button>
            </div>
          </Panel>
          <Panel className="lg:col-span-12 xl:col-span-8" title="Batch jobs" eyebrow="Same ledger path">
            <DataTable
              rows={batchJobs}
              empty="Queued batch jobs appear here."
              columns={[
                { key: "id", header: "Job", render: (row) => <span className="font-mono text-xs text-foreground">{row.id.slice(0, 10)}</span> },
                { key: "status", header: "Status", render: (row) => <StatusPill status={row.status} /> },
                { key: "model", header: "Model", render: (row) => <span className="text-muted">{row.model}</span> },
                { key: "request", header: "Request", render: (row) => row.request_id ? <span className="font-mono text-xs text-muted">{String(row.request_id)}</span> : "pending" },
                { key: "latency", header: "Latency", align: "right", render: (row) => ms(measuredNumber(row.metrics as JsonRecord | undefined, "latency_ms")) },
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
          <Panel className="lg:col-span-12 xl:col-span-12" title="SLO and batch evidence" eyebrow="Operations">
            <div className="grid min-w-0 gap-3 md:grid-cols-2 2xl:grid-cols-4">
              <Metric label="Jobs" value={compactNumber(batchJobs.length)} />
              <Metric label="Completed" value={compactNumber(completedJobs)} tone={completedJobs ? "good" : "neutral"} />
              {/* Durations the profile never reported render an honest em dash (ms(null)), not a
                  fabricated "0 ms" — coalesced is a count and stays 0 when none have coalesced. */}
              <Metric label="Queue wait" value={ms(measuredNumber(profile, "queue_wait_ms"))} />
              <Metric label="Coalesced" value={compactNumber(readNumber(profile, "coalesced_requests"))} />
              <Metric label="Preflight" value={ms(measuredNumber(profile, "shared_preflight_ms"))} />
              <Metric label="Router overhead" value={ms(measuredNumber(profile, "routed_action_overhead_ms"))} />
            </div>
          </Panel>
        </SectionGrid>
      ) : null}
      {activeTab === "diagnostics" ? (
        <SectionGrid>
          <Panel className="lg:col-span-6 xl:col-span-4" title="Brand gate" eyebrow="Scan">
            <StatusRows rows={[{ label: "Scan", status: brandStatus }]} />
            {brandScan ? <div className="mt-4"><Diagnostics value={brandScan} /></div> : null}
          </Panel>
          <Panel className="lg:col-span-6 xl:col-span-4" title="Policies" eyebrow="Cache">
            {/* Counts read as tabular figures, never status pills. */}
            <div className="grid gap-1">
              <SignalRow label="Cache policies" value={compactNumber(cachePolicies.length)} mono />
              <SignalRow label="Adaptive policies" value={compactNumber(Array.isArray((adaptivePolicy?.policy as JsonRecord | undefined)?.items) ? ((adaptivePolicy?.policy as JsonRecord).items as unknown[]).length : 0)} mono />
              <SignalRow label="Events" value={compactNumber(kvEvents.length)} mono />
            </div>
            <div className="mt-4"><Diagnostics value={{ cacheStats, cachePolicies, adaptivePolicy, kvHealth, kvEvents: kvEvents.slice(0, 8) }} /></div>
          </Panel>
          <Panel className="lg:col-span-6 xl:col-span-4" title="Profiles" eyebrow="Runtime">
            <div className="grid gap-1">
              <SignalRow label="Engine profiles" value={compactNumber(engineProfiles.length)} mono />
              <SignalRow label="Router profiles" value={compactNumber(routerProfiles.length)} mono />
              <SignalRow label="Model observations" value={compactNumber(Array.isArray(capabilities?.capabilities) ? capabilities.capabilities.length : 0)} mono />
            </div>
            <div className="mt-4"><Diagnostics value={{ engineProfiles, routerProfiles, capabilities, runtime }} /></div>
          </Panel>
        </SectionGrid>
      ) : null}
      </div>
    </div>
  );
}
