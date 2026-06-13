"use client";

import { useState } from "react";
import { ByteAPI } from "@/lib/api";
import type { BatchJob, HealthResponse, JsonRecord, OptimizationsResponse, RuntimeResponse } from "@/lib/types";
import { Button, CommandBar, DataTable, EmptyState, Field, InlineError, Metric, Panel, SignalRow, StatusPill, TextareaField } from "@/components/ui/primitives";
import { asText, compactNumber, ms } from "@/lib/format";
import { Diagnostics } from "../runtime-evidence-panel";
import { readNumber, readString } from "../runtime-records";
import { SectionGrid, StatusRows, layerDetail, layerStatusLabel, pageTitle, usePolledLoad, valueOf } from "./shared";
import { LiveBadge, RefreshButton } from "./dashboard-parts";
import type { OptimizationLayerState } from "./shared";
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
  const [activeTab, setActiveTab] = useState<"readiness" | "optimization" | "execution" | "batch" | "diagnostics">("readiness");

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
  return (
    <div>
      {pageTitle(
        "Operations",
        "Queues, runtime, SLO, batch, diagnostics.",
        <div className="flex items-center gap-2">
          <LiveBadge lastUpdated={lastUpdated} loading={loading} />
          <RefreshButton onClick={refresh} loading={loading} />
        </div>,
      )}
      <CommandBar label="Command board">
        {[
          ["readiness", "Readiness"],
          ["optimization", "Optimization"],
          ["execution", "Execution"],
          ["batch", "Batch"],
          ["diagnostics", "Diagnostics"],
        ].map(([key, label]) => (
          <button
            key={key}
            type="button"
            onClick={() => setActiveTab(key as typeof activeTab)}
            className={`focus-ring border px-3 py-2 eyebrow transition ${activeTab === key ? "border-accent bg-accent-soft text-accent" : "border-line bg-background/55 text-muted hover:text-foreground"}`}
          >
            {label}
          </button>
        ))}
      </CommandBar>
      <SectionGrid>
        <Panel className="xl:col-span-3" title="Priority" eyebrow="blockers">
          <SignalRow label="Health issues" value={compactNumber(healthIssues)} status={healthIssues ? "review" : "ready"} detail="Non-ready API/runtime checks." />
          <SignalRow label="Failed batch jobs" value={compactNumber(failedJobs)} status={failedJobs ? "failed" : "clear"} detail="Jobs requiring operator action." />
        </Panel>
        <Panel className="xl:col-span-3" title="SLO lane" eyebrow="latency">
          <SignalRow label="Queue wait" value={ms(readNumber(profile, "queue_wait_ms"))} detail="Observed scheduler wait." />
          <SignalRow label="Coalesced" value={compactNumber(readNumber(profile, "coalesced_requests"))} detail="Requests merged by SLO class." />
        </Panel>
        <Panel className="xl:col-span-3" title="Batch lane" eyebrow="offline">
          <SignalRow label="Queued" value={compactNumber(queuedJobs)} status={queuedJobs ? "pending" : "clear"} detail="Ready for offline run." />
          <SignalRow label="Completed" value={compactNumber(completedJobs)} status="ready" detail={`${compactNumber(batchJobs.length)} total jobs.`} />
        </Panel>
        <Panel className="xl:col-span-3" title="Diagnostics" eyebrow="signals">
          <SignalRow label="Brand gate" status={brandStatus} detail="Product naming scan." />
          <SignalRow label="Runtime modules" value={compactNumber((runtime?.modules ?? []).length)} detail="Loaded module inventory." />
        </Panel>
      </SectionGrid>
      <div className="mt-4" />
      {activeTab === "readiness" ? (
        <SectionGrid>
          <Panel className="xl:col-span-4" title="System health" eyebrow="readiness">
            <StatusRows
              rows={["status", "database", "gateway", "engine_status", "kv_cache_status"].map((key) => ({
                label: key === "engine_status" ? "execution" : key.replace("_status", "").replace("_", " "),
                status: readString(health ?? {}, key, "checking"),
              }))}
            />
          </Panel>
          <Panel className="xl:col-span-4" title="Live evidence" eyebrow="summary">
            <div className="grid grid-cols-2 gap-3">
              <Metric label="Active runtime actions" value={compactNumber(readNumber(overview?.summary as JsonRecord | undefined, "active_layers"))} />
              <Metric label="Activated actions" value={compactNumber(readNumber(overview?.summary as JsonRecord | undefined, "activated_actions_recorded"))} />
              <Metric label="Triad wins" value={compactNumber(readNumber(overview?.summary as JsonRecord | undefined, "triad_wins"))} />
              <Metric label="No opportunity" value={compactNumber(readNumber(overview?.summary as JsonRecord | undefined, "triad_no_opportunity"))} />
            </div>
          </Panel>
          <Panel className="xl:col-span-4" title="Runtime modules" eyebrow="modules">
            <div className="flex flex-wrap gap-2">
              {(runtime?.modules ?? []).slice(0, 12).map((module) => (
                <span key={module} className="border border-line bg-background/45 px-2 py-1 eyebrow text-muted">{module}</span>
              ))}
            </div>
          </Panel>
        </SectionGrid>
      ) : null}
      {activeTab === "optimization" ? (
        <SectionGrid>
          <Panel className="xl:col-span-8" title="Evidence groups" eyebrow="byte path">
            <div className="grid gap-3">
              {(overview?.groups ?? []).map((group) => (
                <div key={group.key} className="border border-line bg-background/45 p-3">
                  <h3 className="mb-3 text-sm font-semibold text-foreground">{group.title}</h3>
                  <StatusRows rows={group.layers.map((layer) => ({ label: layer.title, status: layerStatusLabel(layer.status), detail: layerDetail(layer) }))} />
                </div>
              ))}
              {!overview ? <EmptyState title="Evidence data unavailable" body="Start the API and reload this page." /> : null}
            </div>
          </Panel>
          <Panel className="xl:col-span-4" title="Cache and reuse" eyebrow="state">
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
          <Panel className="xl:col-span-6" title="Engine" eyebrow="runtime">
            <StatusRows rows={[{ label: "State", status: engineState }, { label: "Profiles", status: compactNumber(engineProfiles.length) }]} />
            <div className="mt-4 flex flex-wrap gap-3">
              {engineNeedsModel ? <Button onClick={() => (window.location.href = "/setup")}>Setup access</Button> : <Button onClick={() => void engineAction("start")} busy={busy === "start"}>Start</Button>}
              {engineNeedsModel ? null : <Button variant="outline" onClick={() => void engineAction("stop")} busy={busy === "stop"}>Stop</Button>}
            </div>
          </Panel>
          <Panel className="xl:col-span-6" title="Runtime compiler" eyebrow="request path">
            <StatusRows
              rows={[
                { label: "Provider payload", status: layerStatusLabel(layer("provider_payload_compiler")?.status ?? "ready"), detail: layerDetail(layer("provider_payload_compiler") ?? ({ reason: "Minimal request body compiler." } as OptimizationLayerState)) },
                { label: "Output contract", status: layerStatusLabel(layer("output_contract_compiler")?.status ?? "ready"), detail: layerDetail(layer("output_contract_compiler") ?? ({ reason: "Concise response contract compiler." } as OptimizationLayerState)) },
                { label: "Session memory", status: layerStatusLabel(layer("session_memory")?.status ?? "ready"), detail: layerDetail(layer("session_memory") ?? ({ reason: "Stable context store." } as OptimizationLayerState)) },
                { label: "Tool results", status: layerStatusLabel(layer("tool_result_cache")?.status ?? "ready"), detail: layerDetail(layer("tool_result_cache") ?? ({ reason: "Deterministic tool result reuse." } as OptimizationLayerState)) },
              ]}
            />
          </Panel>
          <Panel className="xl:col-span-12" title="Router decision" eyebrow="routing">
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
          <Panel className="xl:col-span-4" title="Submit batch" eyebrow="offline">
            <Field label="Model" value={batchModel} onChange={(event) => setBatchModel(event.target.value)} />
            <TextareaField label="Prompt" value={batchPrompt} onChange={(event) => setBatchPrompt(event.target.value)} rows={6} />
            <div className="mt-4 flex flex-wrap gap-3">
              <Button variant="outline" onClick={() => void submitBatch(false)} busy={busy === "batch-create"}>Queue</Button>
              <Button onClick={() => void submitBatch(true)} busy={busy === "batch-run-now"}>Run now</Button>
            </div>
          </Panel>
          <Panel className="xl:col-span-8" title="Batch jobs" eyebrow="same ledger path">
            <DataTable
              rows={batchJobs}
              empty="Queued batch jobs appear here."
              columns={[
                { key: "id", header: "Job", render: (row) => <span className="font-mono text-xs">{row.id.slice(0, 10)}</span> },
                { key: "status", header: "Status", render: (row) => <StatusPill status={row.status} /> },
                { key: "model", header: "Model", render: (row) => row.model },
                { key: "request", header: "Request", render: (row) => row.request_id ? <span className="font-mono text-xs">{String(row.request_id)}</span> : "pending" },
                { key: "latency", header: "Latency", render: (row) => ms(readNumber(row.metrics as JsonRecord | undefined, "latency_ms")) },
                {
                  key: "actions",
                  header: "Actions",
                  render: (row) => (
                    <div className="flex flex-wrap gap-2">
                      {row.status === "queued" || row.status === "failed" ? <Button className="min-h-8 px-3 py-1 text-xs" variant="outline" onClick={() => void batchAction(row, "run")} busy={busy === `run-${row.id}`}>Run</Button> : null}
                      {row.status === "queued" || row.status === "failed" ? <Button className="min-h-8 px-3 py-1 text-xs" variant="quiet" onClick={() => void batchAction(row, "cancel")} busy={busy === `cancel-${row.id}`}>Cancel</Button> : null}
                    </div>
                  ),
                },
              ]}
            />
          </Panel>
          <Panel className="xl:col-span-12" title="SLO and batch evidence" eyebrow="operations">
            <div className="grid min-w-0 gap-4 md:grid-cols-2 2xl:grid-cols-4">
              <Metric label="Jobs" value={compactNumber(batchJobs.length)} />
              <Metric label="Completed" value={compactNumber(batchJobs.filter((job) => job.status === "completed").length)} />
              <Metric label="Queue wait" value={ms(readNumber(profile, "queue_wait_ms"))} />
              <Metric label="Coalesced" value={compactNumber(readNumber(profile, "coalesced_requests"))} />
              <Metric label="Preflight" value={ms(readNumber(profile, "shared_preflight_ms"))} />
              <Metric label="Router overhead" value={ms(readNumber(profile, "routed_action_overhead_ms"))} />
            </div>
          </Panel>
        </SectionGrid>
      ) : null}
      {activeTab === "diagnostics" ? (
        <SectionGrid>
          <Panel className="xl:col-span-4" title="Brand gate" eyebrow="scan">
            <StatusRows rows={[{ label: "Scan", status: brandStatus }]} />
            {brandScan ? <div className="mt-4"><Diagnostics value={brandScan} /></div> : null}
          </Panel>
          <Panel className="xl:col-span-4" title="Policies" eyebrow="cache">
            <StatusRows rows={[{ label: "Cache policies", status: compactNumber(cachePolicies.length) }, { label: "Adaptive policies", status: compactNumber(Array.isArray((adaptivePolicy?.policy as JsonRecord | undefined)?.items) ? ((adaptivePolicy?.policy as JsonRecord).items as unknown[]).length : 0) }, { label: "Events", status: compactNumber(kvEvents.length) }]} />
            <div className="mt-4"><Diagnostics value={{ cacheStats, cachePolicies, adaptivePolicy, kvHealth, kvEvents: kvEvents.slice(0, 8) }} /></div>
          </Panel>
          <Panel className="xl:col-span-4" title="Profiles" eyebrow="runtime">
            <StatusRows rows={[{ label: "Engine profiles", status: compactNumber(engineProfiles.length) }, { label: "Router profiles", status: compactNumber(routerProfiles.length) }, { label: "Model observations", status: compactNumber(Array.isArray(capabilities?.capabilities) ? capabilities.capabilities.length : 0) }]} />
            <div className="mt-4"><Diagnostics value={{ engineProfiles, routerProfiles, capabilities, runtime }} /></div>
          </Panel>
        </SectionGrid>
      ) : null}
      <InlineError message={error} />
    </div>
  );
}
