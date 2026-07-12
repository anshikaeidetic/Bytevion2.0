"use client";

import clsx from "clsx";
import { useEffect, useState } from "react";

import { Circuitry, Receipt, ShieldCheck, WarningCircle } from "@/components/ui/icon";
import { Button, DataTable, EmptyState, Field, InlineError, Metric, Panel, SelectField, SignalRow, StatusPill, TextareaField } from "@/components/ui/primitives";
import { ByteAPI } from "@/lib/api";
import { asText, compactNumber, currency, ms, percent } from "@/lib/format";
import type { BatchJob, HealthResponse, JsonRecord, OptimizationsResponse, ProviderModel, RuntimeResponse } from "@/lib/types";

import { Diagnostics } from "../runtime-evidence-panel";
import { LiveBadge, RefreshButton, StatTile } from "./dashboard-parts";
import { SectionGrid, pageTitle } from "./shared";

type OperationsTab = "readiness" | "optimization" | "batch" | "proofs" | "diagnostics";

const TABS: [OperationsTab, string][] = [
  ["readiness", "Readiness"],
  ["optimization", "Optimization"],
  ["batch", "Batch"],
  ["proofs", "Proofs & plans"],
  ["diagnostics", "Diagnostics"],
];

export function OperationsView() {
  const [activeTab, setActiveTab] = useState<OperationsTab>("readiness");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [runtime, setRuntime] = useState<RuntimeResponse | null>(null);
  const [overview, setOverview] = useState<OptimizationsResponse | null>(null);
  const [samples, setSamples] = useState<JsonRecord[]>([]);
  const [batchJobs, setBatchJobs] = useState<BatchJob[]>([]);
  const [models, setModels] = useState<ProviderModel[]>([]);
  const [runs, setRuns] = useState<JsonRecord[]>([]);
  const [capabilities, setCapabilities] = useState<JsonRecord | null>(null);
  const [brandScan, setBrandScan] = useState<JsonRecord | null>(null);
  const [cacheStats, setCacheStats] = useState<JsonRecord | null>(null);
  const [result, setResult] = useState<JsonRecord | null>(null);
  const [batchModel, setBatchModel] = useState("");
  const [batchPrompt, setBatchPrompt] = useState("");
  const [proofPrompt, setProofPrompt] = useState("");
  const [proofMethod, setProofMethod] = useState("byte_exact_work");
  const [planTask, setPlanTask] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [lastUpdated, setLastUpdated] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refresh = async () => {
    setLoading(true);
    const responses = await Promise.allSettled([
      ByteAPI.health.check(),
      ByteAPI.health.runtime(),
      ByteAPI.optimizations.overview(),
      ByteAPI.optimizations.pairedSamples(100),
      ByteAPI.batch.list(),
      ByteAPI.models.list(true),
      ByteAPI.proofs.runs(),
      ByteAPI.models.capabilities(),
      ByteAPI.diagnostics.brandScan(),
      ByteAPI.cache.stats(),
    ]);
    setHealth(responses[0].status === "fulfilled" ? responses[0].value : null);
    setRuntime(responses[1].status === "fulfilled" ? responses[1].value : null);
    setOverview(responses[2].status === "fulfilled" ? responses[2].value : null);
    setSamples(responses[3].status === "fulfilled" ? responses[3].value : []);
    setBatchJobs(responses[4].status === "fulfilled" ? responses[4].value : []);
    const modelRows = responses[5].status === "fulfilled" ? responses[5].value.filter((model) => model.enabled && model.byte_alias) : [];
    setModels(modelRows);
    setBatchModel((current) => modelRows.some((model) => model.byte_alias === current) ? current : modelRows[0]?.byte_alias ?? "");
    setRuns(responses[6].status === "fulfilled" ? responses[6].value : []);
    setCapabilities(responses[7].status === "fulfilled" ? responses[7].value : null);
    setBrandScan(responses[8].status === "fulfilled" ? responses[8].value : null);
    setCacheStats(responses[9].status === "fulfilled" ? responses[9].value : null);
    const rejected = responses.find((item) => item.status === "rejected") as PromiseRejectedResult | undefined;
    setError(rejected ? asText(rejected.reason) : null);
    setLastUpdated(Date.now());
    setLoading(false);
  };

  useEffect(() => {
    const timer = window.setTimeout(() => void refresh(), 0);
    return () => window.clearTimeout(timer);
  }, []);

  const runAction = async (id: string, action: () => Promise<JsonRecord | BatchJob>) => {
    setBusy(id);
    setError(null);
    try {
      const response = await action();
      setResult(response as JsonRecord);
      await refresh();
    } catch (reason) {
      setError(asText(reason));
    } finally {
      setBusy(null);
    }
  };

  const createBatch = () => runAction("batch-create", async () => ByteAPI.batch.create({
    model: batchModel,
    messages: [{ role: "user", content: batchPrompt }],
    auto_start: true,
  }) as unknown as Promise<JsonRecord>);

  const runProof = () => runAction("proof", () => ByteAPI.proofs.run({
    suite: [proofPrompt],
    samples_per_task: 30,
    model: batchModel,
    harness: "admin",
    method_ids: [proofMethod],
  }));

  const exportReceipt = async () => {
    setBusy("receipt");
    try {
      const receipt = await ByteAPI.proofs.receipt();
      const url = URL.createObjectURL(new Blob([JSON.stringify(receipt, null, 2)], { type: "application/json" }));
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = "byte-receipt.json";
      anchor.click();
      URL.revokeObjectURL(url);
    } catch (reason) {
      setError(asText(reason));
    } finally {
      setBusy(null);
    }
  };

  const summary = overview?.summary;
  const healthIssues = health ? [health.status, health.database, health.gateway].filter((value) => value && !["ok", "ready", "healthy"].includes(String(value).toLowerCase())).length : 0;
  const failedJobs = batchJobs.filter((job) => job.status === "failed").length;
  const qualityRegressions = samples.filter((sample) => Boolean(sample.direct_quality_passed) && !Boolean(sample.byte_quality_passed));

  return (
    <div>
      {pageTitle(
        "Optimization Lab",
        "Certification, paired evidence, exact-endpoint methods, and runtime diagnostics.",
        <div className="flex items-center gap-2">
          <LiveBadge lastUpdated={lastUpdated} loading={loading} />
          <RefreshButton onClick={() => void refresh()} loading={loading} />
        </div>,
      )}
      <InlineError message={error} />

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatTile icon={ShieldCheck} label="Health issues" value={compactNumber(healthIssues)} sub="Readiness checks" tone={healthIssues ? "warn" : "good"} loading={loading && !lastUpdated} />
        <StatTile icon={Circuitry} label="Certification cells" value={compactNumber(summary?.certification_cells)} sub={`${compactNumber(summary?.active_certification_cells)} active`} loading={loading && !lastUpdated} />
        <StatTile icon={Receipt} label="Run bundles" value={compactNumber(runs.length)} sub="Recorded proofs" loading={loading && !lastUpdated} />
        <StatTile icon={WarningCircle} label="Failed jobs" value={compactNumber(failedJobs)} sub={`${compactNumber(batchJobs.length)} batch jobs`} tone={failedJobs ? "bad" : "neutral"} loading={loading && !lastUpdated} />
      </div>

      <div className="mt-4 inline-flex max-w-full flex-wrap gap-1 rounded-md border border-line bg-panel p-1">
        {TABS.map(([key, label]) => (
          <button
            key={key}
            type="button"
            onClick={() => setActiveTab(key)}
            aria-pressed={activeTab === key}
            className={clsx("focus-ring rounded-md px-3.5 py-1.5 text-sm font-medium", activeTab === key ? "bg-panel-strong text-foreground" : "text-muted hover:text-foreground")}
          >
            {label}
          </button>
        ))}
      </div>

      <div className="mt-4">
        {activeTab === "readiness" ? (
          <SectionGrid>
            <Panel className="xl:col-span-4" title="API" eyebrow="readiness">
              <SignalRow label="Status" status={health?.status ?? "checking"} />
              <SignalRow label="Database" status={health?.database ?? "checking"} />
              <SignalRow label="Gateway" status={health?.gateway ?? "checking"} />
            </Panel>
            <Panel className="xl:col-span-4" title="Runtime" eyebrow="loaded modules">
              <SignalRow label="Modules" value={compactNumber(runtime?.modules?.length)} />
              <SignalRow label="Engine" value={compactNumber(runtime?.engine?.length)} />
              <SignalRow label="Sandbox" value={compactNumber(runtime?.sandbox?.length)} />
            </Panel>
            <Panel className="xl:col-span-4" title="Integrity" eyebrow="hard failures">
              <SignalRow label="Endpoint identity" value={compactNumber(summary?.endpoint_identity_violations)} status={summary?.endpoint_identity_violations ? "failed" : "verified"} />
              <SignalRow label="Quality regressions" value={compactNumber(summary?.quality_regressions)} status={summary?.quality_regressions ? "failed" : "clear"} />
              <SignalRow label="Usage untrusted" value={compactNumber(summary?.usage_untrusted_samples)} />
            </Panel>
          </SectionGrid>
        ) : null}

        {activeTab === "optimization" ? (
          <SectionGrid>
            <Panel className="xl:col-span-4" title="SLO" eyebrow={overview?.policy.version ?? "loading"}>
              <Metric label="Weighted reduction" value={summary ? percent(summary.weighted_cost_reduction_pct / 100) : "-"} />
              <Metric label="Eligibility" value={summary ? percent(summary.eligibility_rate_pct / 100) : "-"} />
              <Metric label="Direct spend" value={currency(summary?.direct_cost_usd)} />
              <Metric label="Byte spend" value={currency(summary?.byte_cost_usd)} />
            </Panel>
            <Panel className="xl:col-span-4" title="Latency" eyebrow="paired measured">
              <SignalRow label="TTFT p50" value={`${ms(overview?.latency.direct_ttft_p50_ms)} / ${ms(overview?.latency.byte_ttft_p50_ms)}`} />
              <SignalRow label="Full p50" value={`${ms(overview?.latency.direct_p50_ms)} / ${ms(overview?.latency.byte_p50_ms)}`} />
              <SignalRow label="Full p95" value={`${ms(overview?.latency.direct_p95_ms)} / ${ms(overview?.latency.byte_p95_ms)}`} />
            </Panel>
            <Panel className="xl:col-span-4" title="Certification coverage" eyebrow="cell activation">
              <SignalRow label="Active" value={compactNumber(summary?.active_certification_cells)} status="active" />
              <SignalRow label="Observing" value={compactNumber(summary?.observing_certification_cells)} status="observing" />
              <SignalRow label="Demoted" value={compactNumber(summary?.demoted_certification_cells)} status={summary?.demoted_certification_cells ? "failed" : "clear"} />
              <SignalRow label="Total" value={compactNumber(summary?.certification_cells)} />
            </Panel>
            <Panel className="xl:col-span-12" title="Cache survival model" eyebrow="exact prefix evidence">
              <div className="grid gap-3 sm:grid-cols-3">
                <SignalRow label="Prefix cells" value={compactNumber(overview?.cache_lattice.prefix_cells)} />
                <SignalRow label="Transitions" value={compactNumber(overview?.cache_lattice.observations)} />
                <SignalRow label="Observed survival" value={`${(overview?.cache_lattice.survival_rate_pct ?? 0).toFixed(2)}%`} detail="Content is represented by SHA-256 digests only." />
              </div>
            </Panel>
            <Panel className="xl:col-span-12" title="Measured methods" eyebrow="trusted attribution">
              <DataTable
                rows={overview?.methods ?? []}
                empty="No method effects recorded."
                columns={[
                  { key: "method", header: "Method", render: (row) => <div><div className="font-medium text-foreground">{row.label}</div><div className="font-mono text-xs">{row.method_id}</div></div> },
                  { key: "requests", header: "Eligible / Applied", render: (row) => `${compactNumber(row.eligible_requests)} / ${compactNumber(row.applied_requests)}` },
                  { key: "physical", header: "Physical tokens", render: (row) => compactNumber(row.physical_input_tokens_removed) },
                  { key: "skipped", header: "Cache skipped", render: (row) => compactNumber(row.cache_skipped_input_tokens) },
                  { key: "provider", header: "Provider read / write", render: (row) => `${compactNumber(row.provider_cached_input_tokens)} / ${compactNumber(row.provider_cache_write_input_tokens)}` },
                  { key: "savings", header: "Measured savings", render: (row) => currency(row.measured_savings_usd) },
                  { key: "overhead", header: "Overhead", render: (row) => ms(row.overhead_ms) },
                ]}
              />
            </Panel>
            <Panel className="xl:col-span-12" title="Certification cells" eyebrow="provider and model matrix">
              <DataTable
                rows={overview?.certifications ?? []}
                empty="No certification cells measured."
                columns={[
                  { key: "provider", header: "Provider / model", render: (row) => <div><div className="text-foreground">{row.provider_family}</div><div className="text-xs">{row.model_revision}</div></div> },
                  { key: "surface", header: "Surface / context", render: (row) => <div><div>{row.native_surface}</div><div className="text-xs">{row.modality} / {row.context_regime}</div></div> },
                  { key: "method", header: "Method", render: (row) => <span className="font-mono text-xs">{row.method_id}</span> },
                  { key: "state", header: "State", render: (row) => <StatusPill status={row.activation_state} /> },
                  { key: "window", header: "Samples", render: (row) => `${row.samples}/30` },
                  { key: "cost", header: "Cost LCB", render: (row) => percent(row.cost_reduction_lcb_pct / 100) },
                  { key: "latency", header: "TTFT / p50 / p95 UCB", render: (row) => `${ms(row.ttft_delta_ucb_ms)} / ${ms(row.p50_delta_ucb_ms)} / ${ms(row.p95_delta_ucb_ms)}` },
                  { key: "failure", header: "Last failure", render: (row) => row.failure_reason || "-" },
                ]}
              />
            </Panel>
            <Panel className="xl:col-span-6" title="Quality regressions" eyebrow="direct pass to Byte fail">
              <DataTable
                rows={qualityRegressions}
                empty="No quality regressions."
                columns={[
                  { key: "pair", header: "Pair", render: (row) => <span className="font-mono text-xs">{String(row.pair_id ?? "").slice(0, 12)}</span> },
                  { key: "validator", header: "Validator", render: (row) => String(row.quality_validator ?? "") },
                  { key: "basis", header: "Basis", render: (row) => String(row.measurement_basis ?? "none") },
                ]}
              />
            </Panel>
            <Panel className="xl:col-span-6" title="No safe opportunity" eyebrow="eligibility coverage">
              <DataTable
                rows={overview?.no_opportunity_reasons ?? []}
                empty="No ineligible requests."
                columns={[
                  { key: "reason", header: "Reason", render: (row) => <span className="font-mono text-xs">{row.reason}</span> },
                  { key: "count", header: "Requests", render: (row) => compactNumber(row.count) },
                ]}
              />
            </Panel>
            <Panel className="xl:col-span-12" title="Paired samples" eyebrow="latest 100">
              <DataTable
                rows={samples}
                empty="No paired measurements recorded."
                columns={[
                  { key: "pair", header: "Pair", render: (row) => <span className="font-mono text-xs">{String(row.pair_id ?? "").slice(0, 12)}</span> },
                  { key: "basis", header: "Basis", render: (row) => String(row.measurement_basis ?? "none") },
                  { key: "eligible", header: "Eligibility", render: (row) => <StatusPill status={Boolean(row.eligible) ? "eligible" : String(row.no_opportunity_reason ?? "no opportunity")} /> },
                  { key: "cost", header: "Direct / Byte", render: (row) => `${currency(Number(row.direct_cost_usd ?? 0))} / ${currency(Number(row.byte_cost_usd ?? 0))}` },
                  { key: "latency", header: "Direct / Byte", render: (row) => `${ms(Number(row.direct_latency_ms ?? 0))} / ${ms(Number(row.byte_latency_ms ?? 0))}` },
                  { key: "physical", header: "Physical tokens", render: (row) => compactNumber(Number(row.physical_input_tokens_removed ?? 0)) },
                  { key: "cache", header: "Skipped / provider read / write", render: (row) => `${compactNumber(Number(row.cache_skipped_input_tokens ?? 0))} / ${compactNumber(Number(row.provider_cached_input_tokens ?? 0))} / ${compactNumber(Number(row.provider_cache_write_input_tokens ?? 0))}` },
                ]}
              />
            </Panel>
          </SectionGrid>
        ) : null}

        {activeTab === "batch" ? (
          <SectionGrid>
            <Panel className="xl:col-span-4" title="Submit batch" eyebrow="exact model">
              <SelectField label="Model" value={batchModel} onChange={(event) => setBatchModel(event.target.value)}>
                {models.map((model) => <option key={model.id} value={model.byte_alias ?? ""}>{model.display_label}</option>)}
              </SelectField>
              <TextareaField className="mt-4" label="Prompt" rows={7} value={batchPrompt} onChange={(event) => setBatchPrompt(event.target.value)} />
              <Button className="mt-4" busy={busy === "batch-create"} disabled={!batchModel || !batchPrompt.trim()} onClick={() => void createBatch()}>Submit</Button>
            </Panel>
            <Panel className="xl:col-span-8" title="Batch jobs" eyebrow="admin queue">
              <DataTable
                rows={batchJobs}
                empty="No batch jobs."
                columns={[
                  { key: "id", header: "ID", render: (row) => <span className="font-mono text-xs">{row.id.slice(0, 10)}</span> },
                  { key: "model", header: "Model", render: (row) => row.model },
                  { key: "status", header: "Status", render: (row) => <StatusPill status={row.status} /> },
                  { key: "actions", header: "", render: (row) => (
                    <div className="flex justify-end gap-2">
                      {row.status === "queued" || row.status === "failed" ? <Button size="minor" variant="quiet" onClick={() => void runAction(`run-${row.id}`, async () => ByteAPI.batch.run(row.id) as unknown as JsonRecord)}>Run</Button> : null}
                      {row.status === "queued" || row.status === "failed" ? <Button size="minor" variant="danger" onClick={() => void runAction(`cancel-${row.id}`, async () => ByteAPI.batch.cancel(row.id) as unknown as JsonRecord)}>Cancel</Button> : null}
                    </div>
                  ) },
                ]}
              />
            </Panel>
          </SectionGrid>
        ) : null}

        {activeTab === "proofs" ? (
          <SectionGrid>
            <Panel className="xl:col-span-6" title="Exact-endpoint proof" eyebrow="paired provider calls">
              <SelectField label="Model" value={batchModel} onChange={(event) => setBatchModel(event.target.value)}>
                {models.map((model) => <option key={model.id} value={model.byte_alias ?? ""}>{model.display_label}</option>)}
              </SelectField>
              <SelectField className="mt-4" label="Method" value={proofMethod} onChange={(event) => setProofMethod(event.target.value)}>
                {(overview?.methods ?? []).map((method) => <option key={method.method_id} value={method.method_id}>{method.label}</option>)}
              </SelectField>
              <TextareaField label="Task" rows={6} value={proofPrompt} onChange={(event) => setProofPrompt(event.target.value)} />
              <div className="mt-4 flex flex-wrap gap-2">
                <Button busy={busy === "proof"} disabled={!batchModel || !proofPrompt.trim()} onClick={() => void runProof()}>Run proof</Button>
                <Button variant="outline" busy={busy === "receipt"} onClick={() => void exportReceipt()}><Receipt size={16} />Export receipt</Button>
              </div>
            </Panel>
            <Panel className="xl:col-span-6" title="Workload plan" eyebrow="compile and verify">
              <Field label="Task" value={planTask} onChange={(event) => setPlanTask(event.target.value)} />
              <div className="mt-4 flex flex-wrap gap-2">
                <Button disabled={!planTask.trim()} onClick={() => void runAction("plan", () => ByteAPI.plans.create({ task: planTask, model: batchModel || undefined }))}>Create plan</Button>
                <Button variant="outline" disabled={!batchModel || !planTask.trim()} onClick={() => void runAction("plan-verify", () => ByteAPI.plans.verify({ task: planTask, model: batchModel }))}>Verify</Button>
              </div>
            </Panel>
            <Panel className="xl:col-span-12" title="Run bundles" eyebrow="recorded sessions">
              <DataTable
                rows={runs}
                empty="No run bundles recorded."
                columns={[
                  { key: "id", header: "Bundle", render: (row) => <span className="font-mono text-xs">{String(row.bundle_id ?? row.id ?? "")}</span> },
                  { key: "label", header: "Label", render: (row) => String(row.label ?? "") },
                  { key: "created", header: "Created", render: (row) => String(row.created_at ?? "") },
                  { key: "diff", header: "", render: (row) => <Button size="minor" variant="quiet" onClick={() => void runAction(`diff-${String(row.bundle_id ?? row.id)}`, () => ByteAPI.proofs.diff({ bundle_id: String(row.bundle_id ?? row.id), samples: 1 }))}>Diff</Button> },
                ]}
              />
            </Panel>
            {result ? <Panel className="xl:col-span-12" title="Result" eyebrow="latest action"><Diagnostics value={result} /></Panel> : null}
          </SectionGrid>
        ) : null}

        {activeTab === "diagnostics" ? (
          <SectionGrid>
            <Panel className="xl:col-span-4" title="Cache accounting" eyebrow="trusted only"><Diagnostics value={cacheStats ?? { status: "unavailable" }} /></Panel>
            <Panel className="xl:col-span-4" title="Capabilities" eyebrow="observations"><Diagnostics value={capabilities ?? { status: "unavailable" }} /></Panel>
            <Panel className="xl:col-span-4" title="Brand scan" eyebrow="Byte"><Diagnostics value={brandScan ?? { status: "unavailable" }} /></Panel>
            <Panel className="xl:col-span-12" title="Runtime inventory" eyebrow="diagnostics">
              {runtime ? <Diagnostics value={runtime as unknown as JsonRecord} /> : <EmptyState title="Runtime unavailable" body="No runtime inventory returned." />}
            </Panel>
          </SectionGrid>
        ) : null}
      </div>
    </div>
  );
}
