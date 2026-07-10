"use client";

import { useState } from "react";
import { ArrowRight, Faders, Gauge, Lightning, PaperPlaneTilt, Scissors } from "@/components/ui/icon";
import { ByteAPI } from "@/lib/api";
import type { ApiKeyRecord, DashboardSummary, HealthResponse, JsonRecord, MetricsSummary, ModelConnection, OptimizationsResponse, ProviderModel, UsageBucket } from "@/lib/types";
import { BUTTON_ICON, Button, CommandPanel, InlineError, Panel, ReadinessStepper, SignalRow } from "@/components/ui/primitives";
import { ChartBlock, TrendChart } from "@/components/ui/charts";
import { asText, compactNumber, currency, ms, percent } from "@/lib/format";
import { Diagnostics } from "../runtime-evidence-panel";
import { displayState, readNumber, readRecord, readString } from "../runtime-records";
import { HeroValue, LiveBadge, RefreshButton, SavingsChannels, StatTile } from "./dashboard-parts";
import { MediaDominancePanel, RevenuePanel, SectionGrid, pageTitle, usePolledLoad, valueOf } from "./shared";

export function DashboardView() {
  const [summary, setSummary] = useState<DashboardSummary | null>(null);
  const [metrics, setMetrics] = useState<MetricsSummary | null>(null);
  const [costs, setCosts] = useState<JsonRecord | null>(null);
  const [routing, setRouting] = useState<JsonRecord | null>(null);
  const [models, setModels] = useState<ProviderModel[]>([]);
  const [connections, setConnections] = useState<ModelConnection[]>([]);
  const [keys, setKeys] = useState<ApiKeyRecord[]>([]);
  const [optimizations, setOptimizations] = useState<OptimizationsResponse | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [trend, setTrend] = useState<UsageBucket[]>([]);
  const [error, setError] = useState<string | null>(null);

  // Live view: refetch on an interval and on tab focus so newly-run traffic shows
  // without a manual reload (the old mount-only load was the "not updating" report).
  const { lastUpdated, loading, refresh } = usePolledLoad(async (alive) => {
    const [summaryResult, metricsResult, costsResult, routingResult, modelsResult, connectionsResult, keysResult, optimizationsResult, healthResult, trendResult] =
      await Promise.allSettled([
        ByteAPI.dashboard.summary(),
        ByteAPI.health.metrics(),
        ByteAPI.dashboard.costs(),
        ByteAPI.dashboard.routing(),
        ByteAPI.models.list(),
        ByteAPI.modelConnections.list(),
        ByteAPI.keys.list(),
        ByteAPI.optimizations.overview(),
        ByteAPI.health.check(),
        ByteAPI.usage.timeseries({ granularity: "day", limit: 30 }),
      ]);
    if (!alive()) return;
    setSummary(valueOf(summaryResult, null));
    setMetrics(valueOf(metricsResult, null));
    setCosts(valueOf(costsResult, null));
    setRouting(valueOf(routingResult, null));
    setModels(valueOf(modelsResult, []));
    setConnections(valueOf(connectionsResult, []));
    setKeys(valueOf(keysResult, []));
    setOptimizations(valueOf(optimizationsResult, null));
    setHealth(valueOf(healthResult, null));
    setTrend(valueOf(trendResult, { granularity: "day", series: [] }).series);
    const rejected = [summaryResult, metricsResult, costsResult, routingResult, modelsResult, connectionsResult, keysResult, optimizationsResult, healthResult, trendResult].find(
      (result) => result.status === "rejected",
    ) as PromiseRejectedResult | undefined;
    setError(rejected ? asText(rejected.reason) : null);
  });

  const trendData = trend.map((bucket) => ({ ...bucket, day: bucket.timestamp.slice(5, 10) }));
  const enabledModels = models.filter((model) => model.enabled).length;
  const activeKeys = keys.filter((key) => key.active).length;
  const optSummary = optimizations?.summary as JsonRecord | undefined;
  const summaryRec = summary as unknown as JsonRecord | undefined;
  // Enabled controls = every layer the gate is not reporting as disabled. Live statuses are
  // measured/ready/needs-calibration; none literally "active", which always counted 0.
  const activeLayers = optimizations?.layers.filter((layer) => layer.status !== "disabled").length ?? 0;
  // Skeletons only on the very first load (no data yet) so re-polls never flash a misleading
  // $0.00 over real figures. This was the "zero savings shown while loading" report.
  const initialLoading = loading && lastUpdated === null;

  const raw = readNumber(costs, "total_raw_usd", readNumber(costs, "raw_cost_usd"));
  const byteCost = readNumber(costs, "total_byte_usd", readNumber(costs, "byte_cost_usd"));
  const savings = readNumber(costs, "total_savings_usd", summary?.total_savings_usd ?? 0);
  const savingsPct = readNumber(costs, "savings_pct");
  const breakdown = readRecord(costs, "breakdown");
  const verified = readNumber(summaryRec, "verified_savings_requests") > 0;
  const hasCostBasis = raw > 0 || byteCost > 0 || (summary?.total_requests ?? 0) > 0;
  const harnessRequests = summary?.harness_requests ?? 0;
  const harnessOptimized = summary?.harness_optimized_requests ?? 0;
  const harnessWins = summary?.harness_wins ?? 0;
  const harnessErrors = summary?.harness_errors ?? 0;

  const channels = [
    { label: "Compression", value: readNumber(breakdown, "compression_savings_usd"), hint: "Context compression, distillation, and trimming." },
    { label: "Cache reuse", value: readNumber(breakdown, "cache_savings_usd"), hint: "Verified response and prefix reuse" },
    { label: "Routing", value: readNumber(breakdown, "routing_savings_usd"), hint: "Same-model surface arbitrage" },
    { label: "Runtime", value: readNumber(breakdown, "runtime_savings_usd"), hint: "Output and reasoning governor" },
  ];

  const nextAction =
    connections.length === 0
      ? { label: "Connect model access", href: "/setup", detail: "Add a native provider source before running traffic." }
      : enabledModels === 0
        ? { label: "Enable models", href: "/models", detail: "Choose the models Byte can route and compare." }
        : activeKeys === 0
          ? { label: "Create Byte key", href: "/keys", detail: "Generate the client key for compatible API calls." }
          : { label: "Run compare", href: "/compare", detail: "Measure direct-vs-Byte cost, latency, and quality." };

  return (
    <div>
      {pageTitle(
        "Overview",
        "Real cost, latency, and signed savings on your own traffic, refreshed live.",
        <div className="flex flex-wrap items-center gap-2">
          <LiveBadge lastUpdated={lastUpdated} loading={loading} />
          <RefreshButton onClick={refresh} loading={loading} />
          <Button onClick={() => (window.location.href = nextAction.href)}>
            {nextAction.label}
            <ArrowRight size={BUTTON_ICON} />
          </Button>
        </div>,
      )}
      <InlineError message={error} />

      <HeroValue
        raw={raw}
        byte={byteCost}
        savings={savings}
        savingsPct={savingsPct}
        requests={summary?.total_requests ?? 0}
        verified={verified}
        loading={initialLoading}
      />

      <div className="mt-4 grid grid-cols-2 gap-3 lg:grid-cols-5">
        <StatTile icon={PaperPlaneTilt} label="Requests" value={compactNumber(summary?.total_requests)} sub="Total routed traffic" loading={initialLoading} />
        <StatTile icon={Gauge} label="Avg latency" value={ms(summary?.avg_latency_ms)} sub={`p95 ${ms(metrics?.p95_latency_ms)}`} loading={initialLoading} />
        <StatTile icon={Lightning} label="Cache hit" value={percent((summary?.cache_hit_rate ?? 0) / 100)} sub="Served from Byte cache" loading={initialLoading} />
        <StatTile icon={Scissors} label="Tokens avoided" value={compactNumber(readNumber(optSummary, "triad_tokens_saved"))} sub="Measured work removed" loading={initialLoading} />
        <StatTile icon={Faders} label="Optimizations" value={compactNumber(activeLayers)} sub="Active canonical controls" loading={initialLoading} className="col-span-2 lg:col-span-1" />
      </div>

      {trend.length >= 2 ? (
        <Panel className="mt-4" title="Thirty-day movement" eyebrow="Measured per day">
          <div className="grid gap-3 lg:grid-cols-2">
            <ChartBlock title="Spend and signed savings">
              {/* Byte cost + signed savings stack to exactly the would-have-paid line:
                  the per-bucket reconciliation invariant, drawn. */}
              <TrendChart
                data={trendData}
                xKey="day"
                valueFormatter={(value) => currency(value)}
                series={[
                  { key: "cost_byte_usd", name: "Byte cost", color: 1, kind: "area", stackId: "money" },
                  { key: "savings_usd", name: "Signed savings", color: 2, kind: "area", stackId: "money" },
                  { key: "would_have_paid_usd", name: "Would have paid", color: 6, kind: "line" },
                ]}
              />
            </ChartBlock>
            <ChartBlock title="Requests and cache serves">
              <TrendChart
                data={trendData}
                xKey="day"
                valueFormatter={(value) => compactNumber(value)}
                series={[
                  { key: "requests", name: "Requests", color: 6, kind: "bar" },
                  { key: "served_from_cache", name: "Served from cache", color: 2, kind: "bar" },
                ]}
              />
            </ChartBlock>
          </div>
        </Panel>
      ) : null}

      <SectionGrid className="mt-4">
        <Panel className="xl:col-span-8" title="Where the savings come from" eyebrow="Same-model channels">
          <SavingsChannels channels={channels} loading={initialLoading} hasData={hasCostBasis} />
        </Panel>

        <Panel className="xl:col-span-4" title="Proof" eyebrow="Confidence-labeled">
          <div className="grid gap-1">
            <SignalRow label="Quality state" status={displayState(readString(optSummary, "quality_guard_state", "not measured"))} detail="Verifier status from recent traffic." />
            <SignalRow label="Dominance gate" status={displayState(readString(optSummary, "dominance_gate_status", "not measured"))} detail="Same-model and multi-model proof gate." />
            <SignalRow label="No opportunity" value={compactNumber(readNumber(optSummary, "triad_no_opportunity"))} detail="Passthrough cases with no savings claim." />
            <SignalRow label="Activated actions" value={compactNumber(readNumber(optSummary, "activated_actions_recorded"))} detail={`${compactNumber(readNumber(optSummary, "action_router_requests"))} routed requests`} />
            <SignalRow label="Harness traffic" value={compactNumber(harnessRequests)} detail={`${compactNumber(harnessOptimized)} recorded with optimization methods`} />
            <SignalRow label="Harness wins" value={compactNumber(harnessWins)} detail={harnessErrors ? `${compactNumber(harnessErrors)} errors` : "No gateway errors recorded"} />
          </div>
        </Panel>

        <Panel className="xl:col-span-4" title="Build" eyebrow="Workspace path">
          <ReadinessStepper
            steps={[
              { label: "Model access", detail: `${connections.length} source${connections.length === 1 ? "" : "s"} configured`, complete: connections.length > 0, href: "/setup" },
              { label: "Enabled models", detail: `${enabledModels} enabled for workbench traffic`, complete: enabledModels > 0, href: "/models" },
              { label: "Client key", detail: `${activeKeys} active key${activeKeys === 1 ? "" : "s"}`, complete: activeKeys > 0, href: "/keys" },
            ]}
          />
        </Panel>

        <Panel className="xl:col-span-4" title="Operate" eyebrow="Runtime state">
          <div className="grid gap-1">
            <SignalRow label="API health" status={health?.status ?? "checking"} detail="Gateway and persistence readiness." />
            <SignalRow label="Database" status={health?.database ?? "checking"} detail="Primary store reachability." />
            <SignalRow label="Gateway" status={health?.gateway ?? "checking"} detail="Native adapter path." />
            <SignalRow label="Effective $/Mtok" value={currency(readNumber(summaryRec, "effective_price_per_mtok"), 2)} detail="Blended customer price." />
          </div>
        </Panel>

        <Panel className="xl:col-span-4" title="Client workflow" eyebrow="First run">
          <div className="grid gap-3">
            <CommandPanel title="Connect model access" body="Fetch inventory and choose aliases." href="/setup" />
            <CommandPanel title="Create Byte key" body="Client key for compatible routes." href="/keys" />
            <CommandPanel title="Run compare" body="Baseline and Byte deltas." href="/compare" />
          </div>
        </Panel>

        <RevenuePanel summary={summary} />

        <Panel className="xl:col-span-4" title="Routing distribution" eyebrow="Surface mix">
          <Diagnostics value={routing ?? { models: [], total_routes: 0 }} />
        </Panel>

        <MediaDominancePanel />
      </SectionGrid>
    </div>
  );
}
