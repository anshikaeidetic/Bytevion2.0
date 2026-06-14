"use client";

import { useState } from "react";
import { ArrowRight, Faders, Gauge, Lightning, PaperPlaneTilt, Scissors } from "@/components/ui/icon";
import { ByteAPI } from "@/lib/api";
import type { ApiKeyRecord, DashboardSummary, HealthResponse, JsonRecord, MetricsSummary, ModelConnection, OptimizationsResponse, ProviderModel, UsageBucket } from "@/lib/types";
import { BUTTON_ICON, Button, CommandPanel, EmptyState, Panel, ReadinessStepper, SignalRow } from "@/components/ui/primitives";
import { ChartBlock, TrendChart } from "@/components/ui/charts";
import { asText, compactNumber, currency, ms, percent, pricePerMtok } from "@/lib/format";
import { Diagnostics } from "../runtime-evidence-panel";
import { displayState, readNumber, readRecord, readString } from "../runtime-records";
import { ErrorRetry, HeroValue, LeadStat, LiveBadge, RefreshButton, SavingsChannels, StatTile } from "./dashboard-parts";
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

  // poll + refetch on focus so newly-run traffic shows without a manual reload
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
  // enabled controls = layers not reporting disabled (live statuses are never literally "active")
  const activeLayers = optimizations?.layers.filter((layer) => layer.status !== "disabled").length ?? 0;
  // skeletons only on first load so re-polls don't flash $0.00 over real figures
  const initialLoading = loading && lastUpdated === null;

  const raw = readNumber(costs, "total_raw_usd", readNumber(costs, "raw_cost_usd"));
  const byteCost = readNumber(costs, "total_byte_usd", readNumber(costs, "byte_cost_usd"));
  const savings = readNumber(costs, "total_savings_usd", summary?.total_savings_usd ?? 0);
  const savingsPct = readNumber(costs, "savings_pct");
  const breakdown = readRecord(costs, "breakdown");
  const verified = readNumber(summaryRec, "verified_savings_requests") > 0;
  // pass token total to pricePerMtok so a zero-token state shows the em dash, not $0.00
  const totalTokens = readNumber(summaryRec, "tokens_in") + readNumber(summaryRec, "tokens_out");
  // route emits `by_model: [{model, requests, pct}]`; read those keys or the panel renders empty
  const routeModels = Array.isArray(routing?.by_model) ? (routing.by_model as JsonRecord[]) : [];
  const totalRoutes = routeModels.reduce((sum, m) => sum + readNumber(m, "requests"), 0);
  const topRoutes = routeModels
    .map((m) => ({ name: readString(m, "model", "model"), count: readNumber(m, "requests") }))
    .filter((m) => m.count > 0)
    .sort((a, b) => b.count - a.count)
    .slice(0, 5);

  const channels = [
    { label: "Compression", value: readNumber(breakdown, "compression_savings_usd"), hint: "Context engine crush, distill, and trim" },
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
        "Value cockpit",
        "Real cost, latency, and signed savings on your own traffic — refreshed live.",
        <div className="flex flex-wrap items-center gap-2">
          <LiveBadge lastUpdated={lastUpdated} loading={loading} />
          <RefreshButton onClick={refresh} loading={loading} />
          <Button onClick={() => (window.location.href = nextAction.href)}>
            {nextAction.label}
            <ArrowRight size={BUTTON_ICON} />
          </Button>
        </div>,
      )}
      <ErrorRetry message={error} onRetry={refresh} />

      <HeroValue
        raw={raw}
        byte={byteCost}
        savings={savings}
        savingsPct={savingsPct}
        requests={summary?.total_requests ?? 0}
        verified={verified}
        loading={initialLoading}
      />

      {/* Asymmetric KPI band: Requests leads (the volume every other figure is measured against);
          the remaining four are demoted to a tighter 2/4-up track. */}
      <div className="mt-3 grid gap-3 lg:grid-cols-[1.4fr_minmax(0,2.6fr)]">
        <LeadStat icon={PaperPlaneTilt} label="Requests" value={compactNumber(summary?.total_requests)} sub="Total routed traffic" loading={initialLoading} />
        <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          <StatTile icon={Gauge} label="Avg latency" value={ms(summary?.avg_latency_ms)} sub={`p95 ${ms(metrics?.p95_latency_ms)}`} loading={initialLoading} />
          <StatTile icon={Lightning} label="Cache hit" value={percent((summary?.cache_hit_rate ?? 0) / 100)} sub="Served from Byte cache" loading={initialLoading} />
          <StatTile icon={Scissors} label="Tokens avoided" value={compactNumber(readNumber(optSummary, "triad_tokens_saved"))} sub="Measured work removed" loading={initialLoading} />
          <StatTile icon={Faders} label="Optimizations" value={compactNumber(activeLayers)} sub="Active canonical controls" loading={initialLoading} />
        </div>
      </div>

      {trend.length >= 2 ? (
        <Panel className="mt-4" title="Thirty-day movement" eyebrow="Measured per day">
          <div className="grid gap-3 lg:grid-cols-2">
            <ChartBlock title="Spend and signed savings">
              {/* Byte cost + savings stack to the would-have-paid line (the invariant); that line is
                  dashed because it's a counterfactual, not measured spend */}
              <TrendChart
                data={trendData}
                xKey="day"
                valueFormatter={(value) => currency(value)}
                series={[
                  { key: "cost_byte_usd", name: "Byte cost", color: 6, kind: "area", stackId: "money" },
                  { key: "savings_usd", name: "Signed savings", color: 2, kind: "area", stackId: "money" },
                  { key: "would_have_paid_usd", name: "Would have paid", color: 4, kind: "line", dashed: true },
                ]}
              />
            </ChartBlock>
            <ChartBlock title="Requests and cache serves">
              {/* count-vs-count, both neutral; green stays reserved for savings */}
              <TrendChart
                data={trendData}
                xKey="day"
                valueFormatter={(value) => compactNumber(value)}
                series={[
                  { key: "requests", name: "Requests", color: 6, kind: "bar" },
                  { key: "served_from_cache", name: "Served from cache", color: 5, kind: "bar" },
                ]}
              />
            </ChartBlock>
          </div>
        </Panel>
      ) : null}

      <SectionGrid className="mt-4">
        <Panel tier="lead" className="lg:col-span-12 xl:col-span-8" title="Where the savings come from" eyebrow="Same-model channels">
          <SavingsChannels channels={channels} />
        </Panel>

        <Panel className="lg:col-span-6 xl:col-span-4" title="Proof" eyebrow="Confidence-labeled">
          <div className="grid gap-1">
            <SignalRow label="Quality state" status={displayState(readString(optSummary, "quality_guard_state", "not measured"))} detail="Verifier status from recent traffic." />
            <SignalRow label="Dominance gate" status={displayState(readString(optSummary, "dominance_gate_status", "not measured"))} detail="Same-model and multi-model proof gate." />
            <SignalRow label="No opportunity" value={compactNumber(readNumber(optSummary, "triad_no_opportunity"))} detail="Passthrough cases with no savings claim." mono />
            <SignalRow label="Activated actions" value={compactNumber(readNumber(optSummary, "activated_actions_recorded"))} detail={`${compactNumber(readNumber(optSummary, "action_router_requests"))} routed requests`} mono />
          </div>
        </Panel>

        <Panel className="lg:col-span-6 xl:col-span-4" title="Build" eyebrow="Workspace path">
          <ReadinessStepper
            steps={[
              { label: "Model access", detail: `${connections.length} source${connections.length === 1 ? "" : "s"} configured`, complete: connections.length > 0, href: "/setup" },
              { label: "Enabled models", detail: `${enabledModels} enabled for workbench traffic`, complete: enabledModels > 0, href: "/models" },
              { label: "Client key", detail: `${activeKeys} active key${activeKeys === 1 ? "" : "s"}`, complete: activeKeys > 0, href: "/keys" },
            ]}
          />
        </Panel>

        <Panel className="lg:col-span-6 xl:col-span-4" title="Operate" eyebrow="Runtime state">
          <div className="grid gap-1">
            <SignalRow label="API health" status={health?.status ?? "checking"} detail="Gateway and persistence readiness." />
            <SignalRow label="Database" status={health?.database ?? "checking"} detail="Primary store reachability." />
            <SignalRow label="Gateway" status={health?.gateway ?? "checking"} detail="Native adapter path." />
            <SignalRow label="Effective $/Mtok" value={pricePerMtok(readNumber(summaryRec, "effective_price_per_mtok"), totalTokens)} detail="Blended customer price." mono />
          </div>
        </Panel>

        <Panel className="lg:col-span-6 xl:col-span-4" title="Client workflow" eyebrow="First run">
          <div className="grid gap-3">
            <CommandPanel title="Connect model access" body="Fetch inventory and choose aliases." href="/setup" />
            <CommandPanel title="Create Byte key" body="Client key for compatible routes." href="/keys" />
            <CommandPanel title="Run compare" body="Baseline and Byte deltas." href="/compare" />
          </div>
        </Panel>

        <RevenuePanel summary={summary} />

        <Panel className="lg:col-span-6 xl:col-span-4" title="Routing distribution" eyebrow="Surface mix">
          {/* Designed view on the happy path: surfaces by share of routed requests. Raw payload
              stays in the collapsed details for power users — never the panel's primary content. */}
          {topRoutes.length ? (
            <div className="grid gap-3">
              {topRoutes.map((route) => {
                const share = totalRoutes > 0 ? route.count / totalRoutes : 0;
                return (
                  <div key={route.name} className="grid gap-1.5">
                    <div className="flex items-baseline justify-between gap-3">
                      <span className="truncate font-mono text-xs text-foreground">{route.name}</span>
                      <span className="shrink-0 font-mono text-xs tabular text-muted">{compactNumber(route.count)} · {percent(share)}</span>
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-panel-strong">
                      <div className="h-full rounded-full bg-chart-neutral transition-[width] duration-700 ease-out" style={{ width: `${Math.min(100, share * 100)}%` }} />
                    </div>
                  </div>
                );
              })}
              <Diagnostics value={routing ?? { by_model: [] }} label="Raw routing payload" />
            </div>
          ) : (
            <EmptyState title="No routes recorded yet" body="Once traffic runs, the surface mix across your enabled models appears here." />
          )}
        </Panel>

        <MediaDominancePanel />
      </SectionGrid>
    </div>
  );
}
