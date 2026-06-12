"use client";

import { useEffect, useState } from "react";
import { ArrowRight } from "@phosphor-icons/react";
import { ByteAPI } from "@/lib/api";
import type { ApiKeyRecord, DashboardSummary, HealthResponse, JsonRecord, MetricsSummary, ModelConnection, OptimizationsResponse, ProviderModel, UsageBucket } from "@/lib/types";
import { Button, CommandBar, CommandPanel, InlineError, Metric, Panel, ReadinessStepper, SignalRow } from "@/components/ui/primitives";
import { ChartBlock, TrendChart } from "@/components/ui/charts";
import { asText, compactNumber, currency, ms } from "@/lib/format";
import { Diagnostics } from "../runtime-evidence-panel";
import { displayState, readNumber, readRecord, readString } from "../runtime-records";
import { MediaDominancePanel, RevenuePanel, SectionGrid, pageTitle, valueOf } from "./shared";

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

  useEffect(() => {
    let cancelled = false;
    const load = async () => {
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
      if (cancelled) return;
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
    };
    void load();
    return () => {
      cancelled = true;
    };
  }, []);

  const enabledModels = models.filter((model) => model.enabled).length;
  const activeKeys = keys.filter((key) => key.active).length;
  const activeLayers = optimizations?.layers.filter((layer) => layer.status === "active").length ?? 0;
  const activatedActionCount = readNumber(optimizations?.summary as JsonRecord | undefined, "activated_actions_recorded");
  const actionRouterRequests = readNumber(optimizations?.summary as JsonRecord | undefined, "action_router_requests");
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
        "Runtime cockpit",
        "Build access, operate traffic, verify value.",
        <Button onClick={() => (window.location.href = nextAction.href)}>
          {nextAction.label}
          <ArrowRight size={18} weight="bold" />
        </Button>,
      )}
      <CommandBar label="Next action">
        <a href={nextAction.href} className="text-sm font-medium text-foreground hover:text-accent">{nextAction.label}</a>
        <span className="text-xs text-muted">{nextAction.detail}</span>
      </CommandBar>
      <InlineError message={error} />
      <SectionGrid>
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
            <SignalRow label="Requests" value={compactNumber(summary?.total_requests)} detail="Total routed traffic." />
            <SignalRow label="Average latency" value={ms(summary?.avg_latency_ms)} detail={`p95 ${ms(metrics?.p95_latency_ms)}`} />
            <SignalRow label="Runtime actions" value={compactNumber(activeLayers)} detail="Active canonical controls." />
            <SignalRow label="Activated actions" value={compactNumber(activatedActionCount)} detail={`${compactNumber(actionRouterRequests)} routed requests`} />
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

        <Panel className="xl:col-span-4" title="Signed savings" eyebrow="Confidence-labeled proof">
          <div className="grid gap-1">
            <SignalRow label="Signed savings" value={currency(summary?.total_savings_usd)} status={(summary?.total_savings_usd ?? 0) >= 0 ? "measured" : "higher cost"} detail="Direct baseline counterfactual. Proof only, never billed." />
            <SignalRow label="Quality state" status={displayState(readString(optimizations?.summary as JsonRecord | undefined, "quality_guard_state", "not measured"))} detail="Verifier status from recent traffic." />
            <SignalRow label="Dominance gate" status={displayState(readString(optimizations?.summary as JsonRecord | undefined, "dominance_gate_status", "not measured"))} detail="Same-model and multi-model proof gate." />
            <SignalRow label="No opportunity" value={compactNumber(readNumber(optimizations?.summary as JsonRecord | undefined, "triad_no_opportunity"))} detail="Passthrough cases with no savings claim." />
            <SignalRow label="Tokens avoided" value={compactNumber(readNumber(optimizations?.summary as JsonRecord | undefined, "triad_tokens_saved"))} detail="Measured work avoided." />
          </div>
        </Panel>

        {trend.length >= 2 ? (
          <Panel className="xl:col-span-12" title="Thirty-day movement" eyebrow="Measured per day">
            <div className="grid gap-3 lg:grid-cols-2">
              <ChartBlock title="Spend and signed savings">
                {/* Byte cost + signed savings stack to exactly the would-have-paid line:
                    the per-bucket reconciliation invariant, drawn. */}
                <TrendChart
                  data={trend.map((bucket) => ({ ...bucket, day: bucket.timestamp.slice(5, 10) }))}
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
                  data={trend.map((bucket) => ({ ...bucket, day: bucket.timestamp.slice(5, 10) }))}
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

        <Panel className="xl:col-span-12" title="Cost movement" eyebrow="Unit economics">
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
            <Metric label="Raw cost" value={currency(readNumber(costs, "total_raw_usd", readNumber(costs, "raw_cost_usd")))} detail="Without Byte" />
            <Metric label="Byte cost" value={currency(readNumber(costs, "total_byte_usd", readNumber(costs, "byte_cost_usd")))} detail="Actual paid" />
            <Metric label="Total savings" value={currency(readNumber(costs, "total_savings_usd"))} detail={`${readNumber(costs, "savings_pct").toFixed(1)}% reduction`} tone={readNumber(costs, "total_savings_usd") >= 0 ? "good" : "bad"} />
            <Metric label="Optimization" value={currency(readNumber(readRecord(costs, "breakdown"), "compression_savings_usd") + readNumber(readRecord(costs, "breakdown"), "cache_savings_usd"))} detail="Compression + cache" tone="good" />
            <Metric label="Routing" value={currency(readNumber(readRecord(costs, "breakdown"), "routing_savings_usd"))} detail="Model arbitrage" />
            <Metric label="Projected monthly" value={currency(readNumber(costs, "monthly_projection_usd", readNumber(costs, "monthly_projection")))} detail="At current rate" />
          </div>
          <div className="mt-4 rounded-md border border-line bg-background/45 p-4">
            <p className="eyebrow">Routing distribution</p>
            <div className="mt-3">
              <Diagnostics value={routing ?? { models: [], total_routes: 0 }} />
            </div>
          </div>
        </Panel>

        <MediaDominancePanel />
      </SectionGrid>
    </div>
  );
}
