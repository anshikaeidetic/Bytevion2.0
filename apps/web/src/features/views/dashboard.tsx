"use client";

import { useState } from "react";

import { ArrowRight, Circuitry, Gauge, PaperPlaneTilt, ShieldCheck, TrendDown, WarningCircle } from "@/components/ui/icon";
import { BUTTON_ICON, Button, DataTable, InlineError, Panel, ReadinessStepper, SignalRow, StatusPill } from "@/components/ui/primitives";
import { ByteAPI } from "@/lib/api";
import { asText, compactNumber, currency, ms, percent } from "@/lib/format";
import type { ApiKeyRecord, DashboardSummary, HealthResponse, ModelConnection, OptimizationsResponse, ProviderModel } from "@/lib/types";

import { LiveBadge, RefreshButton, StatTile } from "./dashboard-parts";
import { SectionGrid, pageTitle, usePolledLoad, valueOf } from "./shared";

export function DashboardView() {
  const [summary, setSummary] = useState<DashboardSummary | null>(null);
  const [models, setModels] = useState<ProviderModel[]>([]);
  const [connections, setConnections] = useState<ModelConnection[]>([]);
  const [keys, setKeys] = useState<ApiKeyRecord[]>([]);
  const [optimizations, setOptimizations] = useState<OptimizationsResponse | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const { lastUpdated, loading, refresh } = usePolledLoad(async (alive) => {
    const results = await Promise.allSettled([
      ByteAPI.dashboard.summary(),
      ByteAPI.models.list(),
      ByteAPI.modelConnections.list(),
      ByteAPI.keys.list(),
      ByteAPI.optimizations.overview(),
      ByteAPI.health.check(),
    ]);
    if (!alive()) return;
    setSummary(valueOf(results[0], null));
    setModels(valueOf(results[1], []));
    setConnections(valueOf(results[2], []));
    setKeys(valueOf(results[3], []));
    setOptimizations(valueOf(results[4], null));
    setHealth(valueOf(results[5], null));
    const rejected = results.find((result) => result.status === "rejected") as PromiseRejectedResult | undefined;
    setError(rejected ? asText(rejected.reason) : null);
  });

  const measured = optimizations?.summary;
  const latency = optimizations?.latency;
  const enabledModels = models.filter((model) => model.enabled).length;
  const activeKeys = keys.filter((key) => key.active).length;
  const firstLoad = loading && lastUpdated === null;
  const nextAction = connections.length === 0
    ? { label: "Connect provider", href: "/setup" }
    : enabledModels === 0
      ? { label: "Enable model", href: "/models" }
      : activeKeys === 0
        ? { label: "Create key", href: "/keys" }
        : { label: "Open integrations", href: "/onboarding" };

  return (
    <div>
      {pageTitle(
        "Exact-endpoint SLO",
        optimizations?.policy.name ?? "Byte automatic exact-endpoint policy",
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

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatTile
          icon={TrendDown}
          label="Weighted reduction"
          value={measured ? percent(measured.weighted_cost_reduction_pct / 100) : "-"}
          sub="95% lower bound gate: 25%"
          tone={measured && measured.weighted_cost_reduction_pct >= 25 ? "good" : "neutral"}
          loading={firstLoad}
        />
        <StatTile
          icon={PaperPlaneTilt}
          label="Eligibility"
          value={measured ? percent(measured.eligibility_rate_pct / 100) : "-"}
          sub={`${compactNumber(measured?.eligible_samples)} of ${compactNumber(measured?.paired_samples)} pairs`}
          loading={firstLoad}
        />
        <StatTile
          icon={Circuitry}
          label="Active gates"
          value={compactNumber(measured?.active_gate_cells)}
          sub={`${compactNumber(measured?.gate_cells)} measured cells`}
          loading={firstLoad}
        />
        <StatTile
          icon={ShieldCheck}
          label="Quality regressions"
          value={compactNumber(measured?.quality_regressions)}
          sub="Direct pass to Byte fail"
          tone={measured?.quality_regressions ? "bad" : "good"}
          loading={firstLoad}
        />
      </div>

      <SectionGrid className="mt-4">
        <Panel className="xl:col-span-4" title="Measured spend" eyebrow="paired trusted usage">
          <SignalRow label="Direct" value={currency(measured?.direct_cost_usd)} />
          <SignalRow label="Byte" value={currency(measured?.byte_cost_usd)} />
          <SignalRow label="Paired samples" value={compactNumber(measured?.paired_samples)} />
          <SignalRow label="Untrusted usage" value={compactNumber(measured?.usage_untrusted_samples)} status={measured?.usage_untrusted_samples ? "review" : "clear"} />
        </Panel>

        <Panel className="xl:col-span-4" title="Latency distribution" eyebrow="caller-visible duration">
          <SignalRow label="TTFT p50" value={`${ms(latency?.direct_ttft_p50_ms)} direct · ${ms(latency?.byte_ttft_p50_ms)} Byte`} />
          <SignalRow label="Latency p50" value={`${ms(latency?.direct_p50_ms)} direct · ${ms(latency?.byte_p50_ms)} Byte`} />
          <SignalRow label="Latency p95" value={`${ms(latency?.direct_p95_ms)} direct · ${ms(latency?.byte_p95_ms)} Byte`} />
          <SignalRow label="Contract" status={optimizations?.policy.latency_contract ?? "checking"} />
        </Panel>

        <Panel className="xl:col-span-4" title="Integrity" eyebrow="activation blockers">
          <SignalRow label="Endpoint identity" value={compactNumber(measured?.endpoint_identity_violations)} status={measured?.endpoint_identity_violations ? "failed" : "verified"} />
          <SignalRow label="Demoted cells" value={compactNumber(measured?.demoted_gate_cells)} status={measured?.demoted_gate_cells ? "review" : "clear"} />
          <SignalRow label="Observing cells" value={compactNumber(measured?.observing_gate_cells)} />
          <SignalRow label="API" status={health?.status ?? "checking"} />
        </Panel>

        <Panel className="xl:col-span-7" title="Measured methods" eyebrow="automatic Byte policy">
          <DataTable
            rows={optimizations?.methods ?? []}
            empty="No method effects measured yet."
            columns={[
              { key: "method", header: "Method", render: (row) => <span className="font-medium text-foreground">{row.label}</span> },
              { key: "eligible", header: "Eligible", render: (row) => compactNumber(row.eligible_requests) },
              { key: "applied", header: "Applied", render: (row) => compactNumber(row.applied_requests) },
              { key: "tokens", header: "Physical tokens", render: (row) => compactNumber(row.physical_input_tokens_removed) },
              { key: "graph", header: "Graph", render: (row) => `${compactNumber(row.delta_nodes)} deltas / ${compactNumber(row.anchored_blocks)} anchors` },
              { key: "verified", header: "Verified", render: (row) => compactNumber(row.verified_reconstructions) },
              { key: "saved", header: "Measured savings", render: (row) => currency(row.measured_savings_usd) },
            ]}
          />
        </Panel>

        <Panel className="xl:col-span-5" title="No safe opportunity" eyebrow="excluded from target">
          {(optimizations?.no_opportunity_reasons ?? []).length ? (
            <div className="grid gap-1">
              {optimizations?.no_opportunity_reasons.map((item) => (
                <SignalRow key={item.reason} label={item.reason.replaceAll("_", " ")} value={compactNumber(item.count)} />
              ))}
            </div>
          ) : (
            <SignalRow label="No exclusions recorded" status="not measured" />
          )}
        </Panel>

        <Panel className="xl:col-span-12" title="Gate cells" eyebrow="latest 100 samples · 30 days">
          <DataTable
            rows={optimizations?.gates ?? []}
            empty="Gate cells appear after paired exact-endpoint measurements."
            columns={[
              { key: "scope", header: "Cell", render: (row) => <span className="text-xs text-foreground">{row.harness} · {row.model_alias} · {row.api_surface}</span> },
              { key: "method", header: "Method", render: (row) => <span className="font-mono text-xs">{row.method_id}</span> },
              { key: "samples", header: "Samples", render: (row) => compactNumber(row.eligible_samples) },
              { key: "cost", header: "Cost LCB", render: (row) => percent(row.cost_reduction_lcb_pct / 100) },
              { key: "overhead", header: "Predicted overhead", render: (row) => ms(row.predicted_overhead_ms) },
              { key: "p95", header: "p95 UCB", render: (row) => ms(row.p95_delta_ucb_ms) },
              { key: "state", header: "State", render: (row) => <StatusPill status={row.activation_state} /> },
            ]}
          />
        </Panel>

        <Panel className="xl:col-span-5" title="Workspace path" eyebrow="key-scoped access">
          <ReadinessStepper
            steps={[
              { label: "Provider", detail: `${connections.length} configured`, complete: connections.length > 0, href: "/setup" },
              { label: "Model", detail: `${enabledModels} enabled`, complete: enabledModels > 0, href: "/models" },
              { label: "Scoped key", detail: `${activeKeys} active`, complete: activeKeys > 0, href: "/keys" },
            ]}
          />
        </Panel>

        <Panel className="xl:col-span-7" title="Traffic" eyebrow="all gateway requests">
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <StatTile icon={PaperPlaneTilt} label="Requests" value={compactNumber(summary?.total_requests)} sub="Recorded" loading={firstLoad} />
            <StatTile icon={Gauge} label="Latency" value={ms(summary?.avg_latency_ms)} sub="Average" loading={firstLoad} />
            <StatTile icon={ShieldCheck} label="Harness wins" value={compactNumber(summary?.harness_wins)} sub="Measured" loading={firstLoad} />
            <StatTile icon={WarningCircle} label="Harness errors" value={compactNumber(summary?.harness_errors)} sub="Native errors" loading={firstLoad} />
          </div>
        </Panel>
      </SectionGrid>
    </div>
  );
}
