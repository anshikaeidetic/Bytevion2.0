"use client";

import { Circuitry, Faders, ICON, PlugsConnected, Terminal } from "@/components/ui/icon";
import { CopyButton, DataTable, EmptyState, Panel, StatusPill } from "@/components/ui/primitives";
import { ByteAPI } from "@/lib/api";
import type { JsonRecord, OptimizationLayer, OptimizationsResponse } from "@/lib/types";
import { asText, compactNumber } from "@/lib/format";
import { useState } from "react";
import { CockpitHero, ErrorRetry, LeadStat, LiveBadge, RefreshButton, StatTile } from "./views/dashboard-parts";
import { SectionGrid, pageTitle, usePolledLoad, valueOf } from "./views/shared";

const ADD_COMMAND = "bytevion mcp add <name> --url https://your-server.example/mcp";

// registration is a CLI action (`bytevion mcp`); show the command, not a fake form
function AddCommand() {
  return (
    <div className="flex min-w-0 items-center gap-2 rounded-[var(--radius-control)] border border-line bg-background/60 px-3 py-2">
      <Terminal size={ICON.sm} className="shrink-0 text-subtle" />
      <code className="min-w-0 flex-1 truncate font-mono text-xs text-foreground">{ADD_COMMAND}</code>
      <CopyButton text={ADD_COMMAND} minor />
    </div>
  );
}

// categorical hero tile (e.g. gateway Mode): a setting, so render as a label not a mono figure
function ModeTile({ value, loading }: { value: string; loading: boolean }) {
  return (
    <div className="overflow-hidden rounded-[var(--radius-control)] border border-line bg-panel p-4">
      <div className="flex items-center gap-2 text-subtle">
        <Terminal size={ICON.sm} weight="regular" className="shrink-0" />
        <p className="truncate text-xs font-medium text-muted">Mode</p>
      </div>
      {loading ? (
        <div className="mt-2.5 h-7 w-24 rounded-[var(--radius-chip)] shimmer" />
      ) : (
        <p className="mt-2 truncate text-lg font-semibold tracking-tight text-foreground">{value}</p>
      )}
      <p className="mt-1 truncate text-xs text-subtle">Applies to every request</p>
    </div>
  );
}

// Tools & MCP: hosted servers + tool/MCP optimization layers. Read-only; register via CLI.
export function McpView() {
  const [servers, setServers] = useState<JsonRecord[]>([]);
  const [optimizations, setOptimizations] = useState<OptimizationsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  // poll + refetch on focus so a new server or changed mode shows without a manual reload
  const { lastUpdated, loading, refresh } = usePolledLoad(async (alive) => {
    const [serverResult, overviewResult] = await Promise.allSettled([ByteAPI.mcp.list(), ByteAPI.optimizations.overview()]);
    if (!alive()) return;
    setServers(valueOf(serverResult, []));
    setOptimizations(valueOf(overviewResult, null));
    setError(serverResult.status === "rejected" ? asText(serverResult.reason) : null);
  });

  const initialLoading = loading && lastUpdated === null;
  const toolLayers: OptimizationLayer[] = (optimizations?.layers ?? []).filter((layer) =>
    /tool|mcp/i.test(`${layer.key} ${layer.plain_label ?? ""}`),
  );
  const enabledServers = servers.filter((server) => Boolean(server.enabled)).length;
  const toolLayersOn = toolLayers.filter((layer) => layer.enabled).length;
  const mode = optimizations?.settings && typeof optimizations.settings.default_mode === "string" ? optimizations.settings.default_mode : "—";
  const noServers = !initialLoading && servers.length === 0;

  return (
    <div>
      {pageTitle(
        "Tools & MCP",
        "Byte-hosted MCP servers and the tool-path optimizations that govern every request.",
        <div className="flex items-center gap-2">
          <LiveBadge lastUpdated={lastUpdated} loading={loading} />
          <RefreshButton onClick={refresh} loading={loading} />
        </div>,
      )}
      <ErrorRetry message={error} onRetry={refresh} />

      {/* hero shows the hosted-server count; the add command lives in the empty-state panel below */}
      <CockpitHero
        eyebrow="MCP servers hosted"
        lead={
          <>
            {initialLoading ? (
              <div className="mt-3 h-12 w-28 rounded-[var(--radius-control)] shimmer" />
            ) : (
              <p className="display mt-2 text-[2.5rem] font-semibold leading-none tracking-tight text-foreground sm:text-[3.25rem]">
                {compactNumber(servers.length)}
              </p>
            )}
            <p className="mt-4 max-w-[46ch] text-sm leading-6 text-muted">
              {noServers
                ? "No MCP servers registered yet. Byte hosts these tool servers so every workspace shares the same governed tool path."
                : `${enabledServers} of ${servers.length} enabled. Byte hosts these tool servers and applies the tool-path optimizations on every routed request.`}
            </p>
          </>
        }
        aside={
          // Servers leads the cluster (matches the hero headline count); enabled, tool layers, and
          // the gateway mode demote to the narrower column.
          <div className="grid min-w-0 gap-3 sm:grid-cols-[1.3fr_minmax(0,1fr)]">
            <LeadStat icon={PlugsConnected} label="Servers" value={compactNumber(servers.length)} sub="Byte-hosted endpoints" loading={initialLoading} />
            <div className="grid grid-cols-1 gap-3 min-[420px]:grid-cols-3 sm:grid-cols-1">
              <StatTile icon={Circuitry} label="Enabled" value={compactNumber(enabledServers)} sub="Reachable for traffic" loading={initialLoading} />
              <StatTile icon={Faders} label="Tool layers on" value={compactNumber(toolLayersOn)} sub={`of ${toolLayers.length} tool/MCP layers`} loading={initialLoading} />
              <ModeTile value={mode} loading={initialLoading} />
            </div>
          </div>
        }
      />

      <SectionGrid className="mt-4">
        <Panel tier="lead" className="lg:col-span-12 xl:col-span-12" title="MCP servers" eyebrow="Byte-hosted">
          {noServers ? (
            <EmptyState
              title="No MCP servers registered yet"
              body="Register a server from the CLI and it appears here with its transport and status. Byte hosts the endpoint so every workspace shares one governed tool path."
              action={<AddCommand />}
            />
          ) : (
            <DataTable
              rows={servers}
              loading={initialLoading}
              empty="Register a server from the CLI and it appears here with its transport and status."
              emptyTitle="No MCP servers registered yet"
              emptyAction={<AddCommand />}
              columns={[
                { key: "name", header: "Name", render: (row) => <span className="font-medium text-foreground">{String(row.name ?? "")}</span> },
                { key: "url", header: "URL", render: (row) => <span className="font-mono text-xs text-muted">{String(row.url ?? "—")}</span> },
                { key: "transport", header: "Transport", render: (row) => <span className="text-muted">{String(row.transport ?? "http")}</span> },
                { key: "enabled", header: "Status", render: (row) => <StatusPill status={row.enabled ? "active" : "inactive"} /> },
              ]}
            />
          )}
        </Panel>

        <Panel className="lg:col-span-12 xl:col-span-12" title="Tool & MCP optimization" eyebrow="Request-path layers">
          {!initialLoading && toolLayers.length === 0 ? (
            <EmptyState
              title="No tool layers reported yet"
              body="Tool gating, tool-result cache, and MCP-aware layers appear here once the optimization overview loads from live traffic."
            />
          ) : (
            <DataTable
              rows={toolLayers}
              loading={initialLoading}
              empty="Tool gating, tool-result cache, and MCP-aware layers appear here once the optimization overview loads."
              emptyTitle="No tool layers reported yet"
              columns={[
                { key: "label", header: "Layer", render: (layer) => <span className="font-medium text-foreground">{layer.plain_label ?? layer.key}</span> },
                { key: "status", header: "Status", render: (layer) => <StatusPill status={layer.enabled ? layer.status || "active" : "inactive"} /> },
                { key: "detail", header: "Detail", render: (layer) => <span className="text-xs text-muted">{layer.reason ?? layer.help ?? "—"}</span> },
              ]}
            />
          )}
        </Panel>
      </SectionGrid>
    </div>
  );
}
