"use client";

import { useEffect, useState } from "react";

import { Circuitry, Faders, PlugsConnected, Terminal } from "@/components/ui/icon";
import { CopyButton, DataTable, EmptyState, InlineError, Panel, StatusPill } from "@/components/ui/primitives";
import { ByteAPI } from "@/lib/api";
import type { JsonRecord, OptimizationLayer, OptimizationsResponse } from "@/lib/types";
import { EMPTY, compactNumber } from "@/lib/format";
import { StatTile } from "./views/dashboard-parts";
import { SectionGrid, pageTitle } from "./views/shared";

const ADD_COMMAND = "bytevion mcp add <name> --url https://your-server.example/mcp";

// Copy of the registration command for the empty/info state. Registration is a CLI action
// (`bytevion mcp`), so the surface points at it rather than faking a form.
function AddCommand() {
  return (
    <div className="flex min-w-0 items-center gap-2 rounded-md border border-line bg-background/60 px-3 py-2">
      <Terminal size={15} className="shrink-0 text-subtle" />
      <code className="min-w-0 flex-1 truncate font-mono text-xs text-foreground">{ADD_COMMAND}</code>
      <CopyButton text={ADD_COMMAND} minor />
    </div>
  );
}

// Tools & MCP analytics: the org's Byte-hosted MCP servers plus the tool/MCP optimization
// layers (gating, tool-result cache, MCP-aware). Read-only; registration is via `bytevion mcp`.
export function McpView() {
  const [servers, setServers] = useState<JsonRecord[]>([]);
  const [optimizations, setOptimizations] = useState<OptimizationsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let alive = true;
    (async () => {
      try {
        const [serverList, overview] = await Promise.all([
          ByteAPI.mcp.list(),
          ByteAPI.optimizations.overview().catch(() => null),
        ]);
        if (!alive) return;
        setServers(serverList);
        setOptimizations(overview);
      } catch (err) {
        if (alive) setError(err instanceof Error ? err.message : "Failed to load MCP data.");
      } finally {
        if (alive) setLoading(false);
      }
    })();
    return () => {
      alive = false;
    };
  }, []);

  const toolLayers: OptimizationLayer[] = (optimizations?.layers ?? []).filter((layer) =>
    /tool|mcp/i.test(`${layer.key} ${layer.plain_label ?? ""}`),
  );
  const enabledServers = servers.filter((server) => Boolean(server.enabled)).length;
  const toolLayersOn = toolLayers.filter((layer) => layer.enabled).length;
  const mode = optimizations?.settings && typeof optimizations.settings.default_mode === "string" ? optimizations.settings.default_mode : EMPTY;
  const noServers = !loading && servers.length === 0;

  return (
    <div>
      {pageTitle("Tools & MCP", "Byte-hosted MCP servers and the tool-path optimizations that govern every request.")}
      <InlineError message={error} />

      {/* Hero focal is the count of hosted servers in neutral foreground (a quantity, not a
          status). A zero reads "none yet" with the action, never a misleading metric. */}
      <section className="surface-in rounded-2xl border border-line bg-panel p-6 shadow-sm sm:p-7">
        <div className="grid gap-6 lg:grid-cols-[minmax(0,0.9fr)_minmax(0,1fr)] lg:items-center lg:gap-10">
          <div className="min-w-0">
            <p className="eyebrow">MCP servers hosted</p>
            {loading ? (
              <div className="mt-3 h-12 w-28 rounded-md shimmer" />
            ) : (
              <p className="mt-2 font-mono text-[2.6rem] font-semibold leading-none tracking-tight text-foreground sm:text-5xl">
                {compactNumber(servers.length)}
              </p>
            )}
            <p className="mt-4 max-w-[46ch] text-sm leading-6 text-muted">
              {noServers
                ? "No MCP servers registered yet. Byte hosts these tool servers so every workspace shares the same governed tool path."
                : `${enabledServers} of ${servers.length} enabled. Byte hosts these tool servers and applies the tool-path optimizations on every routed request.`}
            </p>
            {noServers ? <div className="mt-4 max-w-md"><AddCommand /></div> : null}
          </div>

          <div className="grid min-w-0 grid-cols-2 gap-3">
            <StatTile icon={PlugsConnected} label="Servers" value={loading ? EMPTY : compactNumber(servers.length)} sub="Byte-hosted endpoints" loading={loading} />
            <StatTile icon={Circuitry} label="Enabled" value={loading ? EMPTY : compactNumber(enabledServers)} sub="Reachable for traffic" loading={loading} />
            <StatTile icon={Faders} label="Tool layers on" value={loading ? EMPTY : compactNumber(toolLayersOn)} sub={`of ${toolLayers.length} tool/MCP layers`} loading={loading} />
            <StatTile icon={Terminal} label="Mode" value={loading ? EMPTY : mode} sub="Applies to every request" loading={loading} />
          </div>
        </div>
      </section>

      <SectionGrid className="mt-4">
        <Panel className="xl:col-span-7" title="MCP servers" eyebrow="Byte-hosted">
          {noServers ? (
            <EmptyState
              title="No MCP servers registered yet"
              body="Register a server from the CLI and it appears here with its transport and status. Byte hosts the endpoint so every workspace shares one governed tool path."
              action={<AddCommand />}
            />
          ) : (
            <DataTable
              rows={servers}
              empty="No MCP servers registered yet."
              columns={[
                { key: "name", header: "Name", render: (row) => <span className="font-medium text-foreground">{String(row.name ?? "")}</span> },
                { key: "url", header: "URL", render: (row) => <span className="font-mono text-xs text-muted">{String(row.url ?? EMPTY)}</span> },
                { key: "transport", header: "Transport", render: (row) => <span className="text-muted">{String(row.transport ?? "http")}</span> },
                { key: "enabled", header: "Status", render: (row) => <StatusPill status={row.enabled ? "active" : "inactive"} /> },
              ]}
            />
          )}
        </Panel>

        <Panel className="xl:col-span-5" title="Tool & MCP optimization" eyebrow="Request-path layers">
          {toolLayers.length === 0 ? (
            <EmptyState
              title="No tool layers reported yet"
              body="Tool gating, tool-result cache, and MCP-aware layers appear here once the optimization overview loads from live traffic."
            />
          ) : (
            <div className="grid gap-2">
              {toolLayers.map((layer) => (
                <div
                  key={layer.key}
                  className="grid gap-1.5 rounded-md border border-line bg-background/40 px-3 py-2.5 sm:grid-cols-[minmax(0,1fr)_auto] sm:items-start sm:gap-3"
                >
                  <div className="min-w-0">
                    <p className="text-sm font-medium text-foreground">{layer.plain_label ?? layer.key}</p>
                    {(layer.reason ?? layer.help) ? (
                      <p className="mt-0.5 text-xs leading-5 text-muted">{layer.reason ?? layer.help}</p>
                    ) : null}
                  </div>
                  <div className="sm:justify-self-end">
                    <StatusPill status={layer.enabled ? layer.status || "active" : "inactive"} />
                  </div>
                </div>
              ))}
            </div>
          )}
        </Panel>
      </SectionGrid>
    </div>
  );
}
