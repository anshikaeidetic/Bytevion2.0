"use client";

import { useEffect, useState } from "react";

import { DataTable, EmptyState, InlineError, Metric, Panel, StatusPill } from "@/components/ui/primitives";
import { ByteAPI } from "@/lib/api";
import type { JsonRecord, OptimizationLayer, OptimizationsResponse } from "@/lib/types";

// Tools & MCP analytics: the org's Byte-hosted MCP servers plus the tool/MCP optimization
// layers (gating, tool-result cache, MCP-aware). Read-only; registration is via `byte mcp`.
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
  const mode = optimizations?.settings && typeof optimizations.settings.default_mode === "string" ? optimizations.settings.default_mode : "—";

  return (
    <div className="space-y-6">
      <InlineError message={error} />

      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <Metric label="MCP servers" value={loading ? "…" : String(servers.length)} detail={`${enabledServers} enabled`} tone={servers.length ? "good" : "neutral"} />
        <Metric label="Tool layers on" value={String(toolLayers.filter((layer) => layer.enabled).length)} detail={`of ${toolLayers.length} tool/MCP layers`} />
        <Metric label="Optimization mode" value={mode} detail="applies to every request" />
        <Metric label="MCP hosting" value={servers.length ? "active" : "off"} detail="Byte hosts these tools" tone={servers.length ? "good" : "neutral"} />
      </div>

      <Panel title="MCP servers" eyebrow="Byte-hosted">
        <DataTable
          rows={servers}
          empty="No MCP servers registered yet. Add one with `byte mcp add <name> --url …`."
          columns={[
            { key: "name", header: "Name", render: (row) => <span className="font-medium text-foreground">{String(row.name ?? "")}</span> },
            { key: "url", header: "URL", render: (row) => <span className="font-mono text-xs">{String(row.url ?? "")}</span> },
            { key: "transport", header: "Transport", render: (row) => String(row.transport ?? "http") },
            { key: "enabled", header: "Status", render: (row) => <StatusPill status={row.enabled ? "active" : "inactive"} /> },
          ]}
        />
      </Panel>

      <Panel title="Tool & MCP optimization" eyebrow="Layers">
        {toolLayers.length === 0 ? (
          <EmptyState title="No tool layers reported yet" body="Tool gating, tool-result cache, and MCP-aware layers appear here once the optimization overview loads." />
        ) : (
          <DataTable
            rows={toolLayers}
            empty="No tool layers."
            columns={[
              { key: "label", header: "Layer", render: (layer) => <span className="text-foreground">{layer.plain_label ?? layer.key}</span> },
              { key: "status", header: "Status", render: (layer) => <StatusPill status={layer.enabled ? layer.status || "active" : "inactive"} /> },
              { key: "detail", header: "Detail", render: (layer) => <span className="text-xs">{layer.reason ?? layer.help ?? ""}</span> },
            ]}
          />
        )}
      </Panel>
    </div>
  );
}
