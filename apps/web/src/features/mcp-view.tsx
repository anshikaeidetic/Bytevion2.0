"use client";

import { FormEvent, useEffect, useState } from "react";

import { Circuitry, Faders, PlugsConnected, Trash } from "@/components/ui/icon";
import { BUTTON_ICON, Button, DataTable, Field, InlineError, Panel, SelectField, StatusPill, SuccessNote, TextareaField } from "@/components/ui/primitives";
import { ByteAPI } from "@/lib/api";
import { asText, compactNumber } from "@/lib/format";
import type { JsonRecord, OptimizationsResponse } from "@/lib/types";

import { StatTile } from "./views/dashboard-parts";
import { SectionGrid, pageTitle } from "./views/shared";

export function McpView() {
  const [servers, setServers] = useState<JsonRecord[]>([]);
  const [optimizations, setOptimizations] = useState<OptimizationsResponse | null>(null);
  const [name, setName] = useState("");
  const [url, setUrl] = useState("");
  const [transport, setTransport] = useState("http");
  const [headers, setHeaders] = useState("{}");
  const [busy, setBusy] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const reload = async () => {
    const [serverList, overview] = await Promise.all([ByteAPI.mcp.list(), ByteAPI.optimizations.overview()]);
    setServers(serverList);
    setOptimizations(overview);
  };

  useEffect(() => {
    let cancelled = false;
    const run = async () => {
      try {
        const [serverList, overview] = await Promise.all([ByteAPI.mcp.list(), ByteAPI.optimizations.overview()]);
        if (!cancelled) {
          setServers(serverList);
          setOptimizations(overview);
        }
      } catch (reason) {
        if (!cancelled) setError(asText(reason));
      } finally {
        if (!cancelled) setLoading(false);
      }
    };
    void run();
    return () => {
      cancelled = true;
    };
  }, []);

  const add = async (event: FormEvent) => {
    event.preventDefault();
    setBusy("add");
    setError(null);
    setNotice(null);
    try {
      const parsed = JSON.parse(headers || "{}") as JsonRecord;
      await ByteAPI.mcp.add({ name, url, transport, headers: parsed, upsert: true });
      setName("");
      setUrl("");
      setHeaders("{}");
      await reload();
      setNotice("MCP server saved.");
    } catch (reason) {
      setError(reason instanceof SyntaxError ? "Headers must be a JSON object." : asText(reason));
    } finally {
      setBusy(null);
    }
  };

  const test = async (id: string) => {
    setBusy(`test-${id}`);
    setError(null);
    setNotice(null);
    try {
      const result = await ByteAPI.mcp.test(id);
      const toolNames = Array.isArray(result.tool_names) ? result.tool_names.join(", ") : "";
      setNotice(`${compactNumber(Number(result.tools ?? 0))} tools${toolNames ? `: ${toolNames}` : ""}`);
    } catch (reason) {
      setError(asText(reason));
    } finally {
      setBusy(null);
    }
  };

  const remove = async (id: string) => {
    setBusy(`remove-${id}`);
    setError(null);
    try {
      await ByteAPI.mcp.remove(id);
      await reload();
    } catch (reason) {
      setError(asText(reason));
    } finally {
      setBusy(null);
    }
  };

  const enabled = servers.filter((server) => Boolean(server.enabled)).length;
  const toolMethods = (optimizations?.methods ?? []).filter((method) => /payload|agent|tool/i.test(`${method.method_id} ${method.label}`));

  return (
    <div>
      {pageTitle("Tools & MCP", "Workspace tool servers and measured method effects.")}
      <InlineError message={error} />
      <SuccessNote message={notice} />

      <div className="grid grid-cols-3 gap-3">
        <StatTile icon={PlugsConnected} label="Servers" value={compactNumber(servers.length)} sub="Registered" loading={loading} />
        <StatTile icon={Circuitry} label="Enabled" value={compactNumber(enabled)} sub="Available" loading={loading} />
        <StatTile icon={Faders} label="Tool methods" value={compactNumber(toolMethods.length)} sub="Measured registry" loading={loading} />
      </div>

      <SectionGrid className="mt-4">
        <Panel className="xl:col-span-5" title="Add MCP server" eyebrow="admin registration">
          <form className="grid gap-4" onSubmit={add}>
            <Field label="Name" value={name} onChange={(event) => setName(event.target.value)} required />
            <Field label="URL" type="url" value={url} onChange={(event) => setUrl(event.target.value)} required />
            <SelectField label="Transport" value={transport} onChange={(event) => setTransport(event.target.value)}>
              <option value="http">HTTP</option>
              <option value="sse">SSE</option>
            </SelectField>
            <TextareaField label="Headers (JSON)" rows={5} value={headers} onChange={(event) => setHeaders(event.target.value)} spellCheck={false} />
            <Button type="submit" className="justify-self-start" busy={busy === "add"} disabled={!name.trim() || !url.trim()}>
              <PlugsConnected size={BUTTON_ICON} />
              Save server
            </Button>
          </form>
        </Panel>

        <Panel className="xl:col-span-7" title="MCP servers" eyebrow="test and remove">
          <DataTable
            rows={servers}
            empty="No MCP servers registered."
            columns={[
              { key: "name", header: "Name", render: (row) => <span className="font-medium text-foreground">{String(row.name ?? "")}</span> },
              { key: "url", header: "URL", render: (row) => <span className="font-mono text-xs">{String(row.url ?? "")}</span> },
              { key: "transport", header: "Transport", render: (row) => String(row.transport ?? "http") },
              { key: "status", header: "Status", render: (row) => <StatusPill status={Boolean(row.enabled)} /> },
              {
                key: "actions",
                header: "",
                render: (row) => (
                  <div className="flex justify-end gap-2">
                    <Button size="minor" variant="quiet" busy={busy === `test-${row.id}`} onClick={() => void test(String(row.id))}>Test</Button>
                    <Button size="minor" variant="danger" busy={busy === `remove-${row.id}`} onClick={() => void remove(String(row.id))} aria-label={`Remove ${String(row.name ?? "server")}`}>
                      <Trash size={BUTTON_ICON} />
                    </Button>
                  </div>
                ),
              },
            ]}
          />
        </Panel>

        <Panel className="xl:col-span-12" title="Tool workload methods" eyebrow="request effects">
          <DataTable
            rows={toolMethods}
            empty="No tool method effects measured yet."
            columns={[
              { key: "method", header: "Method", render: (row) => <span className="font-medium text-foreground">{row.label}</span> },
              { key: "eligible", header: "Eligible", render: (row) => compactNumber(row.eligible_requests) },
              { key: "applied", header: "Applied", render: (row) => compactNumber(row.applied_requests) },
              { key: "tokens", header: "Physical tokens", render: (row) => compactNumber(row.physical_input_tokens_removed) },
            ]}
          />
        </Panel>
      </SectionGrid>
    </div>
  );
}
