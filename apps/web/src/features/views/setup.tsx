"use client";

import { FormEvent, useEffect, useState } from "react";
import { ByteAPI } from "@/lib/api";
import type { JsonRecord, ModelConnection, ProviderModel } from "@/lib/types";
import { Button, CommandBar, Field, InlineError, Panel, ReadinessStepper, SelectField, StatusPill, SuccessNote, TraceTable } from "@/components/ui/primitives";
import { asText, compactNumber } from "@/lib/format";
import { readString } from "../runtime-records";
import { GatewayModeField, PagedTable, SectionGrid, nativeModelName, pageTitle, valueOf } from "./shared";

export function SetupView() {
  const [connections, setConnections] = useState<ModelConnection[]>([]);
  const [models, setModels] = useState<ProviderModel[]>([]);
  const [endpoints, setEndpoints] = useState<JsonRecord[]>([]);
  const [aliases, setAliases] = useState<JsonRecord[]>([]);
  const [label, setLabel] = useState("Byte model source");
  const [gatewayMode, setGatewayMode] = useState("byte_auto");
  const [apiKey, setApiKey] = useState("");
  const [baseUrl, setBaseUrl] = useState("");
  const [adapterMode, setAdapterMode] = useState("");
  const [endpointUrl, setEndpointUrl] = useState("http://127.0.0.1:8011/model-gateway");
  const [endpointSecret, setEndpointSecret] = useState("");
  const [aliasName, setAliasName] = useState("byte-default");
  const [aliasModel, setAliasModel] = useState("byte-default");
  const [endpointId, setEndpointId] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<string | null>(null);

  const reload = async () => {
    const [connectionsResult, modelsResult, endpointsResult, aliasesResult] = await Promise.allSettled([
      ByteAPI.modelConnections.list(),
      ByteAPI.models.list(),
      ByteAPI.endpoints.list(),
      ByteAPI.aliases.list(),
    ]);
    setConnections(valueOf(connectionsResult, []));
    setModels(valueOf(modelsResult, []));
    setEndpoints(valueOf(endpointsResult, []));
    setAliases(valueOf(aliasesResult, []));
    const firstEndpoint = valueOf(endpointsResult, [])[0];
    if (firstEndpoint && !endpointId) setEndpointId(String(firstEndpoint.id ?? ""));
  };

  useEffect(() => {
    let cancelled = false;
    const load = async () => {
      try {
        const [connectionsResult, modelsResult, endpointsResult, aliasesResult] = await Promise.allSettled([
          ByteAPI.modelConnections.list(),
          ByteAPI.models.list(),
          ByteAPI.endpoints.list(),
          ByteAPI.aliases.list(),
        ]);
        if (cancelled) return;
        const endpointItems = valueOf(endpointsResult, []);
        setConnections(valueOf(connectionsResult, []));
        setModels(valueOf(modelsResult, []));
        setEndpoints(endpointItems);
        setAliases(valueOf(aliasesResult, []));
        const firstEndpoint = endpointItems[0];
        if (firstEndpoint) setEndpointId((current) => current || String(firstEndpoint.id ?? ""));
        if (!cancelled) setError(null);
      } catch (err) {
        if (!cancelled) setError(asText(err));
      }
    };
    void load();
    return () => {
      cancelled = true;
    };
  }, []);

  const createConnection = async (event: FormEvent) => {
    event.preventDefault();
    setBusy("connection");
    setError(null);
    setSuccess(null);
    try {
      await ByteAPI.modelConnections.create({
        api_key: apiKey,
        gateway_mode: gatewayMode,
        label,
        base_url: baseUrl || undefined,
        adapter_mode: adapterMode || undefined,
        auto_fetch: true,
      });
      setApiKey("");
      await reload();
      setSuccess("Model connection saved and fetch requested.");
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };

  const fetchModels = async (id: string) => {
    setBusy(id);
    try {
      await ByteAPI.modelConnections.fetchModels(id);
      await reload();
      setSuccess("Models refreshed for this connection.");
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };

  const removeConnection = async (id: string, label: string) => {
    if (!window.confirm(`Delete the saved key for "${label}"? This also removes every model imported from this provider.`)) return;
    setBusy(`delete:${id}`);
    setError(null);
    setSuccess(null);
    try {
      await ByteAPI.modelConnections.remove(id);
      await reload();
      setSuccess("Connection deleted. Imported models for this provider were removed.");
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };

  const createEndpoint = async (event: FormEvent) => {
    event.preventDefault();
    setBusy("endpoint");
    setError(null);
    try {
      const item = await ByteAPI.endpoints.create({
        label: endpointUrl.includes("127.0.0.1") ? "Local gateway" : "Client gateway",
        endpoint_url: endpointUrl,
        secret_key: endpointSecret,
        adapter_profile: adapterMode || "byte_auto",
      });
      await reload();
      setEndpointId(String(item.id ?? ""));
      setSuccess("Compatible endpoint saved.");
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };

  const createAlias = async (event: FormEvent) => {
    event.preventDefault();
    setBusy("alias");
    setError(null);
    try {
      await ByteAPI.aliases.create({
        endpoint_id: Number(endpointId),
        alias: aliasName,
        model_ref: aliasModel,
        input_price_per_million: 0,
        output_price_per_million: 0,
      });
      await reload();
      setSuccess("Alias mapped to the selected endpoint.");
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };
  const enabledFetchedModels = models.filter((model) => model.enabled).length;

  return (
    <div>
      {pageTitle("Gateway setup", "Guided model access, inventory, and client route setup.")}
      <CommandBar label="Setup path">
        <a href="#model-intake" className="text-xs font-medium text-foreground hover:text-accent">Model intake</a>
        <a href="#connection-inventory" className="text-xs font-medium text-foreground hover:text-accent">Inventory</a>
        <a href="#client-surface" className="text-xs font-medium text-foreground hover:text-accent">Client surface</a>
      </CommandBar>
      <SectionGrid>
        <Panel className="xl:col-span-4" title="Readiness" eyebrow="setup status">
          <ReadinessStepper
            steps={[
              { label: "Access source", detail: `${connections.length} connection${connections.length === 1 ? "" : "s"} saved`, complete: connections.length > 0, href: "#model-intake" },
              { label: "Fetch inventory", detail: `${models.length} native model${models.length === 1 ? "" : "s"} discovered`, complete: models.length > 0, href: "#connection-inventory" },
              { label: "Enable route", detail: `${enabledFetchedModels} enabled model${enabledFetchedModels === 1 ? "" : "s"}`, complete: enabledFetchedModels > 0, href: "/models" },
              { label: "Client route", detail: `${aliases.length} alias${aliases.length === 1 ? "" : "es"} mapped`, complete: aliases.length > 0, href: "#client-surface" },
            ]}
          />
        </Panel>

        <Panel id="model-intake" className="xl:col-span-8" title="Model intake" eyebrow="connection">
          <form onSubmit={createConnection} className="grid gap-4">
            <div className="grid min-w-0 gap-4">
              <div className="grid min-w-0 gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(18rem,0.78fr)]">
                <Field label="Connection label" value={label} onChange={(event) => setLabel(event.target.value)} helper="Name for this saved native API connection." />
                <GatewayModeField value={gatewayMode} onChange={(event) => setGatewayMode(event.target.value)}>
                  {["byte_auto", "byte_compatible", "byte_reasoning", "byte_messages", "byte_generative", "byte_private"].map((mode) => (
                    <option key={mode} value={mode}>
                      {mode}
                    </option>
                  ))}
                </GatewayModeField>
              </div>
              <div className="grid min-w-0 gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(16rem,0.62fr)]">
                <Field label="Model API key" type="password" value={apiKey} onChange={(event) => setApiKey(event.target.value)} helper="Stored server-side by the API." />
                <Field label="Adapter mode" value={adapterMode} onChange={(event) => setAdapterMode(event.target.value)} placeholder="byte_auto" helper="Keep byte_auto unless this provider needs a custom adapter profile." />
              </div>
              <Field
                label="Provider base URL"
                value={baseUrl}
                onChange={(event) => setBaseUrl(event.target.value)}
                inputMode="url"
                placeholder="https://api.provider.com/v1"
                helper="Optional. Leave blank when the selected gateway mode already knows the provider endpoint."
              />
            </div>
            <Button type="submit" busy={busy === "connection"} disabled={!apiKey || !label}>
              Save and fetch models
            </Button>
          </form>
        </Panel>

        <Panel id="connection-inventory" className="xl:col-span-12" title="Connections" eyebrow="inventory">
          <TraceTable
            rows={connections}
            empty="Connect model access to fetch models and build Byte aliases."
            columns={[
              { key: "label", header: "Label", render: (row) => <span className="text-foreground">{row.label}</span> },
              { key: "mode", header: "Mode", render: (row) => <span className="font-mono text-xs">{row.gateway_mode}</span> },
              { key: "status", header: "Status", render: (row) => <StatusPill status={row.status} /> },
              { key: "models", header: "Models", render: (row) => compactNumber(row.models_fetched ?? 0) },
              {
                key: "action",
                header: "Action",
                render: (row) => (
                  <div className="flex flex-wrap items-center gap-2">
                    <Button variant="outline" busy={busy === row.id} onClick={() => void fetchModels(row.id)}>
                      Fetch models
                    </Button>
                    <Button variant="danger" busy={busy === `delete:${row.id}`} onClick={() => void removeConnection(row.id, row.label)}>
                      Delete
                    </Button>
                  </div>
                ),
              },
            ]}
          />
        </Panel>

        <Panel className="xl:col-span-6" title="Compatible endpoint" eyebrow="advanced">
          <form onSubmit={createEndpoint} className="grid gap-4">
            <Field label="Endpoint URL" value={endpointUrl} onChange={(event) => setEndpointUrl(event.target.value)} />
            <Field label="Endpoint secret" type="password" value={endpointSecret} onChange={(event) => setEndpointSecret(event.target.value)} />
            <Button type="submit" variant="outline" busy={busy === "endpoint"} disabled={!endpointUrl || !endpointSecret}>
              Save endpoint
            </Button>
          </form>
        </Panel>

        <Panel className="xl:col-span-6" title="Alias mapping" eyebrow="client model name">
          <form onSubmit={createAlias} className="grid gap-4">
            <SelectField label="Endpoint" value={endpointId} onChange={(event) => setEndpointId(event.target.value)}>
              <option value="">Select endpoint</option>
              {endpoints.map((item) => (
                <option key={String(item.id)} value={String(item.id)}>
                  {readString(item, "label", `endpoint ${String(item.id)}`)}
                </option>
              ))}
            </SelectField>
            <Field label="Byte alias" value={aliasName} onChange={(event) => setAliasName(event.target.value)} />
            <Field label="Model reference" value={aliasModel} onChange={(event) => setAliasModel(event.target.value)} />
            <Button type="submit" variant="outline" busy={busy === "alias"} disabled={!endpointId || !aliasName || !aliasModel}>
              Map alias
            </Button>
          </form>
        </Panel>

        <Panel id="client-surface" className="xl:col-span-12" title="Fetched models and aliases" eyebrow="client surface">
          <div className="grid min-w-0 gap-5 lg:grid-cols-2">
            <PagedTable
              rows={models}
              searchText={(row) => `${nativeModelName(row)} ${row.model_id} ${row.byte_alias ?? ""}`}
              placeholder="Search fetched models"
              empty="Models appear here after a fetch."
              pageSize={6}
              columns={[
                { key: "label", header: "Model", render: (row) => <span className="text-foreground">{nativeModelName(row)}</span> },
                { key: "alias", header: "Route", render: (row) => <span className="font-mono text-xs">{row.byte_alias ?? "unmapped"}</span> },
                { key: "enabled", header: "Enabled", render: (row) => <StatusPill status={row.enabled} /> },
              ]}
            />
            <TraceTable
              rows={aliases.slice(0, 8)}
              empty="Create an alias to expose a Byte model name."
              columns={[
                { key: "alias", header: "Alias", render: (row) => <span className="font-mono text-xs text-foreground">{readString(row, "alias")}</span> },
                { key: "model", header: "Model", render: (row) => readString(row, "model_ref") },
                { key: "endpoint", header: "Endpoint", render: (row) => String(row.endpoint_id ?? "") },
              ]}
            />
          </div>
        </Panel>
      </SectionGrid>
      <div className="mt-5 grid gap-3">
        <InlineError message={error} />
        <SuccessNote message={success} />
      </div>
    </div>
  );
}
