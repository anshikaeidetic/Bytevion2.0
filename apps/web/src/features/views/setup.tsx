"use client";

import { FormEvent, useState } from "react";
import { CaretRight, CheckCircle, Cpu, GitBranch, PlugsConnected } from "@/components/ui/icon";
import { ByteAPI } from "@/lib/api";
import type { JsonRecord, ModelConnection, ProviderModel } from "@/lib/types";
import { BUTTON_ICON, Button, CommandBar, Field, InlineError, Panel, SelectField, StatusPill, SuccessNote, TraceTable } from "@/components/ui/primitives";
import { useConfirm } from "@/components/ui/confirm";
import { asText, compactNumber } from "@/lib/format";
import { StatTile } from "./dashboard-parts";
import { readString } from "../runtime-records";
import { GatewayModeField, PagedTable, SectionGrid, nativeModelName, pageTitle, useLoadEffect, valueOf } from "./shared";

const GATEWAY_MODES = [
  ["byte_auto", "Auto-detect provider"],
  ["byte_compatible", "Byte Compatible"],
  ["byte_reasoning", "Byte Reasoning"],
  ["byte_messages", "Byte Messages"],
  ["byte_generative", "Byte Generative"],
  ["byte_private", "Private endpoint"],
] as const;

function autoModeNeedsProvider(apiKey: string, baseUrl: string) {
  if (baseUrl.trim()) return false;
  return !/^(AIza|sk-ant-|sk-proj-|sk-svcacct-)/i.test(apiKey.trim());
}

type SetupStep = { label: string; detail: string; complete: boolean; href: string };

// Readiness hero: the accent marks exactly one step, the current task (first incomplete one).
// Done steps show a check; future steps stay neutral. The connector cards under "Compatible
// endpoint" and "Alias mapping" are advanced, so step 1 is always "connect a provider".
function SetupStepper({ steps }: { steps: SetupStep[] }) {
  const currentIndex = steps.findIndex((step) => !step.complete);
  return (
    <section className="surface-in overflow-hidden rounded-2xl border border-line bg-panel p-5 shadow-sm sm:p-6">
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {steps.map((step, index) => {
          const active = index === currentIndex;
          const done = step.complete;
          return (
            <a
              key={step.label}
              href={step.href}
              className={`group grid gap-2 rounded-xl border p-4 transition-colors duration-150 ${
                active ? "border-accent bg-accent-soft" : "border-line bg-background/45 hover:border-line/60 hover:bg-panel-strong"
              }`}
            >
              <div className="flex items-center gap-2">
                <span
                  className={`flex h-6 w-6 shrink-0 items-center justify-center rounded-full border text-xs font-semibold tabular ${
                    done ? "border-positive bg-positive/10 text-positive" : active ? "border-accent bg-panel text-accent" : "border-line bg-background text-muted"
                  }`}
                >
                  {done ? <CheckCircle size={14} weight="fill" /> : index + 1}
                </span>
                <span className={`truncate text-sm font-semibold ${active ? "text-accent" : "text-foreground"}`}>{step.label}</span>
              </div>
              <span className="text-xs leading-5 text-muted">{step.detail}</span>
            </a>
          );
        })}
      </div>
    </section>
  );
}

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
  const [endpointUrl, setEndpointUrl] = useState("");
  const [endpointSecret, setEndpointSecret] = useState("");
  const [aliasName, setAliasName] = useState("byte-default");
  const [aliasModel, setAliasModel] = useState("byte-default");
  const [endpointId, setEndpointId] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<string | null>(null);
  const [confirmDialog, confirm] = useConfirm();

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

  useLoadEffect(async (alive) => {
    try {
      const [connectionsResult, modelsResult, endpointsResult, aliasesResult] = await Promise.allSettled([
        ByteAPI.modelConnections.list(),
        ByteAPI.models.list(),
        ByteAPI.endpoints.list(),
        ByteAPI.aliases.list(),
      ]);
      if (!alive()) return;
      const endpointItems = valueOf(endpointsResult, []);
      setConnections(valueOf(connectionsResult, []));
      setModels(valueOf(modelsResult, []));
      setEndpoints(endpointItems);
      setAliases(valueOf(aliasesResult, []));
      const firstEndpoint = endpointItems[0];
      if (firstEndpoint) setEndpointId((current) => current || String(firstEndpoint.id ?? ""));
      setError(null);
    } catch (err) {
      if (alive()) setError(asText(err));
    } finally {
      if (alive()) setLoading(false);
    }
  });

  const createConnection = async (event: FormEvent) => {
    event.preventDefault();
    if (gatewayMode === "byte_auto" && autoModeNeedsProvider(apiKey, baseUrl)) {
      setError("Choose the provider for this key or enter its base URL.");
      return;
    }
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
    if (!(await confirm({ title: `Delete the saved key for "${label}"?`, body: "This also removes every model imported from this provider.", danger: true, confirmLabel: "Remove connection" }))) return;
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

  const steps: SetupStep[] = [
    { label: "Connect a provider", detail: `${connections.length} connection${connections.length === 1 ? "" : "s"} saved`, complete: connections.length > 0, href: "#model-intake" },
    { label: "Fetch inventory", detail: `${models.length} native model${models.length === 1 ? "" : "s"} discovered`, complete: models.length > 0, href: "#connection-inventory" },
    { label: "Enable a route", detail: `${enabledFetchedModels} enabled model${enabledFetchedModels === 1 ? "" : "s"}`, complete: enabledFetchedModels > 0, href: "/models" },
    { label: "Client surface", detail: `${aliases.length} alias${aliases.length === 1 ? "" : "es"} mapped`, complete: aliases.length > 0, href: "#client-surface" },
  ];

  return (
    <div>
      {confirmDialog}
      {pageTitle("Gateway setup", "Provider access, model inventory, and exact client bindings.")}
      <CommandBar label="Setup path">
        <a href="#model-intake" className="text-xs font-medium text-foreground hover:text-accent">Model intake</a>
        <a href="#connection-inventory" className="text-xs font-medium text-foreground hover:text-accent">Inventory</a>
        <a href="#client-surface" className="text-xs font-medium text-foreground hover:text-accent">Client surface</a>
      </CommandBar>

      <SetupStepper steps={steps} />

      <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
        <StatTile icon={PlugsConnected} label="Connections" value={compactNumber(connections.length)} sub="Saved provider sources" loading={loading} />
        <StatTile icon={Cpu} label="Models" value={compactNumber(models.length)} sub="Discovered native inventory" loading={loading} />
        <StatTile icon={CheckCircle} label="Enabled" value={compactNumber(enabledFetchedModels)} sub="Available for client keys" loading={loading} />
        <StatTile icon={GitBranch} label="Aliases" value={compactNumber(aliases.length)} sub="Mapped client model names" loading={loading} />
      </div>

      <SectionGrid className="mt-4">
        <Panel id="model-intake" className="xl:col-span-12" title="Connect a provider" eyebrow="model intake">
          <form onSubmit={createConnection} className="grid gap-4">
            <div className="grid min-w-0 gap-4">
              <div className="grid min-w-0 gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(18rem,0.78fr)]">
                <Field label="Connection label" value={label} onChange={(event) => setLabel(event.target.value)} helper="Name for this saved native API connection." />
                <GatewayModeField value={gatewayMode} onChange={(event) => setGatewayMode(event.target.value)}>
                  {GATEWAY_MODES.map(([mode, modeLabel]) => (
                    <option key={mode} value={mode}>
                      {modeLabel}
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
            <Button type="submit" className="justify-self-start" busy={busy === "connection"} disabled={!apiKey || !label}>
              Save and fetch models
              <PlugsConnected size={BUTTON_ICON} />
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

        <Panel className="xl:col-span-12" title="Advanced" eyebrow="self-hosted gateway">
          <details className="group overflow-hidden rounded-lg border border-line bg-background/45">
            <summary className="flex cursor-pointer items-center justify-between gap-3 px-4 py-3">
              <span className="grid gap-0.5">
                <span className="text-sm font-medium text-foreground">Compatible endpoint and alias mapping</span>
                <span className="text-xs leading-5 text-muted">Only needed for a self-hosted Byte endpoint. Most workspaces connect a provider above and stop there.</span>
              </span>
              <span className="flex items-center gap-2 text-xs font-medium text-muted">
                <span className="hidden sm:inline">{endpoints.length} endpoint{endpoints.length === 1 ? "" : "s"}</span>
                <CaretRight className="shrink-0 transition-transform duration-150 group-open:rotate-90" size={16} />
              </span>
            </summary>
            <div className="grid gap-4 border-t border-line/70 p-4 lg:grid-cols-2">
              <div className="grid gap-3">
                <p className="eyebrow">Compatible endpoint</p>
                <form onSubmit={createEndpoint} className="grid gap-4">
                  <Field label="Endpoint URL" value={endpointUrl} onChange={(event) => setEndpointUrl(event.target.value)} inputMode="url" placeholder="http://127.0.0.1:8011/model-gateway" />
                  <Field label="Endpoint secret" type="password" value={endpointSecret} onChange={(event) => setEndpointSecret(event.target.value)} />
                  <Button type="submit" variant="outline" busy={busy === "endpoint"} disabled={!endpointUrl || !endpointSecret}>
                    Save endpoint
                  </Button>
                </form>
              </div>
              <div className="grid gap-3">
                <p className="eyebrow">Alias mapping</p>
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
              </div>
            </div>
          </details>
        </Panel>
      </SectionGrid>
      <div className="mt-5 grid gap-3">
        <InlineError message={error} />
        <SuccessNote message={success} />
      </div>
    </div>
  );
}
