"use client";

import { FormEvent, useState } from "react";
import { CaretRight, CheckCircle, ICON, PlugsConnected } from "@/components/ui/icon";
import { ByteAPI } from "@/lib/api";
import type { JsonRecord, ModelConnection, ProviderModel } from "@/lib/types";
import { BUTTON_ICON, Button, CommandBar, Field, InlineError, Panel, SelectField, StatusPill, SuccessNote, TraceTable, useConfirm } from "@/components/ui/primitives";
import { asText, compactNumber } from "@/lib/format";
import { readString } from "../runtime-records";
import { GatewayModeField, PagedTable, SectionGrid, nativeModelName, pageTitle, useLoadEffect, valueOf } from "./shared";

type SetupStep = { label: string; detail: string; count: string; complete: boolean; href: string };

// Asymmetric readiness: the current task (first incomplete step) is the single lead card — it
// carries the accent, the big count, and the action affordance. The other three steps demote to
// a thin progress rail (check / number + label + count), so one focal next-action stands out
// instead of four equal-weight cards. Step 1 is always "connect a provider" (the advanced
// endpoint/alias cards live below), so the lead is the clear primary action on first load.
function SetupStepper({ steps }: { steps: SetupStep[] }) {
  const currentIndex = Math.max(0, steps.findIndex((step) => !step.complete));
  const lead = steps[currentIndex];
  return (
    <section className="grid gap-3 overflow-hidden rounded-[var(--radius-surface)] border border-line bg-panel p-4 shadow-[var(--shadow-1)] lg:grid-cols-[minmax(0,1fr)_minmax(0,1.1fr)] lg:items-stretch">
      <a
        href={lead.href}
        className="focus-ring group grid content-between gap-3 rounded-[var(--radius-control)] border border-accent bg-accent-soft p-4 transition-colors duration-150"
      >
        <div className="flex items-center gap-2">
          <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full border border-accent bg-panel text-xs font-semibold tabular text-accent">
            {lead.complete ? <CheckCircle size={ICON.sm} weight="fill" /> : currentIndex + 1}
          </span>
          <span className="eyebrow text-accent">{lead.complete ? "All set" : "Next step"}</span>
        </div>
        <div>
          <p className="text-sm font-semibold text-accent">{lead.label}</p>
          <p className="mt-1 flex items-baseline gap-2">
            <span className="font-mono text-2xl font-semibold tabular leading-none tracking-tight text-foreground">{lead.count}</span>
            <span className="truncate text-xs text-muted">{lead.detail}</span>
          </p>
        </div>
        <span className="inline-flex items-center gap-1 text-xs font-medium text-accent">
          Go <CaretRight size={ICON.sm} weight="bold" className="transition-transform duration-150 group-hover:translate-x-0.5" />
        </span>
      </a>
      <div className="grid gap-px overflow-hidden rounded-[var(--radius-control)] border border-line bg-line">
        {steps.map((step, index) => {
          if (index === currentIndex) return null;
          const done = step.complete;
          return (
            <a
              key={step.label}
              href={step.href}
              className="focus-ring group grid grid-cols-[auto_minmax(0,1fr)_auto] items-center gap-3 bg-background/52 px-3.5 py-2.5 transition-colors duration-150 hover:bg-panel-strong"
            >
              <span
                className={`flex h-5 w-5 shrink-0 items-center justify-center rounded-full border text-[0.7rem] font-semibold tabular ${
                  done ? "border-positive bg-positive/10 text-positive" : "border-line bg-background text-muted"
                }`}
              >
                {done ? <CheckCircle size={ICON.sm} weight="fill" /> : index + 1}
              </span>
              <span className="min-w-0">
                <span className="block truncate text-sm font-medium text-foreground">{step.label}</span>
                <span className="block truncate text-xs text-muted">{step.detail}</span>
              </span>
              <span className="font-mono text-sm font-semibold tabular text-foreground">{step.count}</span>
            </a>
          );
        })}
      </div>
    </section>
  );
}

export function SetupView() {
  const { confirm, dialog } = useConfirm();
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
    }
  });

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
    if (!(await confirm({ title: "Delete this connection?", body: `Deletes the saved key for "${label}" and removes every model imported from this provider. This cannot be undone.`, confirmLabel: "Delete connection", tone: "danger" }))) return;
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
    { label: "Connect a provider", count: compactNumber(connections.length), detail: `connection${connections.length === 1 ? "" : "s"} saved`, complete: connections.length > 0, href: "#model-intake" },
    { label: "Fetch inventory", count: compactNumber(models.length), detail: `native model${models.length === 1 ? "" : "s"} discovered`, complete: models.length > 0, href: "#connection-inventory" },
    { label: "Enable a route", count: compactNumber(enabledFetchedModels), detail: `enabled model${enabledFetchedModels === 1 ? "" : "s"}`, complete: enabledFetchedModels > 0, href: "/models" },
    { label: "Client surface", count: compactNumber(aliases.length), detail: `alias${aliases.length === 1 ? "" : "es"} mapped`, complete: aliases.length > 0, href: "#client-surface" },
  ];

  return (
    <div>
      {dialog}
      {pageTitle("Gateway setup", "Guided model access, inventory, and client route setup.")}
      <CommandBar label="Setup path">
        <a href="#model-intake" className="focus-ring rounded-[var(--radius-control)] px-1 text-xs font-medium text-foreground transition-colors duration-150 hover:text-accent">Model intake</a>
        <a href="#connection-inventory" className="focus-ring rounded-[var(--radius-control)] px-1 text-xs font-medium text-foreground transition-colors duration-150 hover:text-accent">Inventory</a>
        <a href="#client-surface" className="focus-ring rounded-[var(--radius-control)] px-1 text-xs font-medium text-foreground transition-colors duration-150 hover:text-accent">Client surface</a>
      </CommandBar>

      <SetupStepper steps={steps} />

      <SectionGrid className="mt-4">
        <Panel id="model-intake" tier="lead" className="lg:col-span-12 xl:col-span-12" title="Connect a provider" eyebrow="model intake">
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
              <PlugsConnected size={BUTTON_ICON} />
            </Button>
          </form>
        </Panel>

        <Panel id="connection-inventory" className="lg:col-span-12 xl:col-span-12" title="Connections" eyebrow="inventory">
          <TraceTable
            rows={connections}
            empty="Connect model access to fetch models and build Byte aliases."
            columns={[
              { key: "label", header: "Label", render: (row) => <span className="text-foreground">{row.label}</span> },
              { key: "mode", header: "Mode", render: (row) => <span className="font-mono text-xs">{row.gateway_mode}</span> },
              { key: "status", header: "Status", render: (row) => <StatusPill status={row.status} /> },
              { key: "models", header: "Models", align: "right", render: (row) => compactNumber(row.models_fetched ?? 0) },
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

        <Panel id="client-surface" className="lg:col-span-12 xl:col-span-12" title="Fetched models and aliases" eyebrow="client surface">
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
                // The alias response emits `enabled` and `endpoint_id` (never a model_ref), so bind
                // the columns to fields the route actually returns instead of a permanently-blank cell.
                { key: "enabled", header: "Enabled", render: (row) => <StatusPill status={Boolean(row.enabled)} /> },
                { key: "endpoint", header: "Endpoint", align: "right", render: (row) => <span className="font-mono text-xs">{String(row.endpoint_id ?? "")}</span> },
              ]}
            />
          </div>
        </Panel>

        <Panel className="lg:col-span-12 xl:col-span-12" title="Advanced" eyebrow="self-hosted gateway">
          <details className="group overflow-hidden rounded-[var(--radius-control)] border border-line bg-background/45">
            <summary className="flex cursor-pointer items-center justify-between gap-3 px-4 py-3">
              <span className="grid gap-0.5">
                <span className="text-sm font-medium text-foreground">Compatible endpoint and alias mapping</span>
                <span className="text-xs leading-5 text-muted">Only needed when routing through a self-hosted Byte gateway. Most workspaces connect a provider above and stop there.</span>
              </span>
              <span className="flex items-center gap-2 text-xs font-medium text-muted">
                <span className="hidden sm:inline">{endpoints.length} endpoint{endpoints.length === 1 ? "" : "s"}</span>
                <CaretRight className="shrink-0 transition-transform duration-150 group-open:rotate-90" size={ICON.md} />
              </span>
            </summary>
            <div className="grid gap-4 border-t border-line/70 p-4 lg:grid-cols-2">
              <div className="grid gap-3">
                <p className="eyebrow">Compatible endpoint</p>
                <form onSubmit={createEndpoint} className="grid gap-4">
                  <Field label="Endpoint URL" value={endpointUrl} onChange={(event) => setEndpointUrl(event.target.value)} />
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
      <div className="mt-4 grid gap-3">
        <InlineError message={error} />
        <SuccessNote message={success} />
      </div>
    </div>
  );
}
