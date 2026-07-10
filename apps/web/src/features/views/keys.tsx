"use client";

import { FormEvent, useEffect, useMemo, useState } from "react";
import { Copy, Key, ShieldCheck, Trash, WarningCircle } from "@/components/ui/icon";
import { ByteAPI, GATEWAY_BASE } from "@/lib/api";
import type { ApiKeyRecord, ProviderModel } from "@/lib/types";
import { BUTTON_ICON, Button, CopyButton, DataTable, Field, InlineError, Panel, SelectField, StatusPill, SuccessNote } from "@/components/ui/primitives";
import { useConfirm } from "@/components/ui/confirm";
import { EMPTY, asText, compactNumber, dateTime } from "@/lib/format";
import { StatTile } from "./dashboard-parts";
import { SectionGrid, pageTitle } from "./shared";

const PRESETS = [
  ["maximum", "Maximum"],
  ["max_savings", "Max savings"],
  ["lowest_latency", "Lowest latency"],
  ["balanced", "Balanced"],
  ["reliability_first", "Reliability first"],
] as const;

const CLIENTS = [
  ["opencode", "OpenCode"],
  ["cline", "Cline"],
  ["openai-compatible", "OpenAI-compatible"],
] as const;

type RevealedKey = {
  id: string;
  key: string;
  integration: string;
  model: string;
};

export function KeysView() {
  const [keys, setKeys] = useState<ApiKeyRecord[]>([]);
  const [models, setModels] = useState<ProviderModel[]>([]);
  const [name, setName] = useState("coding harness");
  const [preset, setPreset] = useState("maximum");
  const [integration, setIntegration] = useState("opencode");
  const [selectedModel, setSelectedModel] = useState("");
  const [revealed, setRevealed] = useState<RevealedKey | null>(null);
  const [probeStatus, setProbeStatus] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [confirmDialog, confirm] = useConfirm();

  const load = async () => {
    const [keyItems, modelItems] = await Promise.all([ByteAPI.keys.list(), ByteAPI.models.list(true)]);
    const routable = modelItems.filter((model) => model.enabled && model.byte_alias);
    setKeys(keyItems);
    setModels(routable);
    setSelectedModel((current) => routable.some((model) => model.byte_alias === current) ? current : routable[0]?.byte_alias ?? "");
  };

  useEffect(() => {
    let cancelled = false;
    const run = async () => {
      try {
        const [keyItems, modelItems] = await Promise.all([ByteAPI.keys.list(), ByteAPI.models.list(true)]);
        if (!cancelled) {
          const routable = modelItems.filter((model) => model.enabled && model.byte_alias);
          setKeys(keyItems);
          setModels(routable);
          setSelectedModel((current) => routable.some((model) => model.byte_alias === current) ? current : routable[0]?.byte_alias ?? "");
        }
      } catch (err) {
        if (!cancelled) setError(asText(err));
      } finally {
        if (!cancelled) setLoading(false);
      }
    };
    void run();
    return () => {
      cancelled = true;
    };
  }, []);

  const create = async (event: FormEvent) => {
    event.preventDefault();
    setBusy(true);
    setError(null);
    setProbeStatus(null);
    try {
      const createdProfile = { integration, model: selectedModel };
      const response = await ByteAPI.keys.create({ name, preset, scope: { tool: createdProfile.integration, model: createdProfile.model } });
      setRevealed({ id: response.record.id, key: response.key, ...createdProfile });
      await load();
      const discovered = await ByteAPI.gateway.models(response.key);
      const ready = discovered.some((model) => String(model.id ?? "") === createdProfile.model);
      setProbeStatus(ready ? "ready" : "model unavailable");
      if (!ready) setError("The key was created, but the selected model is not exposed by the client gateway.");
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(false);
    }
  };

  const remove = async (id: string) => {
    if (!(await confirm({ title: "Remove this key?", body: "Any application using it will immediately stop working.", danger: true, confirmLabel: "Revoke key" }))) return;
    setError(null);
    try {
      await ByteAPI.keys.remove(id);
      setKeys((items) => items.filter((item) => item.id !== id));
      if (revealed?.id === id) {
        setRevealed(null);
        setProbeStatus(null);
      }
    } catch (err) {
      setError(asText(err));
    }
  };

  const activeKeys = keys.filter((key) => key.active).length;
  const lastUsed = useMemo(() => {
    const stamps = keys.map((key) => key.last_used_at).filter((value): value is string => Boolean(value));
    if (!stamps.length) return null;
    return stamps.reduce((latest, value) => (value > latest ? value : latest));
  }, [keys]);

  const sampleToken = revealed?.key ?? "<your-byte-key>";
  const snippetIntegration = revealed?.integration ?? integration;
  const modelId = revealed?.model || selectedModel || "<enabled-model-id>";
  const curlSnippet = `curl ${GATEWAY_BASE}/chat/completions \\
  -H "Authorization: Bearer ${sampleToken}" \\
  -H "X-Byte-Client: ${snippetIntegration}" \\
  -H "Content-Type: application/json" \\
  -d '{"model":"${modelId}","messages":[{"role":"user","content":"Hello"}]}'`;
  const openCodeSnippet = JSON.stringify({
    $schema: "https://opencode.ai/config.json",
    provider: {
      byte: {
        npm: "@ai-sdk/openai-compatible",
        name: "Byte",
        options: { baseURL: GATEWAY_BASE, apiKey: sampleToken, headers: { "X-Byte-Client": "opencode" } },
        models: { [modelId]: { name: modelId } },
      },
    },
    model: `byte/${modelId}`,
  }, null, 2);
  const clineSnippet = `Provider: OpenAI Compatible\nBase URL: ${GATEWAY_BASE}\nAPI key: ${sampleToken}\nModel ID: ${modelId}`;
  const clientSnippet = snippetIntegration === "opencode" ? openCodeSnippet : snippetIntegration === "cline" ? clineSnippet : curlSnippet;
  const clientLabel = CLIENTS.find(([id]) => id === snippetIntegration)?.[1] ?? "OpenAI-compatible";

  return (
    <div>
      {confirmDialog}
      {pageTitle("Byte keys", "Client-facing access, source secrets hidden.")}

      <div className="grid grid-cols-3 gap-3">
        <StatTile icon={Key} label="Issued keys" value={compactNumber(keys.length)} sub="Total client keys" loading={loading} />
        <StatTile icon={ShieldCheck} label="Active" value={compactNumber(activeKeys)} sub={activeKeys ? "Accepting client traffic" : "None accepting traffic"} loading={loading} />
        <StatTile icon={Copy} label="Last used" value={lastUsed ? dateTime(lastUsed) : EMPTY} sub="Most recent client call" loading={loading} />
      </div>

      <SectionGrid className="mt-4">
        <Panel className="xl:col-span-5" title="Create key" eyebrow="one-time reveal">
          <form onSubmit={create} className="grid gap-4">
            <Field label="Key name" value={name} onChange={(event) => setName(event.target.value)} helper="A label to recognize this key in the issued list." />
            <div className="grid gap-4 sm:grid-cols-2">
              <SelectField label="Harness" value={integration} onChange={(event) => setIntegration(event.target.value)}>
                {CLIENTS.map(([value, label]) => <option key={value} value={value}>{label}</option>)}
              </SelectField>
              <SelectField label="Optimization preset" value={preset} onChange={(event) => setPreset(event.target.value)}>
                {PRESETS.map(([value, label]) => <option key={value} value={value}>{label}</option>)}
              </SelectField>
            </div>
            <SelectField label="Model route" value={selectedModel} onChange={(event) => setSelectedModel(event.target.value)}>
              {models.length ? models.map((model) => <option key={model.id} value={model.byte_alias ?? ""}>{model.display_label} ({model.byte_alias})</option>) : <option value="">No enabled model</option>}
            </SelectField>
            <Button type="submit" className="justify-self-start" busy={busy} disabled={!name || !selectedModel}>
              Create key
              <Key size={BUTTON_ICON} />
            </Button>
          </form>
          {!loading && !models.length ? <InlineError message="Enable a chat model before creating a harness key." /> : null}
          {revealed ? (
            <div className="mt-5 rounded-lg border border-line bg-panel-strong p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="text-sm font-semibold text-foreground">Copy this key now</p>
                <div className="flex items-center gap-2">
                  {probeStatus ? <StatusPill status={probeStatus} /> : null}
                  <span className="inline-flex items-center gap-1.5 rounded-full border border-caution/40 bg-caution/10 px-2 py-0.5 text-[0.65rem] font-semibold uppercase tracking-wide text-caution">
                    <WarningCircle size={11} weight="bold" />
                    Shown once
                  </span>
                </div>
              </div>
              <p className="mt-1.5 text-xs leading-5 text-muted">Byte stores only a hash. If you lose it, delete the key and create a new one.</p>
              <code className="mt-3 block break-all rounded-md border border-line bg-background/70 p-3 font-mono text-sm text-foreground">{revealed.key}</code>
              <CopyButton className="mt-3" text={revealed.key} label="Copy key" />
            </div>
          ) : null}
          <InlineError message={error} />
        </Panel>

        <Panel className="xl:col-span-7" title="Issued keys" eyebrow="client access">
          <DataTable
            rows={keys}
            empty="Create a key before wiring client applications."
            columns={[
              { key: "name", header: "Name", render: (row) => <span className="text-foreground">{row.name}</span> },
              { key: "prefix", header: "Prefix", render: (row) => <span className="font-mono text-xs">{row.key_prefix ?? row.id.slice(0, 8)}</span> },
              { key: "active", header: "Status", render: (row) => <StatusPill status={row.active} /> },
              { key: "preset", header: "Preset", render: (row) => <span className="text-xs text-foreground">{row.preset ?? "workspace default"}</span> },
              { key: "last", header: "Last used", render: (row) => dateTime(row.last_used_at) },
              {
                key: "actions",
                header: "",
                render: (row) => (
                  <Button size="minor" variant="danger" onClick={() => void remove(row.id)} aria-label={`Remove ${row.name}`}>
                    <Trash size={BUTTON_ICON} />
                    Remove
                  </Button>
                ),
              },
            ]}
          />
        </Panel>

        <Panel className="xl:col-span-12" title="Use your key" eyebrow="client surface">
          <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.1fr)] lg:items-start">
            <div className="grid gap-3">
              <div className="grid gap-1">
                <p className="text-xs font-medium text-muted">Base URL</p>
                <code className="block break-all rounded-md border border-line bg-background/70 px-3 py-2 font-mono text-sm text-foreground">{GATEWAY_BASE}</code>
              </div>
              <div className="grid gap-1">
                <p className="text-xs font-medium text-muted">Authorization header</p>
                <code className="block break-all rounded-md border border-line bg-background/70 px-3 py-2 font-mono text-sm text-foreground">Authorization: Bearer &lt;your-key&gt;</code>
              </div>
              <div className="grid gap-1">
                <p className="text-xs font-medium text-muted">Model ID</p>
                <code className="block break-all rounded-md border border-line bg-background/70 px-3 py-2 font-mono text-sm text-foreground">{modelId}</code>
              </div>
              <SuccessNote message={probeStatus === "ready" ? "Key authentication and model discovery verified." : null} />
            </div>
            <div className="grid min-w-0 gap-2">
              <div className="flex items-center justify-between gap-2">
                <p className="eyebrow">{clientLabel}</p>
                <CopyButton text={clientSnippet} label="Copy configuration" />
              </div>
              <pre className="overflow-x-auto scrollbar-thin rounded-lg border border-line bg-background/70 p-3 font-mono text-xs leading-6 text-foreground">{clientSnippet}</pre>
            </div>
          </div>
        </Panel>
      </SectionGrid>
    </div>
  );
}
