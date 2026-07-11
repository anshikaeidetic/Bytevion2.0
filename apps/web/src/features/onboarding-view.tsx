"use client";

import { useEffect, useMemo, useState } from "react";

import { Download, FileText, MagnifyingGlass } from "@/components/ui/icon";
import { BUTTON_ICON, Button, CopyButton, Field, InlineError, Panel, SelectField, StatusPill } from "@/components/ui/primitives";
import { ByteAPI } from "@/lib/api";
import { asText } from "@/lib/format";
import type { IntegrationDefinition, ProviderModel } from "@/lib/types";

function downloadText(fileName: string, contentType: string, content: string) {
  const url = URL.createObjectURL(new Blob([content], { type: contentType }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = fileName;
  anchor.click();
  URL.revokeObjectURL(url);
}

export function OnboardingView() {
  const [integrations, setIntegrations] = useState<IntegrationDefinition[]>([]);
  const [models, setModels] = useState<ProviderModel[]>([]);
  const [selectedKey, setSelectedKey] = useState("");
  const [selectedModel, setSelectedModel] = useState("");
  const [apiKey, setApiKey] = useState("");
  const [query, setQuery] = useState("");
  const [configuration, setConfiguration] = useState("");
  const [fileName, setFileName] = useState("byte.env");
  const [contentType, setContentType] = useState("text/plain");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    const load = async () => {
      try {
        const [catalog, modelRows] = await Promise.all([ByteAPI.integrations.list(), ByteAPI.models.list(true)]);
        if (cancelled) return;
        const enabled = modelRows.filter((model) => model.enabled && model.byte_alias);
        setIntegrations(catalog);
        setModels(enabled);
        setSelectedKey(catalog[0]?.key ?? "");
        setSelectedModel(enabled[0]?.byte_alias ?? "");
      } catch (reason) {
        if (!cancelled) setError(asText(reason));
      } finally {
        if (!cancelled) setLoading(false);
      }
    };
    void load();
    return () => {
      cancelled = true;
    };
  }, []);

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase();
    if (!needle) return integrations;
    return integrations.filter((item) =>
      `${item.title} ${item.key} ${item.protocol}`.toLowerCase().includes(needle),
    );
  }, [integrations, query]);

  const selected = integrations.find((item) => item.key === selectedKey) ?? null;

  useEffect(() => {
    if (!selectedKey) return;
    let cancelled = false;
    const loadConfiguration = async () => {
      try {
        const result = await ByteAPI.integrations.configuration(selectedKey, selectedModel || "BYTE_MODEL");
        if (cancelled) return;
        setConfiguration(result.content);
        setFileName(result.file_name);
        setContentType(result.content_type);
        setError(null);
      } catch (reason) {
        if (!cancelled) setError(asText(reason));
      }
    };
    void loadConfiguration();
    return () => {
      cancelled = true;
    };
  }, [selectedKey, selectedModel]);

  const rendered = configuration.replaceAll("BYTE_API_KEY", apiKey.trim() || "BYTE_API_KEY");
  const instructionModel = selectedModel || "BYTE_MODEL";

  return (
    <div>
      <div className="mb-5 flex flex-wrap items-end justify-between gap-3 border-b border-line pb-5">
        <div>
          <h1 className="text-xl font-semibold text-foreground sm:text-2xl">Integrations</h1>
          <p className="mt-1 text-sm text-muted">{loading ? "Loading catalog" : `${integrations.length} supported harnesses`}</p>
        </div>
        <StatusPill status={integrations.length === 53 ? "ready" : loading ? "pending" : "error"} />
      </div>

      <div className="grid gap-4 xl:grid-cols-[minmax(20rem,0.75fr)_minmax(0,1.25fr)]">
        <Panel title="Harness catalog" eyebrow="53 native configurations">
          <div className="relative mb-3">
            <MagnifyingGlass className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-subtle" size={16} />
            <input
              aria-label="Search integrations"
              className="focus-ring h-10 w-full rounded-md border border-line bg-background pl-9 pr-3 text-sm text-foreground"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Search harnesses"
            />
          </div>
          <div className="max-h-[38rem] overflow-y-auto border-y border-line scrollbar-thin">
            {filtered.map((item) => {
              const active = item.key === selectedKey;
              return (
                <button
                  key={item.key}
                  type="button"
                  onClick={() => setSelectedKey(item.key)}
                  className={`focus-ring flex w-full items-center gap-3 border-b border-line px-3 py-3 text-left last:border-b-0 ${
                    active ? "bg-panel-strong text-foreground" : "text-muted hover:bg-background/60 hover:text-foreground"
                  }`}
                >
                  <FileText className={active ? "text-accent" : "text-subtle"} size={17} />
                  <span className="min-w-0 flex-1 truncate text-sm font-medium">{item.title}</span>
                  <span className="text-[0.65rem] font-semibold uppercase text-subtle">{item.protocol}</span>
                </button>
              );
            })}
            {!filtered.length ? <p className="px-3 py-8 text-center text-sm text-muted">No matching harnesses.</p> : null}
          </div>
        </Panel>

        <Panel title={selected?.title ?? "Configuration"} eyebrow={selected?.file_name ?? "select a harness"}>
          <div className="grid gap-4 sm:grid-cols-2">
            <SelectField label="Model" value={selectedModel} onChange={(event) => setSelectedModel(event.target.value)}>
              {models.length ? (
                models.map((model) => (
                  <option key={model.id} value={model.byte_alias ?? ""}>
                    {model.display_label} ({model.byte_alias})
                  </option>
                ))
              ) : (
                <option value="">No enabled model</option>
              )}
            </SelectField>
            <Field
              label="Byte API key"
              type="password"
              value={apiKey}
              onChange={(event) => setApiKey(event.target.value)}
              placeholder="Paste a scoped key"
              autoComplete="off"
            />
          </div>

          {selected ? (
            <ol className="mt-5 grid gap-2 border-l-2 border-line pl-4 text-sm leading-6 text-muted">
              {selected.instructions.map((instruction) => (
                <li key={instruction}>{instruction.replaceAll("{model}", instructionModel)}</li>
              ))}
            </ol>
          ) : null}

          <div className="mt-5 flex flex-wrap items-center justify-between gap-2">
            <span className="font-mono text-xs text-muted">{fileName}</span>
            <div className="flex gap-2">
              <CopyButton text={rendered} label="Copy configuration" />
              <Button
                size="minor"
                variant="quiet"
                disabled={!configuration}
                onClick={() => downloadText(fileName, contentType, rendered)}
              >
                <Download size={BUTTON_ICON} />
                Download
              </Button>
            </div>
          </div>
          <pre className="mt-3 max-h-[28rem] overflow-auto rounded-md border border-line bg-background p-4 font-mono text-xs leading-6 text-foreground scrollbar-thin">
            {rendered || "Select a harness to generate its configuration."}
          </pre>
          <InlineError message={error} />
        </Panel>
      </div>
    </div>
  );
}
