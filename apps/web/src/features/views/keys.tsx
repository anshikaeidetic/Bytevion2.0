"use client";

import { FormEvent, useEffect, useMemo, useState } from "react";
import { Copy, Key, ShieldCheck, Trash, WarningCircle } from "@/components/ui/icon";
import { API_PREFIX, ByteAPI } from "@/lib/api";
import type { ApiKeyRecord } from "@/lib/types";
import { BUTTON_ICON, Button, CopyButton, DataTable, Field, InlineError, Panel, StatusPill } from "@/components/ui/primitives";
import { useConfirm } from "@/components/ui/confirm";
import { EMPTY, asText, compactNumber, dateTime } from "@/lib/format";
import { StatTile } from "./dashboard-parts";
import { SectionGrid, pageTitle } from "./shared";

export function KeysView() {
  const [keys, setKeys] = useState<ApiKeyRecord[]>([]);
  const [name, setName] = useState("production client");
  const [revealed, setRevealed] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [confirmDialog, confirm] = useConfirm();

  const load = async () => {
    const items = await ByteAPI.keys.list();
    setKeys(items);
  };

  useEffect(() => {
    let cancelled = false;
    const run = async () => {
      try {
        const items = await ByteAPI.keys.list();
        if (!cancelled) setKeys(items);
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
    try {
      const response = await ByteAPI.keys.create(name);
      setRevealed(response.key);
      await load();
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

  // The token in a snippet is illustrative; the secret is shown only once at create time.
  const sampleToken = revealed ?? keys[0]?.key_prefix ?? "byte_xxx";
  const curlSnippet = `curl ${API_PREFIX}/chat/completions \\
  -H "Authorization: Bearer ${sampleToken}" \\
  -H "Content-Type: application/json" \\
  -d '{"model":"byte-default","messages":[{"role":"user","content":"Hello"}]}'`;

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
            <Button type="submit" className="justify-self-start" busy={busy} disabled={!name}>
              Create key
              <Key size={BUTTON_ICON} />
            </Button>
          </form>
          {revealed ? (
            <div className="mt-5 rounded-lg border border-line bg-panel-strong p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="text-sm font-semibold text-foreground">Copy this key now</p>
                <span className="inline-flex items-center gap-1.5 rounded-full border border-caution/40 bg-caution/10 px-2 py-0.5 text-[0.65rem] font-semibold uppercase tracking-wide text-caution">
                  <WarningCircle size={11} weight="bold" />
                  Shown once
                </span>
              </div>
              <p className="mt-1.5 text-xs leading-5 text-muted">Byte stores only a hash. If you lose it, delete the key and create a new one.</p>
              <code className="mt-3 block break-all rounded-md border border-line bg-background/70 p-3 font-mono text-sm text-foreground">{revealed}</code>
              <CopyButton className="mt-3" text={revealed} label="Copy key" />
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
                <code className="block break-all rounded-md border border-line bg-background/70 px-3 py-2 font-mono text-sm text-foreground">{API_PREFIX}</code>
              </div>
              <div className="grid gap-1">
                <p className="text-xs font-medium text-muted">Authorization header</p>
                <code className="block break-all rounded-md border border-line bg-background/70 px-3 py-2 font-mono text-sm text-foreground">Authorization: Bearer &lt;your-key&gt;</code>
              </div>
              <p className="text-xs leading-5 text-muted">
                Point any OpenAI-compatible client at this base URL with your Byte key. Use a model route ID from
                <span className="font-medium text-foreground"> Models</span>, or <span className="font-mono text-xs">byte-default</span>.
              </p>
            </div>
            <div className="grid min-w-0 gap-2">
              <div className="flex items-center justify-between gap-2">
                <p className="eyebrow">cURL</p>
                <CopyButton text={curlSnippet} label="Copy snippet" />
              </div>
              <pre className="overflow-x-auto scrollbar-thin rounded-lg border border-line bg-background/70 p-3 font-mono text-xs leading-6 text-foreground">{curlSnippet}</pre>
            </div>
          </div>
        </Panel>
      </SectionGrid>
    </div>
  );
}
