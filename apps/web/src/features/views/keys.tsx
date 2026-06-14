"use client";

import { FormEvent, useEffect, useState } from "react";
import { ICON, Key, Trash, WarningCircle } from "@/components/ui/icon";
import { API_PREFIX, ByteAPI } from "@/lib/api";
import type { ApiKeyRecord } from "@/lib/types";
import { BUTTON_ICON, Button, CopyButton, DataTable, Field, InlineError, Panel, StatusPill, useConfirm } from "@/components/ui/primitives";
import { EMPTY, asText, compactNumber, dateTime } from "@/lib/format";
import { SectionGrid, pageTitle } from "./shared";

// One demoted figure in the access header — the issued-keys table is the focal element, so the
// counts/recency read as context beside it (em dash when absent, never $0.00-style zeros).
function AccessStat({ label, value, sub, empty = false }: { label: string; value: string; sub: string; empty?: boolean }) {
  return (
    <div className="min-w-0">
      <p className="truncate text-[0.7rem] font-medium text-muted">{label}</p>
      <p className={empty ? "mt-0.5 truncate font-mono text-sm font-semibold tabular text-subtle" : "mt-0.5 truncate font-mono text-sm font-semibold tabular text-foreground"}>{value}</p>
      <p className="truncate text-[0.7rem] text-subtle">{sub}</p>
    </div>
  );
}

export function KeysView() {
  const { confirm, dialog } = useConfirm();
  const [keys, setKeys] = useState<ApiKeyRecord[]>([]);
  const [name, setName] = useState("production client");
  const [revealed, setRevealed] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [removing, setRemoving] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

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
    if (!(await confirm({ title: "Remove this key?", body: "Any application using this key will immediately stop working. This cannot be undone.", confirmLabel: "Remove key", tone: "danger" }))) return;
    setRemoving(id);
    setError(null);
    try {
      await ByteAPI.keys.remove(id);
      setKeys((items) => items.filter((item) => item.id !== id));
    } catch (err) {
      setError(asText(err));
    } finally {
      setRemoving(null);
    }
  };

  const activeKeys = keys.filter((key) => key.active).length;
  // Derived directly (no manual memo): the React compiler memoizes this, and a hand-rolled
  // useMemo over a type-guarded filter+reduce can't be preserved by the compiler.
  const stamps = keys.map((key) => key.last_used_at).filter((value): value is string => Boolean(value));
  const lastUsed = stamps.length ? stamps.reduce((latest, value) => (value > latest ? value : latest)) : null;

  // The persistent example NEVER carries a live secret: the real key is shown once, only inside
  // the dismissible reveal card below. The reusable snippet always uses a placeholder so it can
  // be copied freely and never contradicts the "Byte stores only a hash" guarantee.
  const curlSnippet = `curl ${API_PREFIX}/chat/completions \\
  -H "Authorization: Bearer <your-key>" \\
  -H "Content-Type: application/json" \\
  -d '{"model":"byte-default","messages":[{"role":"user","content":"Hello"}]}'`;

  return (
    <div>
      {dialog}
      {pageTitle("Byte keys", "Client-facing access, source secrets hidden.")}

      {/* Asymmetric: the issued-key inventory leads (focal, wide, tier=lead) with counts inline in
          its header; the create-key action demotes to the narrow secondary column. */}
      <SectionGrid className="mt-4">
        <Panel
          tier="lead"
          className="lg:col-span-12 xl:col-span-7"
          title="Issued keys"
          eyebrow="client access"
          action={
            <div className="flex items-end gap-5">
              <div className="min-w-0">
                <p className="truncate text-[0.7rem] font-medium text-muted">Active</p>
                <p className="font-mono text-2xl font-semibold tabular leading-none tracking-tight text-foreground">
                  {compactNumber(activeKeys)}<span className="text-base text-subtle">/{compactNumber(keys.length)}</span>
                </p>
              </div>
              <AccessStat label="Last used" value={lastUsed ? dateTime(lastUsed) : EMPTY} sub="recent call" empty={!lastUsed} />
            </div>
          }
        >
          <DataTable
            rows={keys}
            empty="Create a key before wiring client applications."
            columns={[
              { key: "name", header: "Name", render: (row) => <span className="text-foreground">{row.name}</span> },
              { key: "prefix", header: "Prefix", render: (row) => <span className="font-mono text-xs">{row.key_prefix ?? row.id.slice(0, 8)}</span> },
              { key: "active", header: "Status", render: (row) => <StatusPill status={row.active} /> },
              { key: "last", header: "Last used", render: (row) => <span className={row.last_used_at ? "text-muted" : "text-subtle"}>{row.last_used_at ? dateTime(row.last_used_at) : EMPTY}</span> },
              {
                key: "actions",
                header: "",
                align: "right",
                render: (row) => (
                  <Button size="minor" variant="danger" busy={removing === row.id} onClick={() => void remove(row.id)} aria-label={`Remove ${row.name}`}>
                    <Trash size={BUTTON_ICON} />
                    Remove
                  </Button>
                ),
              },
            ]}
          />
        </Panel>

        <Panel className="lg:col-span-12 xl:col-span-5" title="Create key" eyebrow="one-time reveal">
          <form onSubmit={create} className="grid gap-4">
            <Field label="Key name" value={name} onChange={(event) => setName(event.target.value)} helper="A label to recognize this key in the issued list." />
            <Button type="submit" busy={busy} disabled={!name}>
              Create key
              <Key size={BUTTON_ICON} />
            </Button>
          </form>
          {revealed ? (
            <div className="mt-4 rounded-[var(--radius-surface)] border border-line bg-panel-strong p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="text-sm font-semibold text-foreground">Copy this key now</p>
                <span className="inline-flex items-center gap-1.5 rounded-full border border-caution/40 bg-caution/10 px-2 py-0.5 text-[0.65rem] font-semibold uppercase tracking-wide text-caution">
                  <WarningCircle size={ICON.xs} weight="bold" />
                  Shown once
                </span>
              </div>
              <p className="mt-1.5 text-xs leading-5 text-muted">Byte stores only a hash. If you lose it, delete the key and create a new one.</p>
              <code className="mt-3 block break-all rounded-[var(--radius-control)] border border-line bg-background/70 p-3 font-mono text-sm text-foreground">{revealed}</code>
              <CopyButton className="mt-3" text={revealed} label="Copy key" />
            </div>
          ) : null}
          <InlineError message={error} />
        </Panel>

        <Panel className="lg:col-span-12 xl:col-span-12" title="Use your key" eyebrow="client surface">
          <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.1fr)] lg:items-start">
            <div className="grid gap-3">
              <div className="grid gap-1">
                <p className="text-xs font-medium text-muted">Base URL</p>
                <code className="block break-all rounded-[var(--radius-control)] border border-line bg-background/70 px-3 py-2 font-mono text-sm text-foreground">{API_PREFIX}</code>
              </div>
              <div className="grid gap-1">
                <p className="text-xs font-medium text-muted">Authorization header</p>
                <code className="block break-all rounded-[var(--radius-control)] border border-line bg-background/70 px-3 py-2 font-mono text-sm text-foreground">Authorization: Bearer &lt;your-key&gt;</code>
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
              <pre className="overflow-x-auto scrollbar-thin rounded-[var(--radius-control)] border border-line bg-background/70 p-3 font-mono text-xs leading-6 text-foreground">{curlSnippet}</pre>
            </div>
          </div>
        </Panel>
      </SectionGrid>
    </div>
  );
}
