"use client";

import { FormEvent, useEffect, useState } from "react";
import { Copy, Key, Trash } from "@phosphor-icons/react";
import { ByteAPI } from "@/lib/api";
import type { ApiKeyRecord } from "@/lib/types";
import { Button, DataTable, Field, InlineError, Panel, StatusPill } from "@/components/ui/primitives";
import { asText, dateTime } from "@/lib/format";
import { SectionGrid, pageTitle } from "./shared";

export function KeysView() {
  const [keys, setKeys] = useState<ApiKeyRecord[]>([]);
  const [name, setName] = useState("production client");
  const [revealed, setRevealed] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [copied, setCopied] = useState(false);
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

  const copyKey = async () => {
    if (!revealed) return;
    await navigator.clipboard.writeText(revealed);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  const remove = async (id: string) => {
    if (!window.confirm("Remove this key? Any application using it will immediately stop working.")) return;
    setError(null);
    try {
      await ByteAPI.keys.remove(id);
      setKeys((items) => items.filter((item) => item.id !== id));
    } catch (err) {
      setError(asText(err));
    }
  };

  return (
    <div>
      {pageTitle("Byte keys.", "Client-facing access, source secrets hidden.")}
      <SectionGrid>
        <Panel className="xl:col-span-5" title="Create key" eyebrow="one-time reveal">
          <form onSubmit={create} className="grid gap-4">
            <Field label="Key name" value={name} onChange={(event) => setName(event.target.value)} />
            <Button type="submit" busy={busy} disabled={!name}>
              Create key
              <Key size={18} weight="bold" />
            </Button>
          </form>
          {revealed ? (
            <div className="mt-5 border border-accent/40 bg-accent-soft p-3">
              <p className="text-xs font-semibold text-accent">Copy now</p>
              <code className="mt-3 block break-all border border-line bg-background/70 p-3 font-mono text-sm text-foreground">{revealed}</code>
              <Button className="mt-3" variant="outline" onClick={() => void copyKey()}>
                <Copy size={18} />
                {copied ? "Copied" : "Copy key"}
              </Button>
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
                  <button
                    type="button"
                    onClick={() => void remove(row.id)}
                    aria-label={`Remove ${row.name}`}
                    className="focus-ring inline-flex items-center gap-1 rounded-md border border-line px-2 py-1 text-xs font-medium text-muted transition duration-200 hover:border-negative/50 hover:text-negative"
                  >
                    <Trash size={13} />
                    Remove
                  </button>
                ),
              },
            ]}
          />
        </Panel>
      </SectionGrid>
    </div>
  );
}
