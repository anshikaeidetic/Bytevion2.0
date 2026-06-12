"use client";

import { useEffect, useState } from "react";
import { ByteAPI } from "@/lib/api";
import type { ModelConnection, ProviderModel } from "@/lib/types";
import { Button, InlineError, Panel, SignalRow, StatusPill, Switch } from "@/components/ui/primitives";
import { asText, compactNumber } from "@/lib/format";
import { PagedTable, SectionGrid, nativeModelName, pageTitle, valueOf } from "./shared";

export function ModelsView() {
  const [models, setModels] = useState<ProviderModel[]>([]);
  const [connections, setConnections] = useState<ModelConnection[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);

  const load = async () => {
    const [modelResult, connectionResult] = await Promise.allSettled([ByteAPI.models.list(), ByteAPI.modelConnections.list()]);
    setModels(valueOf(modelResult, []));
    setConnections(valueOf(connectionResult, []));
  };

  useEffect(() => {
    let cancelled = false;
    const run = async () => {
      try {
        await load();
        if (!cancelled) setError(null);
      } catch (err) {
        if (!cancelled) setError(asText(err));
      }
    };
    void run();
    return () => {
      cancelled = true;
    };
  }, []);

  const patch = async (model: ProviderModel, body: Partial<ProviderModel>) => {
    setBusy(model.id);
    try {
      const updated = await ByteAPI.models.patch(model.id, body);
      setModels((items) => items.map((item) => (item.id === model.id ? updated : item)));
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };

  return (
    <div>
      {pageTitle("Model inventory", "Native models, pricing, compare eligibility.", <Button variant="outline" onClick={() => void ByteAPI.models.refreshPricing().then(load).catch((err) => setError(asText(err)))}>Refresh pricing</Button>)}
      <SectionGrid>
        <Panel className="xl:col-span-4" title="Connection coverage" eyebrow="sources">
          <SignalRow label="Connections" value={compactNumber(connections.length)} detail="Configured model sources." />
          <SignalRow label="Models" value={compactNumber(models.length)} detail="Fetched provider inventory." />
          <SignalRow label="Compare ready" value={compactNumber(models.filter((model) => model.compare_enabled).length)} detail="Eligible for direct-vs-Byte runs." />
        </Panel>
        <Panel className="xl:col-span-8" title="Models" eyebrow="routing candidates">
          <PagedTable
            rows={models}
            searchText={(row) => `${nativeModelName(row)} ${row.model_id} ${row.byte_alias ?? ""}`}
            placeholder="Search models by name, provider ID, or route"
            empty="Fetch models from setup before enabling the client route."
            columns={[
              { key: "label", header: "Model", render: (row) => <span className="font-medium text-foreground">{nativeModelName(row)}</span> },
              { key: "model", header: "Provider ID", render: (row) => <span className="font-mono text-xs">{row.model_id}</span> },
              { key: "alias", header: "Route ID", render: (row) => <span className="font-mono text-xs text-accent">{row.byte_alias ?? "not assigned"}</span> },
              {
                key: "enabled",
                header: "Enabled",
                render: (row) => <Switch checked={row.enabled} label="" onChange={(checked) => void patch(row, { enabled: checked })} />,
              },
              {
                key: "compare",
                header: "Compare",
                render: (row) => <Switch checked={row.compare_enabled} label="" onChange={(checked) => void patch(row, { compare_enabled: checked })} />,
              },
              { key: "price", header: "Pricing", render: (row) => <StatusPill status={row.pricing_status ?? "pricing pending"} /> },
              { key: "busy", header: "State", render: (row) => (busy === row.id ? <StatusPill status="saving" /> : <StatusPill status="ready" />) },
            ]}
          />
          <InlineError message={error} />
        </Panel>
      </SectionGrid>
    </div>
  );
}
