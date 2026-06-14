"use client";

import { useEffect, useMemo, useState } from "react";
import { Coins, Cpu, ICON, Lightning, PlugsConnected, ShieldCheck } from "@/components/ui/icon";
import { ByteAPI } from "@/lib/api";
import type { ModelConnection, ProviderModel } from "@/lib/types";
import { Button, InlineError, Metric, Panel, Switch } from "@/components/ui/primitives";
import { asText, compactNumber, usd } from "@/lib/format";
import { StatTile } from "./dashboard-parts";
import { PagedTable, SectionGrid, nativeModelName, pageTitle, valueOf } from "./shared";

// Pricing "Verified" is a data attribute, not health: render neutral (check + muted label),
// never green — green is reserved for true pass/fail.
function PricingCell({ status }: { status: string | null | undefined }) {
  const label = (status ?? "pricing pending").replace(/[_-]+/g, " ");
  const verified = label.toLowerCase() === "verified";
  if (verified) {
    return (
      <span className="inline-flex items-center gap-1.5 text-xs font-medium text-foreground">
        <ShieldCheck size={ICON.sm} weight="bold" className="shrink-0 text-subtle" />
        Verified
      </span>
    );
  }
  return <span className="text-xs text-muted">{label.charAt(0).toUpperCase() + label.slice(1)}</span>;
}

// A model carries usable pricing once both per-million rates are present and finite.
function modelPrice(model: ProviderModel): { input: number; output: number } | null {
  const input = model.input_price_per_million;
  const output = model.output_price_per_million;
  if (typeof input !== "number" || typeof output !== "number" || !Number.isFinite(input) || !Number.isFinite(output)) return null;
  return { input, output };
}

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

  const enabledModels = models.filter((model) => model.enabled).length;
  const compareReady = models.filter((model) => model.compare_enabled).length;
  const pricedModels = models.filter((model) => model.pricing_status === "verified").length;

  // Capability + pricing rollup for the summary panel: blended-rate range across priced
  // models, the cheapest blended model, and how much of the inventory reports a context
  // window. Memoized so the table re-renders on a toggle do not recompute the sweep.
  const summary = useMemo(() => {
    const priced = models
      .map((model) => {
        const price = modelPrice(model);
        return price ? { model, blended: (price.input + price.output) / 2, ...price } : null;
      })
      .filter((entry): entry is { model: ProviderModel; blended: number; input: number; output: number } => entry !== null);
    const blendedRates = priced.map((entry) => entry.blended);
    const minRate = blendedRates.length ? Math.min(...blendedRates) : null;
    const maxRate = blendedRates.length ? Math.max(...blendedRates) : null;
    const cheapest = priced.length ? priced.reduce((best, entry) => (entry.blended < best.blended ? entry : best)) : null;
    const windows = models.map((model) => model.context_window).filter((value): value is number => typeof value === "number" && value > 0);
    const maxWindow = windows.length ? Math.max(...windows) : null;
    return { count: priced.length, minRate, maxRate, cheapest, withWindow: windows.length, maxWindow };
  }, [models]);

  return (
    <div>
      {pageTitle(
        "Model inventory",
        "Native models, pricing, compare eligibility.",
        <Button variant="outline" onClick={() => void ByteAPI.models.refreshPricing().then(load).catch((err) => setError(asText(err)))}>
          Refresh pricing
        </Button>,
      )}

      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <StatTile icon={PlugsConnected} label="Models" value={compactNumber(models.length)} sub={`${connections.length} connected source${connections.length === 1 ? "" : "s"}`} />
        <StatTile icon={Cpu} label="Enabled" value={compactNumber(enabledModels)} sub="Routable on the client surface" />
        <StatTile icon={Lightning} label="Compare ready" value={compactNumber(compareReady)} sub="Eligible for direct-vs-Byte runs" />
        <StatTile icon={Coins} label="Priced" value={compactNumber(pricedModels)} sub="Verified per-million rates" />
      </div>

      <SectionGrid className="mt-4">
        <Panel className="lg:col-span-12 xl:col-span-12" title="Models" eyebrow="routing candidates">
          <PagedTable
            rows={models}
            searchText={(row) => `${nativeModelName(row)} ${row.model_id} ${row.byte_alias ?? ""}`}
            placeholder="Search models by name, provider ID, or route"
            empty="Fetch models from setup before enabling the client route."
            columns={[
              { key: "label", header: "Model", render: (row) => <span className="font-medium text-foreground">{nativeModelName(row)}</span> },
              { key: "model", header: "Provider ID", render: (row) => <span className="font-mono text-xs">{row.model_id}</span> },
              { key: "alias", header: "Route ID", render: (row) => <span className="font-mono text-xs text-muted">{row.byte_alias ?? "not assigned"}</span> },
              {
                key: "enabled",
                header: "Enabled",
                render: (row) => <Switch checked={row.enabled} disabled={busy === row.id} label={row.enabled ? "on" : "off"} onChange={(checked) => void patch(row, { enabled: checked })} />,
              },
              {
                key: "compare",
                header: "Compare",
                render: (row) => <Switch checked={row.compare_enabled} disabled={busy === row.id} label={row.compare_enabled ? "on" : "off"} onChange={(checked) => void patch(row, { compare_enabled: checked })} />,
              },
              // Pricing is a verification attribute, not a live health signal: render it as neutral
              // text so green stays reserved for a real pass/fail. Saving state surfaces inline only
              // while a toggle round-trip is in flight (a real transient status), never a constant pill.
              { key: "price", header: "Pricing", render: (row) => <PricingCell status={row.pricing_status} /> },
              {
                key: "busy",
                header: "",
                align: "right",
                render: (row) =>
                  busy === row.id ? (
                    <span className="inline-flex items-center gap-1.5 text-xs text-muted">
                      <span className="h-3 w-3 shrink-0 rounded-full border-2 border-current border-r-transparent spin" aria-hidden="true" />
                      Saving
                    </span>
                  ) : null,
              },
            ]}
          />
          <InlineError message={error} />
        </Panel>

        <Panel className="lg:col-span-12 xl:col-span-12" title="Capability and pricing" eyebrow="inventory summary">
          {summary.count === 0 ? (
            <p className="text-sm leading-6 text-muted">
              No verified pricing yet. Run <span className="font-medium text-foreground">Refresh pricing</span> to pull per-million rates, then a price range and the cheapest model appear here.
            </p>
          ) : (
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <Metric
                label="Blended rate range"
                value={summary.minRate !== null && summary.maxRate !== null ? `${usd(summary.minRate)}–${usd(summary.maxRate)}` : "—"}
                detail={`Per 1M tokens across ${summary.count} priced model${summary.count === 1 ? "" : "s"}`}
              />
              <Metric
                label="Cheapest model"
                value={summary.cheapest ? usd(summary.cheapest.blended) : "—"}
                detail={summary.cheapest ? `${nativeModelName(summary.cheapest.model)} · blended /1M` : "Per 1M blended"}
              />
              <Metric
                label="Widest context"
                value={summary.maxWindow ? `${compactNumber(summary.maxWindow)} tok` : "—"}
                detail={`${summary.withWindow} of ${models.length} report a window`}
              />
              <Metric
                label="Compare coverage"
                value={`${compareReady}/${models.length}`}
                detail={compareReady > 1 ? "Routed evidence ready" : compareReady === 1 ? "Same-model evidence ready" : "Enable compare to baseline"}
              />
            </div>
          )}
        </Panel>
      </SectionGrid>
    </div>
  );
}
