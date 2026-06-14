"use client";

import { useEffect, useMemo, useState } from "react";
import { ICON, ShieldCheck } from "@/components/ui/icon";
import { ByteAPI } from "@/lib/api";
import type { ModelConnection, ProviderModel } from "@/lib/types";
import { Button, InlineError, Metric, Panel, Switch } from "@/components/ui/primitives";
import { asText, compactNumber, usd } from "@/lib/format";
import { PagedTable, SectionGrid, nativeModelName, pageTitle, valueOf } from "./shared";

// Inline context figure: one demoted stat in the lead header. The enabled count is the focal
// figure (rendered larger in the table header); these are the surrounding context.
function ContextStat({ label, value, sub }: { label: string; value: string; sub: string }) {
  return (
    <div className="min-w-0">
      <p className="truncate text-[0.7rem] font-medium text-muted">{label}</p>
      <p className="mt-0.5 truncate font-mono text-sm font-semibold tabular text-foreground">{value}</p>
      <p className="truncate text-[0.7rem] text-subtle">{sub}</p>
    </div>
  );
}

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

      {/* Asymmetric: the routing-candidate table leads (focal, wide, tier=lead); the enabled
          figure is the headline in its header. Capability/pricing demotes to a narrow rail. */}
      <SectionGrid className="mt-4">
        <Panel
          tier="lead"
          className="lg:col-span-12 xl:col-span-8"
          title="Routing candidates"
          eyebrow="model inventory"
          action={
            <div className="flex items-end gap-5">
              <div className="min-w-0">
                <p className="truncate text-[0.7rem] font-medium text-muted">Enabled</p>
                <p className="font-mono text-2xl font-semibold tabular leading-none tracking-tight text-foreground">
                  {compactNumber(enabledModels)}<span className="text-base text-subtle">/{compactNumber(models.length)}</span>
                </p>
              </div>
              {/* Context figures hide on narrow widths so the headline stays uncrowded. */}
              <div className="hidden items-end gap-5 sm:flex">
                <ContextStat label="Sources" value={compactNumber(connections.length)} sub={`connected provider${connections.length === 1 ? "" : "s"}`} />
                <ContextStat label="Compare" value={compactNumber(compareReady)} sub="direct-vs-Byte" />
                <ContextStat label="Priced" value={compactNumber(pricedModels)} sub="verified rates" />
              </div>
            </div>
          }
        >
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

        <Panel className="lg:col-span-12 xl:col-span-4" title="Capability and pricing" eyebrow="inventory summary">
          {summary.count === 0 ? (
            <p className="text-sm leading-6 text-muted">
              No verified pricing yet. Run <span className="font-medium text-foreground">Refresh pricing</span> to pull per-million rates, then a price range and the cheapest model appear here.
            </p>
          ) : (
            <div className="grid gap-2.5">
              <Metric
                compact
                label="Blended rate range"
                value={summary.minRate !== null && summary.maxRate !== null ? `${usd(summary.minRate)}–${usd(summary.maxRate)}` : "—"}
                detail={`Per 1M tokens across ${summary.count} priced model${summary.count === 1 ? "" : "s"}`}
              />
              <Metric
                compact
                label="Cheapest model"
                value={summary.cheapest ? usd(summary.cheapest.blended) : "—"}
                detail={summary.cheapest ? `${nativeModelName(summary.cheapest.model)} · blended /1M` : "Per 1M blended"}
              />
              <Metric
                compact
                label="Widest context"
                value={summary.maxWindow ? `${compactNumber(summary.maxWindow)} tok` : "—"}
                detail={`${summary.withWindow} of ${models.length} report a window`}
              />
              <Metric
                compact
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
