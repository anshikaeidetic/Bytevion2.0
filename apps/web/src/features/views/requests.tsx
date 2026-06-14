"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Coins, Gauge, MagnifyingGlass, PaperPlaneTilt, ShieldCheck } from "@/components/ui/icon";
import { ByteAPI } from "@/lib/api";
import type { JsonRecord, RequestListResponse, RequestSummary } from "@/lib/types";
import { BUTTON_ICON, Button, EmptyState, EvidenceRail, Field, Metric, Panel, SelectField, StatusPill, TraceTable, WorkbenchShell } from "@/components/ui/primitives";
import { asText, compactNumber, currency, ms, percent } from "@/lib/format";
import { ByteProofPanel, Diagnostics, proofStatusLabel } from "../runtime-evidence-panel";
import { displayState, readNumber, readString } from "../runtime-records";
import { ErrorRetry, LiveBadge, RefreshButton, StatTile } from "./dashboard-parts";
import { TraceNav, pageTitle } from "./shared";

// Log-grade timestamp: a latency log needs unambiguous ordering, so include the year, seconds,
// and an explicit timezone (viewer-local, named) — the default dateTime drops all three. Rendered
// monospace + tabular + nowrap by the column so rows hold a single consistent height.
function logTimestamp(value: string | null | undefined): string {
  if (!value) return "never";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return new Intl.DateTimeFormat("en", {
    year: "numeric",
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    timeZoneName: "short",
  }).format(date);
}

// Signed savings for one row: prefer the explicit same/routed split; fall back to the negated
// actual cost delta (a cost reduction is a positive saving). Used only to total the rows in
// view — proof, never billed — so an absent figure contributes nothing.
function rowSavings(row: RequestSummary): number {
  const split = (row.same_model_savings_usd ?? row.single_model_savings_usd ?? 0) + (row.multi_model_savings_usd ?? 0);
  if (split !== 0) return split;
  if (typeof row.actual_cost_delta_usd === "number") return -row.actual_cost_delta_usd;
  return 0;
}

// Cost is unbilled until the row settles — render an em dash rather than a misleading $0.0000.
function rowCost(row: RequestSummary): string {
  return typeof row.cost_usd === "number" && row.cost_usd > 0 ? currency(row.cost_usd) : "—";
}

export function RequestsView() {
  const [data, setData] = useState<RequestListResponse | null>(null);
  const [selected, setSelected] = useState<JsonRecord | null>(null);
  const [status, setStatus] = useState("");
  const [model, setModel] = useState("");
  const [page, setPage] = useState(1);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [lastUpdated, setLastUpdated] = useState<number | null>(null);

  // Loads a page of the log. Drives manual navigation/apply AND the live poll (via loadRef), so
  // the KPI strip and rows refresh every interval without losing the current page or filter.
  const load = useCallback(
    async (nextPage = page) => {
      const params: Record<string, string> = { page: String(nextPage), limit: "20" };
      if (status) params.status = status;
      if (model) params.model = model;
      setLoading(true);
      try {
        const response = await ByteAPI.requests.list(params);
        setData(response);
        setPage(nextPage);
        setError(null);
        setLastUpdated(Date.now());
      } catch (err) {
        setError(asText(err));
      } finally {
        setLoading(false);
      }
    },
    [page, status, model],
  );

  // Pin the latest loader so the interval re-pulls the CURRENT page/filter (the mount-time poll
  // closure would otherwise freeze page 1). The ref write lives in an effect, never in render.
  const loadRef = useRef(load);
  useEffect(() => {
    loadRef.current = load;
  }, [load]);

  // Live log: first load + refetch every 20s and on tab focus, so a request that just ran shows
  // without a manual reload. Interval ticks pause while the tab is hidden.
  useEffect(() => {
    let cancelled = false;
    const tick = () => {
      if (cancelled) return;
      if (typeof document === "undefined" || document.visibilityState === "visible") void loadRef.current();
    };
    queueMicrotask(tick);
    const interval = window.setInterval(tick, 20000);
    document.addEventListener("visibilitychange", tick);
    window.addEventListener("focus", tick);
    return () => {
      cancelled = true;
      window.clearInterval(interval);
      document.removeEventListener("visibilitychange", tick);
      window.removeEventListener("focus", tick);
    };
  }, []);

  const detail = async (id: string) => {
    try {
      const response = await ByteAPI.requests.detail(id);
      setSelected(response);
    } catch (err) {
      setError(asText(err));
    }
  };

  const rows = data?.requests ?? [];
  const initialLoading = loading && lastUpdated === null;
  // KPI strip from the rows in view: latency averages over rows that recorded one; the win rate
  // is wins over the rows that actually had a savings opportunity (passthrough / no-opportunity
  // rows are not eligible, so they neither help nor hurt the rate).
  const latencyRows = rows.filter((row) => typeof row.latency_ms === "number");
  const avgLatency = latencyRows.length ? latencyRows.reduce((sum, row) => sum + (row.latency_ms ?? 0), 0) / latencyRows.length : null;
  const totalSaved = rows.reduce((sum, row) => sum + rowSavings(row), 0);
  const opportunities = rows.filter((row) => {
    const state = (row.opportunity_state || row.triad_state || "").toLowerCase();
    return Boolean(row.triad_win) || (state !== "" && state !== "no_opportunity" && state !== "passthrough" && state !== "baseline");
  });
  const wins = rows.filter((row) => Boolean(row.triad_win)).length;
  const winRate = opportunities.length ? wins / opportunities.length : null;
  const hasRows = rows.length > 0;

  const rail = selected ? (
    <EvidenceRail title="Selected request" status={proofStatusLabel(selected)}>
      <TraceNav rows={rows} selected={selected} onJump={(id) => void detail(id)} />
      {(() => {
        const cost = (selected.cost ?? {}) as JsonRecord;
        const tokens = (selected.tokens ?? {}) as JsonRecord;
        const latency = (selected.latency ?? {}) as JsonRecord;
        const layers = Array.isArray(selected.layers) ? (selected.layers as JsonRecord[]) : [];
        const savingsPct = readNumber(cost, "savings_pct");
        return (
          <div className="mb-4 grid gap-3">
            <div className="grid grid-cols-2 gap-3">
              <Metric label="Savings" value={`${savingsPct.toFixed(1)}%`} detail={`${currency(readNumber(cost, "raw_usd"))} -> ${currency(readNumber(cost, "byte_usd"))}`} tone={savingsPct > 0 ? "good" : "neutral"} />
              <Metric label="Tokens" value={compactNumber(readNumber(tokens, "total"))} detail={`${readNumber(tokens, "in")} in / ${readNumber(tokens, "out")} out`} />
              <Metric label="Latency" value={ms(readNumber(latency, "total_ms"))} detail={readNumber(latency, "saved_ms") ? `saved ${ms(readNumber(latency, "saved_ms"))}` : `ttft ${ms(readNumber(latency, "ttft_ms"))}`} />
              <Metric label="Verdict" value={readString(selected, "dominance_status") || "—"} detail={readString(selected, "quality_gate_state") || readString(selected, "routed_model")} />
            </div>
            {layers.length ? (
              <div className="flex flex-wrap gap-2">
                {layers.map((layer, index) => (
                  <span key={`${readString(layer, "layer")}-${index}`} className="rounded-[var(--radius-chip)] border border-line bg-background/60 px-2 py-1 text-xs text-muted">
                    {readString(layer, "layer")} <span className="font-mono tabular text-foreground">{currency(readNumber(layer, "savings_usd"))}</span>
                  </span>
                ))}
              </div>
            ) : null}
            <ByteProofPanel proof={selected} diagnostics={selected} />
            <Diagnostics value={selected} label="Raw trace" />
          </div>
        );
      })()}
    </EvidenceRail>
  ) : (
    <EvidenceRail title="Selected request">
      <EmptyState title="No request selected" body="Pick a row to inspect its route evidence, verification state, and raw trace here." />
    </EvidenceRail>
  );

  const main = (
    <div className="grid gap-4">
      <Panel title="Filters" eyebrow="Request log" density="compact">
        {/* Real form: Enter applies the filter (matches every other input surface), not only the
            Apply button. */}
        <form
          className="grid items-end gap-4 sm:grid-cols-[minmax(0,1fr)_minmax(0,1fr)_auto]"
          onSubmit={(event) => {
            event.preventDefault();
            void load(1);
          }}
        >
          <SelectField label="Status" value={status} onChange={(event) => setStatus(event.target.value)}>
            <option value="">all</option>
            {["pending", "running", "success", "error", "timeout"].map((item) => <option key={item} value={item}>{item}</option>)}
          </SelectField>
          <Field label="Model contains" value={model} onChange={(event) => setModel(event.target.value)} />
          <Button type="submit">
            Apply
            <MagnifyingGlass size={BUTTON_ICON} />
          </Button>
        </form>
        <ErrorRetry message={error} onRetry={() => void load(page)} />
      </Panel>

      <Panel title="Requests" eyebrow={`${compactNumber(data?.total ?? 0)} total`}>
        <TraceTable
          rows={rows}
          loading={initialLoading}
          empty="Traffic appears after chat, compare, code, or compatible API requests run."
          emptyTitle="No requests logged yet"
          rowKey={(row) => row.id}
          selectedKey={readString(selected, "id")}
          onRowClick={(row) => void detail(row.id)}
          columns={[
            { key: "id", header: "ID", render: (row: RequestSummary) => <span className="font-mono text-xs text-foreground">{row.id.slice(0, 12)}</span> },
            { key: "status", header: "Status", render: (row) => <StatusPill status={row.status} /> },
            { key: "model", header: "Model", render: (row) => <span className="block max-w-[12rem] truncate text-foreground" title={row.model ?? undefined}>{row.model ?? "not recorded"}</span> },
            { key: "proof", header: "Evidence", render: (row) => <StatusPill status={row.opportunity_state || (row.triad_win ? "Won" : row.triad_state || "not measured")} /> },
            { key: "method", header: "Method", render: (row) => <span className="block max-w-[12rem] truncate" title={row.method_family ? displayState(row.method_family) : undefined}>{row.method_family ? displayState(row.method_family) : "not measured"}</span> },
            { key: "latency", header: "Latency", align: "right", render: (row) => typeof row.latency_ms === "number" ? ms(row.latency_ms) : "—" },
            { key: "cost", header: "Cost", align: "right", render: (row) => rowCost(row) },
            { key: "time", header: "Time", align: "right", render: (row) => <span className="whitespace-nowrap" title={row.created_at ?? undefined}>{logTimestamp(row.created_at)}</span> },
          ]}
        />
        <div className="mt-4 flex gap-3">
          <Button variant="outline" disabled={page <= 1 || loading} onClick={() => void load(page - 1)}>Previous</Button>
          <Button variant="outline" disabled={page * 20 >= (data?.total ?? 0) || loading} onClick={() => void load(page + 1)}>Next</Button>
        </div>
      </Panel>
    </div>
  );

  return (
    <div>
      {pageTitle(
        "Request log",
        "Traffic, payloads, and the route evidence behind every request.",
        <div className="flex items-center gap-2">
          <LiveBadge lastUpdated={lastUpdated} loading={loading} />
          <RefreshButton onClick={() => void load(page)} loading={loading} />
        </div>,
      )}

      {/* The Requests count is a global total; the other three are computed over the rows in view.
          Each page-scoped tile says so in its sub-line, and a divider separates the global count. */}
      <div className="mb-4 grid grid-cols-2 gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <StatTile icon={PaperPlaneTilt} label="Requests" value={compactNumber(data?.total ?? 0)} sub="Total logged (all pages)" loading={initialLoading} />
        <StatTile icon={Gauge} label="Avg latency" value={avgLatency === null ? "—" : ms(avgLatency)} sub={hasRows ? `over ${compactNumber(latencyRows.length)} shown` : "no traffic yet"} loading={initialLoading} />
        <StatTile icon={Coins} label="Saved (shown)" value={hasRows && totalSaved !== 0 ? currency(totalSaved, Math.abs(totalSaved) < 1 ? 4 : 2) : "—"} sub={hasRows ? `over ${compactNumber(rows.length)} shown` : "signed, proof only"} tone={totalSaved > 0 ? "good" : totalSaved < 0 ? "bad" : "neutral"} loading={initialLoading} />
        <StatTile icon={ShieldCheck} label="Win rate" value={winRate === null ? "—" : percent(winRate)} sub={winRate === null ? "no opportunities yet" : `${compactNumber(wins)} of ${compactNumber(opportunities.length)} eligible`} tone={winRate !== null && winRate >= 0.5 ? "good" : "neutral"} loading={initialLoading} />
      </div>

      <WorkbenchShell main={main} rail={rail} />
    </div>
  );
}
