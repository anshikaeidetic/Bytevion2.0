"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Coins, MagnifyingGlass } from "@/components/ui/icon";
import { ByteAPI } from "@/lib/api";
import type { JsonRecord, RequestListResponse, RequestSummary } from "@/lib/types";
import { BUTTON_ICON, Button, EmptyState, EvidenceRail, Field, Metric, Panel, SelectField, StatusPill, TraceTable, WorkbenchShell } from "@/components/ui/primitives";
import { asText, compactNumber, currency, dateTime, ms, percent } from "@/lib/format";
import { ByteProofPanel, Diagnostics, proofStatusLabel } from "../runtime-evidence-panel";
import { displayState, readNumber, readString } from "../runtime-records";
import { ErrorRetry, LiveBadge, RefreshButton } from "./dashboard-parts";
import { TraceNav, pageTitle } from "./shared";

// Full ordering stamp (year + seconds + named tz) for the row tooltip only — the column itself
// shows the compact dateTime so rows stay one line. A latency log still needs the unambiguous
// form somewhere, so it lives in title=.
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

// Cost cell: settled cost as the primary figure, with the signed saving as a quiet sub-line only
// when there is one (green when we saved, negative tone when above baseline). Keeps cost + savings
// grouped in one column instead of two competing money columns.
function CostCell({ row }: { row: RequestSummary }) {
  const saved = rowSavings(row);
  return (
    <span className="block leading-tight">
      <span className="block text-foreground">{rowCost(row)}</span>
      {saved !== 0 ? (
        <span className={saved > 0 ? "block text-[0.7rem] text-positive" : "block text-[0.7rem] text-negative"}>
          {saved > 0 ? "+" : ""}
          {currency(saved, Math.abs(saved) < 1 ? 4 : 2)}
        </span>
      ) : null}
    </span>
  );
}

// One demoted KPI: label over a mono figure, no card chrome. The lead metric carries the cards;
// these three sit quiet beside it.
function MiniStat({ label, value, sub, tone }: { label: string; value: string; sub: string; tone?: "good" | "bad" }) {
  return (
    <div className="min-w-0">
      <p className="truncate text-xs text-muted">{label}</p>
      <p className={`mt-0.5 truncate font-mono text-sm font-medium tabular ${tone === "good" ? "text-positive" : tone === "bad" ? "text-negative" : "text-foreground"}`}>{value}</p>
      <p className="mt-0.5 truncate text-[0.7rem] tabular text-subtle">{sub}</p>
    </div>
  );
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
  const savedTone = totalSaved > 0 ? "good" : totalSaved < 0 ? "bad" : undefined;

  const rail = selected ? (
    <EvidenceRail title="Selected request" status={proofStatusLabel(selected)}>
      <TraceNav rows={rows} selected={selected} onJump={(id) => void detail(id)} />
      {(() => {
        const cost = (selected.cost ?? {}) as JsonRecord;
        const tokens = (selected.tokens ?? {}) as JsonRecord;
        const latency = (selected.latency ?? {}) as JsonRecord;
        const layers = Array.isArray(selected.layers) ? (selected.layers as JsonRecord[]) : [];
        const savingsPct = readNumber(cost, "savings_pct");
        const rawUsd = readNumber(cost, "raw_usd");
        const byteUsd = readNumber(cost, "byte_usd");
        const verdict = readString(selected, "dominance_status") || "—";
        const verdictDetail = readString(selected, "quality_gate_state") || readString(selected, "routed_model");
        return (
          <div className="mb-4 grid gap-4">
            {/* Lead block: the cost/savings outcome carries the panel. Saved % is the headline,
                the raw -> byte split sits under it; everything else is demoted below. */}
            <div className="rounded-[var(--radius-control)] border border-line bg-background/50 p-3.5">
              <div className="flex items-center justify-between gap-2">
                <p className="text-xs text-muted">Saved</p>
                <StatusPill status={verdict} />
              </div>
              <p className={`mt-1.5 font-mono text-2xl font-medium tabular tracking-tight ${savingsPct > 0 ? "text-positive" : "text-foreground"}`}>{savingsPct.toFixed(1)}%</p>
              <p className="mt-1 text-xs tabular text-subtle">
                {currency(rawUsd)} <span aria-hidden>→</span> {currency(byteUsd)}
                {verdictDetail ? <> · {displayState(verdictDetail)}</> : null}
              </p>
            </div>
            {/* Secondary metrics: smaller, grouped, no pills. */}
            <div className="grid grid-cols-3 gap-2">
              <Metric compact label="Tokens" value={compactNumber(readNumber(tokens, "total"))} detail={`${readNumber(tokens, "in")} in · ${readNumber(tokens, "out")} out`} />
              <Metric compact label="Latency" value={ms(readNumber(latency, "total_ms"))} detail={readNumber(latency, "saved_ms") ? `saved ${ms(readNumber(latency, "saved_ms"))}` : `ttft ${ms(readNumber(latency, "ttft_ms"))}`} />
              <Metric compact label="Win rate" value={percent(winRate)} detail={winRate === null ? "no opportunity" : `${wins} of ${opportunities.length}`} tone={winRate !== null && winRate >= 0.5 ? "good" : "neutral"} />
            </div>
            {layers.length ? (
              <div className="grid gap-px overflow-hidden rounded-[var(--radius-control)] border border-line bg-line">
                {layers.map((layer, index) => (
                  <div key={`${readString(layer, "layer")}-${index}`} className="flex items-center justify-between gap-3 bg-background/52 px-3 py-1.5 text-xs">
                    <span className="truncate text-muted">{displayState(readString(layer, "layer"))}</span>
                    <span className="shrink-0 font-mono tabular text-foreground">{currency(readNumber(layer, "savings_usd"))}</span>
                  </div>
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
    <Panel
      title="Requests"
      eyebrow={`${compactNumber(data?.total ?? 0)} total`}
      action={
        // Filters live on one tidy row in the panel header instead of a second bordered panel
        // competing with the page title. Enter applies (matches every other input surface).
        <form
          className="flex flex-wrap items-end gap-2"
          onSubmit={(event) => {
            event.preventDefault();
            void load(1);
          }}
        >
          <SelectField label="Status" value={status} onChange={(event) => setStatus(event.target.value)}>
            <option value="">all</option>
            {["pending", "running", "success", "error", "timeout"].map((item) => <option key={item} value={item}>{item}</option>)}
          </SelectField>
          <Field label="Model" value={model} onChange={(event) => setModel(event.target.value)} />
          <Button type="submit" size="minor" variant="outline">
            Apply
            <MagnifyingGlass size={BUTTON_ICON} />
          </Button>
        </form>
      }
    >
      <ErrorRetry message={error} onRetry={() => void load(page)} />
      <TraceTable
        rows={rows}
        loading={initialLoading}
        empty="Traffic appears after chat, compare, code, or compatible API requests run."
        emptyTitle="No requests logged yet"
        rowKey={(row) => row.id}
        selectedKey={readString(selected, "id")}
        onRowClick={(row) => void detail(row.id)}
        columns={[
          { key: "id", header: "ID", render: (row: RequestSummary) => <span className="font-mono text-xs text-subtle">{row.id.slice(0, 8)}</span> },
          { key: "status", header: "Status", render: (row) => <StatusPill status={row.status} /> },
          { key: "model", header: "Model", render: (row) => <span className="block max-w-[14rem] truncate text-foreground" title={row.model ?? undefined}>{row.model ?? "not recorded"}</span> },
          { key: "latency", header: "Latency", align: "right", render: (row) => typeof row.latency_ms === "number" ? ms(row.latency_ms) : "—" },
          { key: "cost", header: "Cost", align: "right", render: (row) => <CostCell row={row} /> },
          { key: "time", header: "Time", align: "right", render: (row) => <span className="whitespace-nowrap font-normal text-muted" title={logTimestamp(row.created_at)}>{dateTime(row.created_at)}</span> },
        ]}
      />
      <div className="mt-4 flex gap-2">
        <Button variant="outline" size="minor" disabled={page <= 1 || loading} onClick={() => void load(page - 1)}>Previous</Button>
        <Button variant="outline" size="minor" disabled={page * 20 >= (data?.total ?? 0) || loading} onClick={() => void load(page + 1)}>Next</Button>
      </div>
    </Panel>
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

      {/* Asymmetric KPI strip: signed savings (the product's whole point) is the one focal card;
          requests / latency / win rate sit demoted beside it. All four scope to the rows in view
          except the global Requests count, which says so. */}
      <div className="mb-4 grid gap-3 lg:grid-cols-[minmax(0,1.1fr)_minmax(0,2fr)]">
        <div className="overflow-hidden rounded-[var(--radius-surface)] border border-line bg-panel p-4 shadow-[var(--shadow-1)]">
          <div className="flex items-center gap-2 text-subtle">
            <Coins size={18} weight="regular" className="shrink-0" />
            <p className="text-xs font-medium text-muted">Saved (shown)</p>
          </div>
          {initialLoading ? (
            <div className="mt-2 h-8 w-28 rounded-[var(--radius-chip)] shimmer" />
          ) : (
            <p className={`mt-2 truncate font-mono text-2xl font-medium tabular tracking-tight ${savedTone === "good" ? "text-positive" : savedTone === "bad" ? "text-negative" : "text-foreground"}`}>
              {hasRows && totalSaved !== 0 ? currency(totalSaved, Math.abs(totalSaved) < 1 ? 4 : 2) : "—"}
            </p>
          )}
          <p className="mt-1 truncate text-xs tabular text-subtle">{hasRows ? `signed over ${compactNumber(rows.length)} shown · proof only` : "signed, proof only"}</p>
        </div>
        <div className="grid grid-cols-3 items-center gap-4 overflow-hidden rounded-[var(--radius-surface)] border border-line bg-panel px-4 py-4 shadow-[var(--shadow-1)]">
          <MiniStat label="Requests" value={compactNumber(data?.total ?? 0)} sub="all pages" />
          <MiniStat label="Avg latency" value={avgLatency === null ? "—" : ms(avgLatency)} sub={hasRows ? `${compactNumber(latencyRows.length)} shown` : "no traffic"} />
          <MiniStat label="Win rate" value={winRate === null ? "—" : percent(winRate)} sub={winRate === null ? "no opportunities" : `${compactNumber(wins)} of ${compactNumber(opportunities.length)}`} tone={winRate !== null && winRate >= 0.5 ? "good" : undefined} />
        </div>
      </div>

      <WorkbenchShell main={main} rail={rail} />
    </div>
  );
}
