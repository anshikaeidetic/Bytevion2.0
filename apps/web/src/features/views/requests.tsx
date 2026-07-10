"use client";

import { useEffect, useState } from "react";
import { Coins, Gauge, MagnifyingGlass, PaperPlaneTilt, ShieldCheck, X } from "@/components/ui/icon";
import { ByteAPI } from "@/lib/api";
import type { JsonRecord, RequestListResponse, RequestSummary } from "@/lib/types";
import { BUTTON_ICON, Button, IconButton, Field, InlineError, Metric, Panel, SelectField, StatusPill, TraceTable } from "@/components/ui/primitives";
import { EMPTY, asText, compactNumber, currency, currencyOr, dateTime, ms, percent } from "@/lib/format";
import { ByteProofPanel, Diagnostics, proofStatusLabel } from "../runtime-evidence-panel";
import { displayState, readNumber, readString } from "../runtime-records";
import { StatTile } from "./dashboard-parts";
import { TraceNav, pageTitle } from "./shared";

// Signed savings for one row: prefer the explicit same/routed split; fall back to the negated
// actual cost delta (a cost reduction is a positive saving). Used only to total the rows in
// view (proof, never billed), so an absent figure contributes nothing.
function rowSavings(row: RequestSummary): number {
  const split = (row.same_model_savings_usd ?? row.single_model_savings_usd ?? 0) + (row.multi_model_savings_usd ?? 0);
  if (split !== 0) return split;
  if (typeof row.actual_cost_delta_usd === "number") return -row.actual_cost_delta_usd;
  return 0;
}

// Cost is unbilled until the row settles: render the placeholder rather than a misleading $0.0000.
function rowCost(row: RequestSummary): string {
  return typeof row.cost_usd === "number" && row.cost_usd > 0 ? currency(row.cost_usd) : EMPTY;
}

export function RequestsView() {
  const [data, setData] = useState<RequestListResponse | null>(null);
  const [selected, setSelected] = useState<JsonRecord | null>(null);
  const [status, setStatus] = useState("");
  const [model, setModel] = useState("");
  const [page, setPage] = useState(1);
  const [error, setError] = useState<string | null>(null);

  const load = async (nextPage = page) => {
    const params: Record<string, string> = { page: String(nextPage), limit: "20" };
    if (status) params.status = status;
    if (model) params.model = model;
    try {
      const response = await ByteAPI.requests.list(params);
      setData(response);
      setPage(nextPage);
      setError(null);
    } catch (err) {
      setError(asText(err));
    }
  };

  useEffect(() => {
    let cancelled = false;
    const run = async () => {
      try {
        const response = await ByteAPI.requests.list({ page: "1", limit: "20" });
        if (!cancelled) setData(response);
      } catch (err) {
        if (!cancelled) setError(asText(err));
      }
    };
    void run();
    return () => {
      cancelled = true;
    };
  }, []);

  // Close the detail modal on Escape.
  useEffect(() => {
    if (!selected) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") setSelected(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [selected]);

  const detail = async (id: string) => {
    try {
      const response = await ByteAPI.requests.detail(id);
      setSelected(response);
    } catch (err) {
      setError(asText(err));
    }
  };

  const rows = data?.requests ?? [];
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

  // Selected request opens a near-full-screen modal: the route evidence is dense (work, runtime,
  // controls, and the raw trace), so it needs the width the old side rail could not give it.
  const detailModal = selected ? (
    <div className="fixed inset-0 z-50 bg-foreground/40 backdrop-blur-sm" onClick={() => setSelected(null)}>
      <div
        role="dialog"
        aria-modal="true"
        className="absolute inset-3 flex flex-col overflow-hidden rounded-lg border border-line bg-panel shadow-lg sm:inset-6 lg:inset-10"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="flex items-center justify-between gap-3 border-b border-line px-5 py-3.5">
          <div className="min-w-0">
            <p className="truncate eyebrow">Request {readString(selected, "id").slice(0, 16)}</p>
            <h2 className="mt-0.5 text-sm font-semibold tracking-tight text-foreground">Route evidence and raw trace</h2>
          </div>
          <div className="flex shrink-0 items-center gap-2">
            <StatusPill status={proofStatusLabel(selected)} />
            <IconButton onClick={() => setSelected(null)} aria-label="Close">
              <X size={16} />
            </IconButton>
          </div>
        </div>
        <div className="min-h-0 flex-1 overflow-auto scrollbar-thin px-5 py-4">
          <TraceNav rows={rows} selected={selected} onJump={(id) => void detail(id)} />
          {(() => {
            const cost = (selected.cost ?? {}) as JsonRecord;
            const tokens = (selected.tokens ?? {}) as JsonRecord;
            const latency = (selected.latency ?? {}) as JsonRecord;
            const layers = Array.isArray(selected.layers) ? (selected.layers as JsonRecord[]) : [];
            const savingsPct = readNumber(cost, "savings_pct");
            const savingsMeasured = typeof cost.savings_pct === "number" && Number.isFinite(cost.savings_pct);
            const rawCost = typeof cost.raw_usd === "number" && Number.isFinite(cost.raw_usd) ? cost.raw_usd : null;
            const byteCost = typeof cost.byte_usd === "number" && Number.isFinite(cost.byte_usd) ? cost.byte_usd : null;
            const costDetail = rawCost === null && byteCost === null ? EMPTY : `${currencyOr(rawCost)} to ${currencyOr(byteCost)}`;
            return (
              <div className="mt-3 grid gap-3">
                <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
                  <Metric label="Savings" value={savingsMeasured ? `${savingsPct.toFixed(1)}%` : EMPTY} detail={costDetail} tone={savingsPct > 0 ? "good" : "neutral"} />
                  <Metric label="Tokens" value={compactNumber(readNumber(tokens, "total"))} detail={`${readNumber(tokens, "in")} in / ${readNumber(tokens, "out")} out`} />
                  <Metric label="Latency" value={ms(readNumber(latency, "total_ms"))} detail={readNumber(latency, "saved_ms") ? `saved ${ms(readNumber(latency, "saved_ms"))}` : `ttft ${ms(readNumber(latency, "ttft_ms"))}`} />
                  <Metric label="Verdict" value={readString(selected, "dominance_status") || EMPTY} detail={readString(selected, "quality_gate_state") || readString(selected, "routed_model")} />
                </div>
                <div className="flex flex-wrap items-center gap-2 text-xs text-muted">
                  <span className="rounded-md border border-line bg-background/60 px-2 py-1">Client: {displayState(readString(selected, "client_integration") || readString(selected, "surface") || "unknown")}</span>
                  <span className="rounded-md border border-line bg-background/60 px-2 py-1">Key: {readString(selected, "client_key_name") || EMPTY}</span>
                  <span className="rounded-md border border-line bg-background/60 px-2 py-1">Preset: {displayState(readString(selected, "optimization_preset") || readString(selected, "client_key_preset") || "workspace default")}</span>
                </div>
                {layers.length ? (
                  <div className="flex flex-wrap gap-2">
                    {layers.map((layer, index) => {
                      const layerSaving = readNumber(layer, "savings_usd");
                      return (
                        <span key={`${readString(layer, "layer")}-${index}`} className="rounded-md border border-line bg-background/60 px-2 py-1 text-xs text-muted">
                          {displayState(readString(layer, "layer"))}
                          {layerSaving > 0 ? <span className="font-mono tabular text-foreground"> {currency(layerSaving)}</span> : null}
                        </span>
                      );
                    })}
                  </div>
                ) : null}
                <ByteProofPanel proof={selected} diagnostics={selected} />
                <Diagnostics value={selected} label="Raw trace" />
              </div>
            );
          })()}
        </div>
      </div>
    </div>
  ) : null;

  return (
    <div>
      {pageTitle("Request log", "Traffic, payloads, and the route evidence behind every request.")}

      <div className="mb-4 grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatTile icon={PaperPlaneTilt} label="Requests" value={compactNumber(data?.total ?? 0)} sub="Total logged traffic" />
        <StatTile icon={Gauge} label="Avg latency" value={avgLatency === null ? EMPTY : ms(avgLatency)} sub={hasRows ? `over ${compactNumber(latencyRows.length)} shown` : "no traffic yet"} />
        <StatTile icon={Coins} label="Saved (shown)" value={hasRows && totalSaved !== 0 ? currency(totalSaved, Math.abs(totalSaved) < 1 ? 4 : 2) : EMPTY} sub="Signed, proof only" tone={totalSaved > 0 ? "good" : totalSaved < 0 ? "bad" : "neutral"} />
        <StatTile icon={ShieldCheck} label="Win rate" value={winRate === null ? EMPTY : percent(winRate)} sub={winRate === null ? "no opportunities yet" : `${compactNumber(wins)} of ${compactNumber(opportunities.length)} eligible`} tone={winRate !== null && winRate >= 0.5 ? "good" : "neutral"} />
      </div>

      <Panel title="Filters" eyebrow="Request log" density="compact">
        <div className="grid items-end gap-4 sm:grid-cols-[minmax(0,1fr)_minmax(0,1fr)_auto]">
          <SelectField label="Status" value={status} onChange={(event) => setStatus(event.target.value)}>
            <option value="">all</option>
            {["pending", "running", "success", "error", "timeout"].map((item) => <option key={item} value={item}>{item}</option>)}
          </SelectField>
          <Field label="Model contains" value={model} onChange={(event) => setModel(event.target.value)} />
          <Button onClick={() => void load(1)}>
            Apply
            <MagnifyingGlass size={BUTTON_ICON} />
          </Button>
        </div>
        <InlineError message={error} />
      </Panel>

      <Panel className="mt-4" title="Requests" eyebrow={`${compactNumber(data?.total ?? 0)} total`}>
        <TraceTable
          rows={rows}
          empty="Traffic appears after chat, compare, code, or compatible API requests run."
          rowKey={(row) => row.id}
          selectedKey={readString(selected, "id")}
          onRowClick={(row) => void detail(row.id)}
          columns={[
            { key: "id", header: "ID", render: (row: RequestSummary) => <span className="font-mono text-xs text-foreground">{row.id.slice(0, 12)}</span> },
            { key: "status", header: "Status", render: (row) => <StatusPill status={row.status} /> },
            { key: "model", header: "Model", render: (row) => <span className="text-foreground">{row.model ?? "not recorded"}</span> },
            { key: "client", header: "Client", render: (row) => displayState(row.client_integration || row.client_key_name || row.surface || "unknown") },
            { key: "proof", header: "Evidence", render: (row) => <StatusPill status={row.opportunity_state || (row.triad_win ? "Won" : row.triad_state || "not measured")} /> },
            { key: "method", header: "Method", render: (row) => row.method_family ? displayState(row.method_family) : "not measured" },
            { key: "latency", header: "Latency", align: "right", render: (row) => typeof row.latency_ms === "number" ? ms(row.latency_ms) : EMPTY },
            { key: "cost", header: "Cost", align: "right", render: (row) => rowCost(row) },
            { key: "time", header: "Time", render: (row) => <span className="font-mono text-xs tabular text-muted">{dateTime(row.created_at)}</span> },
          ]}
        />
        <div className="mt-4 flex gap-3">
          <Button variant="outline" disabled={page <= 1} onClick={() => void load(page - 1)}>Previous</Button>
          <Button variant="outline" disabled={page * 20 >= (data?.total ?? 0)} onClick={() => void load(page + 1)}>Next</Button>
        </div>
      </Panel>

      {detailModal}
    </div>
  );
}
