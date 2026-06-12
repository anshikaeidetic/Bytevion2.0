"use client";

import { useEffect, useState } from "react";
import { MagnifyingGlass } from "@phosphor-icons/react";
import { ByteAPI } from "@/lib/api";
import type { JsonRecord, RequestListResponse, RequestSummary } from "@/lib/types";
import { Button, CommandBar, EmptyState, EvidenceRail, Field, InlineError, Metric, Panel, SelectField, StatusPill, TraceTable } from "@/components/ui/primitives";
import { asText, compactNumber, currency, dateTime, ms } from "@/lib/format";
import { ByteProofPanel, Diagnostics, proofStatusLabel } from "../runtime-evidence-panel";
import { displayState, readNumber, readString } from "../runtime-records";
import { SectionGrid, TraceNav, pageTitle } from "./shared";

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

  const detail = async (id: string) => {
    try {
      const response = await ByteAPI.requests.detail(id);
      setSelected(response);
    } catch (err) {
      setError(asText(err));
    }
  };

  const rows = data?.requests ?? [];

  return (
    <div>
      {pageTitle("Request log", "Traffic, payloads, runtime states.")}
      <CommandBar label="Trace explorer">
        <span className="text-xs font-medium text-foreground">{compactNumber(data?.total ?? 0)} requests</span>
        <span className="text-xs text-muted">Select a row to inspect route evidence and diagnostics.</span>
      </CommandBar>
      <SectionGrid>
        <Panel className="xl:col-span-3" title="Filters" eyebrow="request log">
          <div className="grid gap-4">
            <SelectField label="Status" value={status} onChange={(event) => setStatus(event.target.value)}>
              <option value="">all</option>
              {["pending", "running", "success", "error", "timeout"].map((item) => <option key={item} value={item}>{item}</option>)}
            </SelectField>
            <Field label="Model contains" value={model} onChange={(event) => setModel(event.target.value)} />
            <Button onClick={() => void load(1)}>
              Apply filters
              <MagnifyingGlass size={18} weight="bold" />
            </Button>
            <InlineError message={error} />
          </div>
        </Panel>
        <Panel className="xl:col-span-9" title="Requests" eyebrow={`${data?.total ?? 0} total`}>
          <TraceTable
            rows={rows}
            empty="Traffic appears after chat, compare, code, or compatible API requests run."
            rowKey={(row) => row.id}
            selectedKey={readString(selected, "id")}
            onRowClick={(row) => void detail(row.id)}
            columns={[
              { key: "id", header: "ID", render: (row: RequestSummary) => <button className="font-mono text-xs text-accent" onClick={() => void detail(row.id)}>{row.id.slice(0, 12)}</button> },
              { key: "status", header: "Status", render: (row) => <StatusPill status={row.status} /> },
              { key: "model", header: "Model", render: (row) => row.model ?? "not recorded" },
              { key: "proof", header: "Evidence", render: (row) => <StatusPill status={row.opportunity_state || (row.triad_win ? "Won" : row.triad_state || "not measured")} /> },
              { key: "method", header: "Method", render: (row) => row.method_family ? displayState(row.method_family) : "not measured" },
              { key: "latency", header: "Latency", align: "right", render: (row) => ms(row.latency_ms) },
              { key: "cost", header: "Cost", align: "right", render: (row) => currency(row.cost_usd) },
              { key: "time", header: "Time", render: (row) => dateTime(row.created_at) },
            ]}
          />
          <div className="mt-4 flex gap-3">
            <Button variant="outline" disabled={page <= 1} onClick={() => void load(page - 1)}>Previous</Button>
            <Button variant="outline" disabled={page * 20 >= (data?.total ?? 0)} onClick={() => void load(page + 1)}>Next</Button>
          </div>
        </Panel>
        <Panel className="xl:col-span-12" title="Selected request" eyebrow="trace">
          {selected ? (
            <>
              <TraceNav rows={rows} selected={selected} onJump={(id) => void detail(id)} />
              {(() => {
                const cost = (selected.cost ?? {}) as JsonRecord;
                const tokens = (selected.tokens ?? {}) as JsonRecord;
                const latency = (selected.latency ?? {}) as JsonRecord;
                const layers = Array.isArray(selected.layers) ? (selected.layers as JsonRecord[]) : [];
                return (
                  <div className="mb-4 grid gap-3">
                    <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                      <Metric label="Savings" value={`${readNumber(cost, "savings_pct").toFixed(1)}%`} detail={`${currency(readNumber(cost, "raw_usd"))} â†’ ${currency(readNumber(cost, "byte_usd"))}`} />
                      <Metric label="Tokens" value={compactNumber(readNumber(tokens, "total"))} detail={`${readNumber(tokens, "in")} in / ${readNumber(tokens, "out")} out`} />
                      <Metric label="Latency" value={ms(readNumber(latency, "total_ms"))} detail={readNumber(latency, "saved_ms") ? `saved ${ms(readNumber(latency, "saved_ms"))}` : `ttft ${ms(readNumber(latency, "ttft_ms"))}`} />
                      <Metric label="Verdict" value={readString(selected, "dominance_status") || "â€”"} detail={readString(selected, "quality_gate_state") || readString(selected, "routed_model")} />
                    </div>
                    {layers.length ? (
                      <div className="flex flex-wrap gap-2">
                        {layers.map((layer, index) => (
                          <span key={`${readString(layer, "layer")}-${index}`} className="border border-line bg-background/60 px-2 py-1 text-xs text-muted">
                            {readString(layer, "layer")} <span className="font-mono text-foreground">{currency(readNumber(layer, "savings_usd"))}</span>
                          </span>
                        ))}
                      </div>
                    ) : null}
                  </div>
                );
              })()}
              <div className="grid gap-4 xl:grid-cols-[0.7fr_1.3fr]">
                <EvidenceRail title="Request metrics" status={proofStatusLabel(selected)}>
                  <ByteProofPanel proof={selected} diagnostics={selected} />
                </EvidenceRail>
                <Diagnostics value={selected} label="Raw trace" />
              </div>
            </>
          ) : (
            <EmptyState title="Select a request" body="Open a request to inspect evidence, verification state, and diagnostics." />
          )}
        </Panel>
      </SectionGrid>
    </div>
  );
}
