"use client";

import { useEffect, useState } from "react";
import clsx from "clsx";
import { Coins, ICON, Receipt } from "@/components/ui/icon";
import { ByteAPI } from "@/lib/api";
import type { DashboardSummary, JsonRecord, MediaDominanceSummary, MediaProbeSummaryRow, RevenueBlock } from "@/lib/types";
import { EmptyState, InlineError, Metric, Panel, SignalRow, StatusPill, TraceTable, type TraceColumn } from "@/components/ui/primitives";
import { asText, compactNumber, currency, pricePerMtok, usd } from "@/lib/format";
import { readNumber } from "../runtime-records";
export function readRevenue(block: RevenueBlock | undefined, ...keys: string[]): number {
  if (!block) return 0;
  for (const key of keys) {
    const value = block[key];
    if (typeof value === "number" && Number.isFinite(value)) return value;
  }
  return 0;
}

export type ConfidenceSplit = { verified: number; sampled: number; estimated: number };

export function ConfidenceSplitBar({ split }: { split: ConfidenceSplit }) {
  const total = Math.max(0, split.verified) + Math.max(0, split.sampled) + Math.max(0, split.estimated);
  // 'estimated' is a confidence TIER, not a hazard — give it a quiet low-emphasis neutral, never
  // the amber caution hue reserved for operator-attention states. Verified stays green; sampled
  // and estimated step down the neutral ladder so the three read as graded confidence.
  const segments = [
    { key: "verified", label: "Verified", count: Math.max(0, split.verified), tone: "bg-positive", text: "text-positive" },
    { key: "sampled", label: "Sampled", count: Math.max(0, split.sampled), tone: "bg-chart-neutral", text: "text-muted" },
    { key: "estimated", label: "Estimated", count: Math.max(0, split.estimated), tone: "bg-line", text: "text-subtle" },
  ] as const;
  return (
    <div className="rounded-[var(--radius-control)] border border-line bg-background/50 p-3.5">
      <div className="flex items-center justify-between gap-2">
        <p className="text-xs text-muted">Savings confidence</p>
        <p className="font-mono text-xs text-subtle tabular">{compactNumber(total)} proofs</p>
      </div>
      <div className="mt-2.5 flex h-2 w-full overflow-hidden rounded-full bg-panel-strong">
        {total > 0 ? (
          segments.map((segment) =>
            segment.count > 0 ? (
              <span
                key={segment.key}
                className={clsx("h-full", segment.tone)}
                style={{ width: `${(segment.count / total) * 100}%` }}
                aria-label={`${segment.label} ${segment.count}`}
              />
            ) : null,
          )
        ) : (
          <span className="h-full w-full bg-subtle/40" aria-label="No graded savings yet" />
        )}
      </div>
      <div className="mt-3 grid grid-cols-3 gap-2">
        {segments.map((segment) => (
          <div key={segment.key} className="min-w-0">
            <div className="flex items-center gap-1.5">
              <span className={clsx("h-1.5 w-1.5 shrink-0 rounded-full", segment.tone)} />
              <span className="truncate text-[11px] text-muted">{segment.label}</span>
            </div>
            <p className={clsx("mt-0.5 font-mono text-sm font-semibold tabular", segment.text)}>{compactNumber(segment.count)}</p>
          </div>
        ))}
      </div>
    </div>
  );
}

export function RevenuePanel({ summary }: { summary: DashboardSummary | null }) {
  const revenue = summary?.revenue;
  const grossBillings = readRevenue(revenue, "gross_billings_usd");
  const netRevenue = readRevenue(revenue, "net_revenue_usd");
  const bcuFee = readRevenue(revenue, "bcu_fee_usd", "bcu_usd");
  const passThrough = readRevenue(revenue, "pass_through_usd");
  const platformFee = readRevenue(revenue, "platform_fee_usd", "platform_usd");
  const premium = readRevenue(revenue, "premium_usd");
  const valueShare = readRevenue(revenue, "value_share_usd");
  const customerBill = readRevenue(revenue, "customer_bill_usd");
  const summaryRecord = summary as unknown as JsonRecord | undefined;
  const totalTokens = readNumber(summaryRecord, "tokens_in") + readNumber(summaryRecord, "tokens_out");
  const effectivePrice = readNumber(summaryRecord, "effective_price_per_mtok");
  const split: ConfidenceSplit = {
    verified: readNumber(summaryRecord, "verified_savings_requests"),
    sampled: readNumber(summaryRecord, "sampled_savings_requests"),
    estimated: readNumber(summaryRecord, "estimated_savings_requests"),
  };
  // Honest empty state: with no revenue block or every component at zero, a grid of $0.00 reads
  // as a real (zero) bill. Show a single explainer instead, and drop the green accrued pill.
  const hasRevenue =
    revenue !== undefined &&
    [grossBillings, netRevenue, bcuFee, passThrough, platformFee, premium, valueShare, customerBill].some(
      (value) => value !== 0,
    );

  if (!hasRevenue) {
    return (
      <Panel className="lg:col-span-12 xl:col-span-8" title="Revenue and BCUs" eyebrow="Billing meter">
        <EmptyState title="No billable usage yet" body="Figures appear after your first routed request." />
      </Panel>
    );
  }

  return (
    <Panel className="lg:col-span-12 xl:col-span-8" title="Revenue and BCUs" eyebrow="Billing meter" action={<StatusPill status="accrued" />}>
      <div className="grid gap-4">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div className="overflow-hidden rounded-[var(--radius-control)] border border-line bg-background/50 p-4">
            <div className="flex items-center gap-2">
              <Coins size={ICON.md} weight="duotone" className="text-muted" />
              <p className="truncate text-xs text-muted">Byte Compute Units billed</p>
            </div>
            <p className="mt-1.5 truncate font-mono text-2xl font-semibold tabular text-foreground">{usd(bcuFee)}</p>
            <p className="mt-1 truncate text-xs leading-5 text-subtle">Metered BCU fee this period. The headline meter.</p>
          </div>
          <div className="overflow-hidden rounded-[var(--radius-control)] border border-line bg-background/50 p-4">
            <div className="flex items-center gap-2">
              <Receipt size={ICON.md} weight="duotone" className="text-muted" />
              <p className="truncate text-xs text-muted">Customer bill</p>
            </div>
            <p className="mt-1.5 truncate font-mono text-2xl font-semibold tabular text-foreground">{usd(customerBill)}</p>
            <p className="mt-1 truncate text-xs leading-5 text-subtle">Pass-through + BCU + premium + value share.</p>
          </div>
        </div>

        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
          <Metric label="Gross billings" value={usd(grossBillings)} detail="All revenue components" />
          <Metric label="Net revenue" value={usd(netRevenue)} detail="Gross minus pass-through" tone="good" />
          <Metric label="$/MTok" value={pricePerMtok(effectivePrice, totalTokens)} detail="Effective customer price" />
          <Metric label="Pass-through" value={usd(passThrough)} detail="Provider cost relayed" />
          <Metric label="Platform fee" value={usd(platformFee)} detail="Recurring subscription" />
          <Metric label="Premium + value share" value={usd(premium + valueShare)} detail="Spread + savings rider" />
        </div>

        <ConfidenceSplitBar split={split} />
      </div>
    </Panel>
  );
}

export function _formatSignedUsd(value: number | null | undefined): string {
  if (value === null || value === undefined) return "—";
  const formatted = currency(Math.abs(value));
  if (value > 0) return `+${formatted}`;
  if (value < 0) return `-${formatted}`;
  return formatted;
}

export function _winRatePill(rate: number | null): string {
  if (rate === null) return "no data";
  return `${(rate * 100).toFixed(0)}%`;
}

export function MediaDominancePanel() {
  const [summary, setSummary] = useState<MediaDominanceSummary | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    const load = async () => {
      try {
        const result = await ByteAPI.media.dominanceSummary();
        if (!cancelled) {
          setSummary(result as unknown as MediaDominanceSummary);
          setError(null);
        }
      } catch (err) {
        if (!cancelled) setError(asText(err));
      }
    };
    void load();
    return () => {
      cancelled = true;
    };
  }, []);

  const columns: TraceColumn<MediaProbeSummaryRow>[] = [
    { key: "modality", header: "Modality", render: (row) => <span className="text-foreground">{row.modality || "—"}</span> },
    { key: "qclass", header: "Question", render: (row) => <span className="text-xs text-muted">{row.qclass || "—"}</span> },
    { key: "provider", header: "Provider", render: (row) => <span className="font-mono text-xs">{row.provider_chosen || "—"}</span> },
    { key: "single", header: "Single-model Δ$", render: (row) => <span className="font-mono text-xs">{_formatSignedUsd(row.single_model_signed_cost_delta)}</span>, align: "right" },
    { key: "multi", header: "Multi-model Δ$", render: (row) => <span className="font-mono text-xs">{_formatSignedUsd(row.multi_model_signed_cost_delta)}</span>, align: "right" },
    { key: "status", header: "Outcome", render: (row) => <StatusPill status={row.dominance_status} /> },
  ];

  return (
    <Panel className="lg:col-span-12 xl:col-span-12" title="Media dominance" eyebrow="Byte vs direct provider — both sides">
      <InlineError message={error} />
      {summary && summary.total_probes === 0 ? (
        <EmptyState title="No media probes yet" body="Once the media pipeline runs sampled shadow comparisons, paired single-model and multi-model deltas will appear here." />
      ) : (
        <div className="grid gap-4">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <SignalRow label="Single-model win rate" value={_winRatePill(summary?.single_model_win_rate ?? null)} detail="Same model on both sides — Byte's pre/post-processing is the only difference." />
            <SignalRow label="Multi-model win rate" value={_winRatePill(summary?.multi_model_win_rate ?? null)} detail="Byte's cascade vs the user's one-model default." />
            <SignalRow label="Both-sides win rate" value={_winRatePill(summary?.both_sides_win_rate ?? null)} detail="Headline. Requires both baselines to lose." />
          </div>
          <TraceTable
            rows={summary?.recent ?? []}
            columns={columns}
            empty="No probes captured yet. Run an audio or video request with media optimizations enabled."
          />
        </div>
      )}
    </Panel>
  );
}
