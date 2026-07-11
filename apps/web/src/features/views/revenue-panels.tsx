"use client";

import clsx from "clsx";
import { Coins, Receipt } from "@/components/ui/icon";
import type { DashboardSummary, JsonRecord, RevenueBlock } from "@/lib/types";
import { EmptyState, Metric, Panel, StatusPill } from "@/components/ui/primitives";
import { compactNumber, pricePerMtok, usd, usdOr } from "@/lib/format";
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
  const segments = [
    { key: "verified", label: "Verified", count: Math.max(0, split.verified), tone: "bg-positive", text: "text-positive" },
    { key: "sampled", label: "Sampled", count: Math.max(0, split.sampled), tone: "bg-subtle", text: "text-muted" },
    { key: "estimated", label: "Estimated", count: Math.max(0, split.estimated), tone: "bg-caution", text: "text-caution" },
  ] as const;
  return (
    <div className="rounded-md border border-line bg-background/50 p-3.5">
      <div className="flex items-center justify-between gap-2">
        <p className="text-xs text-muted">Savings confidence</p>
        <p className="font-mono text-xs text-subtle tabular">{compactNumber(total)} proofs</p>
      </div>
      <div className="mt-2.5 flex h-2 w-full overflow-hidden rounded-full bg-line">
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
      <Panel className="xl:col-span-8" title="Revenue and BCUs" eyebrow="Billing meter">
        <EmptyState title="No billable usage yet" body="Figures appear after your first routed request." />
      </Panel>
    );
  }

  return (
    <Panel className="xl:col-span-8" title="Revenue and BCUs" eyebrow="Billing meter" action={<StatusPill status="accrued" />}>
      <div className="grid gap-4">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div className="overflow-hidden rounded-md border border-line bg-background/50 p-4">
            <div className="flex items-center gap-2">
              <Coins size={16} weight="duotone" className="text-muted" />
              <p className="truncate text-xs text-muted">Byte Compute Units billed</p>
            </div>
            <p className="mt-1.5 truncate font-mono text-2xl font-semibold tabular text-foreground">{usd(bcuFee)}</p>
            <p className="mt-1 truncate text-xs leading-5 text-subtle">Metered BCU fee this period. The headline meter.</p>
          </div>
          <div className="overflow-hidden rounded-md border border-line bg-background/50 p-4">
            <div className="flex items-center gap-2">
              <Receipt size={16} weight="duotone" className="text-muted" />
              <p className="truncate text-xs text-muted">Customer bill</p>
            </div>
            <p className="mt-1.5 truncate font-mono text-2xl font-semibold tabular text-foreground">{usd(customerBill)}</p>
            <p className="mt-1 truncate text-xs leading-5 text-subtle">Pass-through + BCU + premium + value share.</p>
          </div>
        </div>

        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
          <Metric label="Gross billings" value={usdOr(grossBillings)} detail="All revenue components" />
          <Metric label="Net revenue" value={usdOr(netRevenue)} detail="Gross minus pass-through" tone="good" />
          <Metric label="$/MTok" value={pricePerMtok(effectivePrice, totalTokens)} detail="Effective customer price" />
          <Metric label="Pass-through" value={usdOr(passThrough)} detail="Provider cost relayed" />
          <Metric label="Platform fee" value={usdOr(platformFee)} detail="Recurring subscription" />
          <Metric label="Premium plus value share" value={usdOr(premium + valueShare)} detail="Spread plus savings rider" />
        </div>

        <ConfidenceSplitBar split={split} />
      </div>
    </Panel>
  );
}
