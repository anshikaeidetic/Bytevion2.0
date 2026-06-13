"use client";

import { type ComponentType, useEffect, useState } from "react";
import clsx from "clsx";
import { ArrowsClockwise, ShieldCheck, TrendDown, type IconProps } from "@phosphor-icons/react";
import { currency, percent } from "@/lib/format";

// "Live · updated 4s ago" — a self-ticking freshness badge. The dot breathes while a
// refresh is in flight so the cockpit always reads as live, not a frozen snapshot.
export function LiveBadge({ lastUpdated, loading }: { lastUpdated: number | null; loading: boolean }) {
  // The clock ticks in an interval (Date.now() off the render path); seconds derive from state.
  const [now, setNow] = useState(0);
  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, []);
  const seconds = lastUpdated === null || now === 0 ? null : Math.max(0, Math.round((now - lastUpdated) / 1000));
  const label =
    lastUpdated === null
      ? loading
        ? "syncing"
        : "—"
      : seconds === null
        ? "just now"
        : seconds < 2
          ? "just now"
          : seconds < 60
            ? `${seconds}s ago`
            : `${Math.round(seconds / 60)}m ago`;
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full border border-line bg-panel/80 px-2.5 py-1 text-xs font-medium text-muted">
      <span className={clsx("h-1.5 w-1.5 rounded-full breathe", loading ? "bg-caution" : "bg-positive")} />
      Live<span className="text-subtle">· {label}</span>
    </span>
  );
}

export function RefreshButton({ onClick, loading }: { onClick: () => void; loading: boolean }) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-label="Refresh now"
      className="focus-ring flex h-9 w-9 items-center justify-center rounded-md border border-line bg-panel text-muted transition duration-200 hover:border-accent/60 hover:text-accent"
    >
      <ArrowsClockwise size={16} weight="bold" className={clsx(loading && "animate-spin")} />
    </button>
  );
}

function ProofChip({ verified }: { verified: boolean }) {
  return (
    <span
      className={clsx(
        "inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[0.65rem] font-semibold uppercase tracking-wide",
        verified ? "bg-positive-soft text-positive" : "bg-accent-soft text-accent",
      )}
    >
      <ShieldCheck size={11} weight="fill" />
      {verified ? "Verified" : "Measured"}
    </span>
  );
}

// The hero money story: signed savings as the focal number, with the reconciliation
// invariant (Byte cost + savings == would-have-paid) drawn as one bar so the proof is
// visual, not just a row of figures.
export function HeroValue({
  raw,
  byte,
  savings,
  savingsPct,
  requests,
  verified,
  loading,
}: {
  raw: number;
  byte: number;
  savings: number;
  savingsPct: number;
  requests: number;
  verified: boolean;
  loading: boolean;
}) {
  const bytePct = raw > 0 ? Math.min(100, Math.max(0, (byte / raw) * 100)) : 100;
  const savePct = raw > 0 ? Math.min(100, Math.max(0, (savings / raw) * 100)) : 0;
  const positive = savings >= 0;

  return (
    <section className="surface-in relative overflow-hidden rounded-2xl border border-line bg-gradient-to-br from-panel via-panel to-accent-soft/40 p-6 shadow-[0_30px_80px_-60px_hsl(var(--shadow-hue))] sm:p-7">
      <div className="pointer-events-none absolute -right-20 -top-24 h-64 w-64 rounded-full bg-accent/10 blur-3xl" aria-hidden />
      <div className="relative grid gap-7 lg:grid-cols-[minmax(0,0.85fr)_minmax(0,1fr)] lg:items-center lg:gap-10">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <p className="eyebrow">Signed savings</p>
            <ProofChip verified={verified} />
          </div>
          {loading ? (
            <div className="mt-3 h-12 w-44 rounded-md shimmer" />
          ) : (
            <p className="mt-2 truncate font-mono text-[2.6rem] font-semibold leading-none tracking-tight text-foreground sm:text-5xl">
              {currency(savings, savings !== 0 && Math.abs(savings) < 1 ? 4 : 2)}
            </p>
          )}
          <p
            className={clsx(
              "mt-3 inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-semibold",
              positive ? "bg-positive-soft text-positive" : "bg-negative-soft text-negative",
            )}
          >
            <TrendDown size={13} weight="bold" className={clsx(!positive && "rotate-180")} />
            {percent(Math.abs(savingsPct) / 100)} {positive ? "below would-have-paid" : "above baseline"}
          </p>
          <p className="mt-4 max-w-[42ch] text-sm leading-6 text-muted">
            Direct-baseline counterfactual across {requests.toLocaleString()} requests. Proof only — never billed.
          </p>
        </div>

        <div className="grid min-w-0 gap-4">
          <div>
            <div className="mb-2 flex items-center justify-between text-xs text-muted">
              <span>What you actually paid</span>
              <span className="font-mono tabular text-foreground">would have paid {currency(raw, 2)}</span>
            </div>
            <div className="flex h-3.5 w-full overflow-hidden rounded-full bg-surface-3">
              <div className="h-full bg-accent transition-[width] duration-700 ease-out" style={{ width: `${bytePct}%` }} />
              <div className="h-full bg-positive transition-[width] duration-700 ease-out" style={{ width: `${savePct}%` }} />
            </div>
            <div className="mt-2.5 flex flex-wrap gap-x-5 gap-y-1 text-xs">
              <span className="inline-flex items-center gap-1.5 text-muted">
                <span className="h-2 w-2 rounded-full bg-accent" /> Byte cost
                <span className="font-mono tabular font-medium text-foreground">{currency(byte, 2)}</span>
              </span>
              <span className="inline-flex items-center gap-1.5 text-muted">
                <span className="h-2 w-2 rounded-full bg-positive" /> Saved
                <span className="font-mono tabular font-medium text-foreground">{currency(savings, 2)}</span>
              </span>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}

// A primary KPI tile: icon + label + a large monospace figure + one supporting line.
export function StatTile({
  icon: Icon,
  label,
  value,
  sub,
  tone = "neutral",
  loading = false,
}: {
  icon: ComponentType<IconProps>;
  label: string;
  value: string;
  sub?: string;
  tone?: "neutral" | "good" | "warn" | "bad" | "accent";
  loading?: boolean;
}) {
  return (
    <div className="surface-in rounded-xl border border-line bg-panel/90 p-4 transition duration-200 hover:border-accent/40">
      <div className="flex items-center gap-2 text-muted">
        <Icon size={15} weight="duotone" className="shrink-0 text-accent" />
        <p className="truncate text-xs font-medium">{label}</p>
      </div>
      {loading ? (
        <div className="mt-2.5 h-7 w-20 rounded shimmer" />
      ) : (
        <p
          className={clsx(
            "mt-2 truncate font-mono text-2xl font-semibold tabular tracking-tight",
            tone === "good" && "text-positive",
            tone === "warn" && "text-caution",
            tone === "bad" && "text-negative",
            tone === "accent" && "text-accent",
            tone === "neutral" && "text-foreground",
          )}
        >
          {value}
        </p>
      )}
      {sub ? <p className="mt-1 truncate text-xs text-subtle">{sub}</p> : null}
    </div>
  );
}

// Where the savings come from: each same-model channel as a proportional bar against the
// largest absolute channel, signed (a negative channel reads honestly in the negative tone).
export function SavingsChannels({
  channels,
}: {
  channels: { label: string; value: number; hint: string }[];
}) {
  const maxAbs = Math.max(1e-12, ...channels.map((c) => Math.abs(c.value)));
  return (
    <div className="grid gap-3">
      {channels.map((channel) => {
        const width = Math.min(100, (Math.abs(channel.value) / maxAbs) * 100);
        const positive = channel.value >= 0;
        return (
          <div key={channel.label} className="grid gap-1.5">
            <div className="flex items-baseline justify-between gap-3">
              <span className="truncate text-sm font-medium text-foreground">{channel.label}</span>
              <span className={clsx("shrink-0 font-mono text-sm tabular font-semibold", positive ? "text-foreground" : "text-negative")}>
                {currency(channel.value, Math.abs(channel.value) < 1 ? 4 : 2)}
              </span>
            </div>
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-surface-3">
              <div
                className={clsx("h-full rounded-full transition-[width] duration-700 ease-out", positive ? "bg-accent" : "bg-negative")}
                style={{ width: `${width}%` }}
              />
            </div>
            <p className="text-xs text-subtle">{channel.hint}</p>
          </div>
        );
      })}
    </div>
  );
}
