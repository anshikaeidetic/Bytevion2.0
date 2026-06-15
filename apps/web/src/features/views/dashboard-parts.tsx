"use client";

import { type ComponentType, useEffect, useState } from "react";
import clsx from "clsx";
import { ArrowsClockwise, ShieldCheck, TrendDown, type IconProps } from "@/components/ui/icon";
import { IconButton } from "@/components/ui/primitives";
import { EMPTY, currency, percent } from "@/lib/format";

// Self-ticking freshness badge. The dot breathes while a refresh is in flight so the
// view always reads as live, not a frozen snapshot.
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
        : EMPTY
      : seconds === null
        ? "just now"
        : seconds < 2
          ? "just now"
          : seconds < 60
            ? `${seconds}s ago`
            : `${Math.round(seconds / 60)}m ago`;
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full border border-line bg-panel px-2.5 py-1 text-xs font-medium text-muted">
      <span className={clsx("h-1.5 w-1.5 rounded-full breathe", loading ? "bg-caution" : "bg-positive")} />
      Live <span className="text-subtle">· {label}</span>
    </span>
  );
}

export function RefreshButton({ onClick, loading }: { onClick: () => void; loading: boolean }) {
  return (
    <IconButton onClick={onClick} aria-label="Refresh now">
      <ArrowsClockwise size={16} weight="bold" className={clsx(loading && "animate-spin")} />
    </IconButton>
  );
}

// Confidence label, not decoration: green once savings are verified, neutral while still
// only measured. Never blue; blue is reserved for actions and navigation.
function ProofChip({ verified }: { verified: boolean }) {
  return (
    <span
      className={clsx(
        "inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[0.65rem] font-semibold uppercase tracking-wide",
        verified ? "bg-positive-soft text-positive" : "bg-panel-strong text-muted",
      )}
    >
      <ShieldCheck size={11} weight="fill" />
      {verified ? "Verified" : "Measured"}
    </span>
  );
}

// The hero money story: signed savings as the focal number (green when it's a real saving,
// neutral when there is nothing to claim yet), with the reconciliation invariant
// (Byte cost plus savings equals would-have-paid) drawn as one bar so the proof is visual.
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
  const noTraffic = requests <= 0 && raw <= 0;
  const realWin = savings >= 0.005;
  const realLoss = savings <= -0.005;
  // Traffic exists but savings round to zero: there is no claim to make, so do not headline a
  // hollow $0.00 at "0.0% below would-have-paid".
  const noSavings = !noTraffic && !realWin && !realLoss;
  const blank = noTraffic || noSavings;
  // The reconciliation bar only means something with a real cost basis; below half a cent it
  // reads as $0.00 across every figure.
  const showBar = raw >= 0.005;

  return (
    <section className="surface-in rounded-2xl border border-line bg-panel p-6 shadow-sm sm:p-7">
      <div className={clsx("grid gap-7 lg:items-center lg:gap-10", showBar && "lg:grid-cols-[minmax(0,0.85fr)_minmax(0,1fr)]")}>
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <p className="eyebrow">Signed savings</p>
            {blank ? null : <ProofChip verified={verified} />}
          </div>
          {loading ? (
            <div className="mt-3 h-12 w-44 rounded-md shimmer" />
          ) : blank ? (
            <p className="mt-2 font-mono text-[2.6rem] font-semibold leading-none tracking-tight text-subtle sm:text-5xl">{EMPTY}</p>
          ) : (
            <p
              className={clsx(
                "mt-2 truncate font-mono text-[2.6rem] font-semibold leading-none tracking-tight sm:text-5xl",
                realWin ? "text-positive" : "text-foreground",
              )}
            >
              {currency(savings, Math.abs(savings) < 1 ? 4 : 2)}
            </p>
          )}
          {noTraffic ? (
            <p className="mt-4 max-w-[44ch] text-sm leading-6 text-muted">
              No traffic yet. Run a compare or send a request and signed savings appear here. Proof only, never billed.
            </p>
          ) : noSavings ? (
            <p className="mt-4 max-w-[46ch] text-sm leading-6 text-muted">
              No savings to claim across {requests.toLocaleString()} requests yet. Proof only, never billed.
            </p>
          ) : (
            <>
              <p
                className={clsx(
                  "mt-3 inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-semibold",
                  realWin ? "bg-positive-soft text-positive" : "bg-negative-soft text-negative",
                )}
              >
                <TrendDown size={13} weight="bold" className={clsx(realLoss && "rotate-180")} />
                {percent(Math.abs(savingsPct) / 100)} {realLoss ? "above baseline" : "below would-have-paid"}
              </p>
              <p className="mt-4 max-w-[42ch] text-sm leading-6 text-muted">
                Direct-baseline counterfactual across {requests.toLocaleString()} requests. Proof only, never billed.
              </p>
            </>
          )}
        </div>

        {showBar ? (
        <div className="grid min-w-0 gap-4">
          <div>
            <div className="mb-2 flex items-center justify-between text-xs text-muted">
              <span>What you actually paid</span>
              <span className="font-mono tabular text-foreground">would have paid {currency(raw, 2)}</span>
            </div>
            <div className="flex h-3 w-full overflow-hidden rounded-full bg-surface-3">
              <div className="h-full bg-foreground/55 transition-[width] duration-700 ease-out" style={{ width: `${bytePct}%` }} />
              <div className="h-full bg-positive transition-[width] duration-700 ease-out" style={{ width: `${savePct}%` }} />
            </div>
            <div className="mt-2.5 flex flex-wrap gap-x-5 gap-y-1 text-xs">
              <span className="inline-flex items-center gap-1.5 text-muted">
                <span className="h-2 w-2 rounded-full bg-foreground/55" /> Byte cost
                <span className="font-mono tabular font-medium text-foreground">{currency(byte, 2)}</span>
              </span>
              <span className="inline-flex items-center gap-1.5 text-muted">
                <span className="h-2 w-2 rounded-full bg-positive" /> Saved
                <span className="font-mono tabular font-medium text-foreground">{currency(savings, 2)}</span>
              </span>
            </div>
          </div>
        </div>
        ) : null}
      </div>
    </section>
  );
}

// A primary KPI tile: figure stays neutral; tone lifts to green/amber/red only when the
// number itself carries good/caution/bad meaning.
export function StatTile({
  icon: Icon,
  label,
  value,
  sub,
  tone = "neutral",
  loading = false,
  className,
}: {
  icon: ComponentType<IconProps>;
  label: string;
  value: string;
  sub?: string;
  tone?: "neutral" | "good" | "warn" | "bad";
  loading?: boolean;
  className?: string;
}) {
  return (
    <div className={clsx("surface-in rounded-xl border border-line bg-panel p-4 transition-colors duration-150 hover:border-line/60 hover:bg-panel-strong", className)}>
      <div className="flex items-center gap-2 text-subtle">
        <Icon size={15} weight="regular" className="shrink-0" />
        <p className="truncate text-xs font-medium text-muted">{label}</p>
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
// largest absolute channel. A saving reads green; a negative channel reads in the negative tone.
export function SavingsChannels({
  channels,
  loading = false,
  hasData = true,
}: {
  channels: { label: string; value: number; hint: string }[];
  loading?: boolean;
  hasData?: boolean;
}) {
  const maxAbs = Math.max(1e-12, ...channels.map((c) => Math.abs(c.value)));
  return (
    <div className="grid gap-3">
      {channels.map((channel) => {
        const width = hasData && !loading ? Math.min(100, (Math.abs(channel.value) / maxAbs) * 100) : 0;
        const positive = channel.value >= 0;
        return (
          <div key={channel.label} className="grid gap-1.5">
            <div className="flex items-baseline justify-between gap-3">
              <span className="truncate text-sm font-medium text-foreground">{channel.label}</span>
              {loading ? (
                <span className="h-4 w-14 shrink-0 rounded shimmer" />
              ) : (
                <span className={clsx("shrink-0 font-mono text-sm tabular font-semibold", hasData && !positive ? "text-negative" : "text-foreground")}>
                  {hasData ? currency(channel.value, Math.abs(channel.value) < 1 ? 4 : 2) : EMPTY}
                </span>
              )}
            </div>
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-surface-3">
              <div
                className={clsx("h-full rounded-full transition-[width] duration-700 ease-out", positive ? "bg-positive" : "bg-negative")}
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
