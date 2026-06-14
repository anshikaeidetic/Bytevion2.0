"use client";

import { type ComponentType, type ReactNode, useEffect, useState } from "react";
import clsx from "clsx";
import { ArrowsClockwise, ICON, type IconProps, ShieldCheck, TrendDown } from "@/components/ui/icon";
import { Button, IconButton, InlineError } from "@/components/ui/primitives";
import { currency, percent } from "@/lib/format";

// error message (role=alert) + retry; caller passes its refresh/reload
export function ErrorRetry({ message, onRetry }: { message: string | null; onRetry: () => void }) {
  if (!message) return null;
  return (
    <div className="grid gap-2">
      <InlineError message={message} />
      <div>
        <Button variant="outline" size="minor" onClick={onRetry}>
          <ArrowsClockwise size={ICON.sm} weight="bold" />
          Try again
        </Button>
      </div>
    </div>
  );
}

// shared headline size for dashboard / operations / mcp hero
const HERO_DISPLAY = "display text-[1.625rem] font-bold leading-tight tracking-tight sm:text-[1.75rem]";

// self-ticking freshness badge; dot animates only while a refresh is in flight, aria-hidden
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
    <span className="inline-flex items-center gap-1.5 rounded-full border border-line bg-panel px-2.5 py-1 text-xs font-medium text-muted">
      <span aria-hidden className={clsx("h-1.5 w-1.5 rounded-full", loading ? "bg-accent breathe" : "bg-positive")} />
      Live <span className="tabular text-subtle">· {label}</span>
    </span>
  );
}

export function RefreshButton({ onClick, loading }: { onClick: () => void; loading: boolean }) {
  return (
    <IconButton onClick={onClick} aria-label="Refresh now">
      <ArrowsClockwise size={ICON.md} weight="bold" className={clsx(loading && "spin")} />
    </IconButton>
  );
}

// shared hero shell for dashboard / operations / mcp; items-start so headline and metrics share a baseline
export function CockpitHero({ eyebrow, lead, aside }: { eyebrow: string; lead: ReactNode; aside: ReactNode }) {
  return (
    <section className="overflow-hidden rounded-[var(--radius-surface)] border border-line bg-panel p-4 shadow-[var(--shadow-1)] sm:p-5">
      <div className="grid gap-6 lg:grid-cols-[minmax(0,0.85fr)_minmax(0,1fr)] lg:items-start lg:gap-6">
        <div className="min-w-0">
          <p className="eyebrow">{eyebrow}</p>
          {lead}
        </div>
        <div className="min-w-0">{aside}</div>
      </div>
    </section>
  );
}

// confidence label: green once verified, neutral while only measured
function ProofChip({ verified }: { verified: boolean }) {
  return (
    <span
      className={clsx(
        "inline-flex items-center gap-1 rounded-[var(--radius-chip)] px-2 py-0.5 text-[0.65rem] font-semibold uppercase tracking-wide",
        verified ? "bg-positive-soft text-positive" : "bg-panel-strong text-muted",
      )}
    >
      <ShieldCheck size={ICON.xs} weight="fill" />
      {verified ? "Verified" : "Measured"}
    </span>
  );
}

// hero: signed savings + reconciliation bar (byte_cost + savings == would_have_paid)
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
  const bytePct = raw > 0 ? Math.min(100, Math.max(0, (byte / raw) * 100)) : 0;
  const savePct = raw > 0 ? Math.min(100, Math.max(0, (savings / raw) * 100)) : 0;
  const positive = savings > 0;
  // no traffic = no figure, not a misleading $0.00
  const noTraffic = raw <= 0 && requests <= 0;
  // sub-dollar savings get 4dp else 2dp; same policy for figure and legend
  const moneyDigits = savings !== 0 && Math.abs(savings) < 1 ? 4 : 2;
  const splitLabel = `Byte cost ${currency(byte, 2)} of would-have-paid ${currency(raw, 2)}; saved ${currency(savings, 2)}`;

  const lead = (
    <>
      <div className="mt-1 flex flex-wrap items-center gap-2">
        {noTraffic ? null : <ProofChip verified={verified} />}
      </div>
      {loading ? (
        <div className="mt-3 h-9 w-32 rounded-[var(--radius-control)] shimmer" />
      ) : noTraffic ? (
        <p aria-live="polite" className={clsx("mt-2 truncate tracking-tight text-subtle", HERO_DISPLAY)}>—</p>
      ) : (
        <p aria-live="polite" className={clsx("mt-2 truncate tabular tracking-tight", HERO_DISPLAY, positive ? "text-positive" : "text-foreground")}>
          {currency(savings, moneyDigits)}
        </p>
      )}
      {noTraffic ? (
        <p className="mt-4 max-w-[44ch] text-sm leading-6 text-muted">
          No traffic yet. Run a compare or send a request and signed savings appear here — proof only, never billed.
        </p>
      ) : (
        <>
          <p
            className={clsx(
              "mt-3 inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-semibold tabular",
              positive ? "bg-positive-soft text-positive" : savings < 0 ? "bg-negative-soft text-negative" : "bg-panel-strong text-muted",
            )}
          >
            <TrendDown size={ICON.sm} weight="bold" className={clsx(savings < 0 && "rotate-180")} />
            {percent(Math.abs(savingsPct) / 100)} {savings < 0 ? "above baseline" : "below would-have-paid"}
          </p>
          <p className="mt-4 max-w-[42ch] text-sm leading-6 text-muted">
            Direct-baseline counterfactual across <span className="tabular">{requests.toLocaleString()}</span> requests. Proof only — never billed.
          </p>
        </>
      )}
    </>
  );

  // gate the bar + legend behind real traffic too, so the em dash applies (no $0.00 bar)
  const aside = loading ? (
    <div className="grid gap-3">
      <div className="h-3 w-full rounded-full shimmer" />
      <div className="h-3 w-2/3 rounded-[var(--radius-chip)] shimmer" />
    </div>
  ) : noTraffic ? (
    <div className="rounded-[var(--radius-control)] border border-line bg-background/35 p-4">
      <p className="text-xs leading-5 text-muted">The cost-vs-savings reconciliation bar appears here once traffic is measured.</p>
    </div>
  ) : (
    <div>
      <div className="mb-2 flex items-center justify-between text-xs text-muted">
        <span>What you actually paid</span>
        <span className="tabular text-foreground">would have paid {currency(raw, 2)}</span>
      </div>
      {/* paid segment uses the neutral swatch so only the green savings fill is saturated */}
      <div role="img" aria-label={splitLabel} className="flex h-3 w-full overflow-hidden rounded-full bg-panel-strong">
        <div className="h-full bg-chart-neutral transition-[width] duration-700 ease-out" style={{ width: `${bytePct}%` }} />
        <div className="h-full bg-positive transition-[width] duration-700 ease-out" style={{ width: `${savePct}%` }} />
      </div>
      <div className="mt-2.5 flex flex-wrap gap-x-5 gap-y-1 text-xs">
        <span className="inline-flex items-center gap-1.5 text-muted">
          <span aria-hidden className="h-2 w-2 rounded-full bg-chart-neutral" /> Byte cost
          <span className="tabular font-medium text-foreground">{currency(byte, 2)}</span>
        </span>
        <span className="inline-flex items-center gap-1.5 text-muted">
          <span aria-hidden className="h-2 w-2 rounded-full bg-positive" /> Saved
          <span className="tabular font-medium text-foreground">{currency(savings, moneyDigits)}</span>
        </span>
      </div>
    </div>
  );

  return <CockpitHero eyebrow="Signed savings" lead={lead} aside={aside} />;
}

// KPI tile: icon + label + mono figure + sub-line. Figure neutral; tone only when the number means good/caution/bad. Non-interactive.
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
  tone?: "neutral" | "good" | "warn" | "bad";
  loading?: boolean;
}) {
  return (
    <div className="overflow-hidden rounded-[var(--radius-control)] border border-line bg-panel p-3">
      <div className="flex items-center gap-2 text-subtle">
        <Icon size={ICON.sm} weight="regular" className="shrink-0" />
        <p className="truncate text-xs font-medium text-muted">{label}</p>
      </div>
      {loading ? (
        <div className="mt-2 h-6 w-20 rounded-[var(--radius-chip)] shimmer" />
      ) : (
        <p
          className={clsx(
            "mt-2 truncate font-mono text-lg font-medium tabular tracking-tight",
            tone === "good" && "text-positive",
            tone === "warn" && "text-caution",
            tone === "bad" && "text-negative",
            tone === "neutral" && "text-foreground",
          )}
        >
          {value}
        </p>
      )}
      {/* sub-line is tabular so digit figures stay column-stable on each poll */}
      {sub ? <p className="mt-1 truncate text-xs tabular text-subtle">{sub}</p> : null}
    </div>
  );
}

// Focal counterpart to StatTile: the one lead metric per cluster carries weight via the strong
// surface + accent left edge + a larger figure, so its peers read as demoted. Icon optional
// (a duotone glyph for billing tiles, none for a label-only headline); `sub` takes a node so a
// detail line can wrap. The single lead-tile shell for dashboard, ops, mcp, revenue, and media.
export function LeadStat({
  icon: Icon,
  iconWeight = "regular",
  label,
  value,
  sub,
  tone = "neutral",
  loading = false,
  className,
}: {
  icon?: ComponentType<IconProps>;
  iconWeight?: IconProps["weight"];
  label: string;
  value: string;
  sub?: ReactNode;
  tone?: "neutral" | "good" | "warn" | "bad";
  loading?: boolean;
  className?: string;
}) {
  return (
    <div className={clsx("overflow-hidden rounded-[var(--radius-control)] border border-line border-l-2 border-l-accent bg-panel-strong p-3.5", className)}>
      <div className="flex items-center gap-2 text-muted">
        {Icon ? <Icon size={ICON.sm} weight={iconWeight} className="shrink-0" /> : null}
        <p className="truncate text-xs font-medium">{label}</p>
      </div>
      {loading ? (
        <div className="mt-2.5 h-8 w-28 rounded-[var(--radius-chip)] shimmer" />
      ) : (
        <p
          className={clsx(
            "mt-2 truncate font-mono text-2xl font-semibold tabular tracking-tight sm:text-[1.625rem]",
            tone === "good" && "text-positive",
            tone === "warn" && "text-caution",
            tone === "bad" && "text-negative",
            tone === "neutral" && "text-foreground",
          )}
        >
          {value}
        </p>
      )}
      {sub ? <p className="mt-1 truncate text-xs tabular text-subtle">{sub}</p> : null}
    </div>
  );
}

// skeleton matching a Metric tile's label+value positions so the grid resolves without shift
export function MetricSkeleton({ compact = false }: { compact?: boolean }) {
  return (
    <div className={clsx("overflow-hidden rounded-[var(--radius-control)] border border-line bg-background/50", compact ? "p-3" : "p-3.5")}>
      <div className="h-3 w-20 rounded-[var(--radius-chip)] shimmer" />
      <div className={clsx("mt-2 rounded-[var(--radius-chip)] shimmer", compact ? "h-4 w-12" : "h-5 w-16")} />
    </div>
  );
}

// each savings channel as a proportional bar vs the largest; saving green, negative in the negative tone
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
              <span className={clsx("shrink-0 font-mono text-sm tabular font-medium", positive ? "text-foreground" : "text-negative")}>
                {currency(channel.value, Math.abs(channel.value) < 1 ? 4 : 2)}
              </span>
            </div>
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-panel-strong">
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
