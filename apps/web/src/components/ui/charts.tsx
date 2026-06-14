"use client";

import type { ReactNode } from "react";
import {
  Area,
  Bar,
  CartesianGrid,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

// Series color is a semantic index into the chart ramp: 1 = accent (the highlighted series),
// 2 = positive, 3-6 = neutral grays. Status hues live in their own tokens, never in a generic
// comparison series, so a chart color always means the same thing as everywhere else.
export type ChartSeries = {
  key: string;
  name: string;
  color: 1 | 2 | 3 | 4 | 5 | 6;
  kind?: "area" | "line" | "bar";
  stackId?: string;
  dashed?: boolean;
};

type Datum = Record<string, string | number>;

const color = (n: ChartSeries["color"]) => `var(--chart-${n})`;

function ChartTooltip({
  active,
  payload,
  label,
  valueFormatter,
}: {
  active?: boolean;
  payload?: { name?: string; value?: number | string; color?: string }[];
  label?: string | number;
  valueFormatter: (value: number) => string;
}) {
  if (!active || !payload?.length) return null;
  // Overlay sits on the shared overlay surface + elevation token (not a second surface ladder),
  // so the most-elevated element actually reads elevated in both themes.
  return (
    <div className="rounded-[var(--radius-control)] border border-line bg-panel-strong px-3 py-2 shadow-[var(--shadow-2)]">
      <p className="font-mono text-xs text-muted tabular">{label}</p>
      <div className="mt-1.5 grid gap-1">
        {payload.map((entry) => (
          <p key={entry.name} className="flex items-center gap-2 text-xs text-muted">
            <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: entry.color }} />
            <span className="min-w-0 truncate">{entry.name}</span>
            <span className="ml-auto font-mono font-semibold tabular text-foreground">
              {valueFormatter(Number(entry.value ?? 0))}
            </span>
          </p>
        ))}
      </div>
    </div>
  );
}

export function TrendChart({
  data,
  xKey,
  series,
  valueFormatter,
  height = 240,
}: {
  data: Datum[];
  xKey: string;
  series: ChartSeries[];
  valueFormatter: (value: number) => string;
  height?: number;
}) {
  return (
    <div className="w-full min-w-0">
      {series.length > 1 ? (
        <div className="mb-3 flex flex-wrap items-center gap-x-4 gap-y-1.5">
          {series.map((entry) => (
            <span key={entry.key} className="inline-flex items-center gap-1.5 text-xs text-muted">
              <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: color(entry.color) }} />
              {entry.name}
            </span>
          ))}
        </div>
      ) : null}
      <div style={{ height }} className="w-full min-w-0">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={data} margin={{ top: 6, right: 8, bottom: 0, left: 4 }}>
            <CartesianGrid stroke="var(--line)" strokeOpacity={0.6} vertical={false} />
            <XAxis
              dataKey={xKey}
              tick={{ fill: "var(--muted)", fontSize: 12 }}
              tickLine={false}
              axisLine={{ stroke: "var(--line)" }}
              minTickGap={24}
            />
            <YAxis
              tick={{ fill: "var(--muted)", fontSize: 12 }}
              tickLine={false}
              axisLine={false}
              width={52}
              tickFormatter={(value: number) => valueFormatter(value)}
            />
            <Tooltip content={<ChartTooltip valueFormatter={valueFormatter} />} cursor={{ stroke: "var(--line)" }} />
            {series.map((entry) => {
              if (entry.kind === "bar") {
                // Square tops at full opacity — no rounded translucent bars (lower data-ink).
                return (
                  <Bar
                    key={entry.key}
                    dataKey={entry.key}
                    name={entry.name}
                    stackId={entry.stackId}
                    fill={color(entry.color)}
                    maxBarSize={26}
                  />
                );
              }
              if (entry.kind === "line") {
                // Solid by default; dashed only when explicitly a reference/projection line.
                return (
                  <Line
                    key={entry.key}
                    type="monotone"
                    dataKey={entry.key}
                    name={entry.name}
                    stroke={color(entry.color)}
                    strokeWidth={2}
                    strokeDasharray={entry.dashed ? "5 4" : undefined}
                    dot={false}
                    activeDot={{ r: 3 }}
                  />
                );
              }
              return (
                <Area
                  key={entry.key}
                  type="monotone"
                  dataKey={entry.key}
                  name={entry.name}
                  stackId={entry.stackId}
                  stroke={color(entry.color)}
                  strokeWidth={1.6}
                  fill={color(entry.color)}
                  fillOpacity={0.18}
                />
              );
            })}
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

export function ChartBlock({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="min-w-0 rounded-[var(--radius-control)] border border-line bg-background/45 p-4">
      <p className="eyebrow">{title}</p>
      <div className="mt-3 min-w-0">{children}</div>
    </div>
  );
}
