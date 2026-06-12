"use client";

import type { ReactNode } from "react";
import {
  Area,
  Bar,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export type ChartSeries = {
  key: string;
  name: string;
  color: 1 | 2 | 3 | 4 | 5 | 6;
  kind?: "area" | "line" | "bar";
  stackId?: string;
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
  return (
    <div className="rounded-md border border-line bg-surface-2 px-3 py-2 shadow-[0_18px_50px_-40px_hsl(var(--shadow-hue))]">
      <p className="font-mono text-xs text-text-3">{label}</p>
      <div className="mt-1.5 grid gap-1">
        {payload.map((entry) => (
          <p key={entry.name} className="flex items-center gap-2 text-xs text-text-2">
            <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: entry.color }} />
            <span className="min-w-0 truncate">{entry.name}</span>
            <span className="ml-auto font-mono font-semibold tabular text-text-1">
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
    <div style={{ height }} className="w-full min-w-0">
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart data={data} margin={{ top: 6, right: 8, bottom: 0, left: 4 }}>
          <CartesianGrid stroke="var(--line)" strokeOpacity={0.6} vertical={false} />
          <XAxis
            dataKey={xKey}
            tick={{ fill: "var(--subtle)", fontSize: 11 }}
            tickLine={false}
            axisLine={{ stroke: "var(--line)" }}
            minTickGap={24}
          />
          <YAxis
            tick={{ fill: "var(--subtle)", fontSize: 11 }}
            tickLine={false}
            axisLine={false}
            width={52}
            tickFormatter={(value: number) => valueFormatter(value)}
          />
          <Tooltip content={<ChartTooltip valueFormatter={valueFormatter} />} cursor={{ stroke: "var(--line)" }} />
          <Legend
            iconType="circle"
            iconSize={7}
            wrapperStyle={{ fontSize: 11, color: "var(--muted)" }}
          />
          {series.map((entry) => {
            if (entry.kind === "bar") {
              return (
                <Bar
                  key={entry.key}
                  dataKey={entry.key}
                  name={entry.name}
                  stackId={entry.stackId}
                  fill={color(entry.color)}
                  fillOpacity={0.78}
                  radius={[3, 3, 0, 0]}
                  maxBarSize={26}
                />
              );
            }
            if (entry.kind === "line") {
              return (
                <Line
                  key={entry.key}
                  type="monotone"
                  dataKey={entry.key}
                  name={entry.name}
                  stroke={color(entry.color)}
                  strokeWidth={2}
                  strokeDasharray="5 4"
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
                fillOpacity={0.22}
              />
            );
          })}
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}

export function ChartBlock({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="min-w-0 rounded-md border border-line bg-background/45 p-4">
      <p className="eyebrow">{title}</p>
      <div className="mt-3 min-w-0">{children}</div>
    </div>
  );
}
