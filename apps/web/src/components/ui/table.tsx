"use client";

import type { ReactNode } from "react";
import clsx from "clsx";
import { EmptyState } from "./panel";
import { StatusPill, type StatusValue } from "./status";

export function DataTable<T>({
  rows,
  columns,
  empty,
}: {
  rows: T[];
  columns: { key: string; header: string; render: (row: T) => ReactNode }[];
  empty: string;
}) {
  if (rows.length === 0) {
    return <EmptyState title="No records yet" body={empty} />;
  }
  return (
    <div className="overflow-hidden rounded-lg border border-line bg-panel/70">
      <div className="overflow-x-auto scrollbar-thin">
        <table className="w-full min-w-[720px] border-collapse text-left text-sm">
          <thead className="bg-panel-strong text-xs text-muted">
            <tr>
              {columns.map((column) => (
                <th key={column.key} className="border-b border-line px-3 py-2.5 font-medium">
                  {column.header}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, index) => (
              <tr key={index} className="border-b border-line/70 transition duration-150 hover:bg-accent-soft/40 last:border-0">
                {columns.map((column) => (
                  <td key={column.key} className="max-w-[24rem] px-3 py-2.5 align-top text-muted">
                    {column.render(row)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export type TraceColumn<T> = {
  key: string;
  header: string;
  render: (row: T) => ReactNode;
  align?: "left" | "right";
};

export function TraceTable<T>({
  rows,
  columns,
  empty,
  rowKey,
  selectedKey,
  onRowClick,
}: {
  rows: T[];
  columns: TraceColumn<T>[];
  empty: string;
  rowKey?: (row: T, index: number) => string;
  selectedKey?: string | null;
  onRowClick?: (row: T) => void;
}) {
  if (rows.length === 0) {
    return <EmptyState title="No records yet" body={empty} />;
  }
  return (
    <div className="overflow-hidden rounded-lg border border-line bg-panel/45">
      <div className="overflow-x-auto scrollbar-thin">
        <table className="w-full min-w-[720px] border-collapse text-left text-sm">
          <thead className="bg-background/65 text-xs text-muted">
            <tr>
              {columns.map((column) => (
                <th key={column.key} className={clsx("border-b border-line px-3 py-2.5 font-medium", column.align === "right" && "text-right")}>
                  {column.header}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-line/70">
            {rows.map((row, index) => {
              const key = rowKey?.(row, index) ?? String(index);
              const selected = selectedKey === key;
              return (
                <tr
                  key={key}
                  onClick={onRowClick ? () => onRowClick(row) : undefined}
                  className={clsx(
                    "transition duration-150",
                    onRowClick && "cursor-pointer hover:bg-accent-soft/40",
                    selected && "bg-accent-soft/70",
                  )}
                >
                  {columns.map((column) => (
                    <td key={column.key} className={clsx("max-w-[24rem] px-3 py-2.5 align-top text-muted", column.align === "right" && "text-right font-mono tabular")}>
                      {column.render(row)}
                    </td>
                  ))}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function SignalRow({
  label,
  value,
  detail,
  status,
  action,
}: {
  label: string;
  value?: ReactNode;
  detail?: string;
  status?: StatusValue;
  action?: ReactNode;
}) {
  return (
    <div className="grid gap-3 border-b border-line/70 px-1 py-3 last:border-b-0 sm:grid-cols-[minmax(0,1fr)_auto] sm:items-center">
      <div className="min-w-0">
        <p className="text-sm font-medium tracking-tight text-foreground">{label}</p>
        {detail ? <p className="mt-0.5 text-xs leading-5 text-muted">{detail}</p> : null}
      </div>
      <div className="flex flex-wrap items-center gap-2 sm:justify-end">
        {value ? <span className="text-right font-mono text-sm font-semibold tabular text-foreground">{value}</span> : null}
        {status !== undefined ? <StatusPill status={status} /> : null}
        {action}
      </div>
    </div>
  );
}
