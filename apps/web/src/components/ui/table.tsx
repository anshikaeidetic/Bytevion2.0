"use client";

import type { KeyboardEvent, ReactNode } from "react";
import clsx from "clsx";
import { EmptyState } from "./panel";
import { StatusPill, type StatusValue } from "./status";

export type Column<T> = {
  key: string;
  header: string;
  render: (row: T) => ReactNode;
  align?: "left" | "right";
};
// Kept as an alias so existing TraceColumn imports keep compiling against the one column type.
export type TraceColumn<T> = Column<T>;

// One dense-table min-width: every record table (keys, models, setup, requests, mcp, revenue)
// shares the same horizontal floor so they read as one component, never two thresholds.
const TABLE_MIN_WIDTH = "min-w-[680px]";

// Structure-matched skeleton: N rows × the real column count so a loading table resolves into
// the same grid with no layout shift, instead of an EmptyState flashing "no records" mid-fetch.
function TableSkeleton({ columnCount, rows = 5 }: { columnCount: number; rows?: number }) {
  return (
    <tbody className="divide-y divide-line/70">
      {Array.from({ length: rows }).map((_, rowIndex) => (
        <tr key={rowIndex}>
          {Array.from({ length: columnCount }).map((__, colIndex) => (
            <td key={colIndex} className="px-3 py-2.5">
              <span className={clsx("block h-3.5 rounded-[var(--radius-chip)] shimmer", colIndex === 0 ? "w-32" : "w-16")} />
            </td>
          ))}
        </tr>
      ))}
    </tbody>
  );
}

// ONE table primitive. Static record tables pass only rows/columns; an interactive log passes
// rowKey/selectedKey/onRowClick to make rows real keyboard-operable controls with a selected
// state. Header, body surface, separators, hover, min-width, and numeric alignment are identical
// across every caller — no second variant to drift against.
export function DataTable<T>({
  rows,
  columns,
  empty,
  emptyTitle = "No records yet",
  emptyAction,
  loading = false,
  rowKey,
  selectedKey,
  onRowClick,
}: {
  rows: T[];
  columns: Column<T>[];
  empty: string;
  emptyTitle?: string;
  emptyAction?: ReactNode;
  loading?: boolean;
  rowKey?: (row: T, index: number) => string;
  selectedKey?: string | null;
  onRowClick?: (row: T) => void;
}) {
  if (!loading && rows.length === 0) {
    return <EmptyState title={emptyTitle} body={empty} action={emptyAction} />;
  }
  const interactive = Boolean(onRowClick);
  const activate = (row: T) => (event: KeyboardEvent<HTMLTableRowElement>) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      onRowClick?.(row);
    }
  };
  return (
    <div className="overflow-hidden rounded-[var(--radius-surface)] border border-line bg-panel/45">
      <div className={clsx("overflow-x-auto scrollbar-thin")}>
        <table className={clsx("w-full border-collapse text-left text-sm", TABLE_MIN_WIDTH)}>
          <thead className="bg-background/65 text-xs text-muted">
            <tr>
              {columns.map((column) => (
                <th key={column.key} className={clsx("border-b border-line px-3 py-2.5 font-medium", column.align === "right" && "text-right")}>
                  {column.header}
                </th>
              ))}
            </tr>
          </thead>
          {loading ? (
            <TableSkeleton columnCount={columns.length} />
          ) : (
            <tbody className="divide-y divide-line/70">
              {rows.map((row, index) => {
                const key = rowKey?.(row, index) ?? String(index);
                const selected = selectedKey === key;
                return (
                  <tr
                    key={key}
                    onClick={interactive ? () => onRowClick?.(row) : undefined}
                    onKeyDown={interactive ? activate(row) : undefined}
                    role={interactive ? "button" : undefined}
                    tabIndex={interactive ? 0 : undefined}
                    aria-selected={interactive ? selected : undefined}
                    className={clsx(
                      "transition-colors duration-150",
                      interactive && "focus-ring cursor-pointer hover:bg-panel-strong",
                      selected && "bg-accent-soft",
                    )}
                  >
                    {columns.map((column, colIndex) => (
                      <td
                        key={column.key}
                        className={clsx(
                          "max-w-[24rem] px-3 py-2.5 align-top text-muted",
                          column.align === "right" && "text-right font-mono tabular",
                          // Accent left-rule on the selected row's first cell (border, not a pseudo,
                          // so it is robust across table layout quirks).
                          colIndex === 0 && (selected ? "border-l-2 border-accent" : interactive ? "border-l-2 border-transparent" : undefined),
                        )}
                      >
                        {column.render(row)}
                      </td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          )}
        </table>
      </div>
    </div>
  );
}

// TraceTable is the same primitive — kept as a named export so the request log and other
// interactive callers read intent-fully and existing imports keep working.
export const TraceTable = DataTable;

export function SignalRow({
  label,
  value,
  detail,
  status,
  action,
  mono = false,
}: {
  label: string;
  value?: ReactNode;
  detail?: string;
  status?: StatusValue;
  action?: ReactNode;
  // Numeric values stay mono + tabular so digits column-align; word values (plan, workspace
  // name, "JSON") render in the body sans face — prose is never typeset as code.
  mono?: boolean;
}) {
  return (
    <div className="grid gap-3 border-b border-line/70 px-1 py-3 last:border-b-0 sm:grid-cols-[minmax(0,1fr)_auto] sm:items-center">
      <div className="min-w-0">
        <p className="text-sm font-medium tracking-tight text-foreground">{label}</p>
        {detail ? <p className="mt-0.5 text-xs leading-5 text-muted">{detail}</p> : null}
      </div>
      <div className="flex flex-wrap items-center gap-2 sm:justify-end">
        {value ? (
          <span className={clsx("text-right text-sm font-semibold text-foreground", mono ? "font-mono tabular" : "tracking-tight")}>{value}</span>
        ) : null}
        {status !== undefined ? <StatusPill status={status} /> : null}
        {action}
      </div>
    </div>
  );
}
