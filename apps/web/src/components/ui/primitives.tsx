"use client";

import type { ButtonHTMLAttributes, InputHTMLAttributes, ReactNode, SelectHTMLAttributes, TextareaHTMLAttributes } from "react";
import clsx from "clsx";
import { motion } from "framer-motion";
import type { HTMLMotionProps } from "framer-motion";
import { ArrowRight, CheckCircle, WarningCircle } from "@phosphor-icons/react";

type ButtonVariant = "solid" | "quiet" | "outline" | "danger";
type ButtonProps = Omit<HTMLMotionProps<"button">, "children"> & {
  children: ReactNode;
  variant?: ButtonVariant;
  busy?: boolean;
};

export function Button({
  className,
  variant = "solid",
  children,
  busy,
  ...props
}: ButtonProps) {
  return (
    <motion.button
      whileTap={{ scale: 0.985, y: 1 }}
      className={clsx(
        "focus-ring inline-flex min-h-9 min-w-0 max-w-full items-center justify-center gap-2 overflow-hidden rounded-md px-3.5 py-2 text-center font-mono text-xs font-semibold uppercase leading-4 tracking-[0.08em] whitespace-nowrap transition duration-200 disabled:opacity-45",
        variant === "solid" && "bg-foreground text-background shadow-[inset_0_1px_0_rgba(255,255,255,0.14)] hover:bg-accent",
        variant === "quiet" && "border border-line bg-panel-strong text-foreground hover:border-accent/50 hover:bg-accent-soft hover:text-accent",
        variant === "outline" && "border border-line bg-transparent text-foreground hover:border-accent/70 hover:bg-accent-soft",
        variant === "danger" && "border border-negative/30 bg-negative/10 text-negative hover:bg-negative/15",
        className,
      )}
      disabled={props.disabled || busy}
      {...props}
    >
      {busy ? <span className="h-2 w-2 rounded-full bg-current breathe" aria-hidden="true" /> : null}
      {children}
    </motion.button>
  );
}

export function IconButton({
  label,
  className,
  children,
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & { label: string; children: ReactNode }) {
  return (
    <button
      aria-label={label}
      title={label}
      className={clsx(
        "focus-ring inline-flex h-9 w-9 items-center justify-center rounded-md border border-line bg-panel text-muted transition duration-200 hover:border-accent/60 hover:bg-accent-soft hover:text-accent active:translate-y-px",
        className,
      )}
      {...props}
    >
      {children}
    </button>
  );
}

export function Field({
  label,
  helper,
  error,
  className,
  ...props
}: InputHTMLAttributes<HTMLInputElement> & { label: string; helper?: string; error?: string }) {
  return (
    <label className={clsx("grid min-w-0 gap-2 text-sm", className)}>
      <span className="min-w-0 break-words font-mono text-[0.68rem] font-semibold uppercase tracking-[0.14em] text-muted">{label}</span>
      <input
        aria-label={props["aria-label"] ?? label}
        className={clsx(
          "focus-ring h-10 w-full min-w-0 rounded-md border bg-background/72 px-3 font-mono text-sm leading-10 text-foreground placeholder:text-subtle transition duration-200",
          error ? "border-negative/70" : "border-line focus:border-accent/70",
        )}
        {...props}
      />
      {error ? <span className="min-w-0 break-words text-xs text-negative">{error}</span> : null}
      {!error && helper ? <span className="min-w-0 break-words text-xs leading-5 text-muted">{helper}</span> : null}
    </label>
  );
}

export function TextareaField({
  label,
  helper,
  error,
  className,
  ...props
}: TextareaHTMLAttributes<HTMLTextAreaElement> & { label: string; helper?: string; error?: string }) {
  return (
    <label className={clsx("grid min-w-0 gap-2 text-sm", className)}>
      <span className="min-w-0 break-words font-mono text-[0.68rem] font-semibold uppercase tracking-[0.14em] text-muted">{label}</span>
      <textarea
        aria-label={props["aria-label"] ?? label}
        className={clsx(
          "focus-ring min-h-24 w-full min-w-0 resize-y rounded-md border bg-background/72 px-3 py-3 font-mono text-sm leading-6 text-foreground placeholder:text-subtle transition duration-200",
          error ? "border-negative/70" : "border-line focus:border-accent/70",
        )}
        {...props}
      />
      {error ? <span className="min-w-0 break-words text-xs text-negative">{error}</span> : null}
      {!error && helper ? <span className="min-w-0 break-words text-xs leading-5 text-muted">{helper}</span> : null}
    </label>
  );
}

export function SelectField({
  label,
  helper,
  className,
  children,
  ...props
}: SelectHTMLAttributes<HTMLSelectElement> & { label: string; helper?: string; children: ReactNode }) {
  return (
    <label className={clsx("grid min-w-0 gap-2 text-sm", className)}>
      <span className="min-w-0 break-words font-mono text-[0.68rem] font-semibold uppercase tracking-[0.14em] text-muted">{label}</span>
      <select
        aria-label={props["aria-label"] ?? label}
        className="focus-ring h-10 w-full min-w-0 rounded-md border border-line bg-background/72 px-3 font-mono text-sm text-foreground transition duration-200 focus:border-accent/70"
        {...props}
      >
        {children}
      </select>
      {helper ? <span className="min-w-0 break-words text-xs leading-5 text-muted">{helper}</span> : null}
    </label>
  );
}

export function Switch({
  checked,
  onChange,
  label,
  disabled = false,
}: {
  checked: boolean;
  onChange: (checked: boolean) => void;
  label: string;
  disabled?: boolean;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      disabled={disabled}
      onClick={() => {
        if (!disabled) onChange(!checked);
      }}
      className={clsx("focus-ring grid min-w-0 grid-cols-[auto_1fr] items-center gap-3 text-left", disabled && "cursor-not-allowed opacity-55")}
    >
      <span
        className={clsx(
          "relative h-5 w-10 rounded-full border transition duration-200",
          checked ? "border-accent bg-accent-soft" : "border-line bg-panel-strong",
        )}
      >
        <span
          className={clsx(
            "absolute top-1 h-3 w-3 rounded-full transition duration-200",
            checked ? "left-6 bg-accent" : "left-1 bg-subtle",
          )}
        />
      </span>
      <span className="min-w-0 break-words font-mono text-xs uppercase tracking-[0.12em] text-foreground">{label}</span>
    </button>
  );
}

export function Panel({
  id,
  title,
  eyebrow,
  action,
  className,
  density = "normal",
  children,
}: {
  id?: string;
  title?: string;
  eyebrow?: string;
  action?: ReactNode;
  className?: string;
  density?: "normal" | "compact" | "comfortable";
  children: ReactNode;
}) {
  return (
    <section
      id={id}
      className={clsx(
        "surface-in min-w-0 overflow-hidden border border-line bg-panel/94 shadow-[0_24px_70px_-58px_hsl(var(--shadow-hue))] backdrop-blur-xl",
        density === "compact" && "p-3",
        density === "normal" && "p-4",
        density === "comfortable" && "p-5",
        className,
      )}
    >
      {(title || eyebrow || action) && (
        <div className="mb-4 flex min-w-0 flex-wrap items-start justify-between gap-3 border-b border-line/70 pb-3">
          <div className="min-w-0">
            {eyebrow ? <p className="min-w-0 break-words font-mono text-[0.64rem] uppercase tracking-[0.18em] text-accent">{eyebrow}</p> : null}
            {title ? <h2 className="mt-1 min-w-0 break-words text-sm font-semibold tracking-tight text-foreground">{title}</h2> : null}
          </div>
          {action ? <div className="min-w-0 shrink-0">{action}</div> : null}
        </div>
      )}
      {children}
    </section>
  );
}

export function Metric({
  label,
  value,
  detail,
  tone = "neutral",
  compact = false,
}: {
  label: string;
  value: string;
  detail?: string;
  tone?: "neutral" | "good" | "warn" | "bad";
  compact?: boolean;
}) {
  return (
    <div className={clsx("min-w-0 overflow-hidden border border-line/80 bg-background/50", compact ? "p-2.5" : "p-3")}>
      <p className="min-w-0 truncate font-mono text-[0.66rem] uppercase tracking-[0.1em] text-muted">{label}</p>
      <p
        className={clsx(
          "mt-2 min-w-0 truncate font-mono font-semibold tabular",
          compact ? "text-base" : "text-lg",
          tone === "good" && "text-positive",
          tone === "warn" && "text-caution",
          tone === "bad" && "text-negative",
          tone === "neutral" && "text-foreground",
        )}
      >
        {value}
      </p>
      {detail ? <p className="mt-1.5 min-w-0 truncate text-xs leading-5 text-subtle">{detail}</p> : null}
    </div>
  );
}

type StatusValue = string | number | boolean | null | undefined | { status?: unknown; state?: unknown; ready?: unknown };

function statusText(status: StatusValue): string {
  if (typeof status === "boolean") return status ? "active" : "inactive";
  if (typeof status === "string" || typeof status === "number") {
    const text = String(status).replace(/[_-]+/g, " ").trim();
    return text.toLowerCase() === "unknown" ? "checking" : text;
  }
  if (status && typeof status === "object") {
    if (typeof status.status === "string" || typeof status.status === "number") return String(status.status).replace(/[_-]+/g, " ");
    if (typeof status.state === "string" || typeof status.state === "number") return String(status.state).replace(/[_-]+/g, " ");
    if (typeof status.ready === "boolean") return status.ready ? "ready" : "not ready";
  }
  return "checking";
}

export function StatusPill({ status }: { status: StatusValue }) {
  const text = statusText(status);
  const normalized = text.toLowerCase();
  const tone =
    normalized.includes("ready") || normalized.includes("active") || normalized.includes("success") || normalized === "ok"
      ? "good"
      : normalized.includes("error") || normalized.includes("failed") || normalized.includes("invalid")
        ? "bad"
        : normalized.includes("pending") || normalized.includes("checking") || normalized.includes("unconfigured") || normalized.includes("needs setup") || normalized.includes("needs model") || normalized.includes("did not report") || normalized.includes("provider not reported")
          ? "warn"
          : "neutral";
  return (
    <span
      className={clsx(
        "inline-flex min-w-0 max-w-full items-center gap-1.5 overflow-hidden rounded-sm border px-2 py-1 text-left font-mono text-[0.64rem] uppercase leading-4 tracking-[0.08em] whitespace-nowrap",
        tone === "good" && "border-positive/40 bg-positive/10 text-positive",
        tone === "bad" && "border-negative/40 bg-negative/10 text-negative",
        tone === "warn" && "border-caution/40 bg-caution/10 text-caution",
        tone === "neutral" && "border-line bg-panel-strong text-muted",
      )}
    >
      <span className={clsx("h-1.5 w-1.5 shrink-0 rounded-full", tone === "good" ? "bg-positive" : tone === "bad" ? "bg-negative" : tone === "warn" ? "bg-caution" : "bg-subtle")} />
      <span className="min-w-0 truncate">{text}</span>
    </span>
  );
}

export function InlineError({ message }: { message: string | null }) {
  if (!message) return null;
  return (
    <div className="flex min-w-0 items-start gap-2 border border-negative/35 bg-negative/10 px-3 py-2 text-sm leading-6 text-negative">
      <WarningCircle className="mt-1 shrink-0" size={16} weight="bold" />
      <span className="min-w-0 break-words">{message}</span>
    </div>
  );
}

export function SuccessNote({ message }: { message: string | null }) {
  if (!message) return null;
  return (
    <div className="flex min-w-0 items-start gap-2 border border-positive/35 bg-positive/10 px-3 py-2 text-sm leading-6 text-positive">
      <CheckCircle className="mt-1 shrink-0" size={16} weight="bold" />
      <span className="min-w-0 break-words">{message}</span>
    </div>
  );
}

export function EmptyState({
  title,
  body,
  action,
}: {
  title: string;
  body: string;
  action?: ReactNode;
}) {
  return (
    <div className="min-w-0 overflow-hidden border border-dashed border-line bg-background/35 p-5">
      <p className="min-w-0 break-words font-mono text-sm font-semibold uppercase tracking-[0.08em] text-foreground">{title}</p>
      <p className="mt-2 max-w-[62ch] break-words text-xs leading-5 text-muted">{body}</p>
      {action ? <div className="mt-5">{action}</div> : null}
    </div>
  );
}

export function SkeletonBlock({ className }: { className?: string }) {
  return <div className={clsx("shimmer", className)} />;
}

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
    <div className="min-w-0 overflow-hidden border border-line bg-panel/70">
      <div className="overflow-x-auto scrollbar-thin">
        <table className="w-full min-w-[720px] border-collapse text-left text-sm">
          <thead className="bg-panel-strong font-mono text-[0.66rem] uppercase tracking-[0.12em] text-muted">
            <tr>
              {columns.map((column) => (
                <th key={column.key} className="border-b border-line px-3 py-2.5 font-medium break-words">
                  {column.header}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, index) => (
              <tr key={index} className="border-b border-line/70 transition duration-150 hover:bg-accent-soft/40 last:border-0">
                {columns.map((column) => (
                  <td key={column.key} className="max-w-[24rem] break-words px-3 py-2.5 align-top text-muted">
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
    <div className="min-w-0 overflow-hidden border-y border-line bg-panel/45">
      <div className="overflow-x-auto scrollbar-thin">
        <table className="w-full min-w-[760px] border-collapse text-left text-sm">
          <thead className="bg-background/65 font-mono text-[0.62rem] uppercase tracking-[0.12em] text-muted">
            <tr>
              {columns.map((column) => (
                <th key={column.key} className={clsx("border-b border-line px-3 py-2 font-medium break-words", column.align === "right" && "text-right")}>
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
                    <td key={column.key} className={clsx("max-w-[24rem] break-words px-3 py-2.5 align-top text-muted", column.align === "right" && "text-right font-mono tabular")}>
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
    <div className="grid min-w-0 gap-3 border-b border-line/70 px-1 py-3 last:border-b-0 sm:grid-cols-[minmax(0,1fr)_auto] sm:items-center">
      <div className="min-w-0">
        <p className="min-w-0 break-words text-sm font-medium tracking-tight text-foreground">{label}</p>
        {detail ? <p className="mt-1 min-w-0 break-words text-xs leading-5 text-muted">{detail}</p> : null}
      </div>
      <div className="flex min-w-0 flex-wrap items-center gap-2 sm:justify-end">
        {value ? <span className="min-w-0 break-words text-right font-mono text-sm font-semibold tabular text-foreground">{value}</span> : null}
        {status !== undefined ? <StatusPill status={status} /> : null}
        {action}
      </div>
    </div>
  );
}

export function CommandBar({
  label,
  children,
  className,
}: {
  label: string;
  children: ReactNode;
  className?: string;
}) {
  return (
    <div className={clsx("mb-4 min-w-0 overflow-hidden border border-line bg-panel/90 p-2 shadow-[0_18px_60px_-50px_hsl(var(--shadow-hue))]", className)}>
      <div className="flex min-w-0 flex-wrap items-center gap-2">
        <span className="mr-1 shrink-0 border-r border-line pr-3 font-mono text-[0.62rem] uppercase tracking-[0.16em] text-accent">{label}</span>
        {children}
      </div>
    </div>
  );
}

export function EvidenceRail({
  title = "Request evidence",
  status,
  children,
}: {
  title?: string;
  status?: StatusValue;
  children: ReactNode;
}) {
  return (
    <aside className="min-w-0 overflow-hidden border border-line bg-panel/90 p-3">
      <div className="mb-3 flex min-w-0 flex-wrap items-center justify-between gap-2 border-b border-line/70 pb-2">
        <p className="min-w-0 break-words font-mono text-[0.64rem] uppercase tracking-[0.16em] text-muted">{title}</p>
        {status !== undefined ? <StatusPill status={status} /> : null}
      </div>
      {children}
    </aside>
  );
}

export function WorkbenchShell({
  sidebar,
  main,
  rail,
  command,
  className,
}: {
  sidebar?: ReactNode;
  main: ReactNode;
  rail?: ReactNode;
  command?: ReactNode;
  className?: string;
}) {
  const layoutClass =
    sidebar && rail
      ? "xl:grid-cols-[250px_minmax(0,1fr)_300px] 2xl:grid-cols-[260px_minmax(0,1fr)_320px]"
      : sidebar
        ? "xl:grid-cols-[260px_minmax(0,1fr)] 2xl:grid-cols-[280px_minmax(0,1fr)]"
        : rail
          ? "xl:grid-cols-[minmax(0,1fr)_320px]"
          : "grid-cols-1";

  return (
    <div className={clsx("grid gap-3", className)}>
      {command}
      <div className={clsx("grid min-w-0 gap-3", layoutClass)}>
        {sidebar ? <div className="min-w-0 xl:sticky xl:top-24 xl:self-start">{sidebar}</div> : null}
        <div className="min-w-0">{main}</div>
        {rail ? <div className="min-w-0 xl:sticky xl:top-24 xl:self-start">{rail}</div> : null}
      </div>
    </div>
  );
}

export function ReadinessStepper({
  steps,
}: {
  steps: { label: string; detail: string; complete: boolean; href?: string }[];
}) {
  return (
    <div className="grid gap-0 border-y border-line">
      {steps.map((step, index) => {
        const content = (
          <>
            <span className={clsx("mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full border font-mono text-[0.62rem]", step.complete ? "border-positive bg-positive/10 text-positive" : "border-line bg-background text-muted")}>
              {step.complete ? <CheckCircle size={13} weight="fill" /> : index + 1}
            </span>
            <span className="min-w-0">
              <span className="block text-sm font-medium text-foreground">{step.label}</span>
              <span className="mt-1 block text-xs leading-5 text-muted">{step.detail}</span>
            </span>
          </>
        );
        const className = "grid min-w-0 grid-cols-[auto_1fr] gap-3 border-b border-line/70 px-1 py-3 text-left transition last:border-b-0 hover:bg-accent-soft/30";
        return step.href ? (
          <a key={step.label} href={step.href} className={className}>
            {content}
          </a>
        ) : (
          <div key={step.label} className={className}>
            {content}
          </div>
        );
      })}
    </div>
  );
}

type RichBlock =
  | { type: "paragraph"; value: string }
  | { type: "heading"; level: number; value: string }
  | { type: "list"; ordered: boolean; items: string[] }
  | { type: "code"; language: string; value: string }
  | { type: "math"; value: string }
  | { type: "table"; rows: string[][] };

function isTableSeparator(line: string): boolean {
  return /^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$/.test(line);
}

function isTableLine(line: string): boolean {
  const trimmed = line.trim();
  return trimmed.includes("|") && !trimmed.startsWith("```") && !trimmed.startsWith("|-") && !isTableSeparator(trimmed);
}

function splitTableRow(line: string): string[] {
  return line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((cell) => cell.trim());
}

function isBlockStart(lines: string[], index: number): boolean {
  const line = lines[index] ?? "";
  const trimmed = line.trim();
  if (!trimmed) return true;
  if (trimmed.startsWith("```") || trimmed === "$$") return true;
  if (/^#{1,4}\s+/.test(trimmed)) return true;
  if (/^[-*]\s+/.test(trimmed) || /^\d+\.\s+/.test(trimmed)) return true;
  return isTableLine(line) && isTableSeparator(lines[index + 1] ?? "");
}

function parseRichBlocks(value: string): RichBlock[] {
  const lines = value.replace(/\r\n/g, "\n").split("\n");
  const blocks: RichBlock[] = [];
  let index = 0;

  while (index < lines.length) {
    const line = lines[index] ?? "";
    const trimmed = line.trim();
    if (!trimmed) {
      index += 1;
      continue;
    }

    if (trimmed.startsWith("```")) {
      const language = trimmed.slice(3).trim();
      const code: string[] = [];
      index += 1;
      while (index < lines.length && !(lines[index] ?? "").trim().startsWith("```")) {
        code.push(lines[index] ?? "");
        index += 1;
      }
      if (index < lines.length) index += 1;
      blocks.push({ type: "code", language, value: code.join("\n").trimEnd() });
      continue;
    }

    if (trimmed === "$$") {
      const math: string[] = [];
      index += 1;
      while (index < lines.length && (lines[index] ?? "").trim() !== "$$") {
        math.push(lines[index] ?? "");
        index += 1;
      }
      if (index < lines.length) index += 1;
      blocks.push({ type: "math", value: math.join("\n").trim() });
      continue;
    }

    if (isTableLine(line) && isTableSeparator(lines[index + 1] ?? "")) {
      const rows = [splitTableRow(line)];
      index += 2;
      while (index < lines.length && isTableLine(lines[index] ?? "")) {
        rows.push(splitTableRow(lines[index] ?? ""));
        index += 1;
      }
      blocks.push({ type: "table", rows });
      continue;
    }

    const heading = /^(#{1,4})\s+(.+)$/.exec(trimmed);
    if (heading) {
      blocks.push({ type: "heading", level: heading[1].length, value: heading[2] });
      index += 1;
      continue;
    }

    if (/^[-*]\s+/.test(trimmed) || /^\d+\.\s+/.test(trimmed)) {
      const ordered = /^\d+\.\s+/.test(trimmed);
      const items: string[] = [];
      while (index < lines.length) {
        const current = (lines[index] ?? "").trim();
        if (ordered && /^\d+\.\s+/.test(current)) {
          items.push(current.replace(/^\d+\.\s+/, ""));
          index += 1;
          continue;
        }
        if (!ordered && /^[-*]\s+/.test(current)) {
          items.push(current.replace(/^[-*]\s+/, ""));
          index += 1;
          continue;
        }
        break;
      }
      blocks.push({ type: "list", ordered, items });
      continue;
    }

    const paragraph: string[] = [];
    while (index < lines.length && !isBlockStart(lines, index)) {
      paragraph.push((lines[index] ?? "").trim());
      index += 1;
    }
    blocks.push({ type: "paragraph", value: paragraph.join(" ") });
  }

  return blocks;
}

function isWord(value: string | undefined): boolean {
  return Boolean(value && /[A-Za-z0-9_]/.test(value));
}

function renderInline(value: string, keyPrefix: string): ReactNode[] {
  const nodes: ReactNode[] = [];
  const pattern = /`([^`]+)`|\$([^$\n]+)\$|\*\*([^*\n]+)\*\*/g;
  let cursor = 0;
  let match: RegExpExecArray | null;

  while ((match = pattern.exec(value))) {
    const token = match[0];
    const start = match.index;
    if (start > cursor) nodes.push(value.slice(cursor, start));
    if (match[1]) {
      nodes.push(
        <code key={`${keyPrefix}-code-${start}`} className="rounded-sm border border-line bg-panel-strong px-1.5 py-0.5 font-mono text-[0.92em] text-foreground break-words">
          {match[1]}
        </code>,
      );
    } else if (match[2]) {
      nodes.push(
        <span key={`${keyPrefix}-math-${start}`} className="inline-flex max-w-full overflow-x-auto rounded-sm border border-line bg-background/70 px-1.5 py-0.5 font-mono text-[0.92em] text-accent scrollbar-thin">
          {match[2]}
        </span>,
      );
    } else if (match[3]) {
      const previous = value[start - 1];
      const next = value[start + token.length];
      if (isWord(previous) || isWord(next)) {
        nodes.push(token);
      } else {
        nodes.push(
          <strong key={`${keyPrefix}-strong-${start}`} className="font-semibold text-foreground">
            {match[3]}
          </strong>,
        );
      }
    }
    cursor = start + token.length;
  }

  if (cursor < value.length) nodes.push(value.slice(cursor));
  return nodes;
}

export function RichText({
  content,
  placeholder,
  className,
}: {
  content: string;
  placeholder?: string;
  className?: string;
}) {
  const blocks = parseRichBlocks(content);
  if (!content.trim()) {
    return <div className={clsx("min-w-0 break-words text-sm leading-6 text-subtle", className)}>{placeholder}</div>;
  }

  return (
    <div className={clsx("rich-output min-w-0 max-w-full overflow-hidden space-y-3 text-sm leading-6 text-foreground", className)}>
      {blocks.map((block, index) => {
        if (block.type === "heading") {
          const HeadingTag = block.level <= 2 ? "h3" : "h4";
          return (
            <HeadingTag key={index} className="min-w-0 break-words font-mono text-sm font-semibold uppercase tracking-[0.08em] text-foreground">
              {renderInline(block.value, `h-${index}`)}
            </HeadingTag>
          );
        }
        if (block.type === "paragraph") {
          return (
            <p key={index} className="whitespace-pre-wrap break-words text-sm leading-6 text-foreground">
              {renderInline(block.value, `p-${index}`)}
            </p>
          );
        }
        if (block.type === "list") {
          const ListTag = block.ordered ? "ol" : "ul";
          return (
            <ListTag key={index} className={clsx("grid min-w-0 gap-1.5 pl-5 text-sm leading-6", block.ordered ? "list-decimal" : "list-disc")}>
              {block.items.map((item, itemIndex) => (
                <li key={itemIndex} className="min-w-0 break-words pl-1 text-foreground">
                  {renderInline(item, `li-${index}-${itemIndex}`)}
                </li>
              ))}
            </ListTag>
          );
        }
        if (block.type === "code") {
          return (
            <div key={index} className="min-w-0 overflow-hidden border border-line bg-background/80 shadow-[inset_2px_0_0_hsl(var(--accent))]">
              <div className="flex min-w-0 flex-wrap items-center justify-between gap-2 border-b border-line/70 bg-panel-strong px-3 py-2 font-mono text-[0.64rem] uppercase tracking-[0.14em] text-muted">
                <span className="min-w-0 break-words">{block.language || "code"}</span>
                <span className="shrink-0">{block.value.split("\n").length} lines</span>
              </div>
              <pre className="max-h-[26rem] overflow-auto p-3 font-mono text-xs leading-5 text-foreground scrollbar-thin">
                <code className="block min-w-max whitespace-pre">{block.value}</code>
              </pre>
            </div>
          );
        }
        if (block.type === "math") {
          return (
            <div key={index} className="min-w-0 overflow-x-auto border border-line bg-background/80 p-3 font-mono text-sm leading-6 text-accent scrollbar-thin">
              <pre className="min-w-max whitespace-pre">{block.value}</pre>
            </div>
          );
        }
        return (
          <div key={index} className="min-w-0 overflow-x-auto border border-line bg-background/70 scrollbar-thin">
            <table className="w-full min-w-[34rem] border-collapse text-left text-sm">
              <thead className="bg-panel-strong font-mono text-[0.64rem] uppercase tracking-[0.12em] text-muted">
                <tr>
                  {block.rows[0].map((cell, cellIndex) => (
                    <th key={cellIndex} className="border-b border-line px-3 py-2 align-top font-medium break-words">
                      {renderInline(cell, `th-${index}-${cellIndex}`)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {block.rows.slice(1).map((row, rowIndex) => (
                  <tr key={rowIndex} className="border-b border-line/70 last:border-0">
                    {row.map((cell, cellIndex) => (
                      <td key={cellIndex} className="max-w-[24rem] px-3 py-2 align-top text-muted">
                        <div className="break-words">{renderInline(cell, `td-${index}-${rowIndex}-${cellIndex}`)}</div>
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        );
      })}
    </div>
  );
}

export function StreamPane({
  title,
  content,
  placeholder,
  active,
  compact = false,
  expanded = false,
  accent = "neutral",
}: {
  title: string;
  content: string;
  placeholder: string;
  active?: boolean;
  compact?: boolean;
  expanded?: boolean;
  accent?: "neutral" | "baseline" | "byte";
}) {
  const paneSize = expanded ? "min-h-[24rem]" : compact ? "min-h-[19rem]" : "min-h-64";
  const bodySize = expanded ? "max-h-[54dvh] min-h-[20rem]" : compact ? "max-h-[46dvh] min-h-[15rem]" : "max-h-[58dvh] min-h-44";

  return (
    <div
      className={clsx(
        "min-w-0 overflow-hidden border bg-background/72 shadow-[0_18px_62px_-56px_hsl(var(--shadow-hue))]",
        paneSize,
        accent === "baseline" && "border-line shadow-[inset_2px_0_0_hsl(var(--muted))]",
        accent === "byte" && "border-accent/35 shadow-[inset_2px_0_0_hsl(var(--accent))]",
        accent === "neutral" && "border-line",
      )}
    >
      <div className="flex min-w-0 items-center justify-between gap-3 border-b border-line/70 bg-panel/78 px-3 py-2">
        <p className="min-w-0 break-words font-mono text-[0.68rem] uppercase tracking-[0.14em] text-muted">{title}</p>
        {active ? <span className="h-2 w-2 shrink-0 rounded-full bg-accent breathe" /> : null}
      </div>
      <div className={clsx("min-w-0 overflow-auto p-3 scrollbar-thin", bodySize)}>
        <RichText content={content} placeholder={placeholder} />
      </div>
    </div>
  );
}

export function CommandPanel({
  title,
  body,
  href,
}: {
  title: string;
  body: string;
  href: string;
}) {
  return (
    <a
      href={href}
      className="group block min-w-0 overflow-hidden border border-line bg-panel/90 p-4 transition duration-300 hover:-translate-y-0.5 hover:border-accent/60 hover:bg-panel-strong"
    >
      <div className="flex min-w-0 items-start justify-between gap-4">
        <div className="min-w-0">
          <h3 className="min-w-0 break-words font-mono text-sm font-semibold uppercase tracking-[0.08em] text-foreground">{title}</h3>
          <p className="mt-2 min-w-0 break-words text-xs leading-5 text-muted">{body}</p>
        </div>
        <ArrowRight className="mt-1 shrink-0 text-accent opacity-70 transition duration-200 group-hover:translate-x-1" size={18} weight="bold" />
      </div>
    </a>
  );
}
