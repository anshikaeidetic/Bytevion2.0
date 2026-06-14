"use client";

import type { ReactNode } from "react";
import clsx from "clsx";

// One inline code/math chip and one block code surface — fixed off-scale size (text-xs) and the
// system control radius, instead of three fills and a context-relative em size that drifts.
const INLINE_CODE_CLASS = "rounded-[var(--radius-control)] border border-line bg-panel-strong px-1.5 py-0.5 font-mono text-xs text-foreground";
const BLOCK_CODE_CLASS = "overflow-hidden rounded-[var(--radius-control)] border border-line bg-panel-strong";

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
        <code key={`${keyPrefix}-code-${start}`} className={INLINE_CODE_CLASS}>
          {match[1]}
        </code>,
      );
    } else if (match[2]) {
      // Math is content, not an action — render neutral. Reserve the accent for links/focus.
      nodes.push(
        <span key={`${keyPrefix}-math-${start}`} className={clsx(INLINE_CODE_CLASS, "inline-flex max-w-full overflow-x-auto scrollbar-thin")}>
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
    return <div className={clsx("text-sm leading-6 text-subtle", className)}>{placeholder}</div>;
  }

  return (
    <div className={clsx("rich-output max-w-full overflow-hidden space-y-3 text-sm leading-6 text-foreground", className)}>
      {blocks.map((block, index) => {
        if (block.type === "heading") {
          const HeadingTag = block.level <= 2 ? "h3" : "h4";
          return (
            <HeadingTag key={index} className="text-sm font-semibold tracking-tight text-foreground">
              {renderInline(block.value, `h-${index}`)}
            </HeadingTag>
          );
        }
        if (block.type === "paragraph") {
          return (
            <p key={index} className="whitespace-pre-wrap text-sm leading-6 text-foreground">
              {renderInline(block.value, `p-${index}`)}
            </p>
          );
        }
        if (block.type === "list") {
          const ListTag = block.ordered ? "ol" : "ul";
          return (
            <ListTag key={index} className={clsx("grid gap-1.5 pl-5 text-sm leading-6", block.ordered ? "list-decimal" : "list-disc")}>
              {block.items.map((item, itemIndex) => (
                <li key={itemIndex} className="pl-1 text-foreground">
                  {renderInline(item, `li-${index}-${itemIndex}`)}
                </li>
              ))}
            </ListTag>
          );
        }
        if (block.type === "code") {
          return (
            <div key={index} className={BLOCK_CODE_CLASS}>
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line/70 px-3 py-2 eyebrow">
                <span>{block.language || "code"}</span>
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
            <div key={index} className={clsx(BLOCK_CODE_CLASS, "overflow-x-auto p-3 font-mono text-sm leading-6 text-foreground scrollbar-thin")}>
              <pre className="min-w-max whitespace-pre">{block.value}</pre>
            </div>
          );
        }
        return (
          <div key={index} className="overflow-x-auto rounded-[var(--radius-control)] border border-line bg-background/70 scrollbar-thin">
            <table className="w-full min-w-[34rem] border-collapse text-left text-sm">
              <thead className="bg-panel-strong text-xs text-muted">
                <tr>
                  {block.rows[0].map((cell, cellIndex) => (
                    <th key={cellIndex} className="border-b border-line px-3 py-2 align-top font-medium">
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
                        <div>{renderInline(cell, `td-${index}-${rowIndex}-${cellIndex}`)}</div>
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
