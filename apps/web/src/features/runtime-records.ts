import type { JsonRecord } from "@/lib/types";

export function isRecord(value: unknown): value is JsonRecord {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function readString(record: JsonRecord | null | undefined, key: string, fallback = ""): string {
  const value = record?.[key];
  if (typeof value === "string") return value;
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  if (isRecord(value)) return readString(value, "status", fallback);
  return fallback;
}

export function readNumber(record: JsonRecord | null | undefined, key: string, fallback = 0): number {
  const value = record?.[key];
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

// Measured read: the number only when it is genuinely present and finite, else null — so an
// unmeasured field can render the honest em dash (ms/usd return EMPTY for null) instead of a
// fabricated 0 that reads as a real measured zero.
export function measuredNumber(record: JsonRecord | null | undefined, ...keys: string[]): number | null {
  if (!record) return null;
  for (const key of keys) {
    const value = record[key];
    if (typeof value === "number" && Number.isFinite(value)) return value;
  }
  return null;
}

export function readRecord(record: JsonRecord | null | undefined, key: string): JsonRecord | undefined {
  const value = record?.[key];
  return isRecord(value) ? value : undefined;
}

export function displayState(value: string): string {
  const text = value.replace(/[_-]+/g, " ").trim();
  return !text || text.toLowerCase() === "unknown" ? "not measured" : text;
}
