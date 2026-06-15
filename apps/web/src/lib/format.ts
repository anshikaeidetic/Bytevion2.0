// Placeholder for an absent or unmeasured value. Not an em dash (banned as an AI tell).
export const EMPTY = "-";

export function compactNumber(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "0";
  return Intl.NumberFormat("en", {
    notation: "compact",
    maximumFractionDigits: digits,
  }).format(value);
}

export function currency(value: number | null | undefined, digits = 4): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "$0.0000";
  return Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  }).format(value);
}

export function percent(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "0.0%";
  const normalized = Math.abs(value) <= 1 ? value * 100 : value;
  return `${normalized.toFixed(1)}%`;
}

// Effective price per million tokens. The server sends effective_price_per_mtok already
// computed (customer_bill / (tokens/1e6)); pass that value plus the total token count so a
// zero-token or non-finite reading renders the placeholder rather than $NaN or $Infinity.
export function pricePerMtok(value: number | null | undefined, totalTokens: number | null | undefined): string {
  if (!totalTokens || !Number.isFinite(totalTokens) || totalTokens <= 0) return EMPTY;
  if (value === null || value === undefined || !Number.isFinite(value)) return EMPTY;
  return Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  }).format(value);
}

// Plain two-decimal USD for invoice-grade money figures (revenue, customer bill). Distinct from
// the four-decimal `currency()` used for per-request micro costs.
export function usd(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "$0.00";
  return Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  }).format(value);
}

// Honest variants: an absent or non-finite value renders the placeholder, not a fake zero.
// A real 0 still formats as money (a measured zero, not a missing one).
export function usdOr(value: number | null | undefined): string {
  return value === null || value === undefined || !Number.isFinite(value) ? EMPTY : usd(value);
}

export function currencyOr(value: number | null | undefined, digits = 4): string {
  return value === null || value === undefined || !Number.isFinite(value) ? EMPTY : currency(value, digits);
}

export function ms(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "0 ms";
  return `${Math.round(value).toLocaleString()} ms`;
}

export function dateTime(value: string | null | undefined): string {
  if (!value) return "never";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return new Intl.DateTimeFormat("en", {
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  }).format(date);
}

// Single source of truth for BYTE_* error code copy. `asText` consults it for
// ByteAPIError instances; `friendlyByteCode` covers raw codes (for example from
// SSE error frames) that never pass through ByteAPIError.
const FRIENDLY_BYTE_CODES: Record<string, string> = {
  BYTE_AUTH_REQUIRED: "Sign in to Byte before using this workspace.",
  BYTE_AUTH_INVALID: "Your Byte session expired. Sign in again.",
  BYTE_USER_MISSING: "This Byte session no longer matches a workspace user. Sign in again.",
  BYTE_REFRESH_REQUIRED: "Sign in to Byte before continuing.",
  BYTE_REFRESH_INVALID: "Your Byte session expired. Sign in again.",
  BYTE_LOGIN_INVALID: "The email or password is incorrect.",
  BYTE_AUTH_FAILED: "The email or password is incorrect.",
  BYTE_SIGNUP_FAILED: "Could not create account. Please try a different email.",
  BYTE_PASSWORD_WEAK: "Password must include uppercase, lowercase, and a digit.",
  BYTE_KEY_REQUIRED: "Use a valid Byte client key for this API route.",
  BYTE_NATIVE_UNAVAILABLE: "The selected provider path did not return content. Check model access or choose another enabled model.",
  BYTE_ALIAS_NOT_CONFIGURED: "No enabled model route is ready for this workspace. Enable a priced model in Models.",
  BYTE_AUTO_PAIR_INCOMPLETE: "Compare needs one enabled priced model for same-model evidence or two for routed evidence.",
  BYTE_MODEL_PRICE_PENDING: "Pricing is not verified for the selected model. Refresh pricing or choose another enabled model.",
  BYTE_SANDBOX_UNCONFIGURED: "Execution needs a runtime profile in Operations before code can run.",
};

export function friendlyByteCode(code: string): string {
  const normalized = code.trim();
  return FRIENDLY_BYTE_CODES[normalized] ?? normalized;
}

export function asText(error: unknown): string {
  if (error && typeof error === "object" && "name" in error && (error as { name?: string }).name === "ByteAPIError") {
    const typed = error as { code?: unknown; detail?: unknown; message?: string };
    const code = typeof typed.code === "string" ? typed.code : "";
    const detail = typeof typed.detail === "string" ? typed.detail : typed.message || "";
    const key = code || detail;
    // BYTE_API_OFFLINE carries the reachable-URL hint in its detail; pass it through.
    if (key === "BYTE_API_OFFLINE") return detail || "Byte API request failed.";
    return FRIENDLY_BYTE_CODES[key] || detail || "Byte API request failed.";
  }
  if (error instanceof Error) return error.message;
  if (typeof error === "string") return error;
  return "Request failed. Check the API process and try again.";
}

export function runtimeStatus(value: unknown, fallback = "checking"): string {
  if (value && typeof value === "object" && !Array.isArray(value)) {
    const status = (value as Record<string, unknown>).status;
    return typeof status === "string" ? status : fallback;
  }
  if (typeof value === "string" || typeof value === "number" || typeof value === "boolean") return String(value);
  return fallback;
}

export function stringify(value: unknown): string {
  if (typeof value === "string") return value;
  return JSON.stringify(value, null, 2);
}
