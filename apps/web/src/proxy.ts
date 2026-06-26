import { NextResponse } from "next/server";
import type { NextRequest } from "next/server";

// Per-request nonce-based Content-Security-Policy.
//
// 'unsafe-inline' is intentionally absent from script-src: every script the
// portal serves is either a Next.js bundle (nonced via the request CSP header
// below and trusted transitively through 'strict-dynamic') or the next-themes
// boot script, which is given the same nonce in the root layout. Inline styles
// stay permitted because Tailwind, framer-motion and Recharts emit runtime
// style attributes; tightening style-src is out of scope for this change.
//
// In development React injects an eval-based stack reconstructor, so
// 'unsafe-eval' is allowed only when NODE_ENV is development. It is never
// emitted in production builds.
export function buildCsp(nonce: string, isDev: boolean): string {
  let apiOrigin = "";
  try {
    const rawApiUrl = process.env.BYTE_PUBLIC_API_URL || process.env.NEXT_PUBLIC_BYTE_API_URL || "";
    apiOrigin = rawApiUrl ? new URL(rawApiUrl).origin : "";
  } catch {
    apiOrigin = "";
  }
  const scriptSrc = [
    "script-src 'self'",
    `'nonce-${nonce}'`,
    "'strict-dynamic'",
    isDev ? "'unsafe-eval'" : "",
  ]
    .filter(Boolean)
    .join(" ");

  return [
    "default-src 'self'",
    scriptSrc,
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data: blob:",
    "font-src 'self' data:",
    ["connect-src 'self'", apiOrigin, "ws:", "wss:"].filter(Boolean).join(" "),
    "frame-ancestors 'none'",
    "base-uri 'self'",
    "form-action 'self'",
    "object-src 'none'",
  ].join("; ");
}

function generateNonce(): string {
  // 16 random bytes, base64-encoded: an unpredictable single-use token.
  const bytes = new Uint8Array(16);
  crypto.getRandomValues(bytes);
  let binary = "";
  for (const byte of bytes) binary += String.fromCharCode(byte);
  return btoa(binary);
}

export function proxy(request: NextRequest): NextResponse {
  const nonce = generateNonce();
  const csp = buildCsp(nonce, process.env.NODE_ENV === "development");

  // The nonce is exposed two ways: x-nonce so the layout can thread it into the
  // next-themes boot script, and on the request CSP header so Next.js applies
  // the same nonce to every framework/page bundle it renders.
  const requestHeaders = new Headers(request.headers);
  requestHeaders.set("x-nonce", nonce);
  requestHeaders.set("Content-Security-Policy", csp);

  const response = NextResponse.next({ request: { headers: requestHeaders } });
  response.headers.set("Content-Security-Policy", csp);
  return response;
}

export const config = {
  matcher: [
    // Run on document requests only. Static assets and image optimisation never
    // execute inline script, and link prefetches reuse the navigated document's
    // policy, so excluding them keeps the dynamic-render cost on real page loads.
    {
      source: "/((?!_next/static|_next/image|favicon.ico).*)",
      missing: [
        { type: "header", key: "next-router-prefetch" },
        { type: "header", key: "purpose", value: "prefetch" },
      ],
    },
  ],
};
