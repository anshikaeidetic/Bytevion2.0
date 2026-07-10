import type { NextConfig } from "next";

// The Content-Security-Policy header is intentionally NOT set here. It carries a
// per-request script nonce and is emitted by src/proxy.ts so that 'unsafe-inline'
// can be dropped from script-src. The static headers below have no per-request
// component and stay at the config layer.
const nextConfig: NextConfig = {
  // Production serves web and API from one origin (nginx routes /api to the API
  // container); this dev-only rewrite gives `next dev` the same shape so the
  // browser never needs CORS and auth cookies stay first-party.
  async rewrites() {
    if (process.env.NODE_ENV !== "development") return [];
    const api = process.env.BYTE_DEV_API_ORIGIN || "http://127.0.0.1:8010";
    return [
      { source: "/api/:path*", destination: `${api}/api/:path*` },
      { source: "/v1", destination: `${api}/v1` },
      { source: "/v1/:path*", destination: `${api}/v1/:path*` },
    ];
  },
  async headers() {
    return [
      {
        source: "/:path*",
        headers: [
          { key: "X-Content-Type-Options", value: "nosniff" },
          { key: "X-Frame-Options", value: "DENY" },
          { key: "Referrer-Policy", value: "no-referrer" },
          { key: "Cross-Origin-Opener-Policy", value: "same-origin" },
          { key: "Permissions-Policy", value: "camera=(), microphone=(), geolocation=(), payment=()" },
          { key: "Strict-Transport-Security", value: "max-age=63072000; includeSubDomains; preload" },
        ],
      },
    ];
  },
};

export default nextConfig;
