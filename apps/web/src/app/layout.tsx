import type { Metadata, Viewport } from "next";
import { headers } from "next/headers";
import { IBM_Plex_Sans, IBM_Plex_Mono } from "next/font/google";
import "./globals.css";
import { ThemeProvider } from "@/components/theme-provider";

// IBM Plex Sans for UI/body, IBM Plex Mono for metrics, IDs, and mono surfaces. Emits the
// --font-app-* names globals.css reads. Replaces Inter, which read as a generic default.
const appSans = IBM_Plex_Sans({ subsets: ["latin"], weight: ["400", "500", "600", "700"], variable: "--font-app-sans", display: "swap" });
const appMono = IBM_Plex_Mono({ subsets: ["latin"], weight: ["400", "500", "600", "700"], variable: "--font-app-mono", display: "swap" });

const PUBLIC_ORIGIN =
  process.env.BYTE_PUBLIC_WEB_ORIGIN ||
  process.env.BYTE_PUBLIC_API_URL ||
  process.env.NEXT_PUBLIC_BYTE_PUBLIC_ORIGIN ||
  process.env.NEXT_PUBLIC_BYTE_API_URL ||
  "http://localhost:3000";

function runtimeConfigScript(): string {
  const config = {
    apiBase: process.env.BYTE_PUBLIC_API_URL || process.env.NEXT_PUBLIC_BYTE_API_URL || "",
    publicOrigin:
      process.env.BYTE_PUBLIC_WEB_ORIGIN ||
      process.env.NEXT_PUBLIC_BYTE_PUBLIC_ORIGIN ||
      process.env.BYTE_PUBLIC_API_URL ||
      process.env.NEXT_PUBLIC_BYTE_API_URL ||
      "",
  };
  return `window.__BYTE_RUNTIME_CONFIG__=${JSON.stringify(config).replace(/</g, "\\u003c")};`;
}

export const metadata: Metadata = {
  metadataBase: new URL(PUBLIC_ORIGIN),
  title: {
    default: ">b_",
    template: "%s | >b_",
  },
  description: "Byte runtime portal for verified work reuse, request evidence, streaming workspaces, and operational controls.",
  openGraph: {
    title: ">b_",
    description: "Byte runtime portal for verified work reuse, request evidence, and operational control.",
    type: "website",
  },
};

export const viewport: Viewport = {
  colorScheme: "light dark",
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#f9fafb" },
    { media: "(prefers-color-scheme: dark)", color: "#0d1116" },
  ],
};

export default async function RootLayout({ children }: { children: React.ReactNode }) {
  // The CSP nonce minted in src/proxy.ts is threaded to the next-themes boot
  // script so it survives a script-src that no longer allows 'unsafe-inline'.
  const nonce = (await headers()).get("x-nonce") ?? undefined;
  return (
    <html lang="en" suppressHydrationWarning className={`${appSans.variable} ${appMono.variable}`}>
      <body className="min-h-[100dvh] font-sans antialiased">
        <script suppressHydrationWarning nonce={nonce} dangerouslySetInnerHTML={{ __html: runtimeConfigScript() }} />
        <a href="#main-content" className="skip-link">
          Skip to content
        </a>
        <ThemeProvider nonce={nonce}>{children}</ThemeProvider>
      </body>
    </html>
  );
}
