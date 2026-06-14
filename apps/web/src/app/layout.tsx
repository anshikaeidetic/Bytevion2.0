import type { Metadata, Viewport } from "next";
import { headers } from "next/headers";
import { Inter, JetBrains_Mono } from "next/font/google";
import "./globals.css";
import { ThemeProvider } from "@/components/theme-provider";

// Premium type pairing: Inter for UI/body (the professional SaaS standard) + JetBrains Mono for the
// tabular numbers/IDs a metrics cockpit leans on. Replaces Geist, which read as a generic default.
const appSans = Inter({ subsets: ["latin"], variable: "--font-app-sans", display: "swap" });
const appMono = JetBrains_Mono({ subsets: ["latin"], variable: "--font-app-mono", display: "swap" });

const PUBLIC_ORIGIN =
  process.env.NEXT_PUBLIC_BYTE_PUBLIC_ORIGIN ||
  process.env.NEXT_PUBLIC_BYTE_API_URL ||
  "http://localhost:3000";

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
  themeColor: "#080d13",
};

export default async function RootLayout({ children }: { children: React.ReactNode }) {
  // The CSP nonce minted in src/proxy.ts is threaded to the next-themes boot
  // script so it survives a script-src that no longer allows 'unsafe-inline'.
  const nonce = (await headers()).get("x-nonce") ?? undefined;
  return (
    <html lang="en" suppressHydrationWarning className={`${appSans.variable} ${appMono.variable}`}>
      <body className="min-h-[100dvh] font-sans antialiased">
        <a href="#main-content" className="skip-link">
          Skip to content
        </a>
        <ThemeProvider nonce={nonce}>{children}</ThemeProvider>
      </body>
    </html>
  );
}
