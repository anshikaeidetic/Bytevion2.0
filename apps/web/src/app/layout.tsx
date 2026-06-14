import type { Metadata, Viewport } from "next";
import { headers } from "next/headers";
import { Space_Grotesk, JetBrains_Mono } from "next/font/google";
import "./globals.css";
import { ThemeProvider } from "@/components/theme-provider";

// Type identity keyed to the >b_ mark. Space Grotesk (characterful grotesque, single-story
// a, cut terminals) carries body/UI; JetBrains Mono (terminal-native, slashed zero, tabular
// by default) carries the display tier, eyebrows, and every font-mono surface. Both ship the
// full weight range as one variable axis. globals.css @theme bridges the emitted vars onto
// --font-app-sans/--font-app-mono. display:swap so a slow fetch never blanks the shell.
// No weight= : both are variable fonts, so the full axis loads (Grotesk 300-700,
// JetBrains Mono 100-800) and every Tailwind weight class resolves to a real instance.
const appSans = Space_Grotesk({
  subsets: ["latin"],
  display: "swap",
  variable: "--font-byte-sans",
});
const appMono = JetBrains_Mono({
  subsets: ["latin"],
  display: "swap",
  variable: "--font-byte-mono",
});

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
