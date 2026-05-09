import type { Metadata, Viewport } from "next";
import "./globals.css";
import { ThemeProvider } from "@/components/theme-provider";

export const metadata: Metadata = {
  metadataBase: new URL("https://bytevion.local"),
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

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body className="min-h-[100dvh] font-sans antialiased">
        <a href="#main-content" className="skip-link">
          Skip to content
        </a>
        <ThemeProvider>{children}</ThemeProvider>
      </body>
    </html>
  );
}
