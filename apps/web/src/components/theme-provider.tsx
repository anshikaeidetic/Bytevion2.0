"use client";

import { ThemeProvider as NextThemeProvider } from "next-themes";

export function ThemeProvider({ children, nonce }: { children: React.ReactNode; nonce?: string }) {
  return (
    <NextThemeProvider attribute="class" defaultTheme="system" enableSystem storageKey="byte-theme" nonce={nonce}>
      {children}
    </NextThemeProvider>
  );
}
