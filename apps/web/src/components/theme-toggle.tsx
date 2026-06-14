"use client";

import { useSyncExternalStore } from "react";
import { useTheme } from "next-themes";
import { Desktop, ICON, Moon, Sun } from "@/components/ui/icon";

const subscribeNoop = () => () => undefined;
// True after hydration only - SSR markup must not depend on the stored theme.
const useMounted = () => useSyncExternalStore(subscribeNoop, () => true, () => false);

const ORDER = ["light", "dark", "system"] as const;
type Mode = (typeof ORDER)[number];

const LABELS: Record<Mode, string> = {
  light: "Theme: light (switch to dark)",
  dark: "Theme: dark (switch to system)",
  system: "Theme: system (switch to light)",
};

// Three-state cycle (light -> dark -> system). Renders nothing theme-dependent until
// mounted so SSR markup never disagrees with the stored preference.
export function ThemeToggle({ className }: { className?: string }) {
  const { theme, setTheme } = useTheme();
  const mounted = useMounted();

  const mode: Mode = mounted && ORDER.includes(theme as Mode) ? (theme as Mode) : "system";
  const next = ORDER[(ORDER.indexOf(mode) + 1) % ORDER.length];
  const icon = mode === "light" ? <Sun size={ICON.lg} /> : mode === "dark" ? <Moon size={ICON.lg} /> : <Desktop size={ICON.lg} />;

  return (
    <button
      type="button"
      className={
        className ??
        "focus-ring flex h-9 w-9 items-center justify-center rounded-[var(--radius-control)] border border-line bg-panel text-muted transition-colors duration-150 hover:border-accent/50 hover:text-accent"
      }
      aria-label={LABELS[mode]}
      title={LABELS[mode]}
      onClick={() => setTheme(next)}
    >
      {mounted ? icon : <Desktop size={ICON.lg} />}
    </button>
  );
}
