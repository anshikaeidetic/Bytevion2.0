"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useMemo, useState } from "react";
import { useTheme } from "next-themes";
import clsx from "clsx";
import {
  ChartLineUp,
  ChatCircleText,
  Circuitry,
  Code,
  Database,
  GearSix,
  GitBranch,
  Key,
  ListMagnifyingGlass,
  PlugsConnected,
  Pulse,
  Moon,
  SquaresFour,
  Sun,
} from "@phosphor-icons/react";
import { ByteAPI, clearToken, getToken, setToken } from "@/lib/api";
import type { HealthResponse, LiveStats, User, Organization } from "@/lib/types";
import { Button, IconButton, StatusPill } from "@/components/ui/primitives";
import { asText, compactNumber, ms, percent } from "@/lib/format";

const navItems = [
  { href: "/dashboard", label: "Dashboard", icon: SquaresFour },
  { href: "/setup", label: "Setup", icon: PlugsConnected },
  { href: "/models", label: "Models", icon: Circuitry },
  { href: "/keys", label: "Keys", icon: Key },
  { href: "/chat", label: "Chat", icon: ChatCircleText },
  { href: "/compare", label: "Compare", icon: GitBranch },
  { href: "/code", label: "Code", icon: Code },
  { href: "/requests", label: "Requests", icon: ListMagnifyingGlass },
  { href: "/operations", label: "Operations", icon: Database },
  { href: "/settings", label: "Settings", icon: GearSix },
];

function statusValue(value: unknown, fallback = "checking"): string {
  if (value && typeof value === "object" && !Array.isArray(value)) {
    const status = (value as Record<string, unknown>).status;
    return typeof status === "string" ? status : fallback;
  }
  if (typeof value === "string" || typeof value === "number" || typeof value === "boolean") return String(value);
  return fallback;
}

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const router = useRouter();
  const [health, setHealth] = useState<HealthResponse | null>(null);

  const [user, setUser] = useState<User | null>(null);
  const [org, setOrg] = useState<Organization | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [authState, setAuthState] = useState<"checking" | "authenticated" | "unauthenticated">("checking");
  const [mobileOpen, setMobileOpen] = useState(false);
  const [liveStats, setLiveStats] = useState<LiveStats | null>(null);
  const { resolvedTheme, setTheme } = useTheme();

  useEffect(() => {
    let cancelled = false;
    const nextPath = pathname && pathname !== "/" ? pathname : "/dashboard";
    const signInPath = `/login?next=${encodeURIComponent(nextPath)}`;

    const syncSession = async () => {
      const token = getToken();
      if (!token) {
        clearToken();
        if (!cancelled) {
          setUser(null);
          setOrg(null);
          setAuthState("unauthenticated");
          router.replace(signInPath);
        }
        return false;
      }
      try {
        const me = await ByteAPI.auth.me();
        if (!cancelled) {
          setUser(me.user);
          setOrg(me.org);
          setAuthState("authenticated");
        }
        return true;
      } catch {
        try {
          const refreshed = await ByteAPI.auth.refresh();
          setToken(refreshed.access_token);
          const me = await ByteAPI.auth.me();
          if (!cancelled) {
            setUser(me.user);
            setOrg(me.org);
            setAuthState("authenticated");
          }
          return true;
        } catch {
          clearToken();
          if (!cancelled) {
            setUser(null);
            setOrg(null);
            setAuthState("unauthenticated");
            router.replace(signInPath);
          }
          return false;
        }
      }
    };

    const load = async () => {
      try {
        const healthData = await ByteAPI.health.check();
        if (!cancelled) {
          setHealth(healthData);
          setError(null);
        }
      } catch (err) {
        if (!cancelled) setError(asText(err));
      }
      const sessionReady = await syncSession();
      if (!sessionReady) return;
      try {
        const metrics = await ByteAPI.health.metrics();
        if (!cancelled) {
          setLiveStats({
            rps: 0,
            cache_hit_rate: metrics.cache_hit_rate,
            avg_latency_ms: metrics.avg_latency_ms,
            tokens_per_sec: 0,
            active_requests: 0,
          });
        }
      } catch {
        if (!cancelled) setLiveStats(null);
      }
    };
    void load();
    const interval = window.setInterval(() => void load(), 24000);
    return () => {
      cancelled = true;
      window.clearInterval(interval);
    };
  }, [pathname, router]);

  const activeLabel = useMemo(() => navItems.find((item) => pathname === item.href)?.label ?? "Portal", [pathname]);

  const logout = () => {
    void ByteAPI.auth.logout().catch(() => undefined);
    clearToken();
    router.push("/login");
  };

  if (authState !== "authenticated") {
    return (
      <main className="grid min-h-[100dvh] place-items-center bg-background px-4">
        <section className="w-full max-w-md rounded-lg border border-line bg-panel/92 p-6 shadow-[0_28px_70px_-54px_hsl(var(--shadow-hue))] backdrop-blur-xl">
          <span className="inline-flex h-9 items-center rounded-md bg-foreground px-2.5 font-mono text-sm font-semibold text-background">&gt;b_</span>
          <h1 className="mt-4 text-lg font-semibold tracking-tight text-foreground">
            {authState === "checking" ? "Checking your session" : "Sign in required"}
          </h1>
          <p className="mt-2 text-sm leading-6 text-muted">
            {authState === "checking"
              ? "Verifying your Bytevion workspace session."
              : "Sign in to your Bytevion workspace to load runtime controls."}
          </p>
          {authState === "unauthenticated" ? (
            <Button className="mt-5 w-full" onClick={() => router.push(`/login?next=${encodeURIComponent(pathname || "/dashboard")}`)}>
              Sign in to Bytevion
            </Button>
          ) : null}
        </section>
      </main>
    );
  }

  return (
    <div className="min-h-[100dvh] overflow-x-hidden bg-background text-foreground">
      <aside className="fixed inset-y-0 left-0 z-40 hidden w-[88px] flex-col border-r border-line bg-panel/88 backdrop-blur-xl lg:flex">
        <Link
          href="/dashboard"
          className="focus-ring mx-4 mt-4 flex h-11 items-center justify-center rounded-md bg-foreground font-mono text-sm font-semibold text-background"
        >
          &gt;b_
        </Link>
        <nav className="mt-6 flex flex-col gap-1.5 px-3">
          {navItems.map((item) => {
            const Icon = item.icon;
            const active = pathname === item.href;
            return (
              <Link
                key={item.href}
                href={item.href}
                title={item.label}
                className={clsx(
                  "focus-ring relative flex h-11 flex-col items-center justify-center gap-1 rounded-md border text-[0.6rem] font-medium transition duration-200",
                  active
                    ? "border-accent/40 bg-accent-soft text-accent"
                    : "border-transparent text-subtle hover:bg-panel-strong hover:text-foreground",
                )}
              >
                <Icon size={19} weight={active ? "fill" : "regular"} />
                <span>{item.label}</span>
              </Link>
            );
          })}
        </nav>
        <div className="mt-auto grid gap-2 p-3">
          <IconButton
            label={resolvedTheme === "dark" ? "Use light theme" : "Use dark theme"}
            onClick={() => setTheme(resolvedTheme === "dark" ? "light" : "dark")}
          >
            {resolvedTheme === "dark" ? <Sun size={18} /> : <Moon size={18} />}
          </IconButton>
        </div>
      </aside>

      <header className="sticky top-0 z-30 border-b border-line bg-panel/86 backdrop-blur-xl lg:ml-[88px]">
        <div className="mx-auto grid max-w-[1500px] gap-3 px-4 py-3.5 sm:px-6">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              <button
                type="button"
                className="focus-ring flex h-10 w-10 items-center justify-center rounded-md border border-line bg-panel text-foreground lg:hidden"
                aria-label="Toggle navigation"
                onClick={() => setMobileOpen((value) => !value)}
              >
                <SquaresFour size={20} />
              </button>
              <h1 className="truncate text-base font-semibold tracking-tight text-foreground">{activeLabel}</h1>
            </div>
            <div className="flex flex-wrap items-center justify-end gap-2">
              <StatusPill status={health?.status ?? "checking"} />
              <div className="hidden max-w-[20rem] truncate rounded-md border border-line bg-background/55 px-3 py-2 text-xs text-muted sm:block">
                {org?.name ?? (user ? "Local workspace" : "Signed out")}
                {user ? <span className="text-subtle"> · {user.email}</span> : null}
              </div>
              <button
                type="button"
                className="focus-ring flex h-9 w-9 items-center justify-center rounded-md border border-line bg-panel text-muted hover:text-accent lg:hidden"
                aria-label={resolvedTheme === "dark" ? "Use light theme" : "Use dark theme"}
                onClick={() => setTheme(resolvedTheme === "dark" ? "light" : "dark")}
              >
                {resolvedTheme === "dark" ? <Sun size={18} /> : <Moon size={18} />}
              </button>
              <Button variant="quiet" onClick={user ? logout : () => router.push("/login")}>
                {user ? "Sign out" : "Sign in"}
              </Button>
            </div>
          </div>
          <div className="hidden grid-cols-4 gap-2 sm:grid">
            <RuntimeCell label="Database" value={statusValue(health?.database)} />
            <RuntimeCell label="Gateway" value={statusValue(health?.gateway)} />
            <RuntimeCell label="Latency" value={ms(liveStats?.avg_latency_ms)} />
            <RuntimeCell label="Cache hit" value={percent(liveStats?.cache_hit_rate)} />
          </div>
        </div>
        {error ? (
          <div className="border-t border-line bg-negative/10 px-4 py-2 text-sm text-negative lg:hidden">{error}</div>
        ) : null}
        {mobileOpen ? (
          <nav className="grid grid-cols-2 gap-2 border-t border-line px-4 py-4 sm:grid-cols-3 lg:hidden">
            {navItems.map((item) => {
              const Icon = item.icon;
              const active = pathname === item.href;
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  onClick={() => setMobileOpen(false)}
                  className={clsx(
                    "focus-ring flex items-center gap-2 rounded-md border px-3 py-3 text-xs font-medium",
                    active ? "border-accent/40 bg-accent-soft text-accent" : "border-line bg-panel text-muted",
                  )}
                >
                  <Icon className="shrink-0" size={18} />
                  <span>{item.label}</span>
                </Link>
              );
            })}
          </nav>
        ) : null}
      </header>

      <div className="lg:ml-[88px]">
        <main
          id="main-content"
          className={clsx("mx-auto grid max-w-[1500px] gap-4 px-4 py-6 sm:px-6", pathname === "/dashboard" && "xl:grid-cols-[minmax(0,1fr)_312px]")}
        >
          <div className="min-w-0">{children}</div>
          {pathname === "/dashboard" ? (
            <aside className="hidden xl:block">
              <div className="sticky top-28 grid gap-4">
                <section className="rounded-lg border border-line bg-panel/90 p-5">
                  <div className="mb-3 flex items-center justify-between gap-2 border-b border-line/70 pb-2.5">
                    <p className="eyebrow">Runtime</p>
                    <Pulse className="text-accent" size={18} />
                  </div>
                  <div className="grid gap-2.5 text-sm">
                    <RailRow label="Database" status={statusValue(health?.database)} />
                    <RailRow label="Gateway" status={statusValue(health?.gateway)} />
                    <RailRow label="Execution" status={statusValue(health?.sandbox)} />
                    <RailRow label="Cache" status={statusValue(health?.kv_cache)} />
                  </div>
                </section>
                <section className="rounded-lg border border-line bg-panel/90 p-5">
                  <div className="mb-3 flex items-center justify-between gap-2 border-b border-line/70 pb-2.5">
                    <p className="eyebrow">Live evidence</p>
                    <ChartLineUp className="text-accent" size={18} />
                  </div>
                  <div className="grid grid-cols-2 gap-2.5">
                    <MiniMetric label="Cache hit" value={percent(liveStats?.cache_hit_rate)} />
                    <MiniMetric label="Latency" value={ms(liveStats?.avg_latency_ms)} />
                    <MiniMetric label="Active" value={compactNumber(liveStats?.active_requests ?? 0)} />
                    <MiniMetric label="Tokens/s" value={compactNumber(liveStats?.tokens_per_sec ?? 0)} />
                  </div>
                </section>
                {error ? (
                  <section className="rounded-lg border border-negative/30 bg-negative/10 p-4 text-sm leading-6 text-negative">
                    {error}
                  </section>
                ) : null}
              </div>
            </aside>
          ) : null}
        </main>
      </div>
    </div>
  );
}

function RailRow({ label, status }: { label: string; status: string }) {
  return (
    <div className="flex items-center justify-between gap-3">
      <span className="text-muted">{label}</span>
      <StatusPill status={status} />
    </div>
  );
}

function MiniMetric({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-md border border-line/80 bg-background/55 p-3">
      <p className="truncate text-xs text-muted">{label}</p>
      <p className="mt-1 truncate font-mono text-sm font-semibold tabular text-foreground">{value}</p>
    </div>
  );
}

function RuntimeCell({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-md border border-line bg-background/55 px-3 py-2">
      <p className="truncate text-xs text-subtle">{label}</p>
      <p className="mt-0.5 truncate font-mono text-sm text-foreground">{value}</p>
    </div>
  );
}
