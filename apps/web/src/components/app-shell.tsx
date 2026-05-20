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
import type { HealthResponse, LiveStats, RuntimeResponse, User, Organization } from "@/lib/types";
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
  const [runtime, setRuntime] = useState<RuntimeResponse | null>(null);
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
        const [healthData, runtimeData] = await Promise.all([ByteAPI.health.check(), ByteAPI.health.runtime()]);
        if (!cancelled) {
          setHealth(healthData);
          setRuntime(runtimeData);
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

  const activeLabel = useMemo(() => navItems.find((item) => pathname === item.href)?.label ?? ">b_ portal", [pathname]);

  const logout = () => {
    void ByteAPI.auth.logout().catch(() => undefined);
    clearToken();
    router.push("/login");
  };

  if (authState !== "authenticated") {
    return (
      <main className="grid min-h-[100dvh] place-items-center bg-background px-4">
        <section className="signal-scan w-full max-w-md border border-line bg-panel/92 p-5 shadow-[0_28px_70px_-54px_hsl(var(--shadow-hue))] backdrop-blur-xl">
          <p className="font-mono text-xs uppercase tracking-[0.16em] text-accent">&gt;b_ access</p>
          <h1 className="mt-3 font-mono text-lg font-semibold uppercase tracking-[0.08em] text-foreground">
            {authState === "checking" ? "Checking Byte session" : "Sign in required"}
          </h1>
          <p className="mt-3 text-xs leading-5 text-muted">
            {authState === "checking"
              ? "Verifying workspace session."
              : "Open a Byte workspace before runtime controls load."}
          </p>
          {authState === "unauthenticated" ? (
            <Button className="mt-5 w-full" onClick={() => router.push(`/login?next=${encodeURIComponent(pathname || "/dashboard")}`)}>
              Sign in to Byte
            </Button>
          ) : null}
        </section>
      </main>
    );
  }

  return (
    <div className="min-h-[100dvh] overflow-x-hidden bg-background text-foreground">
      <aside className="fixed inset-y-0 left-0 z-40 hidden w-[84px] flex-col border-r border-line bg-panel/88 backdrop-blur-xl lg:flex">
        <Link href="/dashboard" className="focus-ring mx-3 mt-3 flex h-12 items-center justify-center border border-line bg-foreground px-1 font-mono text-sm font-semibold tracking-tight text-background">
          &gt;b_
        </Link>
        <nav className="mt-5 flex flex-col gap-1 px-3">
          {navItems.map((item) => {
            const Icon = item.icon;
            const active = pathname === item.href;
            return (
              <Link
                key={item.href}
                href={item.href}
                title={item.label}
                className={clsx(
                  "focus-ring relative flex h-10 items-center justify-center border border-transparent transition duration-200",
                  active ? "border-accent/50 bg-accent-soft text-accent" : "text-muted hover:border-line hover:bg-panel-strong hover:text-foreground",
                )}
              >
                {active ? <span className="absolute left-0 top-2 h-6 w-px bg-accent" aria-hidden="true" /> : null}
                <Icon size={20} weight={active ? "fill" : "regular"} />
              </Link>
            );
          })}
        </nav>
        <div className="mt-auto grid gap-2 border-t border-line p-3">
          <IconButton label={resolvedTheme === "dark" ? "Use light theme" : "Use dark theme"} onClick={() => setTheme(resolvedTheme === "dark" ? "light" : "dark")}>
            {resolvedTheme === "dark" ? <Sun size={18} /> : <Moon size={18} />}
          </IconButton>
          <button type="button" onClick={logout} className="focus-ring border border-line bg-panel-strong px-2 py-2 font-mono text-[0.62rem] uppercase tracking-[0.12em] text-muted transition hover:border-accent/50 hover:text-accent">
            Exit
          </button>
        </div>
      </aside>

      <header className="sticky top-0 z-30 border-b border-line bg-panel/86 backdrop-blur-xl lg:ml-[84px]">
        <div className="mx-auto grid max-w-[1500px] gap-3 px-4 py-3 sm:px-5">
          <div className="flex min-w-0 flex-wrap items-center justify-between gap-3">
          <div className="flex min-w-0 items-center gap-3">
            <button
              type="button"
              className="focus-ring flex h-10 w-10 items-center justify-center border border-line bg-panel text-foreground lg:hidden"
              onClick={() => setMobileOpen((value) => !value)}
            >
              <SquaresFour size={20} />
            </button>
            <button
              type="button"
              className="focus-ring flex h-10 w-10 items-center justify-center border border-line bg-panel text-muted md:hidden"
              aria-label={resolvedTheme === "dark" ? "Use light theme" : "Use dark theme"}
              onClick={() => setTheme(resolvedTheme === "dark" ? "light" : "dark")}
            >
              {resolvedTheme === "dark" ? <Sun size={18} /> : <Moon size={18} />}
            </button>
            <div className="min-w-0">
              <p className="font-mono text-[0.62rem] uppercase tracking-[0.16em] text-accent">&gt;b_ control</p>
              <h1 className="truncate font-mono text-sm font-semibold uppercase tracking-[0.1em] text-foreground">{activeLabel}</h1>
            </div>
          </div>
          <div className="hidden min-w-0 flex-wrap items-center justify-end gap-2 md:flex">
            <StatusPill status={health?.status ?? "checking"} />
            <div className="max-w-[18rem] truncate border border-line bg-background/55 px-3 py-2 font-mono text-xs text-muted">
              {org?.name ?? (user ? "local workspace" : "signed out")}
            </div>
            <IconButton label={resolvedTheme === "dark" ? "Use light theme" : "Use dark theme"} onClick={() => setTheme(resolvedTheme === "dark" ? "light" : "dark")}>
              {resolvedTheme === "dark" ? <Sun size={18} /> : <Moon size={18} />}
            </IconButton>
            {user ? (
              <Button variant="quiet" onClick={logout}>
                Sign out
              </Button>
            ) : (
              <Button variant="quiet" onClick={() => router.push("/login")}>
                Sign in
              </Button>
            )}
          </div>
          </div>
          <div className="hidden min-w-0 grid-cols-4 gap-px overflow-hidden border border-line bg-line md:grid">
            <RuntimeCell label="db" value={health?.database ?? "checking"} />
            <RuntimeCell label="gateway" value={health?.gateway ?? "checking"} />
            <RuntimeCell label="latency" value={ms(liveStats?.avg_latency_ms)} />
            <RuntimeCell label="cache" value={percent(liveStats?.cache_hit_rate)} />
          </div>
        </div>
        {error ? (
          <div className="border-t border-line bg-negative/10 px-4 py-2 text-sm text-negative lg:hidden">{error}</div>
        ) : null}
        {mobileOpen ? (
          <nav className="grid min-w-0 grid-cols-2 gap-2 border-t border-line px-4 py-4 sm:grid-cols-3 lg:hidden">
            {navItems.map((item) => {
              const Icon = item.icon;
              const active = pathname === item.href;
              return (
                <Link
                  key={item.href}
                href={item.href}
                onClick={() => setMobileOpen(false)}
                className={clsx(
                    "focus-ring flex min-w-0 items-center gap-2 border px-3 py-3 font-mono text-xs uppercase tracking-[0.1em]",
                    active ? "border-accent bg-accent-soft text-accent" : "border-line bg-panel text-muted",
                  )}
                >
                  <Icon className="shrink-0" size={18} />
                  <span className="min-w-0 break-words">{item.label}</span>
                </Link>
              );
            })}
          </nav>
        ) : null}
      </header>

      <div className="lg:ml-[84px]">
        <main id="main-content" className={clsx("mx-auto grid max-w-[1500px] gap-4 px-4 py-4 sm:px-5", pathname === "/dashboard" && "xl:grid-cols-[minmax(0,1fr)_300px]")}>
          <div className="min-w-0">{children}</div>
          {pathname === "/dashboard" ? (<aside className="hidden min-w-0 xl:block">
            <div className="sticky top-28 grid gap-3">
              <section className="border border-line bg-panel/90 p-3">
                <div className="mb-3 flex min-w-0 flex-wrap items-center justify-between gap-2 border-b border-line/70 pb-2">
                  <p className="font-mono text-[0.64rem] uppercase tracking-[0.16em] text-muted">runtime</p>
                  <Pulse className="text-accent" size={18} />
                </div>
                <div className="grid gap-2 text-sm">
                  <div className="flex min-w-0 items-center justify-between gap-3">
                    <span className="min-w-0 break-words text-muted">database</span>
                    <StatusPill status={statusValue(health?.database)} />
                  </div>
                  <div className="flex min-w-0 items-center justify-between gap-3">
                    <span className="min-w-0 break-words text-muted">gateway</span>
                    <StatusPill status={statusValue(health?.gateway)} />
                  </div>
                  <div className="flex min-w-0 items-center justify-between gap-3">
                    <span className="min-w-0 break-words text-muted">execution</span>
                    <StatusPill status={statusValue(health?.sandbox)} />
                  </div>
                  <div className="flex min-w-0 items-center justify-between gap-3">
                    <span className="min-w-0 break-words text-muted">cache</span>
                    <StatusPill status={statusValue(health?.kv_cache)} />
                  </div>
                </div>
              </section>
              <section className="border border-line bg-panel/90 p-3">
                <div className="mb-3 flex min-w-0 flex-wrap items-center justify-between gap-2 border-b border-line/70 pb-2">
                  <p className="font-mono text-[0.64rem] uppercase tracking-[0.16em] text-muted">live evidence</p>
                  <ChartLineUp className="text-accent" size={18} />
                </div>
                <div className="grid min-w-0 grid-cols-2 gap-px overflow-hidden border border-line bg-line">
                  <MiniMetric label="cache" value={percent(liveStats?.cache_hit_rate)} />
                  <MiniMetric label="latency" value={ms(liveStats?.avg_latency_ms)} />
                  <MiniMetric label="active" value={compactNumber(liveStats?.active_requests ?? 0)} />
                  <MiniMetric label="tokens/s" value={compactNumber(liveStats?.tokens_per_sec ?? 0)} />
                </div>
              </section>
              <section className="border border-line bg-panel/90 p-3">
                <p className="font-mono text-[0.64rem] uppercase tracking-[0.16em] text-muted">modules</p>
                <div className="mt-3 flex flex-wrap gap-1.5">
                  {(runtime?.modules ?? ["router", "native outcomes", "local runner"]).slice(0, 8).map((module) => (
                    <span key={module} className="border border-line bg-background/55 px-2 py-1 font-mono text-[0.64rem] uppercase tracking-[0.08em] text-muted">
                      {module}
                    </span>
                  ))}
                </div>
              </section>
              {error ? (
                <section className="border border-negative/30 bg-negative/10 p-3 text-sm leading-6 text-negative">
                  {error}
                </section>
              ) : null}
              {user ? (
                <section className="border border-line bg-panel/90 p-3">
                  <p className="font-mono text-[0.64rem] uppercase tracking-[0.16em] text-muted">session</p>
                  <p className="mt-2 truncate font-mono text-xs text-foreground">{user.email}</p>
                </section>
              ) : (
                <IconButton label="Sign in" onClick={() => router.push("/login")}>
                  <Key size={18} />
                </IconButton>
              )}
            </div>
          </aside>) : null}
        </main>
      </div>
    </div>
  );
}

function MiniMetric({ label, value }: { label: string; value: string }) {
  return (
    <div className="min-w-0 overflow-hidden bg-background/70 p-2.5">
      <p className="min-w-0 break-words font-mono text-[0.62rem] uppercase tracking-[0.1em] text-subtle">{label}</p>
      <p className="mt-1 min-w-0 break-words font-mono text-xs text-foreground">{value}</p>
    </div>
  );
}

function RuntimeCell({ label, value }: { label: string; value: string }) {
  return (
    <div className="min-w-0 overflow-hidden bg-background/58 px-3 py-2">
      <p className="min-w-0 break-words font-mono text-[0.6rem] uppercase tracking-[0.12em] text-subtle">{label}</p>
      <p className="mt-1 truncate font-mono text-xs text-foreground">{value}</p>
    </div>
  );
}
