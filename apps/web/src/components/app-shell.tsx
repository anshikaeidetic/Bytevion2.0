"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useMemo, useState } from "react";
import clsx from "clsx";
import { ChatCircleText, Circuitry, Database, GearSix, GitBranch, ICON, Key, ListMagnifyingGlass, PlugsConnected, SquaresFour, Terminal, WarningCircle, X } from "@/components/ui/icon";
import { ByteAPI, clearToken, getToken, setToken } from "@/lib/api";
import { ThemeToggle } from "@/components/theme-toggle";
import type { HealthResponse, User, Organization } from "@/lib/types";
import { Button, StatusPill } from "@/components/ui/primitives";
import { asText } from "@/lib/format";

// nav grouped Build/Run/Operate; dividers separate groups
const navGroups = [
  [{ href: "/dashboard", label: "Dashboard", icon: SquaresFour }],
  [
    { href: "/setup", label: "Setup", icon: PlugsConnected },
    { href: "/onboarding", label: "CLI", icon: Terminal },
    { href: "/models", label: "Models", icon: Circuitry },
    { href: "/keys", label: "Keys", icon: Key },
  ],
  [
    { href: "/chat", label: "Chat", icon: ChatCircleText },
    { href: "/compare", label: "Compare", icon: GitBranch },
    { href: "/requests", label: "Requests", icon: ListMagnifyingGlass },
  ],
  [
    { href: "/operations", label: "Operations", icon: Database },
    { href: "/mcp", label: "MCP", icon: PlugsConnected },
    { href: "/settings", label: "Settings", icon: GearSix },
  ],
];
const navItems = navGroups.flat();
// under-lg bottom bar shows these four; the rest open via the Menu sheet
const primaryMobile = ["/dashboard", "/chat", "/requests", "/operations"];

// shared nav classes for rail, mobile bar, and sheet. active = neutral fill + foreground text
// (icon stays foreground at the call site; the only accent is a thin left tick on rail/sheet).
function navItemClass(active: boolean, layout: "rail" | "bar" | "sheet"): string {
  return clsx(
    "focus-ring relative transition-colors duration-150",
    layout === "rail" && "flex h-12 flex-col items-center justify-center gap-1 rounded-[var(--radius-control)] text-[0.6875rem] font-medium",
    layout === "bar" && "flex flex-col items-center justify-center gap-1 rounded-[var(--radius-control)] py-1.5 text-[0.6875rem] font-medium",
    layout === "sheet" && "flex items-center gap-2 overflow-hidden rounded-[var(--radius-control)] px-3 py-3 text-xs font-medium",
    active ? "bg-panel-strong text-foreground" : "text-muted hover:bg-panel-strong hover:text-foreground",
  );
}

// Thin, vertically-inset accent tick marking the current item. Inset clears the rounded
// corners so it reads as a deliberate marker, not a bar pinned to the fill's edge.
const NAV_TICK = "absolute left-0 inset-y-2.5 w-0.5 rounded-full bg-accent/60";

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const router = useRouter();
  const [health, setHealth] = useState<HealthResponse | null>(null);

  const [user, setUser] = useState<User | null>(null);
  const [org, setOrg] = useState<Organization | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [authState, setAuthState] = useState<"checking" | "authenticated" | "unauthenticated">("checking");
  const [mobileOpen, setMobileOpen] = useState(false);
  const [retryTick, setRetryTick] = useState(0);

  useEffect(() => {
    let cancelled = false;
    const nextPath = pathname && pathname !== "/" ? pathname : "/dashboard";
    const signInPath = `/login?next=${encodeURIComponent(nextPath)}`;

    const syncSession = async () => {
      if (!getToken()) {
        try {
          const refreshed = await ByteAPI.auth.refresh();
          setToken(refreshed.access_token);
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
      await syncSession();
    };
    void load();
    const interval = window.setInterval(() => void load(), 24000);
    return () => {
      cancelled = true;
      window.clearInterval(interval);
    };
  }, [pathname, router, retryTick]);

  const activeLabel = useMemo(() => navItems.find((item) => pathname === item.href)?.label ?? "Portal", [pathname]);

  const logout = () => {
    void ByteAPI.auth.logout().catch(() => undefined);
    clearToken();
    router.push("/login");
  };

  if (authState !== "authenticated") {
    if (authState === "checking") {
      // Skeleton of the real shell so the authenticated layout resolves in place, no layout shift.
      return (
        <div className="min-h-[100dvh] overflow-x-hidden bg-background">
          <aside className="fixed inset-y-0 left-0 z-40 hidden w-[88px] flex-col border-r border-line bg-panel lg:flex" aria-hidden>
            <span className="mx-3 mt-4 h-11 rounded-[var(--radius-control)] shimmer" />
            <div className="mt-6 grid gap-1 px-3">
              {navItems.map((item) => (
                <span key={item.href} className="h-12 rounded-[var(--radius-control)] shimmer" />
              ))}
            </div>
          </aside>
          <header className="sticky top-0 z-30 border-b border-line bg-panel lg:ml-[88px]" aria-hidden>
            <div className="mx-auto flex max-w-[1500px] items-center justify-between gap-3 px-4 py-3 sm:px-6">
              <span className="h-5 w-28 rounded-[var(--radius-chip)] shimmer" />
              <span className="h-8 w-40 rounded-[var(--radius-chip)] shimmer" />
            </div>
          </header>
          <div className="lg:ml-[88px]">
            <main className="mx-auto max-w-[1500px] px-4 py-6 sm:px-6">
              <span className="sr-only" role="status">
                Verifying your Bytevion workspace session.
              </span>
              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                {Array.from({ length: 4 }).map((_, index) => (
                  <div key={index} className="h-28 rounded-[var(--radius-surface)] border border-line bg-panel shadow-[var(--shadow-1)]">
                    <div className="p-4">
                      <span className="block h-3 w-20 rounded-[var(--radius-chip)] shimmer" />
                      <span className="mt-3 block h-7 w-24 rounded-[var(--radius-chip)] shimmer" />
                    </div>
                  </div>
                ))}
              </div>
            </main>
          </div>
        </div>
      );
    }
    return (
      <main className="grid min-h-[100dvh] place-items-center bg-background px-4">
        <section className="w-full max-w-md rounded-[var(--radius-surface)] border border-line bg-panel p-6 shadow-[var(--shadow-2)]">
          <span className="inline-flex h-9 items-center rounded-[var(--radius-control)] bg-foreground px-2.5 font-mono text-sm font-semibold text-background">&gt;b_</span>
          <h1 className="mt-4 text-lg font-semibold tracking-tight text-foreground">Sign in required</h1>
          <p className="mt-2 text-sm leading-6 text-muted">Sign in to your Bytevion workspace to load runtime controls.</p>
          <Button className="mt-5 w-full" onClick={() => router.push(`/login?next=${encodeURIComponent(pathname || "/dashboard")}`)}>
            Sign in to Bytevion
          </Button>
        </section>
      </main>
    );
  }

  return (
    <div className="min-h-[100dvh] overflow-x-hidden bg-background text-foreground">
      <aside className="fixed inset-y-0 left-0 z-40 hidden w-[88px] flex-col border-r border-line bg-panel lg:flex">
        {/* mx-3 matches nav px-3 so the brand chip and item fills share left/right edges */}
        <Link
          href="/dashboard"
          className="focus-ring mx-3 mt-4 flex h-11 items-center justify-center rounded-[var(--radius-control)] bg-foreground font-mono text-sm font-semibold text-background"
        >
          &gt;b_
        </Link>
        <nav className="mt-6 flex flex-col px-3" aria-label="Primary">
          {navGroups.map((group, groupIndex) => (
            <div
              key={group[0].href}
              className={clsx("flex flex-col gap-1", groupIndex > 0 && "mt-3 border-t border-line/70 pt-3")}
            >
              {group.map((item) => {
                const Icon = item.icon;
                const active = pathname === item.href;
                return (
                  <Link
                    key={item.href}
                    href={item.href}
                    title={item.label}
                    aria-current={active ? "page" : undefined}
                    className={navItemClass(active, "rail")}
                  >
                    {active ? <span className={NAV_TICK} aria-hidden /> : null}
                    <Icon size={ICON.nav} weight="regular" />
                    <span>{item.label}</span>
                  </Link>
                );
              })}
            </div>
          ))}
        </nav>
        <div className="mt-auto p-3">
          <ThemeToggle className="focus-ring flex h-9 w-full items-center justify-center rounded-[var(--radius-control)] border border-line bg-panel text-muted transition-colors duration-150 hover:border-accent/50 hover:text-accent" />
        </div>
      </aside>

      <header className="sticky top-0 z-30 border-b border-line bg-panel lg:ml-[88px]">
        {/* single items-center row; right cluster controls all share h-8 for a flush baseline */}
        <div className="mx-auto flex max-w-[1500px] items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <span className="min-w-0 truncate text-xs font-semibold uppercase tracking-wider text-muted">{activeLabel}</span>
          <div className="flex min-w-0 items-center justify-end gap-2">
            <span className="inline-flex h-8 items-center">
              <StatusPill status={health?.status ?? "checking"} />
            </span>
            <div className="flex h-8 min-w-0 max-w-[20rem] items-center gap-1 rounded-[var(--radius-control)] border border-line bg-background/55 px-3 text-xs text-muted">
              <span className="truncate font-medium text-foreground">{org?.name ?? (user ? "Local workspace" : "Signed out")}</span>
              {user ? <span className="hidden truncate text-subtle sm:inline"> · {user.email}</span> : null}
            </div>
            <ThemeToggle className="focus-ring flex h-8 w-8 items-center justify-center rounded-[var(--radius-control)] border border-line bg-panel text-muted transition-colors duration-150 hover:border-accent/50 hover:text-accent lg:hidden" />
            <Button variant="quiet" onClick={user ? logout : () => router.push("/login")}>
              {user ? "Sign out" : "Sign in"}
            </Button>
          </div>
        </div>
        {mobileOpen ? (
          <nav id="mobile-nav" className="grid grid-cols-2 gap-2 border-t border-line px-4 py-4 sm:grid-cols-3 lg:hidden" aria-label="All destinations">
            {navItems.map((item) => {
              const Icon = item.icon;
              const active = pathname === item.href;
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  onClick={() => setMobileOpen(false)}
                  aria-current={active ? "page" : undefined}
                  className={navItemClass(active, "sheet")}
                >
                  {active ? <span className={NAV_TICK} aria-hidden /> : null}
                  <Icon className="shrink-0" size={ICON.lg} />
                  <span>{item.label}</span>
                </Link>
              );
            })}
          </nav>
        ) : null}
      </header>

      <div className="lg:ml-[88px]">
        <main id="main-content" className="mx-auto max-w-[1500px] px-4 py-6 pb-24 sm:px-6 lg:pb-6">
          {children}
        </main>
      </div>

      {/* condensed nav under lg: primary destinations + a Menu toggle for the rest */}
      <nav
        className="fixed inset-x-0 bottom-0 z-40 grid grid-cols-5 gap-1 border-t border-line bg-panel px-2 py-1.5 shadow-[var(--shadow-2)] lg:hidden"
        aria-label="Primary"
      >
        {navItems
          .filter((item) => primaryMobile.includes(item.href))
          .map((item) => {
            const Icon = item.icon;
            const active = pathname === item.href;
            return (
              <Link
                key={item.href}
                href={item.href}
                aria-current={active ? "page" : undefined}
                onClick={() => setMobileOpen(false)}
                className={navItemClass(active, "bar")}
              >
                <Icon size={ICON.nav} />
                <span>{item.label}</span>
              </Link>
            );
          })}
        <button
          type="button"
          onClick={() => setMobileOpen((value) => !value)}
          aria-expanded={mobileOpen}
          aria-controls="mobile-nav"
          className={clsx(navItemClass(mobileOpen, "bar"), "w-full")}
        >
          {mobileOpen ? <X size={ICON.nav} /> : <SquaresFour size={ICON.nav} />}
          <span>{mobileOpen ? "Close" : "Menu"}</span>
        </button>
      </nav>

      {/* health-poll failure: fixed-position toast + retry so a blip doesn't reflow the page */}
      {error ? (
        <div
          role="alert"
          className="fixed bottom-20 left-4 right-4 z-50 mx-auto flex max-w-md items-start gap-3 rounded-[var(--radius-surface)] border border-caution/40 bg-panel px-4 py-3 shadow-[var(--shadow-3)] lg:bottom-4 lg:left-auto lg:right-4 lg:mx-0"
        >
          <WarningCircle size={ICON.lg} weight="bold" className="mt-0.5 shrink-0 text-caution" />
          <div className="min-w-0 flex-1">
            <p className="text-sm font-medium text-foreground">Couldn&apos;t reach the gateway</p>
            <p className="mt-0.5 text-xs leading-5 text-muted">Retrying automatically every 24s. Your session is unaffected.</p>
          </div>
          <button
            type="button"
            onClick={() => setRetryTick((tick) => tick + 1)}
            className="focus-ring shrink-0 rounded-[var(--radius-control)] border border-line bg-panel-strong px-2.5 py-1 text-xs font-medium text-foreground transition-colors duration-150 hover:border-accent/50 hover:text-accent"
          >
            Retry
          </button>
        </div>
      ) : null}
    </div>
  );
}
