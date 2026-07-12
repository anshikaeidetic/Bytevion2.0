"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useMemo, useState } from "react";
import clsx from "clsx";
import {
  ChatCircleText,
  Chart,
  Circuitry,
  Database,
  FileText,
  GearSix,
  GitBranch,
  Key,
  Landmark,
  ListMagnifyingGlass,
  PlugsConnected,
  Receipt,
  SquaresFour,
  Users,
  WalletCards,
  Wrench,
} from "@/components/ui/icon";
import { ByteAPI, clearToken, getToken, setToken } from "@/lib/api";
import { ThemeToggle } from "@/components/theme-toggle";
import type { HealthResponse, User, Organization } from "@/lib/types";
import { Button, StatusPill } from "@/components/ui/primitives";
import { asText } from "@/lib/format";

const navGroups = [
  {
    label: "Intelligence",
    items: [
      { href: "/spend", label: "AI Spend", icon: Chart },
      { href: "/people", label: "People", icon: Users },
      { href: "/tools", label: "Tools", icon: Wrench },
      { href: "/requests", label: "Requests", icon: ListMagnifyingGlass },
    ],
  },
  {
    label: "Optimization",
    items: [
      { href: "/operations", label: "Optimization Lab", icon: Database },
      { href: "/dashboard", label: "Runtime overview", icon: SquaresFour },
      { href: "/compare", label: "Compare", icon: GitBranch },
    ],
  },
  {
    label: "Configuration",
    items: [
      { href: "/connections", label: "Connections", icon: Landmark },
      { href: "/models", label: "Models", icon: Circuitry },
      { href: "/keys", label: "Keys", icon: Key },
      { href: "/onboarding", label: "Integrations", icon: FileText },
      { href: "/setup", label: "Setup", icon: PlugsConnected },
    ],
  },
  {
    label: "Governance",
    items: [
      { href: "/budgets", label: "Budgets", icon: WalletCards },
      { href: "/reconciliation", label: "Reconciliation", icon: Receipt },
      { href: "/settings", label: "Settings", icon: GearSix },
    ],
  },
  {
    label: "Workspace",
    items: [
      { href: "/chat", label: "Chat", icon: ChatCircleText },
      { href: "/mcp", label: "MCP", icon: PlugsConnected },
    ],
  },
];
const navItems = navGroups.flatMap((group) => group.items);

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const router = useRouter();
  const [health, setHealth] = useState<HealthResponse | null>(null);

  const [user, setUser] = useState<User | null>(null);
  const [org, setOrg] = useState<Organization | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [authState, setAuthState] = useState<"checking" | "authenticated" | "unauthenticated">("checking");
  const [mobileOpen, setMobileOpen] = useState(false);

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
        <section className="w-full max-w-md rounded-lg border border-line bg-panel p-6 shadow-sm">
          <span className="inline-flex h-9 items-center rounded-md bg-foreground px-2.5 font-mono text-sm font-semibold text-background">&gt;b_</span>
          <h1 className="mt-4 text-lg font-semibold tracking-tight text-foreground">
            {authState === "checking" ? "Checking your session" : "Sign in required"}
          </h1>
          <p className="mt-2 text-sm leading-6 text-muted">
            {authState === "checking"
              ? "Verifying your Byte workspace session."
              : "Sign in to your Byte workspace to load runtime controls."}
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
      <aside className="fixed inset-y-0 left-0 z-40 hidden w-56 flex-col border-r border-line bg-panel/92 backdrop-blur-xl lg:flex">
        <Link
          href="/dashboard"
          className="focus-ring mx-4 mt-4 flex h-11 items-center gap-2 rounded-md bg-foreground px-3 font-mono text-sm font-semibold text-background"
        >
          <span>&gt;b_</span><span className="font-sans text-xs font-medium">Byte Admin</span>
        </Link>
        <nav className="mt-5 flex min-h-0 flex-1 flex-col overflow-y-auto px-3 pb-4 scrollbar-thin">
          {navGroups.map((group) => (
            <div
              key={group.label}
              className="mb-4 flex flex-col gap-1"
            >
              <p className="px-2 pb-1 text-[0.62rem] font-semibold uppercase tracking-wider text-subtle">{group.label}</p>
              {group.items.map((item) => {
                const Icon = item.icon;
                const active = pathname === item.href;
                return (
                  <Link
                    key={item.href}
                    href={item.href}
                    title={item.label}
                    aria-current={active ? "page" : undefined}
                    className={clsx(
                      "focus-ring relative flex h-9 items-center gap-2.5 rounded-md px-2.5 text-xs font-medium transition-colors duration-150",
                      active ? "bg-panel-strong text-foreground" : "text-subtle hover:bg-panel-strong hover:text-foreground",
                    )}
                  >
                    {active ? <span className="absolute left-0 top-1.5 bottom-1.5 w-0.5 rounded-full bg-accent" aria-hidden /> : null}
                    <Icon size={16} weight="regular" className={clsx("shrink-0", active && "text-accent")} />
                    <span className="truncate">{item.label}</span>
                  </Link>
                );
              })}
            </div>
          ))}
        </nav>
        <div className="mt-auto grid gap-2 p-3">
          <ThemeToggle className="focus-ring flex h-10 w-10 items-center justify-center rounded-md border border-line bg-panel text-muted transition-colors duration-150 hover:border-accent/50 hover:text-accent" />
        </div>
      </aside>

      <header className="sticky top-0 z-30 border-b border-line bg-panel/86 backdrop-blur-xl lg:ml-56">
        <div className="mx-auto grid max-w-[1500px] gap-3 px-4 py-3.5 sm:px-6">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              <button
                type="button"
                className="focus-ring flex h-10 w-10 items-center justify-center rounded-md border border-line bg-panel text-muted transition-colors duration-150 hover:border-accent/50 hover:text-accent lg:hidden"
                aria-label="Toggle navigation"
                onClick={() => setMobileOpen((value) => !value)}
              >
                <SquaresFour size={18} />
              </button>
              <span className="truncate text-xs font-semibold uppercase tracking-wider text-subtle">{activeLabel}</span>
            </div>
            <div className="flex flex-wrap items-center justify-end gap-2">
              <StatusPill status={health?.status ?? "checking"} />
              <div className="hidden max-w-[20rem] truncate rounded-md border border-line bg-background/55 px-3 py-2 text-xs text-muted sm:block">
                {org?.name ?? (user ? "Local workspace" : "Signed out")}
                {user ? <span className="text-subtle"> / {user.email}</span> : null}
              </div>
              <ThemeToggle className="focus-ring flex h-9 w-9 items-center justify-center rounded-md border border-line bg-panel text-muted transition-colors duration-150 hover:border-accent/50 hover:text-accent lg:hidden" />
              <Button variant="quiet" onClick={user ? logout : () => router.push("/login")}>
                {user ? "Sign out" : "Sign in"}
              </Button>
            </div>
          </div>
        </div>
        {error ? (
          <div className="border-t border-line bg-negative/10 px-4 py-2 text-sm text-negative">{error}</div>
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
                  aria-current={active ? "page" : undefined}
                  className={clsx(
                    "focus-ring relative flex items-center gap-2 overflow-hidden rounded-md border px-3 py-3 text-xs font-medium transition-colors duration-150",
                    active ? "border-line bg-panel-strong text-foreground" : "border-line bg-panel text-muted",
                  )}
                >
                  {active ? <span className="absolute inset-y-1.5 left-0 w-0.5 rounded-full bg-accent" aria-hidden /> : null}
                  <Icon className={clsx("shrink-0", active && "text-accent")} size={18} />
                  <span>{item.label}</span>
                </Link>
              );
            })}
          </nav>
        ) : null}
      </header>

      <div className="lg:ml-56">
        <main id="main-content" className="mx-auto max-w-[1500px] px-4 py-6 sm:px-6">
          {children}
        </main>
      </div>
    </div>
  );
}
