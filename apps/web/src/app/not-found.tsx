import Link from "next/link";
import { ArrowLeft, CaretRight } from "@/components/ui/icon";
import { buttonClassName } from "@/components/ui/primitives";

const QUICK_LINKS = [
  { href: "/dashboard", label: "Dashboard", detail: "Savings, latency, and live traffic" },
  { href: "/requests", label: "Requests", detail: "Per-request evidence and traces" },
  { href: "/setup", label: "Setup", detail: "Connect providers and import models" },
];

export default function NotFound() {
  return (
    <main className="flex min-h-[100dvh] items-center justify-center px-6 py-16">
      <section className="grid w-full max-w-3xl gap-6 rounded-[var(--radius-surface)] border border-line bg-panel p-6 shadow-[var(--shadow-2)] md:grid-cols-[1.1fr_0.9fr] md:p-8">
        <div>
          <p className="font-mono text-xs text-muted">404 · route missing</p>
          <h1 className="display mt-4 max-w-xl text-balance text-3xl font-semibold text-foreground md:text-4xl">
            This route isn&apos;t on the map.
          </h1>
          <p className="mt-3 max-w-[48ch] text-pretty text-sm leading-6 text-muted">
            The path you followed is outside the portal route map. Head back to the dashboard or jump straight to a section.
          </p>
          <Link href="/dashboard" className={buttonClassName("solid", "default", "mt-6")}>
            <ArrowLeft size={16} weight="bold" />
            Back to dashboard
          </Link>
        </div>
        <div className="rounded-[var(--radius-surface)] border border-line bg-background/40 p-2">
          {QUICK_LINKS.map((link) => (
            <Link
              key={link.href}
              href={link.href}
              className="focus-ring group flex items-center gap-3 rounded-[var(--radius-control)] px-3 py-2.5 transition-colors duration-150 hover:bg-panel-strong"
            >
              <div className="min-w-0 flex-1">
                <p className="text-sm font-medium text-foreground">{link.label}</p>
                <p className="mt-0.5 text-xs leading-5 text-muted">{link.detail}</p>
              </div>
              <CaretRight size={16} className="shrink-0 text-muted transition-transform duration-150 group-hover:translate-x-0.5 group-hover:text-accent" />
            </Link>
          ))}
        </div>
      </section>
    </main>
  );
}
