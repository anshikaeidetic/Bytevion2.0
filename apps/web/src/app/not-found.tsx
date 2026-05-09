import Link from "next/link";
import { ArrowLeft, Compass } from "@phosphor-icons/react/dist/ssr";

export default function NotFound() {
  return (
    <main className="flex min-h-[100dvh] items-center justify-center px-6 py-16">
      <section className="grid w-full max-w-5xl gap-8 border border-line/80 bg-panel p-6 shadow-[0_24px_64px_-44px_hsl(var(--shadow-hue))] md:grid-cols-[1.1fr_0.9fr] md:p-10">
        <div>
          <p className="font-mono text-sm text-accent">404 / route missing</p>
          <h1 className="mt-5 max-w-3xl text-balance font-mono text-3xl font-semibold uppercase leading-[0.98] tracking-[0.02em] md:text-5xl">
            Route unmapped.
          </h1>
          <p className="mt-5 max-w-[52ch] text-pretty text-sm leading-6 text-muted">
            This path is outside the &gt;b_ portal route map.
          </p>
          <Link
            href="/dashboard"
            className="focus-ring mt-8 inline-flex items-center gap-2 bg-foreground px-4 py-3 font-mono text-xs font-semibold uppercase tracking-[0.12em] text-background transition duration-200 active:translate-y-px"
          >
            <ArrowLeft size={18} weight="bold" />
            Back to dashboard
          </Link>
        </div>
        <div className="relative min-h-64 overflow-hidden border border-line bg-background p-6">
          <div className="absolute inset-x-8 top-8 h-px bg-accent/60" />
          <div className="absolute bottom-8 left-8 right-8 h-px bg-accent/20" />
          <Compass className="absolute right-8 top-8 text-accent/70" size={56} weight="duotone" />
          <div className="absolute bottom-8 left-8 font-mono text-xs uppercase tracking-[0.32em] text-subtle">
            &gt;b_ route index
          </div>
        </div>
      </section>
    </main>
  );
}
