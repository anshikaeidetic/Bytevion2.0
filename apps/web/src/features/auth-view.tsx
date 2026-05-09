"use client";

import { FormEvent, useState } from "react";
import { useRouter } from "next/navigation";
import { ArrowRight, Eye, EyeSlash } from "@phosphor-icons/react";
import { ByteAPI, setToken } from "@/lib/api";
import { asText } from "@/lib/format";
import { Button, Field, InlineError } from "@/components/ui/primitives";

type Mode = "login" | "signup";

export function AuthView() {
  const router = useRouter();
  const [mode, setMode] = useState<Mode>("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [orgName, setOrgName] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const validEmail = /^\S+@\S+\.\S+$/.test(email);
  const canSubmit = validEmail && password.length >= 8 && (mode === "login" || orgName.trim().length >= 2);

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (!canSubmit) {
      setError("Enter a valid email, password, and workspace name before continuing.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const response =
        mode === "login"
          ? await ByteAPI.auth.login({ email, password })
          : await ByteAPI.auth.signup({ email, password, org_name: orgName });
      setToken(response.access_token);
      const next = typeof window === "undefined" ? "" : new URLSearchParams(window.location.search).get("next");
      router.push(next && next.startsWith("/") ? next : "/dashboard");
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <main className="grid min-h-[100dvh] min-w-0 overflow-hidden bg-background lg:grid-cols-[minmax(0,1fr)_430px]">
      <section className="relative flex items-end border-r border-line px-5 py-10 sm:px-8 lg:px-12">
        <div className="relative z-10 min-w-0 w-full max-w-5xl pb-4">
          <p className="font-mono text-xs uppercase tracking-[0.16em] text-accent">&gt;b_ portal</p>
          <h1 className="mt-4 max-w-4xl break-words text-balance font-mono text-[clamp(2rem,5vw,4rem)] font-semibold uppercase leading-[0.96] tracking-normal">
            Runtime control.
          </h1>
          <div className="mt-8 grid min-w-0 max-w-4xl gap-px overflow-hidden border border-line bg-line sm:grid-cols-3">
            {["model access", "request evidence", "signed ledger"].map((item) => (
              <div key={item} className="min-w-0 break-words bg-panel/86 p-4 font-mono text-xs uppercase tracking-[0.14em] text-muted">
                {item}
              </div>
            ))}
          </div>
          <div className="mt-8 h-px w-full max-w-3xl bg-line" />
          <div className="mt-4 grid min-w-0 max-w-3xl grid-cols-3 gap-px overflow-hidden border border-line bg-line">
            {["cost", "latency", "quality"].map((item) => (
              <div key={item} className="signal-scan min-w-0 break-words bg-background/70 px-3 py-2 font-mono text-[0.62rem] uppercase tracking-[0.12em] text-subtle">
                {item}
              </div>
            ))}
          </div>
        </div>
      </section>
      <section className="flex items-center justify-center border-l border-line bg-panel/72 px-5 py-8">
        <form onSubmit={submit} className="min-w-0 w-full max-w-md border border-line bg-background/92 p-5 shadow-[0_28px_70px_-54px_hsl(var(--shadow-hue))] sm:p-6">
          <div className="mb-8">
            <p className="font-mono text-[0.66rem] uppercase tracking-[0.16em] text-accent">{mode === "login" ? "returning workspace" : "new workspace"}</p>
            <h2 className="mt-3 font-mono text-xl font-semibold uppercase tracking-[0.08em]">{mode === "login" ? "Sign in" : "Create workspace"}</h2>
          </div>
          <div className="mb-6 grid grid-cols-2 gap-px border border-line bg-line p-px">
            <button
              type="button"
              onClick={() => setMode("login")}
              className={mode === "login" ? "bg-foreground px-3 py-2 font-mono text-xs font-semibold uppercase tracking-[0.12em] text-background" : "bg-panel px-3 py-2 font-mono text-xs font-semibold uppercase tracking-[0.12em] text-muted"}
            >
              Log in
            </button>
            <button
              type="button"
              onClick={() => setMode("signup")}
              className={mode === "signup" ? "bg-foreground px-3 py-2 font-mono text-xs font-semibold uppercase tracking-[0.12em] text-background" : "bg-panel px-3 py-2 font-mono text-xs font-semibold uppercase tracking-[0.12em] text-muted"}
            >
              Sign up
            </button>
          </div>
          <div className="grid gap-5">
            <Field label="Email" type="text" inputMode="email" autoComplete="email" value={email} onChange={(event) => setEmail(event.target.value)} placeholder="operator@company.com" error={email && !validEmail ? "Use a valid email address." : undefined} />
            {mode === "signup" ? (
              <Field label="Workspace name" value={orgName} onChange={(event) => setOrgName(event.target.value)} placeholder="Byte workspace" helper="Shown in the command bar." />
            ) : null}
            <label className="grid min-w-0 gap-2 text-sm">
              <span className="min-w-0 break-words font-mono text-[0.68rem] font-semibold uppercase tracking-[0.14em] text-muted">Password</span>
              <span className="relative min-w-0">
                <input
                  type={showPassword ? "text" : "password"}
                  value={password}
                  onChange={(event) => setPassword(event.target.value)}
                  placeholder="minimum 8 characters"
                  className="focus-ring min-h-10 w-full min-w-0 border border-line bg-background/72 px-3 pr-12 font-mono text-sm text-foreground placeholder:text-subtle"
                />
                <button
                  type="button"
                  aria-label={showPassword ? "Hide password" : "Show password"}
                  onClick={() => setShowPassword((value) => !value)}
                  className="absolute right-3 top-1/2 -translate-y-1/2 text-muted"
                >
                  {showPassword ? <EyeSlash size={18} /> : <Eye size={18} />}
                </button>
              </span>
            </label>
            <InlineError message={error} />
            <Button type="submit" busy={busy} disabled={!canSubmit} className="w-full">
              Continue
              <ArrowRight size={18} weight="bold" />
            </Button>
          </div>
        </form>
      </section>
    </main>
  );
}
