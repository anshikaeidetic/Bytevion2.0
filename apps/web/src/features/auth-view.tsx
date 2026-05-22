"use client";

import { FormEvent, useState } from "react";
import { useRouter } from "next/navigation";
import clsx from "clsx";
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
    <main className="grid min-h-[100dvh] overflow-hidden bg-background lg:grid-cols-[minmax(0,1fr)_440px]">
      <section className="relative hidden flex-col justify-center border-r border-line px-12 py-12 lg:flex">
        <div className="w-full max-w-2xl">
          <span className="inline-flex h-10 items-center rounded-md bg-foreground px-3 font-mono text-base font-semibold text-background">&gt;b_</span>
          <h1 className="mt-8 max-w-xl text-balance text-4xl font-semibold leading-tight tracking-tight text-foreground">
            Runtime control for every model request.
          </h1>
          <p className="mt-4 max-w-lg text-base leading-7 text-muted">
            Model access, request evidence, and a signed savings ledger — in one workspace.
          </p>
          <div className="mt-10 grid max-w-xl grid-cols-3 gap-3">
            {["Cost", "Latency", "Quality"].map((item) => (
              <div key={item} className="rounded-lg border border-line bg-panel/70 px-4 py-3">
                <p className="eyebrow">{item}</p>
                <p className="mt-1 text-sm text-foreground">Measured per request</p>
              </div>
            ))}
          </div>
        </div>
      </section>
      <section className="flex items-center justify-center bg-panel/72 px-5 py-10">
        <form
          onSubmit={submit}
          className="w-full max-w-md rounded-lg border border-line bg-background/92 p-6 shadow-[0_28px_70px_-54px_hsl(var(--shadow-hue))]"
        >
          <div className="mb-6">
            <p className="eyebrow">{mode === "login" ? "Returning workspace" : "New workspace"}</p>
            <h2 className="mt-1.5 text-xl font-semibold tracking-tight text-foreground">
              {mode === "login" ? "Sign in" : "Create workspace"}
            </h2>
          </div>
          <div className="mb-6 grid grid-cols-2 gap-1 rounded-md border border-line bg-panel-strong p-1">
            <button
              type="button"
              onClick={() => setMode("login")}
              className={clsx(
                "rounded-md px-3 py-2 text-xs font-semibold transition duration-200",
                mode === "login" ? "bg-foreground text-background" : "text-muted hover:text-foreground",
              )}
            >
              Log in
            </button>
            <button
              type="button"
              onClick={() => setMode("signup")}
              className={clsx(
                "rounded-md px-3 py-2 text-xs font-semibold transition duration-200",
                mode === "signup" ? "bg-foreground text-background" : "text-muted hover:text-foreground",
              )}
            >
              Sign up
            </button>
          </div>
          <div className="grid gap-5">
            <Field
              label="Email"
              type="text"
              inputMode="email"
              autoComplete="email"
              value={email}
              onChange={(event) => setEmail(event.target.value)}
              placeholder="operator@company.com"
              error={email && !validEmail ? "Use a valid email address." : undefined}
            />
            {mode === "signup" ? (
              <Field
                label="Workspace name"
                value={orgName}
                onChange={(event) => setOrgName(event.target.value)}
                placeholder="Bytevion workspace"
                helper="Shown across your workspace."
              />
            ) : null}
            <label className="grid gap-1.5">
              <span className="text-xs font-medium text-muted">Password</span>
              <span className="relative">
                <input
                  type={showPassword ? "text" : "password"}
                  value={password}
                  onChange={(event) => setPassword(event.target.value)}
                  placeholder="Minimum 8 characters"
                  className="focus-ring h-10 w-full rounded-md border border-line bg-background/72 px-3 pr-12 text-sm text-foreground placeholder:text-subtle transition duration-200 focus:border-accent/70"
                />
                <button
                  type="button"
                  aria-label={showPassword ? "Hide password" : "Show password"}
                  onClick={() => setShowPassword((value) => !value)}
                  className="absolute right-3 top-1/2 -translate-y-1/2 text-muted hover:text-foreground"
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
