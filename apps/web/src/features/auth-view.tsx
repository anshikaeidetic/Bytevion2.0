"use client";

import { FormEvent, useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import clsx from "clsx";
import { ArrowRight, Eye, EyeSlash } from "@/components/ui/icon";
import { ByteAPI, setToken } from "@/lib/api";
import { asText } from "@/lib/format";
import { BUTTON_ICON, Button, Field, InlineError } from "@/components/ui/primitives";

type Mode = "login" | "signup";

// Google brand mark: literal SVG in its own colors (not substitutable by the Lucide set).
function GoogleMark() {
  return (
    <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true">
      <path fill="#4285F4" d="M17.64 9.2c0-.64-.06-1.25-.16-1.84H9v3.48h4.84a4.14 4.14 0 0 1-1.8 2.72v2.26h2.92c1.7-1.57 2.68-3.88 2.68-6.62Z" />
      <path fill="#34A853" d="M9 18c2.43 0 4.47-.8 5.96-2.18l-2.92-2.26c-.8.54-1.84.86-3.04.86-2.34 0-4.32-1.58-5.03-3.7H.96v2.33A9 9 0 0 0 9 18Z" />
      <path fill="#FBBC05" d="M3.97 10.72A5.41 5.41 0 0 1 3.68 9c0-.6.1-1.18.29-1.72V4.95H.96A9 9 0 0 0 0 9c0 1.45.35 2.83.96 4.05l3.01-2.33Z" />
      <path fill="#EA4335" d="M9 3.58c1.32 0 2.5.45 3.44 1.35l2.58-2.58C13.46.89 11.43 0 9 0A9 9 0 0 0 .96 4.95l3.01 2.33C4.68 5.16 6.66 3.58 9 3.58Z" />
    </svg>
  );
}

// Sample proof values for the marketing column.
const PROOF = [
  { label: "Cost", value: "−38%", detail: "vs direct, last 7d" },
  { label: "p95 latency", value: "412 ms", detail: "time to first token" },
  { label: "Quality", value: "0 loss", detail: "same model, verified" },
];

function Wordmark({ size = "base" }: { size?: "base" | "lg" }) {
  return (
    <span className={clsx("inline-flex items-center rounded-[var(--radius-control)] bg-foreground font-mono font-semibold text-background", size === "lg" ? "h-10 px-3 text-base" : "h-9 px-2.5 text-sm")}>
      &gt;b_
    </span>
  );
}

export function AuthView() {
  const router = useRouter();
  const [mode, setMode] = useState<Mode>("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [orgName, setOrgName] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [googleEnabled, setGoogleEnabled] = useState(false);
  const [googleBusy, setGoogleBusy] = useState(false);
  const [signupDisabled, setSignupDisabled] = useState(false);

  useEffect(() => {
    let cancelled = false;
    ByteAPI.health
      .check()
      .then((health) => {
        if (!cancelled && health.signup_disabled) {
          setSignupDisabled(true);
          setMode("login");
        }
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const params = new URLSearchParams(window.location.search);
    const sso = params.get("sso");
    const status = params.get("status");
    if (sso === "google" && status === "ok") {
      // The OAuth callback set the refresh cookie; exchange it for an access token.
      ByteAPI.auth
        .refresh()
        .then((res) => {
          setToken(res.access_token);
          const next = params.get("next");
          router.push(next && next.startsWith("/") ? next : "/dashboard");
        })
        .catch(() => setError("Google sign-in could not complete. Please try again."));
      return;
    }
    const ssoError = sso === "google" && status === "error" ? "Google sign-in was cancelled or failed. Please try again." : null;
    ByteAPI.auth
      .googleAuthorize()
      .then(() => {
        setGoogleEnabled(true);
        if (ssoError) setError(ssoError);
      })
      .catch(() => {
        if (ssoError) setError(ssoError);
      });
  }, [router]);

  const continueWithGoogle = async () => {
    setGoogleBusy(true);
    setError(null);
    try {
      const { authorize_url } = await ByteAPI.auth.googleAuthorize();
      window.location.href = authorize_url;
    } catch (err) {
      setError(asText(err));
      setGoogleBusy(false);
    }
  };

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
      const text = asText(err);
      setError(text.includes("BYTE_SIGNUP_DISABLED") ? "This workspace is invite-only right now. Ask your workspace owner for an account." : text);
    } finally {
      setBusy(false);
    }
  };

  return (
    <main className="grid min-h-[100dvh] overflow-hidden bg-background lg:grid-cols-[minmax(0,1fr)_480px]">
      <section className="relative hidden flex-col justify-center border-r border-line px-12 py-12 lg:flex">
        <div className="w-full max-w-2xl">
          <Wordmark size="lg" />
          <h1 className="display mt-8 max-w-xl text-balance text-4xl font-semibold text-foreground">
            Runtime control for every model request.
          </h1>
          <p className="mt-4 max-w-lg text-base leading-7 text-muted">
            Model access, request evidence, and a signed savings ledger — in one workspace.
          </p>
          <div className="mt-10 grid max-w-xl grid-cols-3 gap-3">
            {PROOF.map((item) => (
              <div key={item.label} className="rounded-[var(--radius-control)] border border-line bg-panel px-4 py-3.5 shadow-[var(--shadow-1)]">
                <p className="eyebrow">{item.label}</p>
                <p className="mt-1.5 font-mono text-lg font-semibold tabular text-foreground">{item.value}</p>
                <p className="mt-0.5 text-xs leading-5 text-subtle">{item.detail}</p>
              </div>
            ))}
          </div>
        </div>
      </section>
      <section className="flex items-center justify-center bg-panel-strong px-5 py-10">
        <form
          onSubmit={submit}
          className="w-full max-w-sm rounded-[var(--radius-surface)] border border-line bg-panel p-6 shadow-[var(--shadow-3)]"
        >
          {/* Compact wordmark + value line above the form for <lg, where the hero column is hidden. */}
          <div className="mb-5 lg:hidden">
            <Wordmark />
            <p className="mt-3 text-sm leading-6 text-muted">Runtime control for every model request.</p>
          </div>
          <div className="mb-5">
            <p className="eyebrow">{mode === "login" ? "Returning workspace" : "New workspace"}</p>
            <h2 className="mt-1.5 text-xl font-semibold tracking-tight text-foreground">
              {mode === "login" ? "Sign in" : "Create workspace"}
            </h2>
            {signupDisabled ? (
              <p className="mt-2 text-pretty text-xs leading-5 text-muted">
                This workspace is invite-only. Sign in with an existing account, or ask your workspace owner for access.
              </p>
            ) : null}
          </div>
          {/* login/signup toggle; collapses when signup is disabled */}
          {!signupDisabled ? (
            <div className="mb-5 grid grid-cols-2 gap-1 rounded-[var(--radius-control)] border border-line bg-panel-strong p-1">
              <button
                type="button"
                onClick={() => setMode("login")}
                className={clsx(
                  "focus-ring rounded-[var(--radius-control)] px-3 py-2 text-xs font-semibold transition-colors duration-150",
                  mode === "login" ? "bg-accent-strong text-on-accent" : "text-muted hover:text-foreground",
                )}
              >
                Log in
              </button>
              <button
                type="button"
                onClick={() => setMode("signup")}
                className={clsx(
                  "focus-ring rounded-[var(--radius-control)] px-3 py-2 text-xs font-semibold transition-colors duration-150",
                  mode === "signup" ? "bg-accent-strong text-on-accent" : "text-muted hover:text-foreground",
                )}
              >
                Sign up
              </button>
            </div>
          ) : null}
          <div className="grid gap-4">
            <Field
              label="Email"
              type="email"
              name="email"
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
                name="organization"
                autoComplete="organization"
                value={orgName}
                onChange={(event) => setOrgName(event.target.value)}
                placeholder="Bytevion workspace"
                helper="Shown across your workspace."
              />
            ) : null}
            <div className="grid gap-1.5">
              <label htmlFor="auth-password" className="text-xs font-medium text-muted">Password</label>
              <div className="relative">
                <input
                  id="auth-password"
                  name="password"
                  type={showPassword ? "text" : "password"}
                  autoComplete={mode === "login" ? "current-password" : "new-password"}
                  value={password}
                  onChange={(event) => setPassword(event.target.value)}
                  placeholder="Minimum 8 characters"
                  className="focus-ring h-10 w-full rounded-[var(--radius-control)] border border-line bg-background/72 px-3 pr-12 text-sm leading-normal text-foreground placeholder:text-muted transition-colors duration-150 focus:border-accent/70"
                />
                <button
                  type="button"
                  aria-label={showPassword ? "Hide password" : "Show password"}
                  aria-pressed={showPassword}
                  onClick={() => setShowPassword((value) => !value)}
                  className="focus-ring absolute right-1.5 top-1/2 flex h-7 w-7 -translate-y-1/2 items-center justify-center rounded-[var(--radius-control)] text-muted transition-colors duration-150 hover:text-foreground"
                >
                  {showPassword ? <EyeSlash size={16} /> : <Eye size={16} />}
                </button>
              </div>
            </div>
            <InlineError message={error} />
            <Button type="submit" busy={busy} disabled={!canSubmit} className="w-full">
              Continue
              <ArrowRight size={BUTTON_ICON} />
            </Button>
            {googleEnabled ? (
              <>
                <div className="my-1 flex items-center gap-3" aria-hidden="true">
                  <span className="h-px flex-1 bg-line" />
                  <span className="text-[11px] font-medium uppercase tracking-wider text-muted">or</span>
                  <span className="h-px flex-1 bg-line" />
                </div>
                <button
                  type="button"
                  onClick={continueWithGoogle}
                  disabled={googleBusy}
                  className="focus-ring flex h-8 w-full items-center justify-center gap-2.5 rounded-[var(--radius-control)] border border-line bg-background/72 text-xs font-medium text-foreground transition-colors duration-150 hover:border-accent/70 disabled:cursor-not-allowed disabled:opacity-[var(--disabled-opacity)]"
                >
                  <GoogleMark />
                  {googleBusy ? "Redirecting…" : "Continue with Google"}
                </button>
              </>
            ) : null}
          </div>
        </form>
      </section>
    </main>
  );
}
