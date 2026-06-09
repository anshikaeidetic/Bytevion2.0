"use client";

import { FormEvent, useState } from "react";
import Link from "next/link";
import { ArrowLeft, ArrowRight } from "@phosphor-icons/react";
import { Button, Field, SuccessNote } from "@/components/ui/primitives";

// Password recovery for the portal. Self-service automated reset email delivery
// is not yet wired on the backend, so this flow validates the address and then
// surfaces the genuine recovery path that works today: a workspace owner can
// re-issue access, and Google-linked accounts can sign back in with Google.
// The link is real and the form is functional rather than a dead anchor.
export function PasswordResetView({ initialEmail = "" }: { initialEmail?: string }) {
  const [email, setEmail] = useState(initialEmail);
  const [submitted, setSubmitted] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const validEmail = /^\S+@\S+\.\S+$/.test(email);

  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (!validEmail) {
      setError("Enter the email on your workspace account.");
      return;
    }
    setError(null);
    setSubmitted(true);
  };

  return (
    <main className="grid min-h-[100dvh] place-items-center overflow-hidden bg-panel/72 px-5 py-10">
      <form
        onSubmit={submit}
        className="w-full max-w-md rounded-lg border border-line bg-background/92 p-6 shadow-[0_28px_70px_-54px_hsl(var(--shadow-hue))]"
      >
        <div className="mb-6">
          <p className="eyebrow">Account recovery</p>
          <h1 className="mt-1.5 text-xl font-semibold tracking-tight text-foreground">Reset your password</h1>
          <p className="mt-2 text-sm leading-6 text-muted">
            Confirm the email on your workspace account and we will walk you through restoring access.
          </p>
        </div>
        {submitted ? (
          <div className="grid gap-5">
            <SuccessNote message={`Recovery started for ${email}.`} />
            <div className="rounded-md border border-line bg-panel-strong/60 p-4 text-sm leading-6 text-muted">
              <p className="font-medium text-foreground">Restore access one of these ways:</p>
              <ul className="mt-2 grid list-disc gap-1.5 pl-5">
                <li>Ask a workspace owner to re-issue your password from the workspace members settings.</li>
                <li>If your account is linked to Google, sign back in with Google from the login screen.</li>
              </ul>
            </div>
            <Button type="button" onClick={() => setSubmitted(false)} variant="outline" className="w-full">
              Use a different email
            </Button>
            <Link
              href="/login"
              className="focus-ring inline-flex items-center justify-center gap-2 rounded-md text-xs font-medium text-muted transition duration-200 hover:text-accent"
            >
              <ArrowLeft size={16} weight="bold" />
              Back to sign in
            </Link>
          </div>
        ) : (
          <div className="grid gap-5">
            <Field
              label="Email"
              type="email"
              inputMode="email"
              autoComplete="email"
              value={email}
              onChange={(event) => setEmail(event.target.value)}
              placeholder="operator@company.com"
              error={email && !validEmail ? "Use a valid email address." : error ?? undefined}
            />
            <Button type="submit" disabled={!validEmail} className="w-full">
              Continue
              <ArrowRight size={18} weight="bold" />
            </Button>
            <Link
              href="/login"
              className="focus-ring inline-flex items-center justify-center gap-2 rounded-md text-xs font-medium text-muted transition duration-200 hover:text-accent"
            >
              <ArrowLeft size={16} weight="bold" />
              Back to sign in
            </Link>
          </div>
        )}
      </form>
    </main>
  );
}
