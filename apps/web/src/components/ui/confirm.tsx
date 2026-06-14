"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { Button } from "./button";
import { WarningCircle } from "./icon";

// One themed, focus-trapped confirmation in place of the unstyled native window.confirm (which
// ignores theme/dark mode/focus-ring). `useConfirm()` returns an async confirm() that resolves
// true/false plus the dialog node to render once near the view root — a near drop-in for the old
// `if (!window.confirm(...)) return;` pattern: `if (!(await confirm({...}))) return;`.

export type ConfirmOptions = {
  title: string;
  body: string;
  confirmLabel?: string;
  cancelLabel?: string;
  // Highest-blast-radius actions ask the operator to type this exact phrase to enable the
  // confirm button (extra friction, e.g. the workspace reset).
  confirmPhrase?: string;
  tone?: "danger" | "default";
};

export function useConfirm(): { confirm: (options: ConfirmOptions) => Promise<boolean>; dialog: React.ReactNode } {
  const [pending, setPending] = useState<ConfirmOptions | null>(null);
  const [typed, setTyped] = useState("");
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const phraseRef = useRef<HTMLInputElement | null>(null);
  // The pending promise's resolver is kept in a ref (not state) so closing resolves it exactly
  // once, outside any state updater — no side effect inside setState, StrictMode-safe.
  const resolveRef = useRef<((ok: boolean) => void) | null>(null);

  const confirm = useCallback(
    (options: ConfirmOptions) =>
      new Promise<boolean>((resolve) => {
        resolveRef.current = resolve;
        setTyped("");
        setPending(options);
      }),
    [],
  );

  const close = useCallback((ok: boolean) => {
    const resolve = resolveRef.current;
    resolveRef.current = null;
    setPending(null);
    resolve?.(ok);
  }, []);

  // Move focus into the dialog on open (the phrase input when present, else the last action — the
  // confirm button), and close on Escape. The listener lives in the effect, not the render path.
  useEffect(() => {
    if (!pending) return;
    if (pending.confirmPhrase) {
      phraseRef.current?.focus();
    } else {
      const buttons = dialogRef.current?.querySelectorAll<HTMLButtonElement>("button");
      buttons?.[buttons.length - 1]?.focus();
    }
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") close(false);
    };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [pending, close]);

  const dialog =
    pending && typeof document !== "undefined"
      ? createPortal(
          <div
            role="dialog"
            aria-modal="true"
            aria-labelledby="confirm-title"
            aria-describedby="confirm-body"
            className="fixed inset-0 z-[80] flex items-center justify-center p-4"
          >
            {/* Backdrop scrim — the one place a wash is justified (a true overlay). */}
            <button type="button" aria-label="Cancel" className="absolute inset-0 cursor-default bg-foreground/35" onClick={() => close(false)} />
            <div ref={dialogRef} className="relative z-[81] w-full max-w-md overflow-hidden rounded-[var(--radius-surface)] border border-line bg-panel p-5 shadow-[var(--shadow-3)]">
              <div className="flex items-start gap-3">
                {pending.tone === "danger" ? (
                  <span aria-hidden className="mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-[var(--radius-control)] border border-negative/30 bg-negative/10 text-negative">
                    <WarningCircle size={16} weight="bold" />
                  </span>
                ) : null}
                <div className="min-w-0">
                  <h2 id="confirm-title" className="text-sm font-semibold tracking-tight text-foreground">{pending.title}</h2>
                  <p id="confirm-body" className="mt-1.5 text-sm leading-6 text-muted">{pending.body}</p>
                </div>
              </div>
              {pending.confirmPhrase ? (
                <label className="mt-4 grid gap-1.5">
                  <span className="text-xs font-medium text-muted">
                    Type <span className="font-mono text-foreground">{pending.confirmPhrase}</span> to confirm
                  </span>
                  <input
                    ref={phraseRef}
                    value={typed}
                    onChange={(event) => setTyped(event.target.value)}
                    className="focus-ring h-10 w-full min-w-0 rounded-[var(--radius-control)] border border-line bg-background/72 px-3 text-sm text-foreground transition-colors duration-150 focus:border-accent/70"
                  />
                </label>
              ) : null}
              <div className="mt-5 flex flex-wrap justify-end gap-2">
                <Button variant="outline" onClick={() => close(false)}>
                  {pending.cancelLabel ?? "Cancel"}
                </Button>
                <Button
                  variant={pending.tone === "danger" ? "danger" : "solid"}
                  disabled={Boolean(pending.confirmPhrase) && typed.trim() !== pending.confirmPhrase}
                  onClick={() => close(true)}
                >
                  {pending.confirmLabel ?? "Confirm"}
                </Button>
              </div>
            </div>
          </div>,
          document.body,
        )
      : null;

  return { confirm, dialog };
}
