"use client";

import { useCallback, useEffect, useState, type ReactNode } from "react";
import { Button } from "@/components/ui/button";

type ConfirmOptions = {
  title: string;
  body?: string;
  confirmLabel?: string;
  cancelLabel?: string;
  danger?: boolean;
};

type Pending = ConfirmOptions & { resolve: (ok: boolean) => void };

// Themed confirm dialog, replaces native window.confirm so destructive actions stay on-brand in
// both themes. useConfirm returns [dialog node, confirm()]: render the node, await confirm().
export function useConfirm(): [ReactNode, (options: ConfirmOptions) => Promise<boolean>] {
  const [pending, setPending] = useState<Pending | null>(null);

  const confirm = useCallback(
    (options: ConfirmOptions) => new Promise<boolean>((resolve) => setPending({ ...options, resolve })),
    [],
  );

  const settle = useCallback((ok: boolean) => {
    setPending((current) => {
      current?.resolve(ok);
      return null;
    });
  }, []);

  useEffect(() => {
    if (!pending) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") settle(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [pending, settle]);

  const dialog = pending ? (
    <div
      className="fixed inset-0 z-50 grid place-items-center bg-foreground/40 p-4 backdrop-blur-sm"
      onClick={() => settle(false)}
    >
      <div
        role="dialog"
        aria-modal="true"
        className="w-full max-w-sm rounded-lg border border-line bg-panel p-5 shadow-lg"
        onClick={(event) => event.stopPropagation()}
      >
        <h2 className="text-sm font-semibold tracking-tight text-foreground">{pending.title}</h2>
        {pending.body ? <p className="mt-1.5 text-sm leading-6 text-muted">{pending.body}</p> : null}
        <div className="mt-5 flex justify-end gap-2">
          <Button variant="outline" size="minor" onClick={() => settle(false)}>
            {pending.cancelLabel ?? "Cancel"}
          </Button>
          <Button variant={pending.danger ? "danger" : "solid"} size="minor" onClick={() => settle(true)}>
            {pending.confirmLabel ?? "Confirm"}
          </Button>
        </div>
      </div>
    </div>
  ) : null;

  return [dialog, confirm];
}
