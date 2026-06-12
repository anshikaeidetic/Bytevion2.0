"use client";

import type { ReactNode } from "react";
import clsx from "clsx";
import { motion } from "framer-motion";
import type { HTMLMotionProps } from "framer-motion";

type ButtonVariant = "solid" | "quiet" | "outline" | "danger";
type ButtonProps = Omit<HTMLMotionProps<"button">, "children"> & {
  children: ReactNode;
  variant?: ButtonVariant;
  busy?: boolean;
};

export function Button({
  className,
  variant = "solid",
  children,
  busy,
  ...props
}: ButtonProps) {
  return (
    <motion.button
      whileTap={{ scale: 0.99 }}
      className={clsx(
        "focus-ring inline-flex min-h-9 min-w-0 max-w-full items-center justify-center gap-2 overflow-hidden rounded-md px-3.5 py-2 text-center text-xs font-semibold leading-5 whitespace-nowrap transition duration-200 disabled:opacity-45",
        variant === "solid" && "bg-foreground text-background hover:bg-accent",
        variant === "quiet" && "border border-line bg-panel-strong text-foreground hover:border-accent/50 hover:bg-accent-soft hover:text-accent",
        variant === "outline" && "border border-line bg-transparent text-foreground hover:border-accent/70 hover:bg-accent-soft",
        variant === "danger" && "border border-negative/30 bg-negative/10 text-negative hover:bg-negative/15",
        className,
      )}
      disabled={props.disabled || busy}
      {...props}
    >
      {busy ? <span className="h-2 w-2 rounded-full bg-current breathe" aria-hidden="true" /> : null}
      {children}
    </motion.button>
  );
}
