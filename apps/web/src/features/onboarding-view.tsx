"use client";

import { useState, type FormEvent } from "react";
import { Copy } from "@phosphor-icons/react";

import { ByteAPI } from "@/lib/api";
import { asText } from "@/lib/format";
import { Button, Field, InlineError, Panel, ReadinessStepper, StatusPill, SuccessNote } from "@/components/ui/primitives";

const INSTALL_CMD = "npm i -g @bytevion/cli";
const LOGIN_CMD = "byte login";

const COMMANDS: { cmd: string; desc: string }[] = [
  { cmd: "byte", desc: "Interactive home menu (run with no arguments)" },
  { cmd: "byte setup", desc: "Guided wizard: sign in, connect a provider, create a key, wire a tool" },
  { cmd: "byte providers add --provider deepseek --api-key …", desc: "Connect an upstream provider with your own key (BYOK)" },
  { cmd: "byte keys create my-key --preset lowest_latency", desc: "Mint a Byte API key with an optimization preset" },
  { cmd: "byte integrate <tool> --write", desc: "Wire Claude Code, Codex, opencode, Cursor, Cline, Aider, …" },
  { cmd: 'byte run "hello from byte"', desc: "Send a one-off prompt through the gateway" },
  { cmd: "byte usage", desc: "Cost savings, latency, and request volume" },
  { cmd: "byte doctor", desc: "Check auth, provider, and gateway health" },
];

function CodeReveal({ label, value, copied, onCopy }: { label: string; value: string; copied: boolean; onCopy: () => void }) {
  return (
    <div className="border border-accent/40 bg-accent-soft p-3">
      <p className="text-xs font-semibold text-accent">{label}</p>
      <code className="mt-3 block break-all border border-line bg-background/70 p-3 font-mono text-sm text-foreground">{value}</code>
      <Button className="mt-3" variant="outline" onClick={onCopy}>
        <Copy size={18} />
        {copied ? "Copied" : "Copy"}
      </Button>
    </div>
  );
}

export function OnboardingView() {
  // OnboardingView only mounts client-side (AppShell gates children behind auth),
  // so reading the deep-link code in the initializer is safe and avoids an effect.
  const [userCode, setUserCode] = useState<string>(() => {
    if (typeof window === "undefined") return "";
    return (new URLSearchParams(window.location.search).get("user_code") || "").toUpperCase();
  });
  const [status, setStatus] = useState<"idle" | "approving" | "approved">("idle");
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState<string | null>(null);

  const copy = async (text: string, id: string) => {
    await navigator.clipboard.writeText(text);
    setCopied(id);
    window.setTimeout(() => setCopied((current) => (current === id ? null : current)), 1800);
  };

  const approve = async (event: FormEvent) => {
    event.preventDefault();
    setError(null);
    setStatus("approving");
    try {
      await ByteAPI.device.approve(userCode.trim());
      setStatus("approved");
    } catch (err) {
      setStatus("idle");
      setError(asText(err));
    }
  };

  return (
    <div>
      <div className="mb-5 grid gap-3 border-b border-line pb-5 lg:grid-cols-[minmax(0,1fr)_auto] lg:items-end">
        <div className="min-w-0">
          <h1 className="max-w-3xl text-xl font-semibold leading-tight tracking-tight text-foreground sm:text-2xl sm:text-balance">
            Connect your terminal.
          </h1>
          <p className="mt-2 max-w-[64ch] text-pretty text-sm leading-6 text-muted">
            Install the Byte CLI, sign in, and approve this device. Then manage providers, keys, and optimizations
            entirely from your terminal — the dashboard stays here for usage.
          </p>
        </div>
        <div className="lg:justify-self-end">
          <StatusPill status={status === "approved" ? "ready" : "pending"} />
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <Panel className="xl:col-span-5" title="Install" eyebrow="one command">
          <div className="grid gap-4">
            <CodeReveal label="Install the CLI" value={INSTALL_CMD} copied={copied === "install"} onCopy={() => void copy(INSTALL_CMD, "install")} />
            <CodeReveal label="Sign in" value={LOGIN_CMD} copied={copied === "login"} onCopy={() => void copy(LOGIN_CMD, "login")} />
          </div>
          <p className="mt-4 text-xs leading-5 text-muted">
            Requires Node.js 20+. <code className="font-mono">byte login</code> prints a verification code and opens this page to approve.
            Every command also runs as <code className="font-mono">bytevion</code> — use that if <code className="font-mono">byte</code> is already
            taken on your system (after upgrading, reinstall with <code className="font-mono">npm i -g @bytevion/cli</code> so the new command links).
          </p>
        </Panel>

        <Panel className="xl:col-span-7" title="Steps" eyebrow="terminal-first">
          <ReadinessStepper
            steps={[
              {
                label: "Install & run byte login",
                detail: "The CLI prints a verification code and opens this page.",
                complete: status === "approved",
              },
              {
                label: "Approve this device",
                detail: "Confirm the code below to link your terminal to this workspace.",
                complete: status === "approved",
              },
              {
                label: "Run byte setup",
                detail: "Add a provider key, choose a preset, create your Byte API key, and wire a tool.",
                complete: false,
              },
            ]}
          />
        </Panel>

        <Panel className="xl:col-span-12" title="Approve device" eyebrow="device code">
          {status === "approved" ? (
            <SuccessNote message="Device approved — return to your terminal. `byte login` will finish automatically." />
          ) : (
            <form onSubmit={approve} className="grid gap-4 sm:max-w-md">
              <Field
                label="Verification code"
                value={userCode}
                placeholder="WDJB-MJHT"
                onChange={(event) => setUserCode(event.target.value.toUpperCase())}
                helper="Shown by `byte login` in your terminal."
              />
              <Button type="submit" busy={status === "approving"} disabled={!userCode.trim()}>
                Approve device
              </Button>
            </form>
          )}
          <div className="mt-4">
            <InlineError message={error} />
          </div>
        </Panel>

        <Panel className="xl:col-span-12" title="Command reference" eyebrow="all commands">
          <ul className="grid gap-2.5 sm:grid-cols-2">
            {COMMANDS.map((item) => (
              <li key={item.cmd} className="border border-line bg-background/60 p-3">
                <code className="block break-all font-mono text-sm text-foreground">{item.cmd}</code>
                <p className="mt-1 text-xs leading-5 text-muted">{item.desc}</p>
              </li>
            ))}
          </ul>
          <p className="mt-4 text-xs leading-5 text-muted">
            Run <code className="font-mono">byte --help</code> for the full reference, or{" "}
            <code className="font-mono">byte integrate --list</code> to see every supported tool.
          </p>
        </Panel>
      </div>
    </div>
  );
}
