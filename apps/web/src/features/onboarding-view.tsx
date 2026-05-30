"use client";

import { useState, type FormEvent } from "react";
import { Copy } from "@phosphor-icons/react";

import { ByteAPI } from "@/lib/api";
import { asText } from "@/lib/format";
import { Button, Field, InlineError, Panel, ReadinessStepper, StatusPill, SuccessNote } from "@/components/ui/primitives";

const INSTALL_CMD = "npm i -g @bytevion/cli";
const LOGIN_CMD = "bytevion login";

type Cmd = { cmd: string; desc: string };
type Group = { title: string; eyebrow: string; commands: Cmd[] };

// Every command is shown with the `bytevion` binary (the unambiguous name). `byte` is the
// short alias and runs the exact same CLI. Keep this list in step with packages/cli/src/commands.
const GROUPS: Group[] = [
  {
    title: "Get started",
    eyebrow: "first 60 seconds",
    commands: [
      { cmd: "bytevion setup", desc: "Guided wizard — sign in, connect a provider, mint a Byte key, and wire a coding tool in one pass." },
      { cmd: "bytevion", desc: "Interactive home dashboard: account, providers, 7-day savings, and gateway health (run with no arguments)." },
      { cmd: "bytevion doctor", desc: "One-shot check of authentication, provider connectivity, and gateway health." },
      { cmd: "bytevion whoami", desc: "Show the signed-in account, workspace, and the active profile." },
    ],
  },
  {
    title: "Providers & keys",
    eyebrow: "bring your own key",
    commands: [
      { cmd: "bytevion providers add --provider deepseek --api-key …", desc: "Connect an upstream provider (DeepSeek, OpenAI, Anthropic, Gemini, and 20+ more) with your own key." },
      { cmd: "bytevion providers list", desc: "List connected providers and the models imported from each." },
      { cmd: "bytevion providers test <id>", desc: "Re-check a provider connection and import any newly available models." },
      { cmd: "bytevion keys create my-key --preset lowest_latency", desc: "Mint a Byte API key bound to an optimization preset." },
      { cmd: "bytevion keys rotate <id> --sync", desc: "Rotate a key and re-apply it to every wired tool automatically." },
    ],
  },
  {
    title: "Wire your tools",
    eyebrow: "auto-connect",
    commands: [
      { cmd: "bytevion connect", desc: "Auto-detect installed agents (opencode, Claude Code, Codex, Cursor, Cline, Aider…) and wire them all to Byte at once." },
      { cmd: "bytevion integrate <tool> --write", desc: "Wire one specific harness or SDK; writes its config and backs up the original first." },
      { cmd: "bytevion integrate --status", desc: "See which tools are wired, stale, manual-only, or not installed." },
      { cmd: "bytevion sync", desc: "Re-apply every wired config from your current profile (model, preset, and key)." },
    ],
  },
  {
    title: "Run & prove the win",
    eyebrow: "cost · latency · quality",
    commands: [
      { cmd: 'bytevion run "hello from byte"', desc: "Send a one-off prompt through the gateway using your Byte key." },
      { cmd: 'bytevion compare "Refactor this function"', desc: "Run a prompt direct vs through Byte and compare cost, latency, and quality side by side." },
      { cmd: "bytevion usage", desc: "Cost savings, latency, and request volume over time." },
      { cmd: "bytevion dash", desc: "Live terminal dashboard — savings, recent requests, optimization toggles, and gateway health." },
    ],
  },
  {
    title: "MCP servers",
    eyebrow: "tools Byte hosts",
    commands: [
      { cmd: "bytevion mcp add <name> --url <endpoint>", desc: "Register an MCP server so Byte aggregates, caches, and serves its tools to your models." },
      { cmd: "bytevion mcp list", desc: "List registered MCP servers and their status." },
      { cmd: "bytevion mcp test <id>", desc: "Probe a server and list the tools it exposes." },
      { cmd: "bytevion mcp remove <id>", desc: "Unregister an MCP server." },
    ],
  },
  {
    title: "Optimization & batch",
    eyebrow: "tune & scale",
    commands: [
      { cmd: "bytevion opt show", desc: "Show every optimization layer and whether it is currently active." },
      { cmd: "bytevion opt preset balanced", desc: "Switch the optimization preset for the active profile." },
      { cmd: "bytevion providers compare --all", desc: "Enable direct-vs-Byte comparison on every priced model so `bytevion compare` works out of the box." },
      { cmd: "bytevion batch submit jobs.jsonl --auto-start", desc: "Run offline, cost-optimized batch jobs; track them with `bytevion batch poll <id> --watch`." },
    ],
  },
];

const PRESETS: { name: string; desc: string }[] = [
  { name: "balanced", desc: "Best all-round cost, latency, and quality. The default." },
  { name: "max_savings", desc: "Squeeze the maximum cost reduction." },
  { name: "lowest_latency", desc: "Fastest time-to-first-token." },
  { name: "reliability_first", desc: "Most conservative — preserve quality above all." },
  { name: "maximum", desc: "Every optimization layer on for the deepest savings." },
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

function CommandRow({ cmd, desc, copied, onCopy }: { cmd: string; desc: string; copied: boolean; onCopy: () => void }) {
  return (
    <li className="group border border-line bg-background/60 p-3 transition-colors hover:border-accent/40">
      <button type="button" onClick={onCopy} className="flex w-full items-start justify-between gap-3 text-left" title="Click to copy">
        <code className="block break-all font-mono text-sm text-foreground">{cmd}</code>
        <span className="mt-0.5 shrink-0 text-[10px] font-semibold uppercase tracking-wide text-accent opacity-0 transition-opacity group-hover:opacity-100">
          {copied ? "copied" : "copy"}
        </span>
      </button>
      <p className="mt-1 text-xs leading-5 text-muted">{desc}</p>
    </li>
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
            Install the Byte CLI, sign in, and approve this device. Then connect providers, mint keys, wire your coding
            agents, and tune optimizations entirely from your terminal — this dashboard stays here for usage and traces.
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
            Requires Node.js 20+. <code className="font-mono">bytevion login</code> prints a verification code and opens this
            page to approve. Every command also runs as the short alias <code className="font-mono">byte</code>; use{" "}
            <code className="font-mono">bytevion</code> if <code className="font-mono">byte</code> is already taken on your
            system. After upgrading, reinstall with <code className="font-mono">npm i -g @bytevion/cli</code> so the new
            commands link.
          </p>
        </Panel>

        <Panel className="xl:col-span-7" title="Steps" eyebrow="terminal-first">
          <ReadinessStepper
            steps={[
              {
                label: "Install & run bytevion login",
                detail: "The CLI prints a verification code and opens this page.",
                complete: status === "approved",
              },
              {
                label: "Approve this device",
                detail: "Confirm the code below to link your terminal to this workspace.",
                complete: status === "approved",
              },
              {
                label: "Run bytevion setup",
                detail: "Add a provider key, choose a preset, create your Byte API key, and wire a tool.",
                complete: false,
              },
            ]}
          />
        </Panel>

        <Panel className="xl:col-span-12" title="Approve device" eyebrow="device code">
          {status === "approved" ? (
            <SuccessNote message="Device approved — return to your terminal. `bytevion login` will finish automatically." />
          ) : (
            <form onSubmit={approve} className="grid gap-4 sm:max-w-md">
              <Field
                label="Verification code"
                value={userCode}
                placeholder="WDJB-MJHT"
                onChange={(event) => setUserCode(event.target.value.toUpperCase())}
                helper="Shown by `bytevion login` in your terminal."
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

        <Panel className="xl:col-span-12" title="Command reference" eyebrow="grouped by what you're doing">
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
            {GROUPS.map((group) => (
              <section key={group.title}>
                <div className="mb-2 flex items-baseline justify-between gap-2">
                  <h3 className="text-sm font-semibold text-foreground">{group.title}</h3>
                  <span className="text-[10px] uppercase tracking-wide text-muted">{group.eyebrow}</span>
                </div>
                <ul className="grid gap-2.5">
                  {group.commands.map((item) => (
                    <CommandRow
                      key={item.cmd}
                      cmd={item.cmd}
                      desc={item.desc}
                      copied={copied === item.cmd}
                      onCopy={() => void copy(item.cmd, item.cmd)}
                    />
                  ))}
                </ul>
              </section>
            ))}
          </div>
          <p className="mt-4 text-xs leading-5 text-muted">
            Run <code className="font-mono">bytevion --help</code> for the full reference, any{" "}
            <code className="font-mono">bytevion &lt;command&gt; --help</code> for its flags, or{" "}
            <code className="font-mono">bytevion integrate --list</code> to see every supported tool.
          </p>
        </Panel>

        <Panel className="xl:col-span-12" title="Optimization presets" eyebrow="bytevion keys create --preset … · bytevion opt preset …">
          <ul className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 xl:grid-cols-3">
            {PRESETS.map((preset) => (
              <li key={preset.name} className="border border-line bg-background/60 p-3">
                <code className="block font-mono text-sm text-accent">{preset.name}</code>
                <p className="mt-1 text-xs leading-5 text-muted">{preset.desc}</p>
              </li>
            ))}
          </ul>
          <p className="mt-4 text-xs leading-5 text-muted">
            A preset is a named bundle of optimization layers. Bind one to a key at creation, switch the active profile with{" "}
            <code className="font-mono">bytevion opt preset &lt;name&gt;</code>, or inspect exactly what is firing with{" "}
            <code className="font-mono">bytevion opt show</code>.
          </p>
        </Panel>
      </div>
    </div>
  );
}
