"use client";

import { useState, type FormEvent } from "react";

import { ByteAPI } from "@/lib/api";
import { asText } from "@/lib/format";
import { Button, CopyButton, Field, InlineError, Panel, ReadinessStepper, StatusPill, SuccessNote } from "@/components/ui/primitives";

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

function CodeReveal({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-[var(--radius-control)] border border-line bg-background/45 p-3.5">
      <p className="eyebrow">{label}</p>
      <code className="mt-2.5 block break-all rounded-[var(--radius-control)] border border-line bg-panel-strong p-3 font-mono text-sm text-foreground">{value}</code>
      <CopyButton className="mt-2.5" text={value} />
    </div>
  );
}

// Reference command in a dense, borderless divided list — the bordered-card treatment is
// reserved for the primary "Get started" path so the reference doesn't read as 24 equal cards.
function CommandRow({ cmd, desc, copied, onCopy }: { cmd: string; desc: string; copied: boolean; onCopy: () => void }) {
  return (
    <li>
      <button type="button" onClick={onCopy} className="focus-ring group block w-full rounded-[var(--radius-control)] px-2 py-2 text-left transition-colors duration-150 hover:bg-panel-strong" title="Click to copy">
        <span className="flex items-start justify-between gap-3">
          <code className="block break-all font-mono text-sm text-foreground">{cmd}</code>
          <span className="mt-0.5 shrink-0 text-[10px] font-semibold uppercase tracking-wide text-muted opacity-0 transition-opacity group-hover:opacity-100 group-hover:text-accent">
            {copied ? "copied" : "copy"}
          </span>
        </span>
        <span className="mt-1 block text-xs leading-5 text-muted">{desc}</span>
      </button>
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
    // Feature-detect: navigator.clipboard is undefined on insecure origins / older browsers, so
    // guard and only flash "copied" when the write actually succeeds.
    try {
      if (!navigator.clipboard?.writeText) return;
      await navigator.clipboard.writeText(text);
      setCopied(id);
      window.setTimeout(() => setCopied((current) => (current === id ? null : current)), 1800);
    } catch {
      // Clipboard denied — leave the command visible for manual copy, no false confirmation.
    }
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

  // Device-readiness pill reflects the real machine, co-located with the Approve panel (not the
  // page header, where it would pair ambiguously with the gateway-health pill).
  const devicePill = error ? "failed" : status === "approving" ? "approving" : status === "approved" ? "ready" : "pending";

  return (
    <div>
      <div className="mb-4 border-b border-line pb-4">
        <h1 className="display max-w-3xl text-2xl font-semibold text-foreground sm:text-balance">
          Connect your terminal.
        </h1>
        <p className="mt-2 max-w-[64ch] text-pretty text-sm leading-6 text-muted">
          Install the Byte CLI, sign in, and approve this device. Then connect providers, mint keys, wire your coding
          agents, and tune optimizations entirely from your terminal — this dashboard stays here for usage and traces.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <Panel className="lg:col-span-6 xl:col-span-5" title="Install" eyebrow="one command">
          <div className="grid gap-3">
            <CodeReveal label="Install the CLI" value={INSTALL_CMD} />
            <CodeReveal label="Sign in" value={LOGIN_CMD} />
          </div>
          <p className="mt-3 text-xs leading-5 text-muted">
            Requires Node.js 20+. <code className="font-mono">bytevion login</code> prints a verification code and opens this
            page to approve. Every command also runs as the short alias <code className="font-mono">byte</code>; use{" "}
            <code className="font-mono">bytevion</code> if <code className="font-mono">byte</code> is already taken on your
            system. After upgrading, reinstall with <code className="font-mono">npm i -g @bytevion/cli</code> so the new
            commands link.
          </p>
        </Panel>

        <Panel className="lg:col-span-12 xl:col-span-7" title="Steps" eyebrow="terminal-first">
          <ReadinessStepper
            steps={[
              {
                label: "Install & run bytevion login",
                detail: "The CLI prints a verification code and opens this page.",
                state: status === "approved" ? "done" : "active",
              },
              {
                label: "Approve this device",
                detail: "Confirm the code below to link your terminal to this workspace.",
                state: status === "approved" ? "done" : status === "approving" ? "active" : "pending",
              },
              {
                label: "Run bytevion setup",
                detail: "Add a provider key, choose a preset, create your Byte API key, and wire a tool.",
                state: status === "approved" ? "active" : "pending",
              },
            ]}
          />
        </Panel>

        <Panel className="lg:col-span-12 xl:col-span-12" title="Approve device" eyebrow="device code" action={<StatusPill status={devicePill} />}>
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
                error={error ? "We couldn't approve that code. Check it matches your terminal and try again." : undefined}
              />
              <Button type="submit" busy={status === "approving"} disabled={!userCode.trim()}>
                Approve device
              </Button>
              {/* Announced, recoverable failure co-located with the retry (not stranded elsewhere). */}
              <InlineError message={error} />
            </form>
          )}
        </Panel>

        {/* Primary path gets the bordered, slightly-lifted treatment; the rest are dense lists. */}
        <Panel className="lg:col-span-12 xl:col-span-12" title="Command reference" eyebrow="grouped by what you're doing">
          <div className="grid grid-cols-1 gap-x-8 gap-y-6 md:grid-cols-2 xl:grid-cols-3">
            {GROUPS.map((group, groupIndex) => (
              <section
                key={group.title}
                className={clsxLead(groupIndex === 0)}
              >
                <div className="mb-2 flex items-baseline justify-between gap-2">
                  <h3 className="text-sm font-semibold text-foreground">{group.title}</h3>
                  <span className="text-[10px] uppercase tracking-wide text-muted">{group.eyebrow}</span>
                </div>
                <ul className={groupIndex === 0 ? "grid gap-1" : "grid divide-y divide-line/70"}>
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
          <p className="mt-6 text-xs leading-5 text-muted">
            Run <code className="font-mono">bytevion --help</code> for the full reference, any{" "}
            <code className="font-mono">bytevion &lt;command&gt; --help</code> for its flags, or{" "}
            <code className="font-mono">bytevion integrate --list</code> to see every supported tool.
          </p>
        </Panel>

        <Panel className="lg:col-span-12 xl:col-span-12" title="Optimization presets" eyebrow="bytevion keys create --preset … · bytevion opt preset …">
          <ul className="grid grid-cols-1 divide-y divide-line/70 sm:grid-cols-2 sm:divide-y-0 xl:grid-cols-3">
            {PRESETS.map((preset) => (
              <li key={preset.name} className="px-2 py-2.5">
                <code className="block font-mono text-sm font-semibold text-foreground">{preset.name}</code>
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

// The first group reads as the recommended path: an accent left-rule + lifted surface lifts it
// above the reference columns without inventing a new card style.
function clsxLead(lead: boolean): string {
  return lead
    ? "rounded-[var(--radius-control)] border-l-2 border-accent bg-panel-strong/60 pl-3 pr-2 py-2"
    : "";
}
