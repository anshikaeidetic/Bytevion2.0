"use client";

import { type ReactNode, useEffect, useState } from "react";
import { CaretDown, CaretRight, FileText, ICON, Key, ShieldCheck } from "@/components/ui/icon";
import { ByteAPI } from "@/lib/api";
import type { ApiKeyRecord, HealthResponse, JsonRecord, MediaOptimizationsResponse, ModelConnection, OptimizationsResponse, ProviderModel } from "@/lib/types";
import { BUTTON_ICON, Button, CommandBar, CopyButton, EmptyState, Field, InlineError, Panel, SignalRow, StatusPill, Switch, useConfirm } from "@/components/ui/primitives";
import { EMPTY, asText, compactNumber, dateTime } from "@/lib/format";
import { displayState, isRecord, readNumber, readString } from "../runtime-records";
import { InfoHint, OPTIMIZATION_PRESETS, SectionGrid, StatusRows, activePreset, layerDetail, layerEvidence, layerHelp, layerNeedsSetup, layerSetupAction, layerStatusLabel, layerToggleBlocked, makeOptimizationActions, pageTitle, valueOf } from "./shared";

// Parse a raw user-agent into a human "Browser on OS" label for the session row headline; the
// full UA stays available in a tooltip. Falls back to a generic "Session" when unrecognizable,
// never the raw Mozilla/5.0 string as the primary label.
function deviceLabel(ua: string): string {
  if (!ua) return "Session";
  const browser = /\bEdg\//.test(ua) ? "Edge" : /\bOPR\/|\bOpera\b/.test(ua) ? "Opera" : /\bChrome\//.test(ua) ? "Chrome" : /\bFirefox\//.test(ua) ? "Firefox" : /\bSafari\//.test(ua) ? "Safari" : "";
  const os = /\bWindows NT\b/.test(ua) ? "Windows" : /\bMac OS X\b|\bMacintosh\b/.test(ua) ? "macOS" : /\bAndroid\b/.test(ua) ? "Android" : /\biPhone\b|\biPad\b|\biOS\b/.test(ua) ? "iOS" : /\bLinux\b/.test(ua) ? "Linux" : "";
  if (browser && os) return `${browser} on ${os}`;
  return browser || os || "Session";
}

// Collapsible group on native <details> (no effect/ref, keeps React-compiler rules satisfied).
// Default-open so every control is reachable on load; body is a SectionGrid.
function Section({ title, summary, defaultOpen = true, children }: { title: string; summary: string; defaultOpen?: boolean; children: ReactNode }) {
  return (
    <details open={defaultOpen} className="group overflow-hidden rounded-[var(--radius-surface)] border border-line bg-panel shadow-[var(--shadow-1)]">
      <summary className="flex cursor-pointer items-center justify-between gap-3 px-5 py-4">
        <span className="min-w-0">
          <span className="block text-sm font-semibold tracking-tight text-foreground">{title}</span>
          <span className="mt-0.5 block text-xs leading-5 text-muted">{summary}</span>
        </span>
        <CaretRight className="shrink-0 text-subtle transition-transform duration-150 group-open:rotate-90" size={ICON.md} />
      </summary>
      <div className="border-t border-line/70 p-4 sm:p-5">
        <SectionGrid>{children}</SectionGrid>
      </div>
    </details>
  );
}

export function SettingsView() {
  const { confirm, dialog } = useConfirm();
  const [account, setAccount] = useState<JsonRecord | null>(null);
  const [connections, setConnections] = useState<ModelConnection[]>([]);
  const [models, setModels] = useState<ProviderModel[]>([]);
  const [keys, setKeys] = useState<ApiKeyRecord[]>([]);
  const [overview, setOverview] = useState<OptimizationsResponse | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [mediaOptions, setMediaOptions] = useState<MediaOptimizationsResponse | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [members, setMembers] = useState<JsonRecord[]>([]);
  const [sessions, setSessions] = useState<JsonRecord[]>([]);
  const [mfa, setMfa] = useState<{ secret: string; otpauth_uri: string } | null>(null);
  const [mfaCode, setMfaCode] = useState("");
  const [retention, setRetention] = useState("");

  const reloadSecurity = async () => {
    const [memberResult, sessionResult] = await Promise.allSettled([ByteAPI.users.list(), ByteAPI.security.sessions()]);
    setMembers(valueOf(memberResult, []) as unknown as JsonRecord[]);
    setSessions(valueOf(sessionResult, []) as unknown as JsonRecord[]);
  };

  const reload = async () => {
    const [accountResult, connectionResult, modelResult, keyResult, optimizationResult, healthResult, mediaResult] = await Promise.allSettled([
      ByteAPI.auth.me(),
      ByteAPI.modelConnections.list(),
      ByteAPI.models.list(),
      ByteAPI.keys.list(),
      ByteAPI.optimizations.overview(),
      ByteAPI.health.check(),
      ByteAPI.media.optimizations(),
    ]);
    setAccount(valueOf(accountResult, null) as unknown as JsonRecord | null);
    setConnections(valueOf(connectionResult, []));
    setModels(valueOf(modelResult, []));
    setKeys(valueOf(keyResult, []));
    setOverview(valueOf(optimizationResult, null));
    setHealth(valueOf(healthResult, null));
    setMediaOptions(valueOf(mediaResult, null) as unknown as MediaOptimizationsResponse | null);
    const rejected = [accountResult, connectionResult, modelResult, keyResult, optimizationResult, healthResult, mediaResult].find((result) => result.status === "rejected") as PromiseRejectedResult | undefined;
    setError(rejected ? asText(rejected.reason) : null);
  };

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void reload();
      void reloadSecurity();
    }, 0);
    return () => window.clearTimeout(timer);
  }, []);

  const { applyPreset, updateLayer } = makeOptimizationActions({
    update: ByteAPI.optimizations.update,
    reload,
    setBusy,
    setError,
  });

  const clearChatHistory = async () => {
    if (!(await confirm({ title: "Clear chat history?", body: "Removes every chat session and stored chat evidence for this account. This cannot be undone.", confirmLabel: "Clear history", tone: "danger" }))) return;
    setBusy("clear-chat-history");
    setError(null);
    try {
      await ByteAPI.chat.clearHistory();
      await reload();
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };

  const clearMemory = async () => {
    if (!(await confirm({ title: "Clear session memory?", body: "Clears persisted session memory for this account. Chat sessions and request history stay available.", confirmLabel: "Clear memory", tone: "danger" }))) return;
    setBusy("clear-session-memory");
    setError(null);
    try {
      await ByteAPI.account.clearMemory();
      await reload();
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };

  const resetWorkspace = async () => {
    if (
      !(await confirm({
        title: "Reset workspace?",
        body: "Clears requests, cache, keys, model setup, jobs, projects, and chat history. Sign-in stays active. This cannot be undone.",
        confirmLabel: "Reset workspace",
        confirmPhrase: "RESET",
        tone: "danger",
      }))
    )
      return;
    setBusy("reset-workspace");
    setError(null);
    try {
      await ByteAPI.account.reset();
      await reload();
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };

  const updateMediaPipeline = async (enabled: boolean) => {
    setBusy("media-pipeline");
    setError(null);
    try {
      // Opt-out is sticky ("off"); opt-in returns to the default "unset" so
      // the org follows whatever the global kill switch says (currently on).
      const desired = enabled ? "unset" : "off";
      await ByteAPI.media.updateOptimizations({ media_pipeline_override: desired });
      await reload();
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };

  const runSecurity = async (id: string, action: () => Promise<unknown>, refresh = true) => {
    setBusy(id);
    setError(null);
    try {
      await action();
      if (refresh) await reloadSecurity();
    } catch (err) {
      setError(asText(err));
    } finally {
      setBusy(null);
    }
  };

  const changeMemberRole = (memberId: string, role: string) =>
    runSecurity(`role-${memberId}`, () => ByteAPI.users.setRole(memberId, role));

  const revokeOneSession = (sessionId: string) =>
    runSecurity(`session-${sessionId}`, () => ByteAPI.security.revokeSession(sessionId));

  const enrollMfa = () =>
    runSecurity("mfa-enroll", async () => setMfa(await ByteAPI.security.mfaEnroll()), false);

  const verifyMfa = () =>
    runSecurity("mfa-verify", async () => {
      await ByteAPI.security.mfaVerify(mfaCode.trim());
      setMfa(null);
      setMfaCode("");
    }, false);

  const saveRetention = () =>
    runSecurity("retention", () => ByteAPI.security.setRetention(Math.max(0, Number.parseInt(retention || "0", 10) || 0)), false);

  const exportAccount = () =>
    runSecurity("export", async () => {
      const data = await ByteAPI.security.exportData();
      const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = "byte-account-export.json";
      anchor.click();
      URL.revokeObjectURL(url);
    }, false);

  const org = isRecord(account?.["org"]) ? account["org"] : null;
  const user = isRecord(account?.["user"]) ? account["user"] : null;
  const currentRole = readString(user, "role", "member");
  const isOwner = currentRole === "owner";
  const isManager = currentRole === "owner" || currentRole === "admin";
  const roleOptions = isOwner ? ["owner", "admin", "member", "billing", "viewer"] : ["admin", "member", "billing", "viewer"];
  const enabledModels = models.filter((item) => item.enabled).length;
  const pricedModels = models.filter((item) => item.pricing_status === "verified").length;
  const activeKeys = keys.filter((item) => item.active).length;
  const settingsSummary = overview?.summary as JsonRecord | undefined;
  const settingsPresetModeGates = (Array.isArray(overview?.preset_mode_gates)
    ? overview?.preset_mode_gates
    : Array.isArray(settingsSummary?.preset_mode_gates)
      ? settingsSummary?.preset_mode_gates
      : []) as JsonRecord[];

  return (
    <div>
      {dialog}
      {pageTitle("Settings", "Workspace, access, keys, controls.")}
      <CommandBar label="Quick access">
        <a href="/setup" className="focus-ring rounded-[var(--radius-control)] px-1 text-xs font-medium text-foreground transition-colors duration-150 hover:text-accent">Setup access</a>
        <a href="/models" className="focus-ring rounded-[var(--radius-control)] px-1 text-xs font-medium text-foreground transition-colors duration-150 hover:text-accent">Manage models</a>
        <a href="/operations" className="focus-ring rounded-[var(--radius-control)] px-1 text-xs font-medium text-foreground transition-colors duration-150 hover:text-accent">Operations</a>
      </CommandBar>

      <div className="grid gap-4">
        <Section title="Workspace & Access" summary="Plan, model access, client keys, team, and security.">
          {/* Workspace identity leads (focal, tier=lead, wider); model access + keys demote to
              narrower context columns — a 5/4/3 split breaks the equal-weight 4/4/4 row. */}
          <Panel tier="lead" className="lg:col-span-6 xl:col-span-5" title="Workspace" eyebrow="account">
            <SignalRow label="Workspace" value={readString(org, "name", "local workspace")} detail={readString(user, "email", "")} />
            <SignalRow label="Plan" value={readString(org, "plan", "free")} />
            <SignalRow label="API readiness" status={health?.status ?? "checking"} detail="Optional modules report their own status in Operations." />
          </Panel>

          <Panel className="lg:col-span-6 xl:col-span-4" title="Model access" eyebrow="connections">
            <SignalRow label="Connections" value={compactNumber(connections.length)} detail={connections.length ? "Provider access is configured." : "Add model access in Setup."} mono />
            <SignalRow label="Enabled models" value={compactNumber(enabledModels)} detail={`${pricedModels} priced models available`} mono />
            <SignalRow label="Compare mode" status={enabledModels > 1 && pricedModels > 1 ? "routed ready" : enabledModels > 0 ? "same-model ready" : "needs setup"} />
            <div className="mt-4 flex flex-wrap gap-3">
              <Button variant="outline" onClick={() => (window.location.href = "/setup")}>Setup access</Button>
              <Button variant="quiet" onClick={() => (window.location.href = "/models")}>Manage models</Button>
            </div>
          </Panel>

          <Panel className="lg:col-span-6 xl:col-span-3" title="Byte key" eyebrow="client access">
            <SignalRow label="Active keys" value={compactNumber(activeKeys)} detail={activeKeys ? "Client key is ready." : "Create a Byte key before external API calls."} mono />
            <SignalRow label="Last key count" value={compactNumber(keys.length)} mono />
            <Button className="mt-4" variant="outline" onClick={() => (window.location.href = "/keys")}>
              <Key size={BUTTON_ICON} />
              Open keys
            </Button>
          </Panel>

          <Panel className="lg:col-span-6 xl:col-span-6" title="Team" eyebrow="members & roles">
            {members.length === 0 ? (
              <EmptyState
                title={isManager ? "Just you so far" : "Members are managed by an admin"}
                body={isManager ? "Teammates who sign in appear here. Assign each a role." : "Ask an owner or admin to change roles."}
              />
            ) : (
              <div className="grid gap-2">
                {members.map((member) => {
                  const memberId = readString(member, "id", "");
                  const memberRole = readString(member, "role", "member");
                  return (
                    <div key={memberId} className="grid min-w-0 grid-cols-[minmax(0,1fr)_auto] items-center gap-3 rounded-[var(--radius-control)] border border-line bg-background/45 px-3 py-2.5">
                      <div className="min-w-0">
                        <p className="truncate text-sm font-medium text-foreground">{readString(member, "email", memberId)}</p>
                        <p className="text-xs text-muted">
                          {Boolean(member["google_linked"]) ? "Google · " : ""}
                          {Boolean(member["mfa_enabled"]) ? "MFA on" : "MFA off"}
                        </p>
                      </div>
                      {isManager ? (
                        <span className="relative">
                          <select
                            aria-label={`Role for ${readString(member, "email", memberId)}`}
                            value={memberRole}
                            disabled={busy === `role-${memberId}`}
                            onChange={(event) => void changeMemberRole(memberId, event.target.value)}
                            className="focus-ring h-9 appearance-none rounded-[var(--radius-control)] border border-line bg-background/72 pl-2.5 pr-8 text-xs text-foreground transition-colors duration-150 focus:border-accent/70 disabled:cursor-not-allowed disabled:opacity-[var(--disabled-opacity)]"
                          >
                            {roleOptions.map((option) => (
                              <option key={option} value={option}>
                                {option}
                              </option>
                            ))}
                          </select>
                          <CaretDown size={ICON.sm} className="pointer-events-none absolute right-2.5 top-1/2 -translate-y-1/2 text-muted" />
                        </span>
                      ) : (
                        <span className="text-xs font-medium text-muted">{memberRole}</span>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </Panel>

          <Panel className="lg:col-span-6 xl:col-span-6" title="Security" eyebrow="MFA & sessions">
            <SignalRow label="Two-factor (TOTP)" value={mfa ? "enrolling" : "manage"} detail="Add an authenticator app for a second factor." />
            {mfa ? (
              <div className="mt-3 rounded-[var(--radius-control)] border border-line bg-panel-strong p-3">
                <p className="text-xs text-muted">Add this secret to your authenticator, then enter the 6-digit code.</p>
                <code className="mt-2 block break-all rounded-[var(--radius-chip)] border border-line bg-background/70 p-2.5 font-mono text-sm text-foreground">{mfa.secret}</code>
                <CopyButton className="mt-2" minor text={mfa.secret} label="Copy secret" />
                <div className="mt-3 flex flex-wrap items-end gap-2">
                  <Field label="Code" value={mfaCode} onChange={(event) => setMfaCode(event.target.value)} placeholder="123456" inputMode="numeric" />
                  <Button onClick={() => void verifyMfa()} busy={busy === "mfa-verify"} disabled={mfaCode.trim().length < 6}>
                    Verify
                  </Button>
                </div>
              </div>
            ) : (
              <Button className="mt-3" variant="outline" onClick={() => void enrollMfa()} busy={busy === "mfa-enroll"}>
                <ShieldCheck size={BUTTON_ICON} />
                Set up two-factor
              </Button>
            )}
            <div className="mt-5">
              <SignalRow label="Active sessions" value={compactNumber(sessions.length)} detail="Sign-in sessions for this account." mono />
              {/* Capped: the session list can run into the thousands; bound the height and scroll. */}
              <div className="mt-2 grid max-h-72 gap-2 overflow-auto scrollbar-thin pr-1">
                {sessions.map((session) => {
                  const sessionId = readString(session, "id", "");
                  const ua = readString(session, "user_agent", "");
                  const label = readString(session, "client_name", "") || deviceLabel(ua);
                  const ip = readString(session, "ip_address", "");
                  const lastSeen = readString(session, "last_seen_at", readString(session, "created_at", ""));
                  const meta = [ip || null, lastSeen ? dateTime(lastSeen) : null].filter(Boolean).join(" · ");
                  return (
                    <div key={sessionId} className="grid min-w-0 grid-cols-[minmax(0,1fr)_auto] items-center gap-3 rounded-[var(--radius-control)] border border-line bg-background/45 px-3 py-2">
                      <div className="min-w-0">
                        <p className="truncate text-xs font-medium text-foreground" title={ua || undefined}>{label}</p>
                        <p className="truncate text-xs text-muted">{meta || EMPTY}</p>
                      </div>
                      <Button variant="quiet" onClick={() => void revokeOneSession(sessionId)} busy={busy === `session-${sessionId}`}>
                        Revoke
                      </Button>
                    </div>
                  );
                })}
              </div>
            </div>
          </Panel>
        </Section>

        <Section title="Data & Privacy" summary="Local resets, data export and retention, and the media pipeline.">
          <Panel className="lg:col-span-12 xl:col-span-12" title="Data controls" eyebrow="local account">
            <div className="grid min-w-0 gap-2 sm:grid-cols-[minmax(0,1fr)_auto] sm:items-center">
              <div className="min-w-0">
                <p className="text-sm font-medium tracking-tight text-foreground">Local reset</p>
                <p className="mt-0.5 text-xs leading-5 text-muted">Clear chat history or session memory without leaving Settings. These do not sign you out.</p>
              </div>
              <div className="flex flex-wrap gap-2 sm:justify-end">
                <Button variant="outline" onClick={() => void clearChatHistory()} busy={busy === "clear-chat-history"}>
                  Clear chat history
                </Button>
                <Button variant="outline" onClick={() => void clearMemory()} busy={busy === "clear-session-memory"}>
                  Clear memory
                </Button>
              </div>
            </div>
            {/* Highest-blast-radius action gets its own bordered danger zone with extra separation,
                so a catastrophic reset never sits shoulder-to-shoulder with the benign clears. */}
            <div className="mt-4 grid min-w-0 gap-2 rounded-[var(--radius-control)] border border-negative/30 bg-negative/[0.04] p-3 sm:grid-cols-[minmax(0,1fr)_auto] sm:items-center">
              <div className="min-w-0">
                <p className="text-sm font-medium tracking-tight text-foreground">Reset workspace</p>
                <p className="mt-0.5 text-xs leading-5 text-muted">Clears requests, cache, keys, model setup, jobs, projects, and chat history. Sign-in stays active. This cannot be undone.</p>
              </div>
              <div className="sm:justify-self-end">
                <Button variant="danger" onClick={() => void resetWorkspace()} busy={busy === "reset-workspace"}>
                  Reset workspace
                </Button>
              </div>
            </div>
          </Panel>

          <Panel className="lg:col-span-12 xl:col-span-12" title="Data & privacy" eyebrow="GDPR">
            <div className="grid min-w-0 gap-3 lg:grid-cols-[minmax(0,1fr)_auto_auto] lg:items-center">
              <div className="min-w-0">
                <SignalRow label="Export your data" value="JSON" detail="Download your profile, workspace, and chat history." />
              </div>
              {isManager ? (
                <div className="flex items-end gap-2">
                  <Field label="Retention (days, 0 = keep)" value={retention} onChange={(event) => setRetention(event.target.value)} placeholder="0" inputMode="numeric" />
                  <Button variant="outline" onClick={() => void saveRetention()} busy={busy === "retention"}>
                    Save
                  </Button>
                </div>
              ) : null}
              <Button variant="outline" onClick={() => void exportAccount()} busy={busy === "export"}>
                <FileText size={BUTTON_ICON} />
                Export
              </Button>
            </div>
          </Panel>

          <Panel className="lg:col-span-12 xl:col-span-12" title="Media pipeline" eyebrow="audio + video">
            <div className="grid min-w-0 gap-3 lg:grid-cols-[minmax(0,1fr)_auto] lg:items-center">
              <div className="min-w-0">
                <SignalRow
                  label="Audio + video routing"
                  status={mediaOptions ? (mediaOptions.media_pipeline_override === "off" ? "off" : "on") : "loading"}
                  detail="Byte routes audio and video through your wired native providers with silence-gating, fingerprint caching, scene segmentation, and dominance probes. Turn off to use the legacy local Whisper path for transcription."
                />
              </div>
              <Switch
                checked={mediaOptions ? mediaOptions.media_pipeline_override !== "off" : true}
                disabled={busy === "media-pipeline" || mediaOptions === null}
                label={mediaOptions && mediaOptions.media_pipeline_override !== "off" ? "on" : "off"}
                onChange={(checked) => void updateMediaPipeline(checked)}
              />
            </div>
          </Panel>
        </Section>

        <Section title="Optimization" summary="Default preset, benchmark gate, and wired runtime controls.">
          <Panel className="lg:col-span-12 xl:col-span-12" title="Optimization preset" eyebrow="default behavior">
            <div className="grid min-w-0 gap-3 md:grid-cols-2 xl:grid-cols-4">
              {OPTIMIZATION_PRESETS.map((preset) => {
                const selected = activePreset(overview?.settings) === preset.key;
                return (
                  <button
                    key={preset.key}
                    type="button"
                    onClick={() => void applyPreset(preset)}
                    className={`focus-ring min-w-0 overflow-hidden rounded-[var(--radius-control)] border p-4 text-left transition-colors duration-150 ${selected ? "border-accent bg-accent-soft" : "border-line bg-background/45 hover:border-line/60 hover:bg-panel-strong"}`}
                  >
                    <div className="flex min-w-0 flex-wrap items-center justify-between gap-2">
                      <h3 className={`min-w-0 break-words text-sm font-semibold ${selected ? "text-accent" : "text-foreground"}`}>{preset.title}</h3>
                      <StatusPill status={busy === preset.key ? "saving" : selected ? "selected" : "available"} />
                    </div>
                    <p className="mt-2 min-w-0 break-words text-xs leading-5 text-muted">{preset.body}</p>
                  </button>
                );
              })}
            </div>
            <div className="mt-4">
              {settingsPresetModeGates.length ? (
                <StatusRows
                  rows={settingsPresetModeGates.map((gate) => ({
                    label: `${displayState(readString(gate, "preset", "preset"))} / ${displayState(readString(gate, "execution_mode", "mode"))}`,
                    status: displayState(readString(gate, "status", readString(gate, "passed") === "true" ? "passed" : "failed")),
                    detail: `${readNumber(gate, "cost_reduction_pct").toFixed(1)}% cost, ${readNumber(gate, "latency_reduction_pct").toFixed(1)}% latency, ${readNumber(gate, "accuracy_lift_pct").toFixed(1)}% accuracy`,
                  }))}
                />
              ) : (
                <EmptyState title="No preset gate yet" body="Run the optimization benchmark to show same-model and routed pass/fail here." />
              )}
            </div>
          </Panel>

          <Panel className="lg:col-span-12 xl:col-span-12" title="Advanced controls" eyebrow="runtime">
            <details className="group overflow-hidden rounded-[var(--radius-control)] border border-line bg-background/45 p-3">
              <summary className="flex cursor-pointer items-center justify-between gap-3">
                <span className="eyebrow">Show wired runtime controls</span>
                <CaretRight className="shrink-0 text-subtle transition-transform duration-150 group-open:rotate-90" size={ICON.md} />
              </summary>
              <div className="mt-3 grid min-w-0 gap-3 lg:grid-cols-2">
                {(overview?.layers ?? []).map((layer) => {
                  const setupAction = layerSetupAction(layer);
                  return (
                    <div key={layer.key} className="grid min-w-0 gap-3 rounded-[var(--radius-control)] border border-line bg-panel px-3 py-3 sm:grid-cols-[minmax(0,1fr)_auto] sm:items-center">
                      <div className="min-w-0">
                        <div className="flex min-w-0 flex-wrap items-center gap-2">
                          <h4 className="min-w-0 break-words text-sm font-semibold text-foreground">{layer.title}</h4>
                          <StatusPill status={layerStatusLabel(layer.status)} />
                          <InfoHint label={layerHelp(layer)} />
                        </div>
                        <p className="mt-1 text-xs leading-5 text-muted">{layerDetail(layer)}</p>
                        {layerEvidence(layer) ? <p className="mt-1 text-xs leading-5 text-subtle">{layerEvidence(layer)}</p> : null}
                      </div>
                      <div className="flex flex-wrap items-center justify-end gap-3">
                        {layerNeedsSetup(layer) ? (
                          <Button variant="outline" onClick={() => (window.location.href = setupAction.href)}>
                            {setupAction.label}
                          </Button>
                        ) : null}
                        {layer.managed_by === "platform" ? (
                          <StatusPill status="platform managed" />
                        ) : (
                          <Switch checked={layer.enabled} disabled={layerToggleBlocked(layer)} label={layer.enabled ? "on" : "off"} onChange={(checked) => void updateLayer(layer.key, checked)} />
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            </details>
          </Panel>
        </Section>
      </div>

      <InlineError message={error} />
    </div>
  );
}
