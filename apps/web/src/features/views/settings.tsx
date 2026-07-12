"use client";

import { type ReactNode, useEffect, useState } from "react";
import { CaretRight, FileText, Key, ShieldCheck } from "@/components/ui/icon";
import { ByteAPI } from "@/lib/api";
import type { ApiKeyRecord, HealthResponse, JsonRecord, ModelConnection, OptimizationsResponse, ProviderModel } from "@/lib/types";
import { BUTTON_ICON, Button, CommandBar, EmptyState, Field, InlineError, Panel, SignalRow } from "@/components/ui/primitives";
import { useConfirm } from "@/components/ui/confirm";
import { EMPTY, asText, compactNumber } from "@/lib/format";
import { isRecord, readString } from "../runtime-records";
import { SectionGrid, StatusRows, pageTitle, valueOf } from "./shared";

// Local collapsible grouping built on <details>: native open/close state, no effect or ref, so
// the React-compiler rules stay satisfied. Default-open keeps every control reachable on load;
// the marker rotates as an affordance. The body is a SectionGrid so panels stay aligned.
function Section({ title, summary, defaultOpen = true, children }: { title: string; summary: string; defaultOpen?: boolean; children: ReactNode }) {
  return (
    <details open={defaultOpen} className="group overflow-hidden rounded-xl border border-line bg-panel shadow-sm">
      <summary className="flex cursor-pointer items-center justify-between gap-3 px-5 py-4">
        <span className="min-w-0">
          <span className="block text-sm font-semibold tracking-tight text-foreground">{title}</span>
          <span className="mt-0.5 block text-xs leading-5 text-muted">{summary}</span>
        </span>
        <CaretRight className="shrink-0 text-subtle transition-transform duration-150 group-open:rotate-90" size={16} />
      </summary>
      <div className="border-t border-line/70 p-4 sm:p-5">
        <SectionGrid>{children}</SectionGrid>
      </div>
    </details>
  );
}

export function SettingsView() {
  const [account, setAccount] = useState<JsonRecord | null>(null);
  const [connections, setConnections] = useState<ModelConnection[]>([]);
  const [models, setModels] = useState<ProviderModel[]>([]);
  const [keys, setKeys] = useState<ApiKeyRecord[]>([]);
  const [overview, setOverview] = useState<OptimizationsResponse | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [members, setMembers] = useState<JsonRecord[]>([]);
  const [sessions, setSessions] = useState<JsonRecord[]>([]);
  const [mfa, setMfa] = useState<{ secret: string; otpauth_uri: string } | null>(null);
  const [mfaCode, setMfaCode] = useState("");
  const [retention, setRetention] = useState("");
  const [rawContentRetention, setRawContentRetention] = useState(false);
  const [confirmDialog, confirm] = useConfirm();

  const reloadSecurity = async () => {
    const [memberResult, sessionResult] = await Promise.allSettled([ByteAPI.users.list(), ByteAPI.security.sessions()]);
    setMembers(valueOf(memberResult, []) as unknown as JsonRecord[]);
    setSessions(valueOf(sessionResult, []) as unknown as JsonRecord[]);
  };

  const reload = async () => {
    const [accountResult, connectionResult, modelResult, keyResult, optimizationResult, healthResult] = await Promise.allSettled([
      ByteAPI.auth.me(),
      ByteAPI.modelConnections.list(),
      ByteAPI.models.list(),
      ByteAPI.keys.list(),
      ByteAPI.optimizations.overview(),
      ByteAPI.health.check(),
    ]);
    setAccount(valueOf(accountResult, null) as unknown as JsonRecord | null);
    if (accountResult.status === "fulfilled") {
      setRetention(String(accountResult.value.org.retention_days ?? 0));
      setRawContentRetention(Boolean(accountResult.value.org.raw_content_retention));
    }
    setConnections(valueOf(connectionResult, []));
    setModels(valueOf(modelResult, []));
    setKeys(valueOf(keyResult, []));
    setOverview(valueOf(optimizationResult, null));
    setHealth(valueOf(healthResult, null));
    const rejected = [accountResult, connectionResult, modelResult, keyResult, optimizationResult, healthResult].find((result) => result.status === "rejected") as PromiseRejectedResult | undefined;
    setError(rejected ? asText(rejected.reason) : null);
  };

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void reload();
      void reloadSecurity();
    }, 0);
    return () => window.clearTimeout(timer);
  }, []);

  const clearChatHistory = async () => {
    if (!(await confirm({ title: "Clear chat history?", body: "This clears every chat session and stored chat evidence for this account.", danger: true, confirmLabel: "Clear history" }))) return;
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

  const resetWorkspace = async () => {
    if (!(await confirm({ title: "Reset local workspace data?", body: "Sign-in stays active, but requests, cache, keys, model setup, jobs, projects, and chat history are cleared.", danger: true, confirmLabel: "Reset workspace" }))) return;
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

  const saveContentRetention = (enabled: boolean) =>
    runSecurity(
      "content-retention",
      async () => {
        const result = await ByteAPI.security.setContentRetention(enabled);
        setRawContentRetention(result.raw_content_retention);
        await reload();
      },
      false,
    );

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
  const roleOptions = isOwner ? ["owner", "admin", "manager", "member", "billing", "viewer"] : ["admin", "manager", "member", "billing", "viewer"];
  const enabledModels = models.filter((item) => item.enabled).length;
  const pricedModels = models.filter((item) => item.pricing_status === "verified").length;
  const activeKeys = keys.filter((item) => item.active).length;

  return (
    <div>
      {confirmDialog}
      {pageTitle("Settings", "Workspace, access, keys, controls.")}
      <CommandBar label="Quick access">
        <a href="/setup" className="text-xs font-medium text-foreground hover:text-accent">Setup access</a>
        <a href="/models" className="text-xs font-medium text-foreground hover:text-accent">Manage models</a>
        <a href="/operations" className="text-xs font-medium text-foreground hover:text-accent">Operations</a>
      </CommandBar>

      <div className="grid gap-4">
        <Section title="Workspace & Access" summary="Plan, model access, client keys, team, and security.">
          <Panel className="xl:col-span-4" title="Workspace" eyebrow="account">
            <SignalRow label="Workspace" value={readString(org, "name", "local workspace")} detail={readString(user, "email", "")} />
            <SignalRow label="Plan" value={readString(org, "plan", "free")} />
            <SignalRow label="API readiness" status={health?.status ?? "checking"} detail="Optional modules report their own status in Operations." />
          </Panel>

          <Panel className="xl:col-span-4" title="Model access" eyebrow="connections">
            <SignalRow label="Connections" value={compactNumber(connections.length)} detail={connections.length ? "Provider access is configured." : "Add model access in Setup."} />
            <SignalRow label="Enabled models" value={compactNumber(enabledModels)} detail={`${pricedModels} priced models available`} />
            <SignalRow label="Compare mode" status={enabledModels > 1 && pricedModels > 1 ? "routed ready" : enabledModels > 0 ? "same-model ready" : "needs setup"} />
            <div className="mt-4 flex flex-wrap gap-3">
              <Button variant="outline" onClick={() => (window.location.href = "/setup")}>Setup access</Button>
              <Button variant="quiet" onClick={() => (window.location.href = "/models")}>Manage models</Button>
            </div>
          </Panel>

          <Panel className="xl:col-span-4" title="Byte key" eyebrow="client access">
            <SignalRow label="Active keys" value={compactNumber(activeKeys)} detail={activeKeys ? "Client key is ready." : "Create a Byte key before external API calls."} />
            <SignalRow label="Last key count" value={compactNumber(keys.length)} />
            <Button className="mt-4" variant="outline" onClick={() => (window.location.href = "/keys")}>
              <Key size={BUTTON_ICON} />
              Open keys
            </Button>
          </Panel>

          <Panel className="xl:col-span-6" title="Team" eyebrow="members & roles">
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
                    <div key={memberId} className="grid min-w-0 grid-cols-[minmax(0,1fr)_auto] items-center gap-3 rounded-md border border-line bg-background/45 px-3 py-2.5">
                      <div className="min-w-0">
                        <p className="truncate text-sm font-medium text-foreground">{readString(member, "email", memberId)}</p>
                        <p className="text-xs text-muted">
                          {Boolean(member["google_linked"]) ? "Google / " : ""}
                          {Boolean(member["mfa_enabled"]) ? "MFA on" : "MFA off"}
                        </p>
                      </div>
                      {isManager ? (
                        <select
                          aria-label={`Role for ${readString(member, "email", memberId)}`}
                          value={memberRole}
                          disabled={busy === `role-${memberId}`}
                          onChange={(event) => void changeMemberRole(memberId, event.target.value)}
                          className="focus-ring h-10 rounded-md border border-line bg-background/72 px-3 text-sm text-foreground transition duration-200 focus:border-accent/70"
                        >
                          {roleOptions.map((option) => (
                            <option key={option} value={option}>
                              {option}
                            </option>
                          ))}
                        </select>
                      ) : (
                        <span className="text-xs font-medium text-muted">{memberRole}</span>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </Panel>

          <Panel className="xl:col-span-6" title="Security" eyebrow="MFA & sessions">
            <SignalRow label="Two-factor (TOTP)" value={mfa ? "enrolling" : "manage"} detail="Add an authenticator app for a second factor." />
            {mfa ? (
              <div className="mt-3 rounded-md border border-line bg-panel-strong p-3">
                <p className="text-xs text-muted">Add this secret to your authenticator, then enter the 6-digit code.</p>
                <code className="mt-2 block break-all font-mono text-sm text-foreground">{mfa.secret}</code>
                <div className="mt-3 flex flex-wrap items-end gap-2">
                  <Field label="Code" value={mfaCode} onChange={(event) => setMfaCode(event.target.value)} placeholder="123456" inputMode="numeric" />
                  <Button onClick={() => void verifyMfa()} busy={busy === "mfa-verify"} disabled={mfaCode.trim().length < 6}>
                    Verify
                  </Button>
                </div>
              </div>
            ) : (
              <div className="mt-3 flex">
                <Button variant="outline" onClick={() => void enrollMfa()} busy={busy === "mfa-enroll"}>
                  <ShieldCheck size={BUTTON_ICON} />
                  Set up two-factor
                </Button>
              </div>
            )}
            <div className="mt-5">
              <SignalRow label="Active sessions" value={compactNumber(sessions.length)} detail="Sign-in sessions for this account." />
              {/* Capped: the session list can run into the thousands; bound the height and scroll. */}
              <div className="mt-2 grid max-h-72 gap-2 overflow-auto scrollbar-thin pr-1">
                {sessions.map((session) => {
                  const sessionId = readString(session, "id", "");
                  return (
                    <div key={sessionId} className="grid min-w-0 grid-cols-[minmax(0,1fr)_auto] items-center gap-3 rounded-md border border-line bg-background/45 px-3 py-2">
                      <div className="min-w-0">
                        <p className="truncate text-xs text-foreground">{readString(session, "client_name", "") || readString(session, "user_agent", "session")}</p>
                        <p className="truncate text-xs text-muted">{readString(session, "ip_address", EMPTY)}</p>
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
          <Panel className="xl:col-span-12" title="Data controls" eyebrow="local account">
            <div className="grid min-w-0 gap-3 lg:grid-cols-[minmax(0,1fr)_auto_auto] lg:items-center">
              <div className="min-w-0">
                <SignalRow label="Local reset" value="available" detail="Clear chat history or all workspace data without leaving Settings." />
              </div>
              <Button variant="outline" onClick={() => void clearChatHistory()} busy={busy === "clear-chat-history"}>
                Clear chat history
              </Button>
              <Button variant="danger" onClick={() => void resetWorkspace()} busy={busy === "reset-workspace"}>
                Reset workspace
              </Button>
            </div>
          </Panel>

          <Panel className="xl:col-span-12" title="Data & privacy" eyebrow="GDPR">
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
            {isManager ? (
              <label className="mt-4 flex min-w-0 items-start gap-3 border-t border-line pt-4">
                <input
                  type="checkbox"
                  className="focus-ring mt-0.5 size-4 shrink-0 accent-[var(--accent)]"
                  checked={rawContentRetention}
                  disabled={busy === "content-retention"}
                  onChange={(event) => void saveContentRetention(event.target.checked)}
                />
                <span className="min-w-0">
                  <span className="block text-sm font-medium text-foreground">Retain raw request content</span>
                  <span className="mt-0.5 block text-xs leading-5 text-muted">
                    Off by default. Byte otherwise stores hashes, usage, attribution, tool names, status, and timing only.
                  </span>
                </span>
              </label>
            ) : null}
          </Panel>

        </Section>

        <Section title="Optimization" summary="Automatic exact-endpoint policy and activation state.">
          <Panel className="xl:col-span-4" title="Policy" eyebrow={overview?.policy.version ?? "loading"}>
            <SignalRow label="Mode" value="automatic" />
            <SignalRow label="Cost target" value={`${overview?.policy.target_cost_reduction_lcb_pct ?? 25}% LCB`} />
            <SignalRow label="Latency" status={overview?.policy.latency_contract ?? "checking"} />
            <SignalRow label="Active certifications" value={`${compactNumber(overview?.summary.active_certification_cells)} / ${compactNumber(overview?.summary.certification_cells)}`} />
          </Panel>

          <Panel className="xl:col-span-4" title="Proof state" eyebrow="paired measurements">
            <SignalRow label="Eligible samples" value={compactNumber(overview?.summary.eligible_samples)} />
            <SignalRow label="Weighted reduction" value={`${(overview?.summary.weighted_cost_reduction_pct ?? 0).toFixed(2)}%`} />
            <SignalRow label="Quality regressions" value={compactNumber(overview?.summary.quality_regressions)} status={overview?.summary.quality_regressions ? "failed" : "clear"} />
            <SignalRow label="Endpoint violations" value={compactNumber(overview?.summary.endpoint_identity_violations)} status={overview?.summary.endpoint_identity_violations ? "failed" : "verified"} />
          </Panel>

          <Panel className="xl:col-span-4" title="Coverage" eyebrow="eligibility">
            <SignalRow label="Eligibility rate" value={`${(overview?.summary.eligibility_rate_pct ?? 0).toFixed(2)}%`} />
            <SignalRow label="Observing" value={compactNumber(overview?.summary.observing_certification_cells)} />
            <SignalRow label="Demoted" value={compactNumber(overview?.summary.demoted_certification_cells)} />
            <SignalRow label="Usage untrusted" value={compactNumber(overview?.summary.usage_untrusted_samples)} />
          </Panel>

          <Panel className="xl:col-span-6" title="Methods" eyebrow="measured effects only">
            <StatusRows
              rows={(overview?.methods ?? []).map((method) => ({
                label: method.label,
                status: method.applied_requests > 0 ? "measured" : "observing",
                detail: `${compactNumber(method.applied_requests)} applied / ${compactNumber(method.physical_input_tokens_removed)} physical tokens / $${method.measured_savings_usd.toFixed(6)}`,
              }))}
            />
          </Panel>

          <Panel className="xl:col-span-6" title="Certification cells" eyebrow="latest window">
            {(overview?.certifications ?? []).length ? (
              <StatusRows
                rows={(overview?.certifications ?? []).slice(0, 12).map((certification) => ({
                  label: `${certification.provider_family} / ${certification.model_revision} / ${certification.method_id}`,
                  status: certification.activation_state,
                  detail: `${compactNumber(certification.samples)} samples / ${certification.cost_reduction_lcb_pct.toFixed(2)}% cost LCB / ${certification.p95_delta_ucb_ms.toFixed(1)} ms p95 UCB`,
                }))}
              />
            ) : (
              <EmptyState title="No certification cells yet" body="Paired samples populate exact endpoint certifications." />
            )}
          </Panel>
        </Section>
      </div>

      <InlineError message={error} />
    </div>
  );
}
