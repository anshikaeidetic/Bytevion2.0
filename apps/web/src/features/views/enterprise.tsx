"use client";

import { FormEvent, useCallback, useEffect, useMemo, useState } from "react";

import {
  Chart,
  Coins,
  Database,
  Landmark,
  Receipt,
  Users,
  WalletCards,
  WarningCircle,
  Wrench,
} from "@/components/ui/icon";
import {
  Button,
  DataTable,
  Field,
  InlineError,
  Panel,
  SelectField,
  SignalRow,
  StatusPill,
} from "@/components/ui/primitives";
import { ByteAPI } from "@/lib/api";
import { asText, compactNumber, currency, dateTime, percent } from "@/lib/format";
import type {
  AnalyticsOverview,
  BudgetRecord,
  ConnectorRecord,
  CostCenterRecord,
  JsonRecord,
  PrincipalRecord,
  SpendAnalytics,
  TeamRecord,
} from "@/lib/types";

import { LiveBadge, RefreshButton, StatTile } from "./dashboard-parts";
import { SectionGrid, pageTitle } from "./shared";

const numberOf = (row: JsonRecord, key: string): number => Number(row[key] ?? 0);
const textOf = (row: JsonRecord, key: string): string => String(row[key] ?? "");

function PeriodControl({ value, onChange }: { value: number; onChange: (value: number) => void }) {
  return (
    <div className="inline-flex rounded-md border border-line bg-panel p-1" aria-label="Reporting period">
      {[7, 30, 90].map((days) => (
        <button
          key={days}
          type="button"
          aria-pressed={value === days}
          onClick={() => onChange(days)}
          className={`focus-ring rounded px-3 py-1.5 text-xs font-medium ${value === days ? "bg-panel-strong text-foreground" : "text-muted hover:text-foreground"}`}
        >
          {days}d
        </button>
      ))}
    </div>
  );
}

function SpendBars({ rows }: { rows: { date: string; cost_usd: number }[] }) {
  const visible = rows.slice(-45);
  const maximum = Math.max(0.000001, ...visible.map((row) => row.cost_usd));
  return (
    <div className="grid h-52 grid-cols-[repeat(auto-fit,minmax(5px,1fr))] items-end gap-1 border-b border-line px-1 pt-4" role="img" aria-label="Daily AI spend">
      {visible.map((row) => (
        <div
          key={row.date}
          title={`${row.date}: ${currency(row.cost_usd, 2)}`}
          className="min-h-1 rounded-t-sm bg-accent/75 transition-colors hover:bg-accent"
          style={{ height: `${Math.max(2, (row.cost_usd / maximum) * 100)}%` }}
        />
      ))}
    </div>
  );
}

export function SpendView() {
  const [days, setDays] = useState(30);
  const [overview, setOverview] = useState<AnalyticsOverview | null>(null);
  const [spend, setSpend] = useState<SpendAnalytics | null>(null);
  const [loading, setLoading] = useState(true);
  const [updated, setUpdated] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [nextOverview, nextSpend] = await Promise.all([
        ByteAPI.analytics.overview(days),
        ByteAPI.analytics.spend(days),
      ]);
      setOverview(nextOverview);
      setSpend(nextSpend);
      setUpdated(Date.now());
    } catch (reason) {
      setError(asText(reason));
    } finally {
      setLoading(false);
    }
  }, [days]);

  useEffect(() => {
    const timer = window.setTimeout(() => void load(), 0);
    return () => window.clearTimeout(timer);
  }, [load]);

  const summary = overview?.spend;
  const slo = overview?.slo;
  return (
    <div>
      {pageTitle(
        "AI Spend",
        "Observed provider spend, Byte traffic, attribution, and optimization SLO.",
        <div className="flex items-center gap-2">
          <PeriodControl value={days} onChange={setDays} />
          <LiveBadge lastUpdated={updated} loading={loading} />
          <RefreshButton onClick={() => void load()} loading={loading} />
        </div>,
      )}
      <InlineError message={error} />
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
        <StatTile icon={Coins} label="Observed spend" value={currency(summary?.total_observed_usd, 2)} sub="Byte and connected accounts" loading={loading} />
        <StatTile icon={Database} label="Byte traffic" value={currency(summary?.byte_traffic_usd, 2)} sub="Provider-counted actual" loading={loading} />
        <StatTile icon={Landmark} label="External spend" value={currency(summary?.external_usd, 2)} sub="Reconciled sources" loading={loading} />
        <StatTile icon={Chart} label="Forecast" value={currency(spend?.forecast_usd, 2)} sub={`${percent(spend?.trend_pct)} recent trend`} loading={loading} />
        <StatTile icon={Receipt} label="Savings LCB" value={percent(slo?.cost_reduction_lcb_pct)} sub="95% lower confidence bound" tone={slo?.passing ? "good" : "warn"} loading={loading} />
      </div>

      <SectionGrid className="mt-4">
        <Panel className="xl:col-span-8" title="Daily spend" eyebrow={`${days}-day window`}>
          {spend?.daily.length ? <SpendBars rows={spend.daily} /> : <p className="py-16 text-center text-sm text-muted">No connected spend events.</p>}
        </Panel>
        <Panel className="xl:col-span-4" title="Optimization SLO" eyebrow="all traffic">
          <SignalRow label="Weighted reduction" value={percent(slo?.weighted_cost_reduction_pct)} />
          <SignalRow label="95% lower bound" value={percent(slo?.cost_reduction_lcb_pct)} status={slo?.passing ? "passing" : "below target"} />
          <SignalRow label="Eligibility" value={percent(overview?.requests.eligibility_rate_pct)} />
          <SignalRow label="Quality regressions" value={compactNumber(overview?.requests.quality_regressions)} status={overview?.requests.quality_regressions ? "failed" : "clear"} />
          <SignalRow label="Endpoint mismatches" value={compactNumber(overview?.requests.endpoint_mismatches)} status={overview?.requests.endpoint_mismatches ? "failed" : "clear"} />
        </Panel>
        <Panel className="xl:col-span-7" title="Vendor allocation" eyebrow="reconciled USD">
          <DataTable
            rows={spend?.by_vendor ?? []}
            empty="No vendor cost events."
            columns={[
              { key: "vendor", header: "Vendor", render: (row) => <span className="font-medium text-foreground">{row.vendor}</span> },
              { key: "cost", header: "Cost", render: (row) => currency(row.cost_usd, 2) },
              { key: "share", header: "Share", render: (row) => percent(spend?.total_usd ? row.cost_usd / spend.total_usd : 0) },
            ]}
          />
        </Panel>
        <Panel className="xl:col-span-5" title="Attribution" eyebrow="source granularity">
          <SignalRow label="Request" value={compactNumber(spend?.attribution.request)} />
          <SignalRow label="User-hour" value={compactNumber(spend?.attribution.user_hour)} />
          <SignalRow label="Workspace-day" value={compactNumber(spend?.attribution.workspace_day)} />
          <SignalRow label="Invoice-only" value={compactNumber(spend?.attribution.invoice_only)} />
          <SignalRow label="Average confidence" value={percent(spend?.attribution.average_confidence)} />
        </Panel>
        <Panel className="xl:col-span-12" title="Spend anomalies" eyebrow="robust daily baseline">
          <DataTable
            rows={spend?.anomalies ?? []}
            empty="No spend anomalies in this period."
            columns={[
              { key: "date", header: "Date", render: (row) => row.date },
              { key: "cost", header: "Observed", render: (row) => currency(row.cost_usd, 2) },
              { key: "baseline", header: "Baseline", render: (row) => currency(row.baseline_usd, 2) },
              { key: "state", header: "Severity", render: (row) => <StatusPill status={row.severity} /> },
            ]}
          />
        </Panel>
      </SectionGrid>
    </div>
  );
}

export function PeopleView() {
  const [people, setPeople] = useState<JsonRecord[]>([]);
  const [principals, setPrincipals] = useState<PrincipalRecord[]>([]);
  const [teams, setTeams] = useState<TeamRecord[]>([]);
  const [centers, setCenters] = useState<CostCenterRecord[]>([]);
  const [displayName, setDisplayName] = useState("");
  const [email, setEmail] = useState("");
  const [principalType, setPrincipalType] = useState<"person" | "service">("person");
  const [teamName, setTeamName] = useState("");
  const [centerCode, setCenterCode] = useState("");
  const [centerName, setCenterName] = useState("");
  const [busy, setBusy] = useState("");
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    const [peopleResult, principalRows, teamRows, centerRows] = await Promise.all([
      ByteAPI.analytics.people(),
      ByteAPI.enterprise.principals(),
      ByteAPI.enterprise.teams(),
      ByteAPI.enterprise.costCenters(),
    ]);
    setPeople(peopleResult.people);
    setPrincipals(principalRows);
    setTeams(teamRows);
    setCenters(centerRows);
  };
  useEffect(() => {
    queueMicrotask(() => void load().catch((reason) => setError(asText(reason))));
  }, []);

  const submit = async (id: string, action: () => Promise<unknown>) => {
    setBusy(id);
    setError(null);
    try {
      await action();
      await load();
    } catch (reason) {
      setError(asText(reason));
    } finally {
      setBusy("");
    }
  };

  return (
    <div>
      {pageTitle("People", "Principals, teams, cost centers, and attributed AI usage.")}
      <InlineError message={error} />
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatTile icon={Users} label="Principals" value={compactNumber(principals.length)} sub="People and services" />
        <StatTile icon={Users} label="Teams" value={compactNumber(teams.length)} sub="Managed scopes" />
        <StatTile icon={WalletCards} label="Cost centers" value={compactNumber(centers.length)} sub="Financial attribution" />
        <StatTile icon={Coins} label="Attributed spend" value={currency(people.reduce((sum, row) => sum + numberOf(row, "byte_cost_usd") + numberOf(row, "external_cost_usd"), 0), 2)} sub="Last 30 days" />
      </div>
      <SectionGrid className="mt-4">
        <Panel className="xl:col-span-8" title="Usage by principal" eyebrow="30 days">
          <DataTable
            rows={people}
            empty="No attributed requests or external cost events."
            columns={[
              { key: "name", header: "Principal", render: (row) => <span className="font-medium text-foreground">{textOf(row, "display_name")}</span> },
              { key: "requests", header: "Requests", render: (row) => compactNumber(numberOf(row, "requests")) },
              { key: "byte", header: "Byte cost", render: (row) => currency(numberOf(row, "byte_cost_usd"), 2) },
              { key: "external", header: "External cost", render: (row) => currency(numberOf(row, "external_cost_usd"), 2) },
              { key: "savings", header: "Savings", render: (row) => currency(numberOf(row, "savings_usd"), 2) },
            ]}
          />
        </Panel>
        <Panel className="xl:col-span-4" title="Add principal" eyebrow="key attribution">
          <form
            className="grid gap-3"
            onSubmit={(event: FormEvent) => {
              event.preventDefault();
              void submit("principal", async () => {
                await ByteAPI.enterprise.createPrincipal({ display_name: displayName, email, principal_type: principalType });
                setDisplayName("");
                setEmail("");
              });
            }}
          >
            <SelectField label="Type" value={principalType} onChange={(event) => setPrincipalType(event.target.value as "person" | "service")}>
              <option value="person">Person</option>
              <option value="service">Service principal</option>
            </SelectField>
            <Field label="Display name" value={displayName} onChange={(event) => setDisplayName(event.target.value)} required />
            <Field label="Email" type="email" value={email} onChange={(event) => setEmail(event.target.value)} required={principalType === "person"} />
            <Button type="submit" busy={busy === "principal"} disabled={!displayName.trim() || (principalType === "person" && !email.trim())}>Add principal</Button>
          </form>
        </Panel>
        <Panel className="xl:col-span-6" title="Teams" eyebrow="manager scope">
          <form className="mb-4 flex gap-2" onSubmit={(event) => { event.preventDefault(); void submit("team", async () => { await ByteAPI.enterprise.createTeam({ name: teamName }); setTeamName(""); }); }}>
            <Field className="min-w-0 flex-1" label="Team name" value={teamName} onChange={(event) => setTeamName(event.target.value)} required />
            <Button className="self-end" type="submit" busy={busy === "team"} disabled={!teamName.trim()}>Add</Button>
          </form>
          <DataTable rows={teams} empty="No teams." columns={[
            { key: "name", header: "Team", render: (row) => <span className="text-foreground">{row.name}</span> },
            { key: "manager", header: "Manager", render: (row) => row.manager_principal_id || "Unassigned" },
            { key: "status", header: "Status", render: (row) => <StatusPill status={row.active} /> },
          ]} />
        </Panel>
        <Panel className="xl:col-span-6" title="Cost centers" eyebrow="financial scope">
          <form className="mb-4 grid grid-cols-[minmax(0,0.45fr)_minmax(0,1fr)_auto] gap-2" onSubmit={(event) => { event.preventDefault(); void submit("center", async () => { await ByteAPI.enterprise.createCostCenter({ code: centerCode, name: centerName }); setCenterCode(""); setCenterName(""); }); }}>
            <Field label="Code" value={centerCode} onChange={(event) => setCenterCode(event.target.value)} required />
            <Field label="Name" value={centerName} onChange={(event) => setCenterName(event.target.value)} required />
            <Button className="self-end" type="submit" busy={busy === "center"} disabled={!centerCode.trim() || !centerName.trim()}>Add</Button>
          </form>
          <DataTable rows={centers} empty="No cost centers." columns={[
            { key: "code", header: "Code", render: (row) => <span className="font-mono text-xs text-foreground">{row.code}</span> },
            { key: "name", header: "Name", render: (row) => row.name },
            { key: "status", header: "Status", render: (row) => <StatusPill status={row.active} /> },
          ]} />
        </Panel>
      </SectionGrid>
    </div>
  );
}

export function ToolsView() {
  const [tools, setTools] = useState<JsonRecord[]>([]);
  const [subscriptions, setSubscriptions] = useState<JsonRecord[]>([]);
  const [duplicates, setDuplicates] = useState(0);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    void Promise.all([ByteAPI.analytics.tools(), ByteAPI.analytics.subscriptions()])
      .then(([toolResult, subscriptionResult]) => {
        setTools(toolResult.tools);
        setSubscriptions(subscriptionResult.subscriptions);
        setDuplicates(subscriptionResult.duplicate_assignees);
      })
      .catch((reason) => setError(asText(reason)));
  }, []);
  const unused = subscriptions.reduce((sum, row) => sum + numberOf(row, "unused_seats"), 0);
  return (
    <div>
      {pageTitle("Tools", "Harness usage, subscriptions, seats, and per-tool cost.")}
      <InlineError message={error} />
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatTile icon={Wrench} label="Active tools" value={compactNumber(tools.length)} sub="Observed harnesses" />
        <StatTile icon={Receipt} label="Subscriptions" value={compactNumber(subscriptions.length)} sub="Connected products" />
        <StatTile icon={WarningCircle} label="Unused seats" value={compactNumber(unused)} sub="No activity in 30 days" tone={unused ? "warn" : "neutral"} />
        <StatTile icon={Users} label="Duplicate assignees" value={compactNumber(duplicates)} sub="Across subscriptions" tone={duplicates ? "warn" : "neutral"} />
      </div>
      <SectionGrid className="mt-4">
        <Panel className="xl:col-span-7" title="Harness usage" eyebrow="30 days">
          <DataTable rows={tools} empty="No harness traffic." columns={[
            { key: "tool", header: "Tool", render: (row) => <span className="font-medium text-foreground">{textOf(row, "tool")}</span> },
            { key: "requests", header: "Requests", render: (row) => compactNumber(numberOf(row, "requests")) },
            { key: "cost", header: "Cost", render: (row) => currency(numberOf(row, "cost_usd"), 2) },
            { key: "savings", header: "Savings", render: (row) => currency(numberOf(row, "savings_usd"), 2) },
            { key: "errors", header: "Errors", render: (row) => <StatusPill status={numberOf(row, "errors") ? `${numberOf(row, "errors")} errors` : "clear"} /> },
          ]} />
        </Panel>
        <Panel className="xl:col-span-5" title="Subscriptions" eyebrow="seat utilization">
          <DataTable rows={subscriptions} empty="No subscription inventory." columns={[
            { key: "product", header: "Product", render: (row) => <div><div className="text-foreground">{textOf(row, "product")}</div><div className="text-xs">{textOf(row, "vendor")}</div></div> },
            { key: "seats", header: "Assigned / Purchased", render: (row) => `${compactNumber(numberOf(row, "assigned_seats"))} / ${compactNumber(numberOf(row, "purchased_seats"))}` },
            { key: "unused", header: "Unused", render: (row) => compactNumber(numberOf(row, "unused_seats")) },
            { key: "renewal", header: "Renews", render: (row) => dateTime(textOf(row, "renews_at")) },
          ]} />
        </Panel>
      </SectionGrid>
    </div>
  );
}

function connectorSecret(provider: string, primary: string, secondary: string): JsonRecord {
  if (provider === "github_copilot") return { token: primary };
  if (provider === "google_cloud" || provider === "azure") return { access_token: primary };
  if (provider === "aws") return { access_key_id: primary, secret_access_key: secondary };
  return { admin_key: primary };
}

function connectorConfig(provider: string, account: string, endpoint: string): JsonRecord {
  if (provider === "github_copilot") return { organization: account };
  if (provider === "aws") return { bucket: account, prefix: endpoint };
  if (provider === "google_cloud" || provider === "azure") return { query_url: endpoint };
  return {};
}

export function ConnectionsView() {
  const [connectors, setConnectors] = useState<ConnectorRecord[]>([]);
  const [providers, setProviders] = useState<string[]>([]);
  const [provider, setProvider] = useState("");
  const [name, setName] = useState("");
  const [primary, setPrimary] = useState("");
  const [secondary, setSecondary] = useState("");
  const [account, setAccount] = useState("");
  const [endpoint, setEndpoint] = useState("");
  const [importId, setImportId] = useState("");
  const [importVendor, setImportVendor] = useState("");
  const [importFile, setImportFile] = useState<File | null>(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    const result = await ByteAPI.enterprise.connectors();
    setConnectors(result.connectors);
    setProviders(result.supported_providers);
    setProvider((current) => result.supported_providers.includes(current) ? current : result.supported_providers[0] ?? "");
    setImportId((current) => result.connectors.some((row) => row.id === current) ? current : result.connectors.find((row) => ["csv", "focus", "invoice", "github_copilot"].includes(row.provider))?.id ?? "");
  };
  useEffect(() => { queueMicrotask(() => void load().catch((reason) => setError(asText(reason)))); }, []);

  const action = async (id: string, fn: () => Promise<unknown>) => {
    setBusy(id);
    setError(null);
    try { await fn(); await load(); } catch (reason) { setError(asText(reason)); } finally { setBusy(""); }
  };

  const create = async (event: FormEvent) => {
    event.preventDefault();
    await action("create", async () => {
      await ByteAPI.enterprise.createConnector({
        provider,
        name,
        secret: connectorSecret(provider, primary, secondary),
        config: connectorConfig(provider, account, endpoint),
      });
      setName(""); setPrimary(""); setSecondary(""); setAccount(""); setEndpoint("");
    });
  };
  const imports = connectors.filter((row) => ["csv", "focus", "invoice", "github_copilot"].includes(row.provider));
  return (
    <div>
      {pageTitle("Connections", "Read-only provider billing, usage, seat, and invoice sources.")}
      <InlineError message={error} />
      <SectionGrid>
        <Panel className="xl:col-span-4" title="Add connection" eyebrow="write-only credential">
          <form className="grid gap-3" onSubmit={(event) => void create(event)}>
            <SelectField label="Provider" value={provider} onChange={(event) => setProvider(event.target.value)}>
              {providers.map((item) => <option key={item} value={item}>{item.replaceAll("_", " ")}</option>)}
            </SelectField>
            <Field label="Connection name" value={name} onChange={(event) => setName(event.target.value)} required />
            {!['csv', 'focus', 'invoice'].includes(provider) ? <Field label={provider === "aws" ? "Access key ID" : "Credential"} type="password" autoComplete="new-password" value={primary} onChange={(event) => setPrimary(event.target.value)} required /> : null}
            {provider === "aws" ? <Field label="Secret access key" type="password" autoComplete="new-password" value={secondary} onChange={(event) => setSecondary(event.target.value)} required /> : null}
            {provider === "github_copilot" ? <Field label="Organization" value={account} onChange={(event) => setAccount(event.target.value)} required /> : null}
            {provider === "aws" ? <><Field label="CUR bucket" value={account} onChange={(event) => setAccount(event.target.value)} required /><Field label="CUR prefix" value={endpoint} onChange={(event) => setEndpoint(event.target.value)} /></> : null}
            {provider === "google_cloud" || provider === "azure" ? <Field label="Billing query URL" type="url" value={endpoint} onChange={(event) => setEndpoint(event.target.value)} required /> : null}
            <Button type="submit" busy={busy === "create"} disabled={!name.trim() || !provider}>Add connection</Button>
          </form>
        </Panel>
        <Panel className="xl:col-span-8" title="Connected sources" eyebrow="freshness and sync">
          <DataTable rows={connectors} empty="No external sources." columns={[
            { key: "name", header: "Source", render: (row) => <div><div className="font-medium text-foreground">{row.name}</div><div className="text-xs">{row.provider}</div></div> },
            { key: "state", header: "State", render: (row) => <StatusPill status={row.status} /> },
            { key: "secret", header: "Credential", render: (row) => <StatusPill status={row.has_secret ? "configured" : "missing"} /> },
            { key: "sync", header: "Last sync", render: (row) => dateTime(row.last_sync_at) },
            { key: "actions", header: "", render: (row) => <div className="flex justify-end gap-2"><Button size="minor" variant="quiet" busy={busy === `test-${row.id}`} onClick={() => void action(`test-${row.id}`, () => ByteAPI.enterprise.testConnector(row.id))}>Test</Button><Button size="minor" variant="outline" busy={busy === `sync-${row.id}`} onClick={() => void action(`sync-${row.id}`, () => ByteAPI.enterprise.syncConnector(row.id))}>Sync</Button></div> },
          ]} />
        </Panel>
        <Panel className="xl:col-span-12" title="Import billing data" eyebrow="FOCUS, CSV, invoice, or seat report">
          <form className="grid gap-3 md:grid-cols-[minmax(0,0.7fr)_minmax(0,0.7fr)_minmax(0,1fr)_auto] md:items-end" onSubmit={(event) => { event.preventDefault(); if (importFile && importId) void action("import", () => ByteAPI.enterprise.importConnector(importId, importFile, importVendor || "Imported")); }}>
            <SelectField label="Connection" value={importId} onChange={(event) => setImportId(event.target.value)}>
              <option value="">Select</option>{imports.map((row) => <option key={row.id} value={row.id}>{row.name}</option>)}
            </SelectField>
            <Field label="Vendor" value={importVendor} onChange={(event) => setImportVendor(event.target.value)} />
            <Field label="File" type="file" accept=".csv,.tsv" onChange={(event) => setImportFile(event.target.files?.[0] ?? null)} />
            <Button type="submit" busy={busy === "import"} disabled={!importId || !importFile}>Import</Button>
          </form>
        </Panel>
      </SectionGrid>
    </div>
  );
}

export function BudgetsView() {
  const [budgets, setBudgets] = useState<BudgetRecord[]>([]);
  const [alerts, setAlerts] = useState<JsonRecord[]>([]);
  const [name, setName] = useState("");
  const [amount, setAmount] = useState("1000");
  const [scopeType, setScopeType] = useState("organization");
  const [scopeId, setScopeId] = useState("");
  const [period, setPeriod] = useState("monthly");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const load = async () => { const result = await ByteAPI.enterprise.budgets(); setBudgets(result.budgets); setAlerts(result.open_alerts); };
  useEffect(() => { queueMicrotask(() => void load().catch((reason) => setError(asText(reason)))); }, []);
  const total = budgets.reduce((sum, row) => sum + row.amount, 0);
  const spent = budgets.reduce((sum, row) => sum + row.spent, 0);
  return (
    <div>
      {pageTitle("Budgets", "Organization, team, principal, cost-center, and tool controls.")}
      <InlineError message={error} />
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatTile icon={WalletCards} label="Budgeted" value={currency(total, 2)} sub="Active limits" />
        <StatTile icon={Coins} label="Spent" value={currency(spent, 2)} sub="Current periods" />
        <StatTile icon={WarningCircle} label="Open alerts" value={compactNumber(alerts.length)} sub="Threshold breaches" tone={alerts.length ? "warn" : "neutral"} />
        <StatTile icon={Chart} label="Utilization" value={percent(total ? spent / total : 0)} sub="Across visible budgets" />
      </div>
      <SectionGrid className="mt-4">
        <Panel className="xl:col-span-4" title="Create budget" eyebrow="threshold policy">
          <form className="grid gap-3" onSubmit={(event) => { event.preventDefault(); setBusy(true); setError(null); void ByteAPI.enterprise.createBudget({ name, amount: Number(amount), scope_type: scopeType, scope_id: scopeId, period, currency: "USD", warning_threshold_pct: 80, critical_threshold_pct: 100 }).then(async () => { setName(""); await load(); }).catch((reason) => setError(asText(reason))).finally(() => setBusy(false)); }}>
            <Field label="Name" value={name} onChange={(event) => setName(event.target.value)} required />
            <Field label="Amount (USD)" type="number" min="0" step="0.01" value={amount} onChange={(event) => setAmount(event.target.value)} required />
            <SelectField label="Scope" value={scopeType} onChange={(event) => setScopeType(event.target.value)}>
              <option value="organization">Organization</option><option value="team">Team</option><option value="principal">Principal</option><option value="cost_center">Cost center</option><option value="tool">Tool</option>
            </SelectField>
            {scopeType !== "organization" ? <Field label="Scope ID" value={scopeId} onChange={(event) => setScopeId(event.target.value)} required /> : null}
            <SelectField label="Period" value={period} onChange={(event) => setPeriod(event.target.value)}>
              <option value="weekly">Weekly</option><option value="monthly">Monthly</option><option value="quarterly">Quarterly</option><option value="annual">Annual</option>
            </SelectField>
            <Button type="submit" busy={busy} disabled={!name.trim() || Number(amount) < 0 || (scopeType !== "organization" && !scopeId.trim())}>Create budget</Button>
          </form>
        </Panel>
        <Panel className="xl:col-span-8" title="Budget utilization" eyebrow="current period">
          <DataTable rows={budgets} empty="No budgets." columns={[
            { key: "name", header: "Budget", render: (row) => <div><div className="font-medium text-foreground">{row.name}</div><div className="text-xs">{row.scope_type}{row.scope_id ? ` / ${row.scope_id}` : ""}</div></div> },
            { key: "spent", header: "Spent / Limit", render: (row) => `${currency(row.spent, 2)} / ${currency(row.amount, 2)}` },
            { key: "used", header: "Used", render: (row) => percent(row.percent_used) },
            { key: "remaining", header: "Remaining", render: (row) => currency(row.remaining, 2) },
            { key: "state", header: "State", render: (row) => <StatusPill status={row.state} /> },
          ]} />
        </Panel>
        <Panel className="xl:col-span-12" title="Alerts" eyebrow="open">
          <DataTable rows={alerts} empty="No open budget alerts." columns={[
            { key: "title", header: "Alert", render: (row) => <span className="text-foreground">{textOf(row, "title")}</span> },
            { key: "severity", header: "Severity", render: (row) => <StatusPill status={textOf(row, "severity")} /> },
            { key: "opened", header: "Opened", render: (row) => dateTime(textOf(row, "opened_at")) },
          ]} />
        </Panel>
      </SectionGrid>
    </div>
  );
}

export function ReconciliationView() {
  const [data, setData] = useState<JsonRecord | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { void ByteAPI.analytics.reconciliation().then(setData).catch((reason) => setError(asText(reason))); }, []);
  const currencies = useMemo(() => Array.isArray(data?.unconverted_currencies) ? data.unconverted_currencies.map(String) : [], [data]);
  return (
    <div>
      {pageTitle("Reconciliation", "Invoice, provider-cost, and verified-pricing evidence priority.")}
      <InlineError message={error} />
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
        <StatTile icon={Receipt} label="Reconciled" value={currency(numberOf(data ?? {}, "reconciled_cost_usd"), 2)} sub="Selected evidence" />
        <StatTile icon={Database} label="Raw sources" value={currency(numberOf(data ?? {}, "raw_cost_usd"), 2)} sub="Before deduplication" />
        <StatTile icon={Landmark} label="Invoice total" value={currency(numberOf(data ?? {}, "invoice_cost_usd"), 2)} sub="Highest priority" />
        <StatTile icon={Users} label="Shared unallocated" value={currency(numberOf(data ?? {}, "shared_unallocated_usd"), 2)} sub="Not invented per user" />
        <StatTile icon={Database} label="Rows removed" value={compactNumber(numberOf(data ?? {}, "deduplicated_rows"))} sub="Duplicate evidence" />
      </div>
      <SectionGrid className="mt-4">
        <Panel className="xl:col-span-7" title="Evidence order" eyebrow="deterministic precedence">
          {(Array.isArray(data?.priority) ? data.priority : []).map((item, index) => <SignalRow key={String(item)} label={`${index + 1}. ${String(item).replaceAll("_", " ")}`} status={index === 0 ? "highest" : "fallback"} />)}
        </Panel>
        <Panel className="xl:col-span-5" title="Currency state" eyebrow="unconverted">
          {currencies.length ? currencies.map((item) => <SignalRow key={item} label={item} status="requires rate" />) : <SignalRow label="All imported rows" status="converted" />}
        </Panel>
      </SectionGrid>
    </div>
  );
}
