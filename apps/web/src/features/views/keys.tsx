"use client";

import { FormEvent, useEffect, useMemo, useState } from "react";

import { ArrowsClockwise, Copy, Key, ShieldCheck, Trash, WarningCircle } from "@/components/ui/icon";
import { BUTTON_ICON, Button, CopyButton, DataTable, Field, InlineError, Panel, SelectField, StatusPill, SuccessNote } from "@/components/ui/primitives";
import { useConfirm } from "@/components/ui/confirm";
import { ByteAPI, GATEWAY_BASE } from "@/lib/api";
import { EMPTY, asText, compactNumber, dateTime } from "@/lib/format";
import type { ApiKeyRecord, CostCenterRecord, IntegrationDefinition, PrincipalRecord, ProviderModel, TeamRecord } from "@/lib/types";

import { StatTile } from "./dashboard-parts";
import { SectionGrid, pageTitle } from "./shared";

type RevealedKey = {
  id: string;
  key: string;
  harness: string;
  model: string;
};

export function KeysView() {
  const [keys, setKeys] = useState<ApiKeyRecord[]>([]);
  const [models, setModels] = useState<ProviderModel[]>([]);
  const [integrations, setIntegrations] = useState<IntegrationDefinition[]>([]);
  const [principals, setPrincipals] = useState<PrincipalRecord[]>([]);
  const [teams, setTeams] = useState<TeamRecord[]>([]);
  const [costCenters, setCostCenters] = useState<CostCenterRecord[]>([]);
  const [name, setName] = useState("coding harness");
  const [harness, setHarness] = useState("");
  const [selectedModel, setSelectedModel] = useState("");
  const [principalId, setPrincipalId] = useState("");
  const [teamId, setTeamId] = useState("");
  const [costCenterId, setCostCenterId] = useState("");
  const [revealed, setRevealed] = useState<RevealedKey | null>(null);
  const [configuration, setConfiguration] = useState("");
  const [probeStatus, setProbeStatus] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [confirmDialog, confirm] = useConfirm();

  const load = async () => {
    const [keyItems, modelItems, harnessItems, principalItems, teamItems, centerItems] = await Promise.all([
      ByteAPI.keys.list(),
      ByteAPI.models.list(true),
      ByteAPI.integrations.list(),
      ByteAPI.enterprise.principals(),
      ByteAPI.enterprise.teams(),
      ByteAPI.enterprise.costCenters(),
    ]);
    const enabled = modelItems.filter((model) => model.enabled && model.byte_alias);
    setKeys(keyItems);
    setModels(enabled);
    setIntegrations(harnessItems);
    setPrincipals(principalItems);
    setTeams(teamItems);
    setCostCenters(centerItems);
    setHarness((current) => harnessItems.some((item) => item.key === current) ? current : harnessItems[0]?.key ?? "");
    setSelectedModel((current) => enabled.some((model) => model.byte_alias === current) ? current : enabled[0]?.byte_alias ?? "");
    setPrincipalId((current) => principalItems.some((item) => item.id === current) ? current : principalItems[0]?.id ?? "");
  };

  useEffect(() => {
    let cancelled = false;
    const run = async () => {
      try {
        const [keyItems, modelItems, harnessItems, principalItems, teamItems, centerItems] = await Promise.all([
          ByteAPI.keys.list(),
          ByteAPI.models.list(true),
          ByteAPI.integrations.list(),
          ByteAPI.enterprise.principals(),
          ByteAPI.enterprise.teams(),
          ByteAPI.enterprise.costCenters(),
        ]);
        if (cancelled) return;
        const enabled = modelItems.filter((model) => model.enabled && model.byte_alias);
        setKeys(keyItems);
        setModels(enabled);
        setIntegrations(harnessItems);
        setPrincipals(principalItems);
        setTeams(teamItems);
        setCostCenters(centerItems);
        setHarness(harnessItems[0]?.key ?? "");
        setSelectedModel(enabled[0]?.byte_alias ?? "");
        setPrincipalId(principalItems[0]?.id ?? "");
      } catch (reason) {
        if (!cancelled) setError(asText(reason));
      } finally {
        if (!cancelled) setLoading(false);
      }
    };
    void run();
    return () => {
      cancelled = true;
    };
  }, []);

  const revealConfiguration = async (record: RevealedKey) => {
    const result = await ByteAPI.integrations.configuration(record.harness, record.model);
    setConfiguration(result.content.replaceAll("BYTE_API_KEY", record.key));
  };

  const create = async (event: FormEvent) => {
    event.preventDefault();
    setBusy(true);
    setError(null);
    setProbeStatus(null);
    try {
      const selectedPrincipal = principals.find((item) => item.id === principalId);
      const response = await ByteAPI.keys.create({
        name,
        harness,
        model_alias: selectedModel,
        principal_id: principalId,
        team_id: teamId,
        cost_center_id: costCenterId,
        key_type: selectedPrincipal?.principal_type ?? "person",
      });
      const next = { id: response.record.id, key: response.key, harness, model: selectedModel };
      setRevealed(next);
      await revealConfiguration(next);
      await load();
      const discovered = await ByteAPI.gateway.models(response.key);
      const ready = discovered.length === 1 && String(discovered[0]?.id ?? "") === selectedModel;
      setProbeStatus(ready ? "ready" : "model scope error");
      if (!ready) setError("The key was created, but its model discovery scope did not match the selected model.");
    } catch (reason) {
      setError(asText(reason));
    } finally {
      setBusy(false);
    }
  };

  const rotate = async (row: ApiKeyRecord) => {
    if (!(await confirm({ title: "Rotate this key?", body: "The current secret stops working immediately.", confirmLabel: "Rotate key" }))) return;
    setError(null);
    try {
      const response = await ByteAPI.keys.rotate(row.id);
      const next = { id: response.record.id, key: response.key, harness: response.record.harness, model: response.record.model_alias };
      setRevealed(next);
      await revealConfiguration(next);
      await load();
      setProbeStatus("rotated");
    } catch (reason) {
      setError(asText(reason));
    }
  };

  const remove = async (row: ApiKeyRecord) => {
    if (!(await confirm({ title: "Revoke this key?", body: "The bound harness stops working immediately.", danger: true, confirmLabel: "Revoke key" }))) return;
    setError(null);
    try {
      await ByteAPI.keys.remove(row.id);
      setKeys((items) => items.filter((item) => item.id !== row.id));
      if (revealed?.id === row.id) {
        setRevealed(null);
        setConfiguration("");
        setProbeStatus(null);
      }
    } catch (reason) {
      setError(asText(reason));
    }
  };

  const activeKeys = keys.filter((item) => item.active).length;
  const lastUsed = useMemo(() => {
    const stamps = keys.map((item) => item.last_used_at).filter((value): value is string => Boolean(value));
    return stamps.length ? stamps.reduce((latest, value) => (value > latest ? value : latest)) : null;
  }, [keys]);

  return (
    <div>
      {confirmDialog}
      {pageTitle("Byte keys", "One harness and one exact model per key.")}

      <div className="grid grid-cols-3 gap-3">
        <StatTile icon={Key} label="Issued keys" value={compactNumber(keys.length)} sub="Total client keys" loading={loading} />
        <StatTile icon={ShieldCheck} label="Active" value={compactNumber(activeKeys)} sub="Accepting traffic" loading={loading} />
        <StatTile icon={Copy} label="Last used" value={lastUsed ? dateTime(lastUsed) : EMPTY} sub="Most recent call" loading={loading} />
      </div>

      <SectionGrid className="mt-4">
        <Panel className="xl:col-span-5" title="Create key" eyebrow="one-time reveal">
          <form onSubmit={create} className="grid gap-4">
            <Field label="Key name" value={name} onChange={(event) => setName(event.target.value)} />
            <SelectField label="Harness" value={harness} onChange={(event) => setHarness(event.target.value)}>
              {integrations.map((item) => <option key={item.key} value={item.key}>{item.title}</option>)}
            </SelectField>
            <SelectField label="Model" value={selectedModel} onChange={(event) => setSelectedModel(event.target.value)}>
              {models.length ? models.map((model) => (
                <option key={model.id} value={model.byte_alias ?? ""}>{model.display_label} ({model.byte_alias})</option>
              )) : <option value="">No enabled model</option>}
            </SelectField>
            <SelectField label="Principal" value={principalId} onChange={(event) => setPrincipalId(event.target.value)}>
              {principals.map((item) => <option key={item.id} value={item.id}>{item.display_name} ({item.principal_type})</option>)}
            </SelectField>
            <SelectField label="Team" value={teamId} onChange={(event) => setTeamId(event.target.value)}>
              <option value="">Unassigned</option>
              {teams.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
            </SelectField>
            <SelectField label="Cost center" value={costCenterId} onChange={(event) => setCostCenterId(event.target.value)}>
              <option value="">Unassigned</option>
              {costCenters.map((item) => <option key={item.id} value={item.id}>{item.code} / {item.name}</option>)}
            </SelectField>
            <Button type="submit" className="justify-self-start" busy={busy} disabled={!name.trim() || !harness || !selectedModel || !principalId}>
              <Key size={BUTTON_ICON} />
              Create key
            </Button>
          </form>
          {!loading && !models.length ? <InlineError message="Enable a model before creating a key." /> : null}
          {revealed ? (
            <div className="mt-5 border-t border-line pt-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="text-sm font-semibold text-foreground">Copy this key now</p>
                <span className="inline-flex items-center gap-1.5 text-[0.65rem] font-semibold uppercase text-caution">
                  <WarningCircle size={12} /> Shown once
                </span>
              </div>
              <code className="mt-3 block break-all rounded-md border border-line bg-background p-3 font-mono text-sm text-foreground">{revealed.key}</code>
              <div className="mt-3 flex flex-wrap items-center gap-2">
                <CopyButton text={revealed.key} label="Copy key" />
                {probeStatus ? <StatusPill status={probeStatus} /> : null}
              </div>
            </div>
          ) : null}
          <InlineError message={error} />
        </Panel>

        <Panel className="xl:col-span-7" title="Issued keys" eyebrow="exact model scope">
          <DataTable
            rows={keys}
            empty="Create a key before wiring a harness."
            columns={[
              { key: "name", header: "Name", render: (row) => <span className="text-foreground">{row.name}</span> },
              { key: "harness", header: "Harness", render: (row) => <span className="text-xs text-foreground">{row.harness}</span> },
              { key: "model", header: "Model", render: (row) => <span className="font-mono text-xs">{row.model_alias}</span> },
              { key: "principal", header: "Principal / scope", render: (row) => <div><div className="font-mono text-xs">{row.principal_id.slice(0, 12)}</div><div className="text-xs">{row.team_id || "No team"} / {row.cost_center_id || "No cost center"}</div></div> },
              { key: "status", header: "Status", render: (row) => <StatusPill status={row.active} /> },
              {
                key: "actions",
                header: "",
                render: (row) => (
                  <div className="flex justify-end gap-2">
                    <Button size="minor" variant="quiet" onClick={() => void rotate(row)} aria-label={`Rotate ${row.name}`}>
                      <ArrowsClockwise size={BUTTON_ICON} />
                    </Button>
                    <Button size="minor" variant="danger" onClick={() => void remove(row)} aria-label={`Revoke ${row.name}`}>
                      <Trash size={BUTTON_ICON} />
                    </Button>
                  </div>
                ),
              },
            ]}
          />
        </Panel>

        <Panel className="xl:col-span-12" title="Harness configuration" eyebrow={revealed ? `${revealed.harness} / ${revealed.model}` : "create or rotate a key"}>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <code className="font-mono text-xs text-muted">{GATEWAY_BASE}</code>
            <CopyButton text={configuration} label="Copy configuration" />
          </div>
          <pre className="mt-3 max-h-[28rem] overflow-auto rounded-md border border-line bg-background p-4 font-mono text-xs leading-6 text-foreground scrollbar-thin">
            {configuration || "A scoped configuration appears here after key creation or rotation."}
          </pre>
          <SuccessNote message={probeStatus === "ready" ? "Key authentication and one-model discovery verified." : null} />
        </Panel>
      </SectionGrid>
    </div>
  );
}
