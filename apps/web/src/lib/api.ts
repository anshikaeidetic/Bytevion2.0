import type {
  ApiKeyCreateResponse,
  ApiKeyRecord,
  AnalyticsOverview,
  AttachmentRecord,
  AuthResponse,
  BatchJob,
  ChatMessage,
  ChatSession,
  DashboardSummary,
  HealthResponse,
  IntegrationDefinition,
  JsonRecord,
  BudgetRecord,
  ConnectorRecord,
  CostCenterRecord,
  MetricsSummary,
  ModelConnection,
  OptimizationsResponse,
  Organization,
  ProviderModel,
  PrincipalRecord,
  RequestListResponse,
  RequestSummary,
  RuntimeResponse,
  SpendAnalytics,
  TeamRecord,
  UsageTimeseries,
  User,
} from "./types";

declare global {
  interface Window {
    __BYTE_RUNTIME_CONFIG__?: {
      apiBase?: string;
      publicOrigin?: string;
    };
  }
}

const CLIENT_BASE =
  typeof window !== "undefined"
    ? window.__BYTE_RUNTIME_CONFIG__?.apiBase || process.env.NEXT_PUBLIC_BYTE_API_URL || window.location.origin
    : process.env.BYTE_INTERNAL_API_URL || process.env.BYTE_PUBLIC_API_URL || process.env.NEXT_PUBLIC_BYTE_API_URL || "http://127.0.0.1:8010";

export const API_BASE = CLIENT_BASE;
export const API_PREFIX = `${API_BASE}/api/v1`;
export const GATEWAY_BASE = `${API_BASE}/v1`;

// Encode any id before it lands in a URL path so a hostile value can't reshape the route (BYTE-041).
const seg = (id: string | number): string => encodeURIComponent(String(id));

type Method = "GET" | "POST" | "PATCH" | "DELETE";

export class ByteAPIError extends Error {
  status: number;
  code: string;
  detail: string;

  constructor({ status, code, detail }: { status: number; code: string; detail: string }) {
    super(detail || code);
    this.name = "ByteAPIError";
    this.status = status;
    this.code = code;
    this.detail = detail || code;
  }
}

function parseErrorDetail(raw: string, fallback: string): { code: string; detail: string } {
  if (!raw) return { code: fallback, detail: fallback };
  try {
    const parsed = JSON.parse(raw) as unknown;
    if (parsed && typeof parsed === "object" && "detail" in parsed) {
      const detail = (parsed as { detail?: unknown }).detail;
      if (typeof detail === "string") return { code: detail, detail };
      return { code: fallback, detail: JSON.stringify(detail) };
    }
  } catch {
    return { code: raw, detail: raw };
  }
  return { code: raw, detail: raw };
}

function normalizeFetchError(error: unknown): never {
  if (error instanceof ByteAPIError) throw error;
  throw new ByteAPIError({
    status: 0,
    code: "BYTE_API_OFFLINE",
    detail: `Byte API is not reachable at ${API_BASE}. Start the backend or update NEXT_PUBLIC_BYTE_API_URL.`,
  });
}

function unwrapArray<T>(payload: unknown, key: string): T[] {
  if (Array.isArray(payload)) return payload as T[];
  if (payload && typeof payload === "object") {
    const value = (payload as Record<string, unknown>)[key];
    if (Array.isArray(value)) return value as T[];
  }
  return [];
}

function unwrapRecord<T>(payload: unknown, key: string): T {
  if (payload && typeof payload === "object" && key in payload) {
    return (payload as Record<string, unknown>)[key] as T;
  }
  return payload as T;
}

function normalizeRequestList(payload: unknown): RequestListResponse {
  if (!payload || typeof payload !== "object") {
    return { total: 0, page: 1, limit: 20, requests: [] };
  }
  const record = payload as Record<string, unknown>;
  const rawRequests = Array.isArray(record.requests) ? record.requests : [];
  const requests = rawRequests.map((item) => {
    const row = item && typeof item === "object" ? (item as Record<string, unknown>) : {};
    return {
      id: String(row.id ?? ""),
      status: String(row.status ?? "unknown"),
      model: typeof row.model === "string" ? row.model : undefined,
      surface: typeof row.surface === "string" ? row.surface : undefined,
      client_integration: typeof row.client_integration === "string" ? row.client_integration : undefined,
      client_key_name: typeof row.client_key_name === "string" ? row.client_key_name : undefined,
      client_key_prefix: typeof row.client_key_prefix === "string" ? row.client_key_prefix : undefined,
      client_harness: typeof row.client_harness === "string" ? row.client_harness : undefined,
      client_model_alias: typeof row.client_model_alias === "string" ? row.client_model_alias : undefined,
      client_scope: row.client_scope && typeof row.client_scope === "object" && !Array.isArray(row.client_scope) ? row.client_scope as JsonRecord : undefined,
      latency_ms: Number(row.latency_ms ?? 0),
      ttft_ms: Number(row.ttft_ms ?? 0),
      provider_latency_ms: Number(row.provider_latency_ms ?? 0),
      byte_overhead_ms: Number(row.byte_overhead_ms ?? 0),
      tokens_in: Number(row.tokens_in ?? 0),
      tokens_out: Number(row.tokens_out ?? 0),
      cost_usd: Number(row.cost_usd ?? 0),
      raw_cost_usd: Number(row.raw_cost_usd ?? 0),
      byte_cost_usd: Number(row.byte_cost_usd ?? 0),
      savings_usd: Number(row.savings_usd ?? 0),
      savings_pct: Number(row.savings_pct ?? 0),
      cost_reduction_pct: Number(row.cost_reduction_pct ?? 0),
      measurement_basis: typeof row.measurement_basis === "string" ? row.measurement_basis : undefined,
      usage_source: typeof row.usage_source === "string" ? row.usage_source : undefined,
      pricing_status: typeof row.pricing_status === "string" ? row.pricing_status : undefined,
      quality_gate_state: typeof row.quality_gate_state === "string" ? row.quality_gate_state : undefined,
      quality_result: typeof row.quality_result === "string" ? row.quality_result : undefined,
      method_ids: Array.isArray(row.method_ids) ? row.method_ids.filter((value): value is string => typeof value === "string") : [],
      method_family: typeof row.method_family === "string" ? row.method_family : undefined,
      opportunity_state: typeof row.opportunity_state === "string" ? row.opportunity_state : undefined,
      no_opportunity_reason: typeof row.no_opportunity_reason === "string" ? row.no_opportunity_reason : undefined,
      attribution: row.attribution && typeof row.attribution === "object" && !Array.isArray(row.attribution) ? row.attribution as JsonRecord : undefined,
      endpoint_identity: typeof row.endpoint_identity === "string" ? row.endpoint_identity : undefined,
      endpoint_identity_match: typeof row.endpoint_identity_match === "boolean" ? row.endpoint_identity_match : undefined,
      provider_call_skipped: Boolean(row.provider_call_skipped),
      cache_layer: typeof row.cache_layer === "string" ? row.cache_layer : undefined,
      physical_input_tokens_removed: Number(row.physical_input_tokens_removed ?? 0),
      cache_skipped_input_tokens: Number(row.cache_skipped_input_tokens ?? 0),
      cache_skipped_output_tokens: Number(row.cache_skipped_output_tokens ?? 0),
      provider_cached_input_tokens: Number(row.provider_cached_input_tokens ?? 0),
      provider_cache_write_input_tokens: Number(row.provider_cache_write_input_tokens ?? 0),
      provider_cached_discount_usd: Number(row.provider_cached_discount_usd ?? 0),
      coalesced_requests: Number(row.coalesced_requests ?? 0),
      batch_job_id: typeof row.batch_job_id === "string" ? row.batch_job_id : undefined,
      created_at: typeof row.received_at === "string" ? row.received_at : undefined,
    } satisfies RequestSummary;
  });
  return {
    total: Number(record.total ?? requests.length),
    page: Number(record.page ?? 1),
    limit: Number(record.limit ?? (requests.length || 20)),
    requests,
  };
}
let _accessToken: string | null = null;

export function getToken(): string | null {
  return _accessToken;
}

export function setToken(token: string): void {
  _accessToken = token;
}

export function clearToken(): void {
  _accessToken = null;
}

async function request<T>(path: string, init: { method?: Method; body?: unknown; token?: string | null } = {}): Promise<T> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
  };
  const token = init.token === undefined ? getToken() : init.token;
  if (token) headers.Authorization = `Bearer ${token}`;

  let response: Response;
  try {
    response = await fetch(`${API_PREFIX}${path}`, {
      method: init.method ?? "GET",
      headers,
      credentials: "include",
      body: init.body === undefined ? undefined : JSON.stringify(init.body),
    });
  } catch (error) {
    normalizeFetchError(error);
  }

  if (!response.ok) {
    const detail = await response.text().catch(() => "");
    const parsed = parseErrorDetail(detail, `BYTE_API_${response.status}`);
    throw new ByteAPIError({ status: response.status, code: parsed.code, detail: parsed.detail });
  }

  const text = await response.text();
  if (!text) return undefined as T;
  return JSON.parse(text) as T;
}

async function uploadFile<T>(path: string, file: File): Promise<T> {
  const headers: Record<string, string> = {};
  const token = getToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  const form = new FormData();
  form.append("file", file);

  let response: Response;
  try {
    response = await fetch(`${API_PREFIX}${path}`, { method: "POST", headers, credentials: "include", body: form });
  } catch (error) {
    normalizeFetchError(error);
  }

  if (!response.ok) {
    const detail = await response.text().catch(() => "");
    const parsed = parseErrorDetail(detail, `BYTE_API_${response.status}`);
    throw new ByteAPIError({ status: response.status, code: parsed.code, detail: parsed.detail });
  }

  const text = await response.text();
  if (!text) return undefined as T;
  return JSON.parse(text) as T;
}

async function uploadForm<T>(path: string, values: Record<string, string>, file: File): Promise<T> {
  const headers: Record<string, string> = {};
  const token = getToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  const form = new FormData();
  for (const [key, value] of Object.entries(values)) form.append(key, value);
  form.append("file", file);
  let response: Response;
  try {
    response = await fetch(`${API_PREFIX}${path}`, {
      method: "POST",
      headers,
      credentials: "include",
      body: form,
    });
  } catch (error) {
    normalizeFetchError(error);
  }
  if (!response.ok) {
    const detail = await response.text().catch(() => "");
    const parsed = parseErrorDetail(detail, `BYTE_API_${response.status}`);
    throw new ByteAPIError({ status: response.status, code: parsed.code, detail: parsed.detail });
  }
  const text = await response.text();
  return (text ? JSON.parse(text) : undefined) as T;
}

export async function* streamSSE(
  url: string,
  body: unknown,
  token?: string | null,
): AsyncGenerator<{ type: string; data: unknown }> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  const resolvedToken = token === undefined ? getToken() : token;
  if (resolvedToken) headers.Authorization = `Bearer ${resolvedToken}`;

  const absoluteUrl = url.startsWith("http") ? url : `${API_BASE}${url}`;
  let response: Response;
  try {
    response = await fetch(absoluteUrl, {
      method: "POST",
      headers,
      credentials: "include",
      body: JSON.stringify(body),
    });
  } catch (error) {
    normalizeFetchError(error);
  }

  if (!response.ok) {
    const detail = await response.text().catch(() => "");
    const parsed = parseErrorDetail(detail, `BYTE_STREAM_${response.status}`);
    throw new ByteAPIError({ status: response.status, code: parsed.code, detail: parsed.detail });
  }

  const reader = response.body?.getReader();
  if (!reader) return;

  const decoder = new TextDecoder();
  let buffer = "";
  let eventType = "message";

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() ?? "";

      for (const rawLine of lines) {
        const line = rawLine.trimEnd();
        if (line.startsWith("event:")) {
          eventType = line.slice(6).trim() || "message";
          continue;
        }
        if (!line.startsWith("data:")) continue;
        const raw = line.slice(5).trim();
        if (!raw || raw === "[DONE]") {
          eventType = "message";
          continue;
        }
        try {
          yield { type: eventType, data: JSON.parse(raw) as unknown };
        } catch {
          yield { type: eventType, data: raw };
        }
        eventType = "message";
      }
    }
    const tail = buffer.trimEnd();
    if (tail.startsWith("data:")) {
      const raw = tail.slice(5).trim();
      if (raw && raw !== "[DONE]") {
        try {
          yield { type: eventType, data: JSON.parse(raw) as unknown };
        } catch {
          yield { type: eventType, data: raw };
        }
      }
    }
  } finally {
    reader.releaseLock();
  }
}

export const ByteAPI = {
  auth: {
    signup: (body: { email: string; password: string; org_name: string }) =>
      request<AuthResponse>("/auth/signup", { method: "POST", body, token: null }),
    login: (body: { email: string; password: string }) =>
      request<AuthResponse>("/auth/login", { method: "POST", body, token: null }),
    refresh: () => request<{ access_token: string }>("/auth/refresh", { method: "POST", token: null }),
    logout: () => request<void>("/auth/logout", { method: "POST" }),
    me: () => request<{ user: User; org: Organization }>("/auth/me"),
    googleAuthorize: (redirect_to?: string) =>
      request<{ authorize_url: string; state: string }>(
        `/auth/google/authorize${redirect_to ? `?redirect_to=${encodeURIComponent(redirect_to)}` : ""}`,
        { token: null },
      ),
  },
  users: {
    list: async () => unwrapArray<User & { mfa_enabled: boolean; google_linked: boolean }>(await request<unknown>("/users"), "users"),
    setRole: (id: string, role: string) => request<{ id: string; email: string; role: string }>(`/users/${seg(id)}/role`, { method: "POST", body: { role } }),
  },
  security: {
    sessions: async () => unwrapArray<JsonRecord>(await request<unknown>("/account/sessions"), "sessions"),
    revokeSession: (id: string) => request<{ status: string }>(`/account/sessions/${seg(id)}`, { method: "DELETE" }),
    mfaEnroll: () => request<{ secret: string; otpauth_uri: string }>("/account/mfa/enroll", { method: "POST" }),
    mfaVerify: (code: string) => request<{ mfa_enabled: boolean }>("/account/mfa/verify", { method: "POST", body: { code } }),
    mfaDisable: (code: string) => request<{ mfa_enabled: boolean }>("/account/mfa/disable", { method: "POST", body: { code } }),
    exportData: () => request<JsonRecord>("/account/export"),
    deleteAccount: () => request<{ status: string }>("/account", { method: "DELETE" }),
    setRetention: (retention_days: number) => request<{ retention_days: number }>("/org/retention", { method: "PATCH", body: { retention_days } }),
    setContentRetention: (enabled: boolean) =>
      request<{ raw_content_retention: boolean; recording_available: boolean; purged_bundles: number; purged_context_nodes: number }>(
        "/org/content-retention",
        { method: "PATCH", body: { enabled } },
      ),
  },
  account: {
    reset: () => request<JsonRecord>("/account/reset", { method: "POST" }),
  },
  health: {
    check: () => request<HealthResponse>("/health"),
    runtime: () => request<RuntimeResponse>("/runtime"),
    metrics: () => request<MetricsSummary>("/metrics/summary"),
  },
  dashboard: {
    summary: () => request<DashboardSummary>("/dashboard/summary"),
    costs: () => request<JsonRecord>("/costs/breakdown"),
  },
  usage: {
    timeseries: (options?: { granularity?: "day" | "hour"; limit?: number }) => {
      const params = new URLSearchParams({ granularity: options?.granularity ?? "day" });
      if (options?.limit) params.set("limit", String(options.limit));
      return request<UsageTimeseries>(`/usage/timeseries?${params}`);
    },
  },
  modelConnections: {
    list: async () => unwrapArray<ModelConnection>(await request<JsonRecord>("/model-connections"), "connections"),
    create: (body: JsonRecord) => request<ModelConnection>("/model-connections", { method: "POST", body }),
    fetchModels: (id: string) => request<{ fetched: number }>(`/model-connections/${seg(id)}/fetch-models`, { method: "POST" }),
    remove: (id: string) => request<JsonRecord>(`/model-connections/${seg(id)}`, { method: "DELETE" }),
  },
  models: {
    list: async (enabled?: boolean) => unwrapArray<ProviderModel>(await request<JsonRecord>(`/models${enabled === undefined ? "" : `?enabled=${enabled}`}`), "models"),
    patch: (id: string, body: Partial<ProviderModel>) => request<ProviderModel>(`/models/${seg(id)}`, { method: "PATCH", body }),
    refreshPricing: () => request<JsonRecord>("/pricing/refresh", { method: "POST" }),
    capabilities: () => request<JsonRecord>("/model-capabilities"),
  },
  endpoints: {
    list: async () => unwrapArray<JsonRecord>(await request<unknown>("/endpoints"), "endpoints"),
    create: (body: JsonRecord) => request<JsonRecord>("/endpoints", { method: "POST", body }),
  },
  aliases: {
    list: async () => unwrapArray<JsonRecord>(await request<unknown>("/aliases"), "aliases"),
    create: (body: JsonRecord) => request<JsonRecord>("/aliases", { method: "POST", body }),
  },
  keys: {
    list: async () => unwrapArray<ApiKeyRecord>(await request<unknown>("/keys"), "keys"),
    create: (body: { name: string; harness: string; model_alias: string; principal_id?: string; team_id?: string; cost_center_id?: string; key_type?: "person" | "service" }) => request<ApiKeyCreateResponse>("/keys", { method: "POST", body }),
    rotate: (id: string) => request<ApiKeyCreateResponse>(`/keys/${seg(id)}/rotate`, { method: "POST", body: {} }),
    remove: (id: string) => request<void>(`/keys/${seg(id)}`, { method: "DELETE" }),
  },
  integrations: {
    list: async () => unwrapArray<IntegrationDefinition>(await request<unknown>("/integrations"), "items"),
    configuration: (harness: string, model = "BYTE_MODEL") =>
      request<{ harness: string; file_name: string; content_type: string; content: string }>(
        `/integrations/${seg(harness)}/configuration?model=${encodeURIComponent(model)}`,
      ),
  },
  gateway: {
    models: async (key: string) => {
      let response: Response;
      try {
        response = await fetch(`${GATEWAY_BASE}/models`, {
          headers: { Authorization: `Bearer ${key}`, Accept: "application/json", "X-Byte-Client": "portal-check" },
          cache: "no-store",
        });
      } catch (error) {
        normalizeFetchError(error);
      }
      const raw = await response.text();
      if (!response.ok) {
        const parsed = parseErrorDetail(raw, `HTTP_${response.status}`);
        throw new ByteAPIError({ status: response.status, code: parsed.code, detail: parsed.detail });
      }
      const payload = raw ? JSON.parse(raw) as JsonRecord : {};
      return unwrapArray<JsonRecord>(payload, "data");
    },
  },
  mcp: {
    list: async () => unwrapArray<JsonRecord>(await request<unknown>("/mcp/servers"), "servers"),
    add: (body: JsonRecord) => request<JsonRecord>("/mcp/servers", { method: "POST", body }),
    remove: (id: string) => request<JsonRecord>(`/mcp/servers/${seg(id)}`, { method: "DELETE" }),
    test: (id: string) => request<JsonRecord>(`/mcp/servers/${seg(id)}/test`, { method: "POST" }),
  },
  optimizations: {
    overview: () => request<OptimizationsResponse>("/optimizations"),
    registry: () => request<JsonRecord>("/optimizations/registry"),
    pairedSamples: async (limit = 100) =>
      unwrapArray<JsonRecord>(await request<unknown>(`/optimizations/paired-samples?limit=${limit}`), "items"),
    requestEffects: async (requestId: string | number) =>
      unwrapArray<JsonRecord>(await request<unknown>(`/requests/${seg(requestId)}/optimization-effects`), "items"),
  },
  batch: {
    list: async () => unwrapArray<BatchJob>(await request<JsonRecord>("/batch/jobs"), "jobs"),
    create: async (body: JsonRecord) => unwrapRecord<BatchJob>(await request<JsonRecord>("/batch/jobs", { method: "POST", body }), "job"),
    detail: async (id: string) => unwrapRecord<BatchJob>(await request<JsonRecord>(`/batch/jobs/${seg(id)}`), "job"),
    run: async (id: string) => unwrapRecord<BatchJob>(await request<JsonRecord>(`/batch/jobs/${seg(id)}/run`, { method: "POST" }), "job"),
    cancel: async (id: string) => unwrapRecord<BatchJob>(await request<JsonRecord>(`/batch/jobs/${seg(id)}/cancel`, { method: "POST" }), "job"),
  },
  cache: {
    stats: () => request<JsonRecord>("/cache/stats"),
  },
  analytics: {
    overview: (days = 30) => request<AnalyticsOverview>(`/analytics/overview?days=${days}`),
    spend: (days = 30, filters?: Record<string, string>) => {
      const params = new URLSearchParams({ days: String(days), ...(filters ?? {}) });
      return request<SpendAnalytics>(`/analytics/spend?${params}`);
    },
    people: (days = 30) => request<{ people: JsonRecord[] }>(`/analytics/people?days=${days}`),
    tools: (days = 30) => request<{ tools: JsonRecord[] }>(`/analytics/tools?days=${days}`),
    requests: (params?: Record<string, string>) => request<{ requests: JsonRecord[] }>(`/analytics/requests${params ? `?${new URLSearchParams(params)}` : ""}`),
    subscriptions: () => request<{ subscriptions: JsonRecord[]; duplicate_assignees: number; identity_redacted: boolean }>("/analytics/subscriptions"),
    reconciliation: (days = 30) => request<JsonRecord>(`/analytics/reconciliation?days=${days}`),
  },
  enterprise: {
    principals: async () => unwrapArray<PrincipalRecord>(await request<unknown>("/principals"), "principals"),
    createPrincipal: (body: { display_name: string; email?: string; principal_type: "person" | "service"; principal_key?: string }) => request<PrincipalRecord>("/principals", { method: "POST", body }),
    teams: async () => unwrapArray<TeamRecord>(await request<unknown>("/teams"), "teams"),
    createTeam: (body: { name: string; manager_principal_id?: string }) => request<TeamRecord>("/teams", { method: "POST", body }),
    costCenters: async () => unwrapArray<CostCenterRecord>(await request<unknown>("/cost-centers"), "cost_centers"),
    createCostCenter: (body: { code: string; name: string; owner_principal_id?: string }) => request<CostCenterRecord>("/cost-centers", { method: "POST", body }),
    budgets: () => request<{ budgets: BudgetRecord[]; open_alerts: JsonRecord[] }>("/budgets"),
    createBudget: (body: JsonRecord) => request<BudgetRecord>("/budgets", { method: "POST", body }),
    connectors: async () => request<{ connectors: ConnectorRecord[]; supported_providers: string[] }>("/connectors"),
    createConnector: (body: JsonRecord) => request<ConnectorRecord>("/connectors", { method: "POST", body }),
    updateConnector: (id: string, body: JsonRecord) => request<ConnectorRecord>(`/connectors/${seg(id)}`, { method: "PATCH", body }),
    removeConnector: (id: string) => request<{ deleted: boolean }>(`/connectors/${seg(id)}`, { method: "DELETE" }),
    testConnector: (id: string) => request<JsonRecord>(`/connectors/${seg(id)}/test`, { method: "POST" }),
    syncConnector: (id: string) => request<JsonRecord>(`/connectors/${seg(id)}/sync`, { method: "POST" }),
    importConnector: (id: string, file: File, vendor: string) => uploadForm<JsonRecord>(`/connectors/${seg(id)}/import`, { vendor }, file),
    certifications: async () => unwrapArray<JsonRecord>(await request<unknown>("/optimizations/certifications"), "certifications"),
    calibrationJobs: async () => unwrapArray<JsonRecord>(await request<unknown>("/optimizations/calibration-jobs"), "jobs"),
    optimizationSlo: () => request<JsonRecord>("/optimizations/slo"),
  },
  proofs: {
    run: (body: { suite: string[]; samples_per_task?: number; model: string; harness?: string; method_ids?: string[]; stream?: boolean }) => request<JsonRecord>("/prove", { method: "POST", body }),
    receipt: () => request<JsonRecord>("/receipts/export"),
    runs: async () => unwrapArray<JsonRecord>(await request<unknown>("/runs"), "data"),
    runDetail: (id: string) => request<JsonRecord>(`/runs/${seg(id)}`),
    diff: (body: { bundle_id: string; samples?: number }) => request<JsonRecord>("/run-diff", { method: "POST", body }),
  },
  plans: {
    create: (body: { task: string; model?: string }) => request<JsonRecord>("/plan", { method: "POST", body }),
    verify: (body: { task: string; model?: string }) => request<JsonRecord>("/plan/verify", { method: "POST", body }),
    execute: (reference: string) => request<JsonRecord>(`/plan/${seg(reference)}/execute`, { method: "POST" }),
  },
  diagnostics: {
    brandScan: () => request<JsonRecord>("/brand-scan"),
    workflows: async () => unwrapArray<JsonRecord>(await request<unknown>("/workflow-runs"), "workflows"),
  },
  chat: {
    sessions: async () => unwrapArray<ChatSession>(await request<JsonRecord>("/chat/sessions"), "sessions"),
    createSession: (body: { title: string; mode: "chat" | "compare" | "code" }) =>
      request<ChatSession>("/chat/sessions", { method: "POST", body }),
    renameSession: (id: string, body: { title: string }) =>
      request<ChatSession>(`/chat/sessions/${seg(id)}`, { method: "PATCH", body }),
    deleteSession: (id: string) => request<void>(`/chat/sessions/${seg(id)}`, { method: "DELETE" }),
    clearHistory: () => request<JsonRecord>("/chat/sessions", { method: "DELETE" }),
    messages: async (id: string) => unwrapArray<ChatMessage>(await request<JsonRecord>(`/chat/sessions/${seg(id)}/messages`), "messages"),
    send: async (id: string, body: JsonRecord) => unwrapRecord<ChatMessage>(await request<JsonRecord>(`/chat/sessions/${seg(id)}/send`, { method: "POST", body }), "message"),
    streamUrl: (id: string) => `${API_PREFIX}/chat/sessions/${seg(id)}/stream`,
    complete: (body: JsonRecord) => request<JsonRecord>("/chat/complete", { method: "POST", body }),
  },
  attachments: {
    upload: (file: File) => uploadFile<AttachmentRecord>("/attachments", file),
    get: (id: string) => request<AttachmentRecord>(`/attachments/${seg(id)}`),
    list: async () => unwrapArray<AttachmentRecord>(await request<JsonRecord>("/attachments"), "attachments"),
    remove: (id: string) => request<void>(`/attachments/${seg(id)}`, { method: "DELETE" }),
  },
  compare: {
    create: (body: JsonRecord) => request<{ url: string; token: string }>("/compare/chat", { method: "POST", body }),
    streamUrl: () => `${API_PREFIX}/compare/chat`,
  },
  requests: {
    list: (params?: Record<string, string>) => {
      const query = params ? `?${new URLSearchParams(params).toString()}` : "";
      return request<JsonRecord>(`/requests${query}`).then(normalizeRequestList);
    },
    detail: (id: string) => request<JsonRecord>(`/requests/${seg(id)}`),
  },
  voice: {
    transcript: (attachmentId: string) => request<JsonRecord>(`/voice/${seg(attachmentId)}/transcript`),
  },
  video: {
    chapters: (attachmentId: string) => request<JsonRecord>(`/video/${seg(attachmentId)}/chapters`),
    keyframes: (attachmentId: string, params?: { scene_id?: number; limit?: number }) => {
      const search = new URLSearchParams();
      if (params?.scene_id !== undefined) search.set("scene_id", String(params.scene_id));
      if (params?.limit !== undefined) search.set("limit", String(params.limit));
      const query = search.toString();
      return request<JsonRecord>(`/video/${seg(attachmentId)}/keyframes${query ? `?${query}` : ""}`);
    },
  },
  image: {
    preflight: (attachmentId: string) => request<JsonRecord>(`/image/${seg(attachmentId)}/preflight`),
    ocr: (attachmentId: string) => request<JsonRecord>(`/image/${seg(attachmentId)}/ocr`),
  },
};
