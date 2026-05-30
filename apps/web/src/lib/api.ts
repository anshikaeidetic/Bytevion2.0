import type {
  ApiKeyCreateResponse,
  ApiKeyRecord,
  AttachmentRecord,
  AuthResponse,
  BatchJob,
  ChatMessage,
  ChatRole,
  ChatSession,
  CodeFile,
  DashboardSummary,
  HealthResponse,
  JsonRecord,
  MetricsSummary,
  ModelConnection,
  OptimizationLayer,
  OptimizationsResponse,
  Organization,
  ProviderModel,
  RequestListResponse,
  RequestSummary,
  RuntimeResponse,
  SandboxRun,
  SandboxRuntime,
  User,
} from "./types";

const CLIENT_BASE =
  typeof window !== "undefined"
    ? process.env.NEXT_PUBLIC_BYTE_API_URL || window.location.origin
    : process.env.BYTE_INTERNAL_API_URL || process.env.NEXT_PUBLIC_BYTE_API_URL || "http://127.0.0.1:8010";

export const API_BASE = CLIENT_BASE;
export const API_PREFIX = `${API_BASE}/api/v1`;
export const WS_SUBPROTOCOL = "byte-bearer";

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
  const rawRequests = Array.isArray(record.requests) ? record.requests : Array.isArray(payload) ? payload : [];
  const requests = rawRequests.map((item) => {
    const row = item && typeof item === "object" ? (item as Record<string, unknown>) : {};
    return {
      id: String(row.id ?? ""),
      status: String(row.status ?? "unknown"),
      model: String(row.model ?? row.routed_model ?? row.requested_model ?? "unknown"),
      cache_hit: Boolean(row.cache_hit ?? false),
      latency_ms: Number(row.latency_ms ?? row.total_latency_ms ?? 0),
      tokens_in: Number(row.tokens_in ?? row.original_tokens ?? 0),
      tokens_out: Number(row.tokens_out ?? row.output_tokens ?? 0),
      cost_usd: Number(row.cost_usd ?? row.byte_cost_usd ?? row.raw_cost_usd ?? 0),
      triad_state: typeof row.triad_state === "string" ? row.triad_state : undefined,
      triad_mode: typeof row.triad_mode === "string" ? row.triad_mode : undefined,
      triad_win: typeof row.triad_win === "boolean" ? row.triad_win : undefined,
      triad_reason: typeof row.triad_reason === "string" ? row.triad_reason : undefined,
      accuracy_state: typeof row.accuracy_state === "string" ? row.accuracy_state : undefined,
      cost_state: typeof row.cost_state === "string" ? row.cost_state : undefined,
      latency_state: typeof row.latency_state === "string" ? row.latency_state : undefined,
      actual_cost_delta_usd: Number(row.actual_cost_delta_usd ?? row.cost_delta_usd ?? 0),
      actual_latency_delta_ms: Number(row.actual_latency_delta_ms ?? row.latency_delta_ms ?? 0),
      actual_tokens_saved: Number(row.actual_tokens_saved ?? row.token_delta ?? 0),
      signed_cost_delta_usd: Number(row.signed_cost_delta_usd ?? row.actual_cost_delta_usd ?? row.cost_delta_usd ?? 0),
      signed_latency_delta_ms: Number(row.signed_latency_delta_ms ?? row.actual_latency_delta_ms ?? row.latency_delta_ms ?? 0),
      method_ids: Array.isArray(row.method_ids) ? row.method_ids.filter((value): value is string => typeof value === "string") : [],
      method_family: typeof row.method_family === "string" ? row.method_family : undefined,
      opportunity_state: typeof row.opportunity_state === "string" ? row.opportunity_state : undefined,
      attribution: row.attribution && typeof row.attribution === "object" && !Array.isArray(row.attribution) ? row.attribution as JsonRecord : undefined,
      cost_reduction_pct: Number(row.cost_reduction_pct ?? 0),
      latency_reduction_pct: Number(row.latency_reduction_pct ?? 0),
      quality_gate_state: typeof row.quality_gate_state === "string" ? row.quality_gate_state : undefined,
      single_model_savings_usd: Number(row.single_model_savings_usd ?? row.same_model_savings_usd ?? 0),
      same_model_savings_usd: Number(row.same_model_savings_usd ?? row.single_model_savings_usd ?? 0),
      multi_model_savings_usd: Number(row.multi_model_savings_usd ?? 0),
      discard_reason: typeof row.discard_reason === "string" ? row.discard_reason : undefined,
      tool_contract_status: typeof row.tool_contract_status === "string" ? row.tool_contract_status : undefined,
      tools_before: Number(row.tools_before ?? 0),
      tools_after: Number(row.tools_after ?? 0),
      schema_tokens_avoided: Number(row.schema_tokens_avoided ?? 0),
      rag_budget_status: typeof row.rag_budget_status === "string" ? row.rag_budget_status : undefined,
      retrieval_chunks_before: Number(row.retrieval_chunks_before ?? 0),
      retrieval_chunks_after: Number(row.retrieval_chunks_after ?? 0),
      retrieval_tokens_before: Number(row.retrieval_tokens_before ?? 0),
      retrieval_tokens_after: Number(row.retrieval_tokens_after ?? 0),
      retrieval_tokens_saved: Number(row.retrieval_tokens_saved ?? 0),
      repair_status: typeof row.repair_status === "string" ? row.repair_status : undefined,
      repair_attempts: Number(row.repair_attempts ?? 0),
      repair_cost_usd: Number(row.repair_cost_usd ?? 0),
      slo_class: typeof row.slo_class === "string" ? row.slo_class : undefined,
      queue_wait_ms: Number(row.queue_wait_ms ?? 0),
      coalesced_requests: Number(row.coalesced_requests ?? 0),
      batch_job_id: typeof row.batch_job_id === "string" ? row.batch_job_id : undefined,
      savings_ledger_state: typeof row.savings_ledger_state === "string" ? row.savings_ledger_state : undefined,
      no_opportunity_reason: typeof row.no_opportunity_reason === "string" ? row.no_opportunity_reason : undefined,
      action_router_state: typeof row.action_router_state === "string" ? row.action_router_state : undefined,
      activated_actions: Array.isArray(row.activated_actions) ? row.activated_actions.filter((value): value is string => typeof value === "string") : [],
      skipped_actions: Array.isArray(row.skipped_actions) ? row.skipped_actions.filter((value): value is JsonRecord => Boolean(value && typeof value === "object" && !Array.isArray(value))) : [],
      shared_preflight_ms: Number(row.shared_preflight_ms ?? 0),
      routed_action_overhead_ms: Number(row.routed_action_overhead_ms ?? 0),
      fast_thought_state: typeof row.fast_thought_state === "string" ? row.fast_thought_state : undefined,
      long_context_policy: typeof row.long_context_policy === "string" ? row.long_context_policy : undefined,
      activated_cost_delta: row.activated_cost_delta && typeof row.activated_cost_delta === "object" && !Array.isArray(row.activated_cost_delta) ? row.activated_cost_delta as JsonRecord : undefined,
      single_model_governor_status: typeof row.single_model_governor_status === "string" ? row.single_model_governor_status : undefined,
      model_capability_profile: row.model_capability_profile && typeof row.model_capability_profile === "object" && !Array.isArray(row.model_capability_profile) ? row.model_capability_profile as JsonRecord : undefined,
      cacheable_prefix_tokens: Number(row.cacheable_prefix_tokens ?? 0),
      reasoning_budget_state: typeof row.reasoning_budget_state === "string" ? row.reasoning_budget_state : undefined,
      evidence_sketch_status: typeof row.evidence_sketch_status === "string" ? row.evidence_sketch_status : undefined,
      evidence_sketch_coverage: Number(row.evidence_sketch_coverage ?? 0),
      deterministic_prework_status: typeof row.deterministic_prework_status === "string" ? row.deterministic_prework_status : undefined,
      output_governor_status: typeof row.output_governor_status === "string" ? row.output_governor_status : undefined,
      early_close_status: typeof row.early_close_status === "string" ? row.early_close_status : undefined,
      cancelled_output_tokens: Number(row.cancelled_output_tokens ?? 0),
      provider_payload_compiler_status: typeof row.provider_payload_compiler_status === "string" ? row.provider_payload_compiler_status : undefined,
      payload_bytes_before: Number(row.payload_bytes_before ?? 0),
      payload_bytes_after: Number(row.payload_bytes_after ?? 0),
      payload_bytes_avoided: Number(row.payload_bytes_avoided ?? 0),
      payload_tokens_avoided: Number(row.payload_tokens_avoided ?? 0),
      session_memory_status: typeof row.session_memory_status === "string" ? row.session_memory_status : undefined,
      session_memory_tokens_saved: Number(row.session_memory_tokens_saved ?? 0),
      memory_facts_used: Number(row.memory_facts_used ?? 0),
      tool_result_cache_status: typeof row.tool_result_cache_status === "string" ? row.tool_result_cache_status : undefined,
      tool_result_cache_hit: Boolean(row.tool_result_cache_hit ?? false),
      tool_result_tokens_saved: Number(row.tool_result_tokens_saved ?? 0),
      stream_coalesced_subscribers: Number(row.stream_coalesced_subscribers ?? 0),
      capability_route_reason: typeof row.capability_route_reason === "string" ? row.capability_route_reason : undefined,
      capability_score: Number(row.capability_score ?? 0),
      calibration_policy_version: Number(row.calibration_policy_version ?? 1),
      output_contract_tokens_saved: Number(row.output_contract_tokens_saved ?? 0),
      verifier_receipt_status: typeof row.verifier_receipt_status === "string" ? row.verifier_receipt_status : undefined,
      verifier_receipt_count: Number(row.verifier_receipt_count ?? 0),
      quality_fallback_state: typeof row.quality_fallback_state === "string" ? row.quality_fallback_state : undefined,
      quality_fallback_reason: typeof row.quality_fallback_reason === "string" ? row.quality_fallback_reason : undefined,
      decision_trace: row.decision_trace && typeof row.decision_trace === "object" && !Array.isArray(row.decision_trace) ? row.decision_trace as JsonRecord : undefined,
      ttft_ms: Number(row.ttft_ms ?? 0),
      total_latency_ms: Number(row.total_latency_ms ?? row.latency_ms ?? 0),
      created_at: typeof row.created_at === "string" ? row.created_at : typeof row.received_at === "string" ? row.received_at : undefined,
    } satisfies RequestSummary;
  });
  return {
    total: Number(record.total ?? requests.length),
    page: Number(record.page ?? 1),
    limit: Number(record.limit ?? (requests.length || 20)),
    requests,
  };
}

function normalizeOptimizations(payload: unknown): OptimizationsResponse {
  const record = payload && typeof payload === "object" ? { ...(payload as Record<string, unknown>) } : {};
  if (!Array.isArray(record.layers) && Array.isArray(record.cards)) {
    record.layers = record.cards;
  }
  if (!Array.isArray(record.groups)) {
    record.groups = [];
  }
  if (!Array.isArray(record.layers)) {
    record.layers = [];
  }
  if (!record.settings || typeof record.settings !== "object") {
    record.settings = {};
  }
  return record as unknown as OptimizationsResponse;
}

let _accessToken: string | null = null;
const _tokenListeners = new Set<(token: string | null) => void>();

function notifyTokenListeners(): void {
  for (const listener of _tokenListeners) {
    try {
      listener(_accessToken);
    } catch {
      // listener errors must not break callers
    }
  }
}

export function getToken(): string | null {
  return _accessToken;
}

export function setToken(token: string): void {
  _accessToken = token;
  notifyTokenListeners();
}

export function clearToken(): void {
  _accessToken = null;
  notifyTokenListeners();
}

export function subscribeToken(listener: (token: string | null) => void): () => void {
  _tokenListeners.add(listener);
  return () => {
    _tokenListeners.delete(listener);
  };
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

export class ByteSocket {
  private ws: WebSocket | null = null;
  private closed = false;
  private attempts = 0;
  onMessage?: (data: unknown) => void;
  onState?: (connected: boolean) => void;

  connect() {
    if (typeof window === "undefined") return;
    const token = getToken();
    const wsBase = API_PREFIX.replace(/^http/, "ws");
    const url = `${wsBase}/ws/live`;
    this.closed = false;
    this.ws = token ? new WebSocket(url, [WS_SUBPROTOCOL, token]) : new WebSocket(url);
    this.ws.onopen = () => {
      this.attempts = 0;
      this.onState?.(true);
    };
    this.ws.onmessage = (event) => {
      try {
        this.onMessage?.(JSON.parse(event.data) as unknown);
      } catch {
        this.onMessage?.(event.data);
      }
    };
    this.ws.onclose = () => {
      this.onState?.(false);
      if (this.closed || this.attempts > 6) return;
      const delay = Math.min(1200 * 2 ** this.attempts, 15000);
      this.attempts += 1;
      window.setTimeout(() => this.connect(), delay);
    };
  }

  close() {
    this.closed = true;
    this.ws?.close();
    this.ws = null;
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
    setRole: (id: string, role: string) => request<{ id: string; email: string; role: string }>(`/users/${id}/role`, { method: "POST", body: { role } }),
  },
  security: {
    sessions: async () => unwrapArray<JsonRecord>(await request<unknown>("/account/sessions"), "sessions"),
    revokeSession: (id: string) => request<{ status: string }>(`/account/sessions/${id}`, { method: "DELETE" }),
    mfaEnroll: () => request<{ secret: string; otpauth_uri: string }>("/account/mfa/enroll", { method: "POST" }),
    mfaVerify: (code: string) => request<{ mfa_enabled: boolean }>("/account/mfa/verify", { method: "POST", body: { code } }),
    mfaDisable: (code: string) => request<{ mfa_enabled: boolean }>("/account/mfa/disable", { method: "POST", body: { code } }),
    exportData: () => request<JsonRecord>("/account/export"),
    deleteAccount: () => request<{ status: string }>("/account", { method: "DELETE" }),
    setRetention: (retention_days: number) => request<{ retention_days: number }>("/org/retention", { method: "PATCH", body: { retention_days } }),
  },
  device: {
    approve: (user_code: string) =>
      request<{ status: string; client_name: string }>("/auth/device/approve", { method: "POST", body: { user_code } }),
    info: (user_code: string) =>
      request<{ user_code: string; client_name: string; status: string }>(
        `/auth/device/info?user_code=${encodeURIComponent(user_code)}`,
      ),
  },
  account: {
    reset: () => request<JsonRecord>("/account/reset", { method: "POST" }),
    clearMemory: () => request<JsonRecord>("/session-memory/clear", { method: "POST" }),
  },
  health: {
    check: () => request<HealthResponse>("/health"),
    runtime: () => request<RuntimeResponse>("/runtime"),
    metrics: () => request<MetricsSummary>("/metrics/summary"),
    internalSummary: () => request<JsonRecord>("/internal/summary"),
  },
  dashboard: {
    summary: () => request<DashboardSummary>("/dashboard/summary"),
    usage: async (bucket = "day") => unwrapArray<JsonRecord>(await request<JsonRecord>(`/usage/timeseries?granularity=${encodeURIComponent(bucket)}`), "series"),
    routing: () => request<JsonRecord>("/routing/breakdown"),
    costs: () => request<JsonRecord>("/costs/breakdown"),
  },
  modelConnections: {
    list: async () => unwrapArray<ModelConnection>(await request<JsonRecord>("/model-connections"), "connections"),
    create: (body: JsonRecord) => request<ModelConnection>("/model-connections", { method: "POST", body }),
    fetchModels: (id: string) => request<{ fetched: number }>(`/model-connections/${id}/fetch-models`, { method: "POST" }),
    remove: (id: string) => request<JsonRecord>(`/model-connections/${id}`, { method: "DELETE" }),
  },
  models: {
    list: async (enabled?: boolean) => unwrapArray<ProviderModel>(await request<JsonRecord>(`/models${enabled === undefined ? "" : `?enabled=${enabled}`}`), "models"),
    patch: (id: string, body: Partial<ProviderModel>) => request<ProviderModel>(`/models/${id}`, { method: "PATCH", body }),
    refreshPricing: () => request<JsonRecord>("/pricing/refresh", { method: "POST" }),
    gatewayModels: () => request<JsonRecord>("/model-gateway/models"),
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
    create: (name: string) => request<ApiKeyCreateResponse>("/keys", { method: "POST", body: { name } }),
    remove: (id: string) => request<void>(`/keys/${id}`, { method: "DELETE" }),
  },
  mcp: {
    list: async () => unwrapArray<JsonRecord>(await request<unknown>("/mcp/servers"), "servers"),
    add: (body: JsonRecord) => request<JsonRecord>("/mcp/servers", { method: "POST", body }),
    remove: (id: string) => request<JsonRecord>(`/mcp/servers/${id}`, { method: "DELETE" }),
    test: (id: string) => request<JsonRecord>(`/mcp/servers/${id}/test`, { method: "POST" }),
  },
  optimizations: {
    overview: async () => normalizeOptimizations(await request<unknown>("/optimizations")),
    update: (body: JsonRecord) => request<JsonRecord>("/optimizations", { method: "PATCH", body }),
    setup: (body: JsonRecord) => request<JsonRecord>("/optimizations/setup", { method: "POST", body }),
    benchmark: (body: JsonRecord) => request<JsonRecord>("/optimizations/benchmark", { method: "POST", body }),
    benchmarks: async () => unwrapArray<JsonRecord>(await request<JsonRecord>("/optimizations/benchmarks"), "benchmarks"),
    profile: () => request<JsonRecord>("/optimizations/profile"),
    policy: () => request<JsonRecord>("/optimization-policies/current"),
    status: () => request<{ layers?: OptimizationLayer[]; [key: string]: unknown }>("/optimization/status"),
  },
  batch: {
    list: async () => unwrapArray<BatchJob>(await request<JsonRecord>("/batch/jobs"), "jobs"),
    create: async (body: JsonRecord) => unwrapRecord<BatchJob>(await request<JsonRecord>("/batch/jobs", { method: "POST", body }), "job"),
    detail: async (id: string) => unwrapRecord<BatchJob>(await request<JsonRecord>(`/batch/jobs/${id}`), "job"),
    run: async (id: string) => unwrapRecord<BatchJob>(await request<JsonRecord>(`/batch/jobs/${id}/run`, { method: "POST" }), "job"),
    cancel: async (id: string) => unwrapRecord<BatchJob>(await request<JsonRecord>(`/batch/jobs/${id}/cancel`, { method: "POST" }), "job"),
  },
  cache: {
    stats: () => request<JsonRecord>("/cache/stats"),
    policies: async () => unwrapArray<JsonRecord>(await request<unknown>("/cache/policies"), "policies"),
    updateDefault: (body: JsonRecord) => request<JsonRecord>("/cache/policies/default", { method: "PATCH", body }),
  },
  kv: {
    health: () => request<JsonRecord>("/kv-cache/health"),
    policies: async () => unwrapArray<JsonRecord>(await request<unknown>("/kv-cache/policies"), "policies"),
    createPolicy: (body: JsonRecord) => request<JsonRecord>("/kv-cache/policies", { method: "POST", body }),
    plan: (body: JsonRecord) => request<JsonRecord>("/kv-cache/plan", { method: "POST", body }),
    events: async () => unwrapArray<JsonRecord>(await request<unknown>("/kv-cache/events"), "events"),
  },
  router: {
    health: () => request<JsonRecord>("/router/health"),
    kinds: async () => unwrapArray<JsonRecord>(await request<unknown>("/router/kinds"), "kinds"),
    profiles: async () => unwrapArray<JsonRecord>(await request<unknown>("/router/profiles"), "profiles"),
    createProfile: (body: JsonRecord) => request<JsonRecord>("/router/profiles", { method: "POST", body }),
    decide: (body: { messages: { role: ChatRole; content: string }[]; [key: string]: unknown }) =>
      request<JsonRecord>("/router/decide", { method: "POST", body }),
    calibrate: (body: JsonRecord) => request<JsonRecord>("/router/calibrations", { method: "POST", body }),
    calibrations: async () => unwrapArray<JsonRecord>(await request<unknown>("/router/calibrations"), "calibrations"),
    evaluate: (body: JsonRecord) => request<JsonRecord>("/router/evaluations", { method: "POST", body }),
    evaluations: async () => unwrapArray<JsonRecord>(await request<unknown>("/router/evaluations"), "evaluations"),
    workflows: async () => unwrapArray<JsonRecord>(await request<unknown>("/router/workflow-runs"), "workflows"),
    brandScan: () => request<JsonRecord>("/router/brand-scan"),
  },
  chat: {
    sessions: async () => unwrapArray<ChatSession>(await request<JsonRecord>("/chat/sessions"), "sessions"),
    createSession: (body: { title: string; mode: "chat" | "compare" | "code" }) =>
      request<ChatSession>("/chat/sessions", { method: "POST", body }),
    renameSession: (id: string, body: { title: string }) =>
      request<ChatSession>(`/chat/sessions/${id}`, { method: "PATCH", body }),
    deleteSession: (id: string) => request<void>(`/chat/sessions/${id}`, { method: "DELETE" }),
    clearHistory: () => request<JsonRecord>("/chat/sessions", { method: "DELETE" }),
    messages: async (id: string) => unwrapArray<ChatMessage>(await request<JsonRecord>(`/chat/sessions/${id}/messages`), "messages"),
    send: async (id: string, body: JsonRecord) => unwrapRecord<ChatMessage>(await request<JsonRecord>(`/chat/sessions/${id}/send`, { method: "POST", body }), "message"),
    streamUrl: (id: string) => `${API_PREFIX}/chat/sessions/${id}/stream`,
    complete: (body: JsonRecord) => request<JsonRecord>("/chat/complete", { method: "POST", body }),
  },
  attachments: {
    upload: (file: File) => uploadFile<AttachmentRecord>("/attachments", file),
    get: (id: string) => request<AttachmentRecord>(`/attachments/${id}`),
    list: async () => unwrapArray<AttachmentRecord>(await request<JsonRecord>("/attachments"), "attachments"),
    remove: (id: string) => request<void>(`/attachments/${id}`, { method: "DELETE" }),
  },
  compare: {
    create: (body: JsonRecord) => request<{ url: string; token: string }>("/compare/chat", { method: "POST", body }),
    streamUrl: () => `${API_PREFIX}/compare/chat`,
  },
  code: {
    execute: (body: { language: string; version?: string; files: CodeFile[]; stdin?: string; args?: string[] }) =>
      request<JsonRecord>("/code/execute", { method: "POST", body }),
    assistUrl: () => `${API_PREFIX}/code/assist/stream`,
    projects: async () => unwrapArray<JsonRecord>(await request<JsonRecord>("/code/projects"), "projects"),
    createProject: (body: JsonRecord) => request<JsonRecord>("/code/projects", { method: "POST", body }),
    getProject: (id: string) => request<JsonRecord>(`/code/projects/${id}`),
    updateProject: (id: string, body: JsonRecord) => request<JsonRecord>(`/code/projects/${id}`, { method: "PATCH", body }),
    deleteProject: (id: string) => request<void>(`/code/projects/${id}`, { method: "DELETE" }),
  },
  sandbox: {
    health: () => request<JsonRecord>("/sandbox/health"),
    runtimes: async () => unwrapArray<SandboxRuntime>(await request<unknown>("/sandbox/runtimes"), "runtimes"),
    profiles: async () => unwrapArray<JsonRecord>(await request<unknown>("/sandbox/profiles"), "profiles"),
    createProfile: (body: JsonRecord) => request<JsonRecord>("/sandbox/profiles", { method: "POST", body }),
    execute: (body: JsonRecord) => request<JsonRecord>("/sandbox/execute", { method: "POST", body }),
    runs: async () => unwrapArray<SandboxRun>(await request<unknown>("/sandbox/runs"), "runs"),
  },
  engine: {
    status: () => request<JsonRecord>("/engine/status"),
    start: () => request<JsonRecord>("/engine/start", { method: "POST" }),
    stop: () => request<JsonRecord>("/engine/stop", { method: "POST" }),
    profiles: async () => unwrapArray<JsonRecord>(await request<unknown>("/engine/profiles"), "profiles"),
    createProfile: (body: JsonRecord) => request<JsonRecord>("/engine/profiles", { method: "POST", body }),
    launchPlan: (slug: string) => request<JsonRecord>(`/engine/profiles/${slug}/launch-plan`, { method: "POST" }),
    startProfile: (slug: string) => request<JsonRecord>(`/engine/profiles/${slug}/start`, { method: "POST" }),
    stopProfile: (slug: string) => request<JsonRecord>(`/engine/profiles/${slug}/stop`, { method: "POST" }),
  },
  compatibility: {
    chat: (body: JsonRecord) => request<JsonRecord>("/model-gateway/chat/completions", { method: "POST", body }),
  },
  requests: {
    list: (params?: Record<string, string>) => {
      const query = params ? `?${new URLSearchParams(params).toString()}` : "";
      return request<JsonRecord>(`/requests${query}`).then(normalizeRequestList);
    },
    detail: (id: string) => request<JsonRecord>(`/requests/${id}`),
    decisionTrace: (id: string) => request<JsonRecord>(`/requests/${id}/decision-trace`),
  },
  media: {
    optimizations: () => request<JsonRecord>("/media/optimizations"),
    updateOptimizations: (body: JsonRecord) => request<JsonRecord>("/media/optimizations", { method: "PATCH", body }),
    dominanceSummary: () => request<JsonRecord>("/media/dominance/summary"),
    dominanceForRequest: (requestId: string | number) => request<JsonRecord>(`/media/dominance/${requestId}`),
    probe: (body: JsonRecord) => request<JsonRecord>("/media/dominance/probe", { method: "POST", body }),
  },
  voice: {
    transcript: (attachmentId: string) => request<JsonRecord>(`/voice/${attachmentId}/transcript`),
    segments: (attachmentId: string, params?: { from_ms?: number; to_ms?: number; q?: string }) => {
      const search = new URLSearchParams();
      if (params?.from_ms !== undefined) search.set("from_ms", String(params.from_ms));
      if (params?.to_ms !== undefined) search.set("to_ms", String(params.to_ms));
      if (params?.q) search.set("q", params.q);
      const query = search.toString();
      return request<JsonRecord>(`/voice/${attachmentId}/segments${query ? `?${query}` : ""}`);
    },
    search: (attachmentId: string, body: { question: string; k?: number }) =>
      request<JsonRecord>(`/voice/${attachmentId}/search`, { method: "POST", body }),
    escalate: (attachmentId: string, body?: { target_tier?: number }) =>
      request<JsonRecord>(`/voice/${attachmentId}/escalate`, { method: "POST", body: body ?? {} }),
    routeTrace: (attachmentId: string) => request<JsonRecord>(`/voice/${attachmentId}/route-trace`),
    reuseStats: () => request<JsonRecord>("/voice/reuse-stats"),
  },
  video: {
    chapters: (attachmentId: string) => request<JsonRecord>(`/video/${attachmentId}/chapters`),
    scenes: (attachmentId: string) => request<JsonRecord>(`/video/${attachmentId}/scenes`),
    keyframes: (attachmentId: string, params?: { scene_id?: number; limit?: number }) => {
      const search = new URLSearchParams();
      if (params?.scene_id !== undefined) search.set("scene_id", String(params.scene_id));
      if (params?.limit !== undefined) search.set("limit", String(params.limit));
      const query = search.toString();
      return request<JsonRecord>(`/video/${attachmentId}/keyframes${query ? `?${query}` : ""}`);
    },
    frameAt: (attachmentId: string, timestamp_ms: number) =>
      request<JsonRecord>(`/video/${attachmentId}/frame_at?timestamp_ms=${timestamp_ms}`),
    segmentSearch: (attachmentId: string, body: { question: string; k?: number }) =>
      request<JsonRecord>(`/video/${attachmentId}/segment_search`, { method: "POST", body }),
    routeTrace: (attachmentId: string, requestId?: string | number) => {
      const query = requestId !== undefined ? `?request_id=${requestId}` : "";
      return request<JsonRecord>(`/video/${attachmentId}/route_trace${query}`);
    },
  },
  image: {
    preflight: (attachmentId: string) => request<JsonRecord>(`/image/${attachmentId}/preflight`),
    ocr: (attachmentId: string) => request<JsonRecord>(`/image/${attachmentId}/ocr`),
    routeTrace: (attachmentId: string, requestId?: string | number) => {
      const query = requestId !== undefined ? `?request_id=${requestId}` : "";
      return request<JsonRecord>(`/image/${attachmentId}/route_trace${query}`);
    },
    question: (attachmentId: string, body: { question: string; image_b64: string }) =>
      request<JsonRecord>(`/image/${attachmentId}/question`, { method: "POST", body }),
  },
};
