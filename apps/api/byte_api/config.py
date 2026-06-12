from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path


class Settings:
    def __init__(self) -> None:
        self.database_url = os.getenv("BYTE_DATABASE_URL", "sqlite+aiosqlite:///./byte_runtime.db")
        self.redis_url = os.getenv("BYTE_REDIS_URL", os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0"))
        self.environment = os.getenv("BYTE_ENV", "development").strip().lower() or "development"
        production = self.environment in {"prod", "production"}
        self.secret = os.getenv("BYTE_SECRET", "byte-development-secret-change-me")
        if production and self.secret == "byte-development-secret-change-me":
            raise RuntimeError("BYTE_SECRET_REQUIRED")
        self.require_auth = os.getenv("BYTE_REQUIRE_AUTH", "1" if production else "0") == "1"
        self.access_token_expire_minutes = int(os.getenv("BYTE_ACCESS_TOKEN_EXPIRE_MINUTES", "15"))
        self.refresh_token_expire_days = int(os.getenv("BYTE_REFRESH_TOKEN_EXPIRE_DAYS", "7"))
        self.cookie_secure = os.getenv("BYTE_COOKIE_SECURE", str(int(production))) == "1"
        self.cookie_domain = os.getenv("BYTE_COOKIE_DOMAIN", "").strip() or None
        # Google sign-in (confidential authorization-code flow). Disabled until a client is configured.
        self.google_client_id = os.getenv("BYTE_GOOGLE_CLIENT_ID", "").strip()
        self.google_client_secret = os.getenv("BYTE_GOOGLE_CLIENT_SECRET", "").strip()
        self.google_redirect_uri = os.getenv("BYTE_GOOGLE_REDIRECT_URI", "").strip()
        # Multi-factor (TOTP) + data governance.
        self.mfa_issuer = os.getenv("BYTE_MFA_ISSUER", "Byte").strip() or "Byte"
        self.mfa_required_roles = [
            value.strip()
            for value in os.getenv("BYTE_MFA_REQUIRED_ROLES", "").split(",")
            if value.strip()
        ]
        self.data_retention_days = max(0, int(os.getenv("BYTE_DATA_RETENTION_DAYS", "0")))
        self.margin_pct = float(os.getenv("BYTE_MARGIN_PCT", "0.20"))
        self.provider_cached_input_price_ratio = max(0.0, min(1.0, float(os.getenv("BYTE_PROVIDER_CACHED_INPUT_PRICE_RATIO", "0.5"))))
        self.api_url = os.getenv("BYTE_API_URL", os.getenv("NEXT_PUBLIC_BYTE_API_URL", "http://127.0.0.1:8010")).strip().rstrip("/")
        self.gateway_url = os.getenv("BYTE_GATEWAY_URL", "http://127.0.0.1:8090")
        self.model_gateway_override_enabled = bool(
            os.getenv("BYTE_MODEL_GATEWAY_URL")
            or os.getenv("BYTE_MODEL_GATEWAY_AUTO_URL")
            or os.getenv("BYTE_MODEL_GATEWAY_COMPATIBLE_URL")
            or os.getenv("BYTE_MODEL_GATEWAY_REASONING_URL")
            or os.getenv("BYTE_MODEL_GATEWAY_MESSAGES_URL")
            or os.getenv("BYTE_MODEL_GATEWAY_GENERATIVE_URL")
        )
        self.model_gateway_url = os.getenv("BYTE_MODEL_GATEWAY_URL", f"{self.api_url}/api/v1/model-gateway").strip().rstrip("/")
        self.model_gateway_auto_url = os.getenv("BYTE_MODEL_GATEWAY_AUTO_URL", self.model_gateway_url).strip().rstrip("/")
        self.model_gateway_compatible_url = os.getenv("BYTE_MODEL_GATEWAY_COMPATIBLE_URL", self.model_gateway_url).strip().rstrip("/")
        self.model_gateway_reasoning_url = os.getenv("BYTE_MODEL_GATEWAY_REASONING_URL", "").strip().rstrip("/")
        self.model_gateway_messages_url = os.getenv("BYTE_MODEL_GATEWAY_MESSAGES_URL", "").strip().rstrip("/")
        self.model_gateway_generative_url = os.getenv("BYTE_MODEL_GATEWAY_GENERATIVE_URL", "").strip().rstrip("/")
        self.model_gateway_private_url = os.getenv("BYTE_MODEL_GATEWAY_PRIVATE_URL", "").strip().rstrip("/")
        # Advanced-provider base URLs. Each is host-specific (Azure deployment endpoint, Cohere host,
        # Vertex project endpoint, Bedrock regional runtime), so they have no shared default and stay
        # empty until an operator configures the connection.
        self.model_gateway_azure_url = os.getenv("BYTE_MODEL_GATEWAY_AZURE_URL", "").strip().rstrip("/")
        self.model_gateway_cohere_url = os.getenv("BYTE_MODEL_GATEWAY_COHERE_URL", "").strip().rstrip("/")
        self.model_gateway_vertex_url = os.getenv("BYTE_MODEL_GATEWAY_VERTEX_URL", "").strip().rstrip("/")
        self.model_gateway_bedrock_url = os.getenv("BYTE_MODEL_GATEWAY_BEDROCK_URL", "").strip().rstrip("/")
        # Advanced-provider controls. azure_api_version pins the Azure data-plane window; the two
        # *_enabled kill-switches default OFF so Vertex/Bedrock stay inert (mapped to byte_compatible)
        # until an operator opts in (dark rollout).
        self.azure_api_version = os.getenv("BYTE_AZURE_API_VERSION", "2024-10-21").strip() or "2024-10-21"
        self.vertex_enabled = os.getenv("BYTE_VERTEX_ENABLED", "0") == "1"
        self.bedrock_enabled = os.getenv("BYTE_BEDROCK_ENABLED", "0") == "1"
        self.model_gateway_public_probe_enabled = os.getenv("BYTE_MODEL_GATEWAY_PUBLIC_PROBE", "1") == "1"
        self.model_gateway_public_bases = [value.strip().rstrip("/") for value in os.getenv("BYTE_MODEL_GATEWAY_PUBLIC_BASES", "").split(",") if value.strip()]
        self.model_pricing_public_lookup_enabled = os.getenv("BYTE_MODEL_PRICING_PUBLIC_LOOKUP", "1") == "1"
        self.model_pricing_source_urls = [value.strip() for value in os.getenv("BYTE_MODEL_PRICING_SOURCE_URLS", "").split(",") if value.strip()]
        self.gateway_bin = os.getenv("BYTE_GATEWAY_BIN", str(Path("engines/byte-gateway/byte-gateway.exe")))
        self.gateway_host = os.getenv("BYTE_GATEWAY_HOST", "127.0.0.1")
        self.gateway_port = int(os.getenv("BYTE_GATEWAY_PORT", "8090"))
        self.gateway_source_dir = os.getenv("BYTE_GATEWAY_SOURCE_DIR", ".tools/engine-source/byte-gateway-source").strip()
        self.enable_sidecar_supervision = os.getenv("BYTE_SUPERVISE_GATEWAY", "1") == "1"
        self.request_timeout_seconds = float(os.getenv("BYTE_REQUEST_TIMEOUT_SECONDS", "60"))
        self.cors_origins = [
            value.strip()
            for value in os.getenv("BYTE_WEB_ORIGIN", "http://127.0.0.1:3000").split(",")
            if value.strip()
        ]
        self.web_app_url = (
            os.getenv("BYTE_WEB_APP_URL", "").strip().rstrip("/")
            or (self.cors_origins[0] if self.cors_origins else "")
        )
        self.hsts_enabled = os.getenv("BYTE_HSTS_ENABLED", str(int(production))) == "1"
        self.router_cache_dir = os.getenv("BYTE_ROUTER_CACHE_DIR", ".byte-router-cache")
        self.router_artifact_config = os.getenv("BYTE_ROUTER_ARTIFACT_CONFIG", "")
        self.router_workflow_dir = os.getenv("BYTE_ROUTER_WORKFLOW_DIR", ".byte-router-workflows")
        self.router_runtime_mode = os.getenv("BYTE_ROUTER_RUNTIME_MODE", "auto").strip().lower() or "auto"
        self.router_source_dir = os.getenv("BYTE_ROUTER_SOURCE_DIR", ".tools/engine-source/byte-router-source").strip()
        # Phase 1 learned router. off|shadow|active (default shadow = compute + log, route by
        # heuristic). The engine reads the same env var directly; keep them in sync.
        self.router_learned_mode = os.getenv("BYTE_ROUTER_LEARNED_MODE", "shadow").strip().lower() or "shadow"
        self.router_learned_min_train = int(os.getenv("BYTE_ROUTER_LEARNED_MIN_TRAIN", "200"))
        self.router_learned_min_auc = float(os.getenv("BYTE_ROUTER_LEARNED_MIN_AUC", "0.60"))
        # Learned reasoning-effort / verifier-confidence / detector-reuse models. Default SHADOW
        # (compute + log the prediction, heuristic still decides) so a fresh prod rollout is
        # byte-for-byte identical until promoted to "active" after the held-out + measurement review.
        self.reasoning_learned_mode = os.getenv("BYTE_REASONING_LEARNED_MODE", "shadow").strip().lower() or "shadow"
        self.reasoning_learned_min_auc = float(os.getenv("BYTE_REASONING_LEARNED_MIN_AUC", "0.60"))
        self.verifier_confidence_learned_mode = os.getenv("BYTE_VERIFIER_CONFIDENCE_LEARNED_MODE", "shadow").strip().lower() or "shadow"
        self.verifier_confidence_learned_min_auc = float(os.getenv("BYTE_VERIFIER_CONFIDENCE_LEARNED_MIN_AUC", "0.60"))
        self.answer_change_learned_mode = os.getenv("BYTE_ANSWER_CHANGE_LEARNED_MODE", "shadow").strip().lower() or "shadow"
        self.answer_change_learned_min_auc = float(os.getenv("BYTE_ANSWER_CHANGE_LEARNED_MIN_AUC", "0.60"))
        # Learned triad-value / adaptive-temperature / self-consistency-fanout models. Default SHADOW
        # (compute + log the prediction, the heuristic still decides) so a fresh prod rollout is
        # byte-for-byte identical until a model is promoted to "active" after the held-out +
        # measurement review. Each min-auc is the held-out promotion floor (== the other phases).
        self.triad_learned_mode = os.getenv("BYTE_TRIAD_LEARNED_MODE", "shadow").strip().lower() or "shadow"
        self.triad_learned_min_auc = float(os.getenv("BYTE_TRIAD_LEARNED_MIN_AUC", "0.60"))
        self.adaptive_temperature_mode = os.getenv("BYTE_ADAPTIVE_TEMPERATURE_MODE", "shadow").strip().lower() or "shadow"
        self.adaptive_temperature_min_auc = float(os.getenv("BYTE_ADAPTIVE_TEMPERATURE_MIN_AUC", "0.60"))
        self.self_consistency_learned_mode = os.getenv("BYTE_SELF_CONSISTENCY_LEARNED_MODE", "shadow").strip().lower() or "shadow"
        self.self_consistency_learned_min_auc = float(os.getenv("BYTE_SELF_CONSISTENCY_LEARNED_MIN_AUC", "0.60"))
        # Token-economics learned acceptance model (R5). Default SHADOW: the planner computes + logs a
        # would-be expected_acceptance from the model but the STATIC ratios still decide, so a fresh
        # prod rollout is byte-for-byte identical until a row is promoted to "active" after the
        # held-out + measurement review. ``min_auc`` here is repurposed as the held-out R2 promotion
        # floor (the model regresses acceptance, not a binary outcome). The overlap floor mirrors the
        # engine's prediction overlap gate; ``min_net_savings_usd`` is the per-request expected-net
        # floor below which the planner stays on ``none`` (defence in depth atop the engine's <=0 floor).
        self.token_economics_learned_mode = os.getenv("BYTE_TOKEN_ECONOMICS_LEARNED_MODE", "shadow").strip().lower() or "shadow"
        self.token_economics_learned_min_train = int(os.getenv("BYTE_TOKEN_ECONOMICS_LEARNED_MIN_TRAIN", "50"))
        self.token_economics_learned_min_auc = float(os.getenv("BYTE_TOKEN_ECONOMICS_LEARNED_MIN_AUC", "0.10"))
        self.token_economics_prediction_overlap_floor = max(0.0, min(1.0, float(os.getenv("BYTE_TOKEN_ECONOMICS_PREDICTION_OVERLAP_FLOOR", "0.12"))))
        self.token_economics_min_net_savings_usd = max(0.0, float(os.getenv("BYTE_TOKEN_ECONOMICS_MIN_NET_SAVINGS_USD", "0.0")))
        # Output structured-decoding + learned output-compiler layers. Both default SHADOW so the
        # structured-enforcement channel and the learned savings model are computed/logged but the
        # payload is NOT mutated (today's instruction-only contract stands) until promoted to "active".
        # The deterministic repair ladder defaults ON (it is strictly never-worse: a repair is kept
        # only when it then parses + validates, otherwise the original content is returned unchanged).
        self.output_structured_decoding_mode = os.getenv("BYTE_OUTPUT_STRUCTURED_DECODING_MODE", "shadow").strip().lower() or "shadow"
        self.output_compiler_learned_mode = os.getenv("BYTE_OUTPUT_COMPILER_LEARNED_MODE", "shadow").strip().lower() or "shadow"
        self.output_compiler_learned_min_train = int(os.getenv("BYTE_OUTPUT_COMPILER_LEARNED_MIN_TRAIN", "50"))
        self.output_compiler_learned_min_auc = float(os.getenv("BYTE_OUTPUT_COMPILER_LEARNED_MIN_AUC", "0.10"))
        self.output_compiler_repair_enabled = os.getenv("BYTE_OUTPUT_COMPILER_REPAIR_ENABLED", "1") == "1"
        # Phase 5 measured latency/capability features. Default OFF: production behaviour is
        # byte-for-byte identical until enabled per-org. When on, the router augments the prompt
        # features with each candidate alias's MEASURED behaviour (avg latency / verifier pass rate
        # / error rate) from ByteModelCapabilityObservation, and the lowest_latency preset tilts
        # toward the lower-measured-latency alias. Promote per-org only after Phase 1 is active.
        self.router_capability_features = os.getenv("BYTE_ROUTER_CAPABILITY_FEATURES", "0") == "1"
        # Per-alias request_count floor below which measured capability is treated as too noisy to
        # steer routing (the cost-proxy fallback applies). Guards cold-start observations.
        self.router_capability_min_requests = max(1, int(os.getenv("BYTE_ROUTER_CAPABILITY_MIN_REQUESTS", "20")))
        # Phase 4 N-way routing. off|shadow|active (default off = no N-way code runs, the served
        # alias is exactly the 2-model pair pick). shadow = rank all enabled+verified-priced
        # candidates and record the trace in the policy trace, but still route by the pair (zero
        # routing risk). active = serve the N-way argmax over quality-per-dollar / quality-per-second.
        self.router_nway_mode = os.getenv("BYTE_ROUTER_NWAY_MODE", "off").strip().lower() or "off"
        # Fewer than this many enabled+verified-priced candidates -> the N-way branch is a no-op and
        # the 2-model pair decision stands (the pair is the terminal fallback).
        self.router_nway_min_candidates = max(3, int(os.getenv("BYTE_ROUTER_NWAY_MIN_CANDIDATES", "3")))
        # Per-alias request_count gate: below it the ranking uses the cost-proxy prior instead of
        # trusting that alias's measured verifier_pass_rate (cold-start guard for under-observed arms).
        self.router_nway_min_alias_requests = max(0, int(os.getenv("BYTE_ROUTER_NWAY_MIN_ALIAS_REQUESTS", "30")))
        # Phase 3 online router policy. off|shadow|active (default off = no policy code runs, no
        # DB writes, score and routing identical to the Phase 1 / heuristic path). shadow = draw a
        # sample and write the per-scope posterior/reward updates but still route by the Phase 1
        # point estimate (zero routing risk, data collection only). active = perturb the decision
        # score with the drawn sample before the step policy consumes it.
        self.router_bandit_mode = os.getenv("BYTE_ROUTER_BANDIT_MODE", "off").strip().lower() or "off"
        # Upper bound on the score perturbation weight; decays with the per-scope sample count so
        # exploration shrinks as the arm is learned and the policy converges to the point estimate.
        self.router_bandit_explore_pct = max(0.0, min(1.0, float(os.getenv("BYTE_ROUTER_BANDIT_EXPLORE_PCT", "0.10"))))
        # Below this per-scope sample count the active perturbation is suppressed (the policy
        # defers to the Phase 1 point estimate) to avoid early-noise routing swings.
        self.router_bandit_min_samples = max(0, int(os.getenv("BYTE_ROUTER_BANDIT_MIN_SAMPLES", "30")))
        # Phase 2 verification cascade. off|cost|accuracy (default cost == today's cheap-first
        # probe: keep the cheap answer when confident, else let the strong path run implicitly).
        # accuracy adds the escalation edge (cheap fails the free verifier -> route up to the
        # strong alias); it can only raise accuracy because it never down-routes.
        self.router_cascade_mode = os.getenv("BYTE_ROUTER_CASCADE_MODE", "cost").strip().lower() or "cost"
        # Consult the already-computed free verifier signal (quality gate + receipts) when
        # deciding accept-vs-escalate. On by default but inert in cost mode (cost never escalates).
        self.router_cascade_verify = os.getenv("BYTE_ROUTER_CASCADE_VERIFY", "1") == "1"
        # Fire the cheap + strong aliases concurrently and ship the cheap one only if it passes
        # the gate, cancelling the strong call. Off by default; only active under accuracy mode.
        self.router_cascade_hedge = os.getenv("BYTE_ROUTER_CASCADE_HEDGE", "0") == "1"
        # Per-org rolling cap on the escalation share for cost control. 1.0 == uncapped.
        self.router_cascade_max_escalation_pct = max(0.0, min(1.0, float(os.getenv("BYTE_ROUTER_CASCADE_MAX_ESCALATION_PCT", "1.0"))))
        # Phase 6 kNN router. off|shadow|active (default off). Blends the decision_score toward
        # the outcome of similar past queries (feature-space kNN over stored router_feature_json).
        self.router_knn_mode = os.getenv("BYTE_ROUTER_KNN_MODE", "off").strip().lower() or "off"
        self.router_knn_min_exemplars = max(1, int(os.getenv("BYTE_ROUTER_KNN_MIN_EXEMPLARS", "25")))
        self.router_knn_k = max(1, int(os.getenv("BYTE_ROUTER_KNN_K", "15")))
        self.router_knn_blend = max(0.0, min(1.0, float(os.getenv("BYTE_ROUTER_KNN_BLEND", "0.35"))))
        # Byte Reranker. off|lexical|hybrid|learned|cross_encoder (default lexical = RRF-fused
        # BM25 + semantic-term ranking with MMR diversity, pure-Python). hybrid adds the cached
        # embedding signal; learned / cross_encoder gate the model phases. Effective only when the
        # env permits it AND the per-org rag_reranker toggle is on; off falls back to input order.
        self.rag_reranker_mode = os.getenv("BYTE_RAG_RERANKER_MODE", "hybrid").strip().lower() or "hybrid"
        # Learned compressor (C3): off|shadow|active (default active — cold-start model = the C1
        # heuristic, so active-with-no-trained-model is heuristic-equivalent; a trained model is
        # promoted per-org only when it beats the heuristic on a held-out split).
        # Aggressive-promotion defaults: a low train floor (50) so a model promotes from less data,
        # and a 0.55 AUC floor. Safety is unchanged — promotion still requires the model to BEAT the
        # cold-start heuristic on the held-out split (model_auc > base_auc), so faster promotion can
        # never ship a model worse than the heuristic it replaces.
        self.compressor_learned_mode = os.getenv("BYTE_COMPRESSOR_LEARNED_MODE", "active").strip().lower() or "active"
        self.compressor_learned_min_train = int(os.getenv("BYTE_COMPRESSOR_LEARNED_MIN_TRAIN", "50"))
        self.compressor_learned_min_auc = float(os.getenv("BYTE_COMPRESSOR_LEARNED_MIN_AUC", "0.55"))
        # Learned reranker (R3): off|shadow|active (default active — cold-start = lexical fusion).
        self.rag_reranker_learned_mode = os.getenv("BYTE_RAG_RERANKER_LEARNED_MODE", "active").strip().lower() or "active"
        self.rag_reranker_learned_min_train = int(os.getenv("BYTE_RAG_RERANKER_LEARNED_MIN_TRAIN", "50"))
        self.rag_reranker_learned_min_auc = float(os.getenv("BYTE_RAG_RERANKER_LEARNED_MIN_AUC", "0.55"))
        # Train the GLOBAL default compressor/reranker from the offline synthetic dataset at startup
        # (once, if none is active) so a proven model is on-by-default for every org with no model of
        # its own. Default OFF so tests/local stay deterministic; prod enables it via the CFN env.
        self.global_optimizers_autotrain = os.getenv("BYTE_GLOBAL_OPTIMIZERS_AUTOTRAIN", "0") == "1"
        self.compressor_enabled = os.getenv("BYTE_COMPRESSOR_ENABLED", "1") == "1"
        self.compressor_backend = os.getenv("BYTE_COMPRESSOR_BACKEND", "auto").strip().lower() or "auto"
        self.compressor_model_ref = os.getenv("BYTE_COMPRESSOR_MODEL_REF", "").strip()
        self.kv_cache_enabled = os.getenv("BYTE_KV_CACHE_ENABLED", "1") == "1"
        self.kv_cache_default_policy = os.getenv("BYTE_KV_CACHE_DEFAULT_POLICY", "default").strip() or "default"
        self.engine_host = os.getenv("BYTE_ENGINE_HOST", "127.0.0.1")
        self.engine_port = int(os.getenv("BYTE_ENGINE_PORT", "30000"))
        self.engine_backend = os.getenv("BYTE_ENGINE_BACKEND", "byte_provider").strip() or "byte_provider"
        self.engine_command = os.getenv("BYTE_ENGINE_COMMAND", "").strip()
        self.engine_model_path = os.getenv("BYTE_ENGINE_MODEL_PATH", "").strip()
        self.engine_model_name = os.getenv("BYTE_ENGINE_MODEL_NAME", "").strip()
        self.engine_api_key = os.getenv("BYTE_ENGINE_API_KEY", "").strip()
        self.engine_auto_alias = os.getenv("BYTE_ENGINE_AUTO_ALIAS", "byte-default").strip()
        self.engine_quant_artifact = os.getenv("BYTE_ENGINE_QUANT_ARTIFACT", "").strip()
        self.engine_source_dir = os.getenv("BYTE_ENGINE_SOURCE_DIR", ".tools/engine-source/byte-engine-source").strip()
        self.engine_allow_structured_launch = os.getenv("BYTE_ENGINE_ALLOW_STRUCTURED_LAUNCH", "0") == "1"
        self.engine_start_timeout_seconds = float(os.getenv("BYTE_ENGINE_START_TIMEOUT_SECONDS", "90"))
        self.engine_probe_timeout_seconds = float(os.getenv("BYTE_ENGINE_PROBE_TIMEOUT_SECONDS", "2"))
        self.provider_fallback_slug = os.getenv("BYTE_PROVIDER_FALLBACK_SLUG", "byte-provider-fallback").strip()
        self.provider_fallback_label = os.getenv("BYTE_PROVIDER_FALLBACK_LABEL", "Byte Provider Fallback").strip()
        self.provider_fallback_alias = os.getenv("BYTE_PROVIDER_FALLBACK_ALIAS", "byte-provider-fallback").strip()
        self.provider_fallback_base_url = os.getenv("BYTE_PROVIDER_FALLBACK_BASE_URL", "").strip().rstrip("/")
        self.provider_fallback_adapter_profile = os.getenv("BYTE_PROVIDER_FALLBACK_ADAPTER", "byte_compatible").strip()
        self.provider_fallback_model_ref = os.getenv("BYTE_PROVIDER_FALLBACK_MODEL_REF", "").strip()
        self.provider_fallback_api_key = os.getenv("BYTE_PROVIDER_FALLBACK_API_KEY", "").strip()
        self.provider_fallback_rank = int(os.getenv("BYTE_PROVIDER_FALLBACK_RANK", "100"))
        self.provider_fallback_reason_policy = os.getenv("BYTE_PROVIDER_FALLBACK_REASON_POLICY", "retryable_native_error").strip()
        self.provider_fallback_preview_token_cap = int(os.getenv("BYTE_PROVIDER_FALLBACK_PREVIEW_TOKEN_CAP", "8192"))
        self.provider_fallback_concurrency_cap = int(os.getenv("BYTE_PROVIDER_FALLBACK_CONCURRENCY_CAP", "64"))
        self.provider_fallback_probe_timeout_seconds = float(os.getenv("BYTE_PROVIDER_FALLBACK_PROBE_TIMEOUT_SECONDS", "2"))
        self.sandbox_url = os.getenv("BYTE_SANDBOX_URL", "").strip().rstrip("/")
        self.sandbox_request_timeout_seconds = float(os.getenv("BYTE_SANDBOX_REQUEST_TIMEOUT_SECONDS", "15"))
        self.sandbox_default_profile = os.getenv("BYTE_SANDBOX_DEFAULT_PROFILE", "default").strip() or "default"
        self.sandbox_max_files = int(os.getenv("BYTE_SANDBOX_MAX_FILES", "8"))
        self.sandbox_max_file_bytes = int(os.getenv("BYTE_SANDBOX_MAX_FILE_BYTES", "65536"))
        self.sandbox_max_stdin_bytes = int(os.getenv("BYTE_SANDBOX_MAX_STDIN_BYTES", "16384"))
        self.sandbox_max_args = int(os.getenv("BYTE_SANDBOX_MAX_ARGS", "32"))
        self.sandbox_compile_timeout_ms = int(os.getenv("BYTE_SANDBOX_COMPILE_TIMEOUT_MS", "10000"))
        self.sandbox_run_timeout_ms = int(os.getenv("BYTE_SANDBOX_RUN_TIMEOUT_MS", "3000"))
        self.sandbox_compile_cpu_time_ms = int(os.getenv("BYTE_SANDBOX_COMPILE_CPU_TIME_MS", "10000"))
        self.sandbox_run_cpu_time_ms = int(os.getenv("BYTE_SANDBOX_RUN_CPU_TIME_MS", "3000"))
        self.sandbox_compile_memory_limit = int(os.getenv("BYTE_SANDBOX_COMPILE_MEMORY_LIMIT", "536870912"))
        self.sandbox_run_memory_limit = int(os.getenv("BYTE_SANDBOX_RUN_MEMORY_LIMIT", "268435456"))
        self.sandbox_output_preview_chars = int(os.getenv("BYTE_SANDBOX_OUTPUT_PREVIEW_CHARS", "4096"))
        # Early exact-hit fast path: when an exact, reusable cache row already exists for a request
        # whose skipped preflight stages are provably no-ops, prepare returns a minimal payload and
        # the cached answer is served without paying the planning stages. Deterministic kill-switch.
        self.fast_exact_path_enabled = os.getenv("BYTE_FAST_EXACT_PATH", "1") == "1"
        # --- Byte Frontier layer modes (off|shadow|active; default shadow = decide + stamp, never
        # act). Each layer also honors its per-org opt-out column; activation needs both keys.
        # Pillar 3 round-2 layers (shadow-first; "active" is the only mutating mode).
        self.groundwire_mode = os.getenv("BYTE_GROUNDWIRE_MODE", "shadow").strip().lower() or "shadow"
        self.coprocessor_mode = os.getenv("BYTE_COPROCESSOR_MODE", "shadow").strip().lower() or "shadow"
        self.immune_mode = os.getenv("BYTE_IMMUNE_MODE", "shadow").strip().lower() or "shadow"
        self.lexicon_mode = os.getenv("BYTE_LEXICON_MODE", "shadow").strip().lower() or "shadow"
        # Salvage Not Regenerate: verified draft transmutation for gray-zone cache hits, cascade
        # escalations, failed-verification micro-patches, and speculative drafts.
        self.salvage_mode = os.getenv("BYTE_SALVAGE_MODE", "shadow").strip().lower() or "shadow"
        self.salvage_similarity_floor = float(os.getenv("BYTE_SALVAGE_SIMILARITY_FLOOR", "0.60"))
        self.salvage_min_draft_tokens = int(os.getenv("BYTE_SALVAGE_MIN_DRAFT_TOKENS", "24"))
        self.salvage_max_draft_tokens = int(os.getenv("BYTE_SALVAGE_MAX_DRAFT_TOKENS", "1600"))
        self.salvage_patch_budget_ratio = float(os.getenv("BYTE_SALVAGE_PATCH_BUDGET_RATIO", "0.45"))
        # Gateway-Virtual Toolspace: absorbed tool-result paging behind recall stubs + deferred
        # tool catalogs behind a virtual search tool, both served gateway-side.
        self.toolspace_mode = os.getenv("BYTE_TOOLSPACE_MODE", "shadow").strip().lower() or "shadow"
        self.toolspace_page_min_tokens = int(os.getenv("BYTE_TOOLSPACE_PAGE_MIN_TOKENS", "320"))
        self.toolspace_page_keep_recent = int(os.getenv("BYTE_TOOLSPACE_PAGE_KEEP_RECENT", "2"))
        self.toolspace_catalog_budget_tokens = int(os.getenv("BYTE_TOOLSPACE_CATALOG_BUDGET_TOKENS", "2400"))
        self.toolspace_catalog_keep_top = int(os.getenv("BYTE_TOOLSPACE_CATALOG_KEEP_TOP", "10"))
        self.toolspace_max_hops = int(os.getenv("BYTE_TOOLSPACE_MAX_HOPS", "3"))
        # Prefix Forge: prompt physical design for provider caches (canonical serialization,
        # change-frequency layout, the single mutation cost model, prefix-affinity scheduling).
        self.prefix_forge_mode = os.getenv("BYTE_PREFIX_FORGE_MODE", "shadow").strip().lower() or "shadow"
        self.prefix_forge_cache_discount = float(os.getenv("BYTE_PREFIX_FORGE_CACHE_DISCOUNT", "0.1"))
        # Loop Sentinel: trajectory health detection + the non-destructive intervention ladder +
        # turn-level model arbitrage for agentic episodes.
        self.loop_sentinel_mode = os.getenv("BYTE_LOOP_SENTINEL_MODE", "shadow").strip().lower() or "shadow"
        self.loop_sentinel_cycle_threshold = int(os.getenv("BYTE_LOOP_SENTINEL_CYCLE_THRESHOLD", "3"))
        self.loop_sentinel_error_streak = int(os.getenv("BYTE_LOOP_SENTINEL_ERROR_STREAK", "4"))
        self.loop_sentinel_episode_budget_tokens = int(os.getenv("BYTE_LOOP_SENTINEL_EPISODE_BUDGET_TOKENS", "0"))
        # Loop Short-Circuit: gateway-side continuation of agentic loops over deterministic
        # cached/virtual tool results (opt-in per request via metadata/header).
        self.loop_short_circuit_mode = os.getenv("BYTE_LOOP_SHORT_CIRCUIT_MODE", "shadow").strip().lower() or "shadow"
        self.loop_max_hops = int(os.getenv("BYTE_LOOP_MAX_HOPS", "3"))
        # Conversation Futures: speculative next-turn pre-generation under a daily budget,
        # served only through salvage verification.
        self.conversation_futures_mode = os.getenv("BYTE_CONVERSATION_FUTURES_MODE", "shadow").strip().lower() or "shadow"
        self.futures_daily_budget_usd = float(os.getenv("BYTE_FUTURES_DAILY_BUDGET_USD", "1.0"))
        # Run speculation inline with the request instead of as a background task. Deterministic
        # mode for tests and low-traffic deployments; default off (speculation never adds latency).
        self.futures_inline = os.getenv("BYTE_FUTURES_INLINE", "0") == "1"
        self.futures_min_transition_count = int(os.getenv("BYTE_FUTURES_MIN_TRANSITION_COUNT", "3"))
        self.futures_min_transition_share = float(os.getenv("BYTE_FUTURES_MIN_TRANSITION_SHARE", "0.5"))
        # Byte Exchange: calibrated EV bids + memoized per-work-class composition plans.
        self.exchange_mode = os.getenv("BYTE_EXCHANGE_MODE", "shadow").strip().lower() or "shadow"
        self.exchange_plan_ttl_seconds = int(os.getenv("BYTE_EXCHANGE_PLAN_TTL_SECONDS", "300"))
        self.exchange_latency_budget_ms = int(os.getenv("BYTE_EXCHANGE_LATENCY_BUDGET_MS", "150"))
        # Operator kill-switches (ceilings) for the work-graph family. Default ON (the layers are
        # org-controlled and run by default); setting an env to 0 forces the layer OFF for every
        # org -- optimization_flags() ANDs these into the snapshot. claim_level_cascade is the one
        # default-OFF env: it arms the claim-level escalation rung (a paid extra call), so the
        # operator must opt in explicitly (prod CloudFormation pins it to 1).
        self.work_graph_enabled = os.getenv("BYTE_WORK_GRAPH_ENABLED", "1") == "1"
        self.answer_change_detector_enabled = os.getenv("BYTE_ANSWER_CHANGE_DETECTOR_ENABLED", "1") == "1"
        self.claim_level_cascade_enabled = os.getenv("BYTE_CLAIM_LEVEL_CASCADE_ENABLED", "0") == "1"
        self.deterministic_verifier_enabled = os.getenv("BYTE_DETERMINISTIC_VERIFIER_ENABLED", "1") == "1"
        self.reasoning_governor_enabled = os.getenv("BYTE_REASONING_GOVERNOR_ENABLED", "1") == "1"
        self.typed_context_enabled = os.getenv("BYTE_TYPED_CONTEXT_ENABLED", "1") == "1"
        self.output_compiler_enabled = os.getenv("BYTE_OUTPUT_COMPILER_ENABLED", "1") == "1"
        self.provider_arbitrage_enabled = os.getenv("BYTE_PROVIDER_ARBITRAGE_ENABLED", "1") == "1"
        self.provider_arbitrage_min_savings_pct = max(0.0, min(1.0, float(os.getenv("BYTE_PROVIDER_ARBITRAGE_MIN_SAVINGS_PCT", "0.02"))))
        # Best-execution (viability) layer for arbitrage. Default ON, but byte-identical to today at
        # cold start: with no measured channel health every candidate scores at the conservative
        # parity prior and the never-worse gate refuses to move traffic onto an under-observed channel,
        # so the layer only ever *holds* the incumbent until a candidate has provably cleared the
        # observation floor on quality / latency / errors. The kill-switch reverts to price-only ranking.
        self.provider_arbitrage_viability_enabled = os.getenv("BYTE_PROVIDER_ARBITRAGE_VIABILITY_ENABLED", "1") == "1"
        self.provider_arbitrage_viability_floor = max(1, int(os.getenv("BYTE_PROVIDER_ARBITRAGE_VIABILITY_FLOOR", "20")))
        self.provider_arbitrage_latency_target_ms = max(1.0, float(os.getenv("BYTE_PROVIDER_ARBITRAGE_LATENCY_TARGET_MS", "1500")))
        self.stream_interceptor_enabled = os.getenv("BYTE_STREAM_INTERCEPTOR_ENABLED", "1") == "1"
        # Stream interceptor confirmation knobs. ``cancel`` closes the provider stream the moment the
        # interceptor decides to terminate, so the $-savings are real (the tokens we would have cut are
        # never billed); default ON and byte-identical because cancelling AFTER terminate emits no extra
        # bytes. ``stop_inject`` merges the interceptor's structural terminators into the payload ``stop[]``
        # so generation halts server-side; default ON and empty pre-stream so prose is unaffected.
        # ``lookahead_k`` is the bounded buffer depth; default 0 == pure pass-through (byte-identical).
        # ``redact`` (off|shadow|active) masks secret/PII spans in the emitted stream; default shadow logs
        # the redaction count without altering any byte.
        self.stream_interceptor_cancel = os.getenv("BYTE_STREAM_INTERCEPTOR_CANCEL", "1") == "1"
        self.stream_interceptor_stop_inject = os.getenv("BYTE_STREAM_INTERCEPTOR_STOP_INJECT", "1") == "1"
        self.stream_interceptor_lookahead_k = max(0, int(os.getenv("BYTE_STREAM_INTERCEPTOR_LOOKAHEAD_K", "0")))
        self.stream_interceptor_redact = os.getenv("BYTE_STREAM_INTERCEPTOR_REDACT", "shadow").strip().lower() or "shadow"
        self.prefix_immutability_enabled = os.getenv("BYTE_PREFIX_IMMUTABILITY_ENABLED", "1") == "1"
        self.token_economics_enabled = os.getenv("BYTE_TOKEN_ECONOMICS_ENABLED", "1") == "1"
        # Tool Result Cache binding. Default ON because its cold start is byte-identical to today: an
        # empty cache yields no hits, and the binding only changes the SHAPE of a hit (a proper
        # answered tool turn instead of a truncated system hint) so the model never re-issues a tool
        # call it already has the full result for. Kill-switch reverts to the legacy hint path. The
        # semantic (embedding) cache match mode is OFF by default (exact canonical-args match only).
        self.tool_cache_bind_enabled = os.getenv("BYTE_TOOL_CACHE_BIND_ENABLED", "1") == "1"
        self.tool_cache_semantic_mode = os.getenv("BYTE_TOOL_CACHE_SEMANTIC_MODE", "off").strip().lower() or "off"
        # Tool-call round-trips: forward tool defs to every adapter and surface tool_calls back to the
        # client. A tool-call turn legitimately carries empty text, so the gateway must not treat it as
        # an empty/failed response. Default on (correctness); kill-switch for safe rollback.
        self.tool_call_passthrough_enabled = os.getenv("BYTE_TOOL_CALL_PASSTHROUGH_ENABLED", "1") == "1"
        # Reasoning models spend output tokens on a hidden reasoning pass before any visible answer, so
        # a small client max_tokens (e.g. 5) can be fully consumed by reasoning and return EMPTY content.
        # When a reasoning model is pinned, the requested budget is floored to this many tokens so there
        # is room for both the reasoning and a real answer (the original request.max_tokens is recorded
        # for truncation honesty). Never lowers a budget; only raises a too-small one. 0 disables.
        self.reasoning_output_floor_tokens = max(0, int(os.getenv("BYTE_REASONING_OUTPUT_FLOOR_TOKENS", "512")))
        # Max accepted request-body size (bytes) for the gateway/control-plane. An over-size body is
        # rejected with 413 BEFORE it is buffered/parsed, so a giant or runaway payload can no longer
        # hang the worker (the BV-072 "200k payload hangs, no 413" repro). Default 8 MiB; 0 disables.
        self.max_request_body_bytes = max(0, int(os.getenv("BYTE_MAX_REQUEST_BODY_BYTES", str(8 * 1024 * 1024))))
        # Max tool definitions kept after semantic gating (the rest are dropped to cut schema
        # tokens and recover tool-selection accuracy). Default 6; raise for tool-heavy agents.
        self.tool_gate_max_k = max(1, int(os.getenv("BYTE_TOOL_GATE_MAX_K", "6")))
        # Agentic carve-out: when a request carries an explicit tools list and lets the model decide
        # (tool_choice in {None, auto, required}), every tool definition is preserved verbatim -- no
        # semantic gating, no schema compression, no cheap-first cascade probe. An agent that needs a
        # tool dropped by the gate silently loses the ability to call it, so correctness wins here.
        # Default on; set BYTE_AGENTIC_TOOL_CARVEOUT=0 to revert to the token-saving gate.
        self.agentic_tool_carveout_enabled = os.getenv("BYTE_AGENTIC_TOOL_CARVEOUT", "1") == "1"
        # MCP host + agentic execution. Both opt-in and independent: with these off the
        # gateway is a pure passthrough. When on (and the org has MCP servers), Byte hosts
        # those servers' tools, lets the model call them, executes the calls, and loops.
        self.mcp_aware_enabled = os.getenv("BYTE_MCP_AWARE_ENABLED", "0") == "1"
        self.agentic_exec_enabled = os.getenv("BYTE_AGENTIC_EXEC_ENABLED", "0") == "1"
        self.agentic_max_iterations = max(1, int(os.getenv("BYTE_AGENTIC_MAX_ITERATIONS", "8")))
        self.batch_routing_enabled = os.getenv("BYTE_BATCH_ROUTING_ENABLED", "1") == "1"
        self.self_consistency_enabled = os.getenv("BYTE_SELF_CONSISTENCY_ENABLED", "0") == "1"
        self.self_consistency_samples = max(2, min(int(os.getenv("BYTE_SELF_CONSISTENCY_SAMPLES", "3")), 7))
        self.self_consistency_confidence_threshold = max(0.0, min(1.0, float(os.getenv("BYTE_SELF_CONSISTENCY_CONFIDENCE_THRESHOLD", "0.7"))))
        # Difficulty floor below which the high-stakes tail is too cheap-to-resolve to fan out. Default
        # 0.0 == NEVER-WORSE: difficulty is not consulted (today's two-gate fire decision stands) until
        # an operator raises the floor. ``min_samples`` is the early-stop draw floor for the adaptive
        # mini-batch sampler (a single early sample can never short-circuit the vote).
        self.self_consistency_difficulty_floor = max(0.0, min(1.0, float(os.getenv("BYTE_SELF_CONSISTENCY_DIFFICULTY_FLOOR", "0.0"))))
        self.self_consistency_min_samples = max(2, int(os.getenv("BYTE_SELF_CONSISTENCY_MIN_SAMPLES", "2")))
        self.parallel_hedging_enabled = os.getenv("BYTE_PARALLEL_HEDGING_ENABLED", "0") == "1"
        self.semantic_cache_enabled = os.getenv("BYTE_SEMANTIC_CACHE_ENABLED", "1") == "1"
        self.semantic_cache_similarity_floor = max(0.5, min(1.0, float(os.getenv("BYTE_SEMANTIC_CACHE_SIMILARITY_FLOOR", "0.93"))))
        # Off-peak cross-request cache warmer. A scheduled batch job pre-warms each org's top-N stable
        # prefixes so the first real request of the day hits a warm provider cache. Writes-only, OpenAI-
        # compatible only, amortization/frequency gated, with an env kill-switch + per-org opt-out; a cold
        # org yields zero candidates, so default ON is never-worse. ``max_warm_tokens`` caps the warm-event
        # token estimate (the throwaway completion asks for <= 1 output token regardless).
        self.cache_warmer_enabled = os.getenv("BYTE_CACHE_WARMER_ENABLED", "1") == "1"
        self.cache_warmer_top_n = max(1, int(os.getenv("BYTE_CACHE_WARMER_TOP_N", "8")))
        self.cache_warmer_concurrency = max(1, int(os.getenv("BYTE_CACHE_WARMER_CONCURRENCY", "2")))
        self.cache_warmer_lookback_hours = max(1, int(os.getenv("BYTE_CACHE_WARMER_LOOKBACK_HOURS", "48")))
        self.cache_warmer_max_warm_tokens = max(1, int(os.getenv("BYTE_CACHE_WARMER_MAX_WARM_TOKENS", "1")))
        # Persistent L2 for the embedding cache (content-addressed, cross-org dedup). ``persist`` binds the
        # DB-backed store + warm-starts L1 from the hottest rows on boot; with it off the engine is the
        # pure in-process LRU exactly as today. ``read_through`` (default shadow OFF) controls whether an
        # L1 miss consults the store on the hot read path; warm-start alone already covers the win. A store
        # error never breaks the L1 fast path, so every setting here is never-worse.
        self.embed_cache_persist = os.getenv("BYTE_EMBED_CACHE_PERSIST", "1") == "1"
        self.embed_cache_cross_org = os.getenv("BYTE_EMBED_CACHE_CROSS_ORG", "1") == "1"
        self.embed_cache_warm_topk = max(0, int(os.getenv("BYTE_EMBED_CACHE_WARM_TOPK", "20000")))
        self.embed_cache_read_through = os.getenv("BYTE_EMBED_CACHE_READ_THROUGH", "0") == "1"
        # Default provider for the /v1/embeddings surface when no embeddings-capable connection is
        # found by adapter. Blank (default) => no env-default provider; the route still tries the
        # org's configured embeddings connection, then the local ONNX embedder, then returns the
        # OpenAI-shaped BYTE_EMBEDDINGS_NOT_CONFIGURED envelope exactly as today (never-worse).
        self.embeddings_default_provider = os.getenv("BYTE_EMBEDDINGS_DEFAULT_PROVIDER", "").strip()
        self.embeddings_max_batch = max(1, int(os.getenv("BYTE_EMBEDDINGS_MAX_BATCH", "2048")))
        # The local CPU embedder is opt-in: without an explicit ONNX path it stays OFF so the surface
        # never serves low-fidelity vectors from the heuristic fallback tokenizer.
        self.rag_embedder_path = os.getenv("BYTE_RAG_EMBEDDER_PATH", "").strip()
        # Device-token idempotent replay window. After the CLI's approve->consume mints a token, a
        # re-poll within this many seconds returns the SAME token again (so a dropped approve response
        # never costs the user their login). After the window the row purges its cipher and returns
        # the expired_token status exactly as before. 0 disables replay (today's behaviour).
        self.device_token_replay_seconds = max(0, int(os.getenv("BYTE_DEVICE_TOKEN_REPLAY_SECONDS", "120")))
        # In-memory idempotency-key TTL (seconds) for the create POSTs that accept an Idempotency-Key
        # header. Per-instance only (not shared across replicas); a replay within the window returns the
        # prior response instead of creating a duplicate. Absent header => today's behaviour.
        self.idempotency_ttl_seconds = max(1, int(os.getenv("BYTE_IDEMPOTENCY_TTL_SECONDS", "86400")))
        # Media pipeline (audio + video). All defaults are safe for an unchanged deploy:
        # the kill switch defaults to off in any environment unless explicitly enabled.
        self.media_pipeline_enabled = os.getenv("BYTE_MEDIA_PIPELINE_ENABLED", "0") == "1"
        # How long a chat request waits (server-side, 0.25s polls) for a referenced attachment
        # that is still extracting before failing LOUDLY with BYTE_ATTACHMENT_NOT_READY (409 /
        # SSE error). Failed or missing attachments never wait -- they raise immediately.
        self.attachment_ready_timeout_seconds = max(0.0, float(os.getenv("BYTE_ATTACHMENT_READY_TIMEOUT_SECONDS", "8.0")))
        # Deployment-wide media default. With the kill switch on, this makes an org that has not set a
        # per-org override run the pipeline by default (opt-out per-org). Default off (never-worse): media
        # stays feature-flag gated unless an operator turns this on for a media-focused deployment.
        self.media_override_bootstrap = os.getenv("BYTE_MEDIA_OVERRIDE_BOOTSTRAP", "0") == "1"
        # Within-request media coalescing (image / video-frame dedup). Default ON because its cold path is
        # byte-identical to today: a turn with <2 tiles, an order-sensitive intent, or no redundant tile
        # is a no-op. Shadow (default OFF) computes + measures the saving without reassigning the staged
        # lists; active drops provably-redundant tiles before the provider call. ``phash_k``/``dhash_k``
        # are the Hamming near-duplicate thresholds (both must match for a near-drop).
        self.multimodal_coalesce_enabled = os.getenv("BYTE_MULTIMODAL_COALESCE_ENABLED", "1") == "1"
        self.multimodal_coalesce_shadow = os.getenv("BYTE_MULTIMODAL_COALESCE_SHADOW", "0") == "1"
        self.multimodal_coalesce_phash_k = max(0, int(os.getenv("BYTE_MULTIMODAL_COALESCE_PHASH_K", "4")))
        self.multimodal_coalesce_dhash_k = max(0, int(os.getenv("BYTE_MULTIMODAL_COALESCE_DHASH_K", "4")))
        self.av_probe_rate = max(0.0, min(1.0, float(os.getenv("BYTE_AV_PROBE_RATE", "0.02"))))
        self.av_probe_max_concurrency = max(1, int(os.getenv("BYTE_AV_PROBE_MAX_CONCURRENCY", "1")))
        self.av_provider_arbitrage_enabled = os.getenv("BYTE_AV_PROVIDER_ARBITRAGE_ENABLED", "1") == "1"
        self.av_frame_rel_floor = max(0.0, min(1.0, float(os.getenv("BYTE_AV_FRAME_REL_FLOOR", "0.78"))))
        self.av_accuracy_floor = float(os.getenv("BYTE_AV_ACCURACY_FLOOR", "-0.05"))
        self.av_require_both_wins = os.getenv("BYTE_AV_REQUIRE_BOTH_WINS", "1") == "1"
        self.av_judge_alias = os.getenv("BYTE_AV_JUDGE_ALIAS", "byte_judge_cheap").strip()
        self.media_cache_ttl_seconds = max(60, int(os.getenv("BYTE_MEDIA_CACHE_TTL_SECONDS", "2592000")))
        self.media_fingerprint_algo = os.getenv("BYTE_MEDIA_FINGERPRINT_ALGO", "blake3").strip().lower() or "blake3"
        self.voice_silence_dbfs = float(os.getenv("BYTE_VOICE_SILENCE_DBFS", "-38"))
        self.voice_silence_min_gap_ms = max(0, int(os.getenv("BYTE_VOICE_SILENCE_MIN_GAP_MS", "350")))
        self.voice_segment_seconds = max(5, int(os.getenv("BYTE_VOICE_SEGMENT_SECONDS", "30")))
        self.voice_conf_tau_1 = max(0.0, min(1.0, float(os.getenv("BYTE_VOICE_CONF_TAU_1", "0.78"))))
        self.voice_conf_tau_2 = max(0.0, min(1.0, float(os.getenv("BYTE_VOICE_CONF_TAU_2", "0.72"))))
        self.voice_long_form_seconds = max(30, int(os.getenv("BYTE_VOICE_LONG_FORM_SECONDS", "180")))
        self.video_keyframe_interval = max(0.5, float(os.getenv("BYTE_VIDEO_KEYFRAME_INTERVAL", "2.0")))
        self.video_keyframes_per_scene_max = max(1, int(os.getenv("BYTE_VIDEO_KEYFRAMES_PER_SCENE_MAX", "4")))
        self.video_chapter_min_seconds = max(5, int(os.getenv("BYTE_VIDEO_CHAPTER_MIN_SECONDS", "20")))
        self.video_token_compactor_target = max(512, int(os.getenv("BYTE_VIDEO_TOKEN_COMPACTOR_TARGET", "4096")))
        self.video_provider_priority = [
            value.strip()
            for value in os.getenv(
                "BYTE_VIDEO_PROVIDER_PRIORITY",
                "byte_generative,byte_compatible,byte_messages,byte_reasoning",
            ).split(",")
            if value.strip()
        ]
        self.video_max_frames_per_request = max(1, int(os.getenv("BYTE_VIDEO_MAX_FRAMES_PER_REQUEST", "6")))
        self.video_gop_clip_max_seconds = max(5, int(os.getenv("BYTE_VIDEO_GOP_CLIP_MAX_SECONDS", "30")))
        # Byte Agent Workload Planner (BAWP) for `bytevion plan`. Default OFF: with it off the plan
        # endpoints 404 ("feature-off") and production behaviour is byte-for-byte today. The plan-only
        # path mutates no live traffic (a dry-run route + a triad projection per node, no execute_chat);
        # only `plan --execute` runs the signed plan, reusing the normal execute_chat path. Enable
        # per-deployment after review.
        self.workload_planner_enabled = os.getenv("BYTE_WORKLOAD_PLANNER", "0").strip().lower() in {"1", "true", "on", "yes"}
        # Per-(org, work_class_hash) ByteTriadLedger sample floor below which a node falls back from the
        # calibrated average to the cold estimate_triad_decision projection (labelled `estimated`).
        self.workload_planner_evidence_floor = max(1, int(os.getenv("BYTE_WORKLOAD_PLANNER_EVIDENCE_FLOOR", "5")))
        # Turn-level run RECORDER (F-proof). ON by default: the recorder tees the agent<->LLM I/O of an
        # agentic session into an encrypted run bundle so `bytevion run-diff` can replay it. The tee is
        # NON-BLOCKING (deltas are buffered after they reach the client and flushed after the turn
        # closes), so it never perturbs TTFT or inter-token timing. The env flag is the operator
        # ceiling; each org can opt out via byte_optimization_settings.run_recorder_enabled. A retention
        # cap bounds storage by keeping only the most recent N bundles per org (older ones are pruned).
        self.run_recorder_enabled = os.getenv("BYTE_RUN_RECORDER", "1").strip().lower() in {"1", "true", "on", "yes"}
        self.run_recorder_retention_bundles = max(1, int(os.getenv("BYTE_RUN_RECORDER_RETENTION_BUNDLES", "200")))
        # Default N-sample replicate count for a `run-diff` counterfactual replay (each replicate is a
        # full re-run of every turn through the candidate config; CIs come from these replicates).
        self.run_diff_samples = max(1, min(int(os.getenv("BYTE_RUN_DIFF_SAMPLES", "3")), 10))
        # Versioned org-constrained BASELINE engine (Wave 1, savings = proof). The savings/proof ledger
        # is always-on (calc/proof); these only tune the counterfactual baseline + confidence labelling,
        # never a route decision. Per-(org, work_class_hash) evidence floor below which the baseline
        # mixture P(r) cannot be estimated from history and the engine falls back to the cold-start
        # degenerate single priciest enabled+verified model (confidence=cold).
        self.baseline_min_evidence_n = max(1, int(os.getenv("BYTE_BASELINE_MIN_EVIDENCE_N", "5")))
        # Per-(org, work_class_hash) ByteTriadLedger actuals floor for the savings CONFIDENCE label to be
        # promoted to `calibrated`/`sampled` (reuses byte_prove.MIN_PROOF_N semantics). Below it the
        # label is `estimated`. LOG-ONLY for routing; it only labels savings + later gates the
        # value-share rider.
        self.savings_confidence_min_evidence_n = max(1, int(os.getenv("BYTE_SAVINGS_CONFIDENCE_MIN_EVIDENCE_N", "5")))
        # A confidence calibration older than this many days is treated as STALE (the calibrated sample
        # exists but is no longer trustworthy); the savings stay recorded but the label degrades.
        self.savings_calibration_stale_after_days = max(1, int(os.getenv("BYTE_SAVINGS_CALIBRATION_STALE_AFTER_DAYS", "30")))
        # Default INVOICE currency for the BCU/REVENUE ledger (Wave 2). Per-request customer_bill is stamped
        # with this; INR (paise integer minor units) is the default, international currencies supported. The
        # provider-COST currency (USD) stays separate on each request.
        self.billing_currency_default = (os.getenv("BYTE_BILLING_CURRENCY_DEFAULT", "INR").strip().upper() or "INR")
        # --- Wave 3: Razorpay charging (GATED INERT) -------------------------------------------------
        # The calc/record/proof ledgers are ALWAYS-ON; only the CHARGING side (creating Razorpay
        # customers/subscriptions/invoices + assembling+collecting) is gated. Charging requires BOTH the
        # kill-switch ``BYTE_BILLING_ENABLED=1`` AND a configured key pair; absent either, every Razorpay
        # call is inert (the client never makes a network call) and the test-mode rzp_test_* default stands.
        self.billing_enabled = os.getenv("BYTE_BILLING_ENABLED", "0").strip().lower() in {"1", "true", "on", "yes"}
        self.razorpay_key_id = os.getenv("RAZORPAY_KEY_ID", "").strip()
        self.razorpay_key_secret = os.getenv("RAZORPAY_KEY_SECRET", "").strip()
        self.razorpay_webhook_secret = os.getenv("RAZORPAY_WEBHOOK_SECRET", "").strip()
        # Procurement spread for MANAGED provider mode (a Decimal fraction applied per request to Byte's
        # supplier cost, recorded as premium_micro_usd). Reuses the long-dead ``margin_pct`` so a managed
        # invoice = pass_through + premium + bcu_fee. BYOK ignores it (pass_through = premium = 0).
        self.managed_margin_pct = max(0.0, float(os.getenv("BYTE_MANAGED_MARGIN_PCT", os.getenv("BYTE_MARGIN_PCT", "0.20"))))
        # Value-share rider (a discount-style rider on PROVEN savings, gated on confidence). ``rate`` is the
        # share of qualified savings (memo 5-15%, default 0.10); ``monthly_cap_usd`` is a SOFT per-org-per-
        # month ceiling (minor overshoot acceptable for a discount rider; 0 == uncapped). The confidence
        # FLOOR below which a request's savings does NOT qualify for the rider (sampled-or-verified): a
        # request only feeds the rider when savings_eligible AND its confidence_state clears the floor.
        self.value_share_rate = max(0.0, min(1.0, float(os.getenv("BYTE_VALUE_SHARE_RATE", "0.10"))))
        self.value_share_monthly_cap_usd = max(0.0, float(os.getenv("BYTE_VALUE_SHARE_MONTHLY_CAP_USD", "0")))
        self.value_share_confidence_floor = (os.getenv("BYTE_VALUE_SHARE_CONFIDENCE_FLOOR", "sampled").strip().lower() or "sampled")


@lru_cache
def get_settings() -> Settings:
    return Settings()
