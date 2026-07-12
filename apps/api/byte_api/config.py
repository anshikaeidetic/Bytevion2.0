from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path


class Settings:

    def __init__(self) -> None:
        self.database_url = os.getenv('BYTE_DATABASE_URL', 'sqlite+aiosqlite:///./byte_runtime.db')
        self.environment = os.getenv('BYTE_ENV', 'development').strip().lower() or 'development'
        production = self.environment in {'prod', 'production'}
        self.secret = os.getenv('BYTE_SECRET', 'byte-development-secret-change-me')
        if production and self.secret == 'byte-development-secret-change-me':
            raise RuntimeError('BYTE_SECRET_REQUIRED')
        self.require_auth = os.getenv('BYTE_REQUIRE_AUTH', '1' if production else '0') == '1'
        self.signup_disabled = os.getenv('BYTE_SIGNUP_DISABLED', '0') == '1'
        self.access_token_expire_minutes = int(os.getenv('BYTE_ACCESS_TOKEN_EXPIRE_MINUTES', '15'))
        self.refresh_token_expire_days = int(os.getenv('BYTE_REFRESH_TOKEN_EXPIRE_DAYS', '7'))
        self.cookie_secure = os.getenv('BYTE_COOKIE_SECURE', str(int(production))) == '1'
        self.cookie_domain = os.getenv('BYTE_COOKIE_DOMAIN', '').strip() or None
        self.google_client_id = os.getenv('BYTE_GOOGLE_CLIENT_ID', '').strip()
        self.google_client_secret = os.getenv('BYTE_GOOGLE_CLIENT_SECRET', '').strip()
        self.google_redirect_uri = os.getenv('BYTE_GOOGLE_REDIRECT_URI', '').strip()
        self.mfa_issuer = os.getenv('BYTE_MFA_ISSUER', 'Byte').strip() or 'Byte'
        self.provider_cached_input_price_ratio = max(0.0, min(1.0, float(os.getenv('BYTE_PROVIDER_CACHED_INPUT_PRICE_RATIO', '0.5'))))
        self.api_url = os.getenv('BYTE_API_URL', os.getenv('NEXT_PUBLIC_BYTE_API_URL', 'http://127.0.0.1:8010')).strip().rstrip('/')
        self.gateway_url = os.getenv('BYTE_GATEWAY_URL', 'http://127.0.0.1:8090')
        self.model_gateway_override_enabled = bool(os.getenv('BYTE_MODEL_GATEWAY_URL') or os.getenv('BYTE_MODEL_GATEWAY_COMPATIBLE_URL'))
        self.model_gateway_url = os.getenv('BYTE_MODEL_GATEWAY_URL', f'{self.api_url}/api/v1/model-gateway').strip().rstrip('/')
        self.model_gateway_compatible_url = os.getenv('BYTE_MODEL_GATEWAY_COMPATIBLE_URL', self.model_gateway_url).strip().rstrip('/')
        self.gateway_bin = os.getenv('BYTE_GATEWAY_BIN', str(Path('engines/byte-gateway/byte-gateway.exe')))
        self.gateway_host = os.getenv('BYTE_GATEWAY_HOST', '127.0.0.1')
        self.gateway_port = int(os.getenv('BYTE_GATEWAY_PORT', '8090'))
        self.enable_sidecar_supervision = os.getenv('BYTE_SUPERVISE_GATEWAY', '1') == '1'
        self.request_timeout_seconds = float(os.getenv('BYTE_REQUEST_TIMEOUT_SECONDS', '60'))
        self.cors_origins = [value.strip() for value in os.getenv('BYTE_WEB_ORIGIN', 'http://127.0.0.1:3000').split(',') if value.strip()]
        self.web_app_url = os.getenv('BYTE_WEB_APP_URL', '').strip().rstrip('/') or (self.cors_origins[0] if self.cors_origins else '')
        self.hsts_enabled = os.getenv('BYTE_HSTS_ENABLED', str(int(production))) == '1'
        self.max_request_body_bytes = max(0, int(os.getenv('BYTE_MAX_REQUEST_BODY_BYTES', str(8 * 1024 * 1024))))
        self.embed_cache_persist = os.getenv('BYTE_EMBED_CACHE_PERSIST', '1') == '1'
        self.embed_cache_warm_topk = max(0, int(os.getenv('BYTE_EMBED_CACHE_WARM_TOPK', '20000')))
        self.embed_cache_read_through = os.getenv('BYTE_EMBED_CACHE_READ_THROUGH', '0') == '1'
        self.embeddings_default_provider = os.getenv('BYTE_EMBEDDINGS_DEFAULT_PROVIDER', '').strip()
        self.embeddings_max_batch = max(1, int(os.getenv('BYTE_EMBEDDINGS_MAX_BATCH', '2048')))
        self.rag_embedder_path = os.getenv('BYTE_RAG_EMBEDDER_PATH', '').strip()
        self.idempotency_ttl_seconds = max(1, int(os.getenv('BYTE_IDEMPOTENCY_TTL_SECONDS', '86400')))
        self.media_pipeline_enabled = os.getenv('BYTE_MEDIA_PIPELINE_ENABLED', '1') == '1'
        self.attachment_ready_timeout_seconds = max(0.0, float(os.getenv('BYTE_ATTACHMENT_READY_TIMEOUT_SECONDS', '8.0')))
        self.video_keyframes_per_scene_max = max(1, int(os.getenv('BYTE_VIDEO_KEYFRAMES_PER_SCENE_MAX', '4')))
        self.video_chapter_min_seconds = max(5, int(os.getenv('BYTE_VIDEO_CHAPTER_MIN_SECONDS', '20')))
        self.run_recorder_enabled = os.getenv('BYTE_RUN_RECORDER', '0').strip().lower() in {'1', 'true', 'on', 'yes'}
        self.run_recorder_retention_bundles = max(1, int(os.getenv('BYTE_RUN_RECORDER_RETENTION_BUNDLES', '200')))
        self.billing_currency_default = os.getenv('BYTE_BILLING_CURRENCY_DEFAULT', 'INR').strip().upper() or 'INR'
        self.billing_enabled = os.getenv('BYTE_BILLING_ENABLED', '0') == '1'
        self.razorpay_key_id = os.getenv('RAZORPAY_KEY_ID', '').strip()
        self.razorpay_key_secret = os.getenv('RAZORPAY_KEY_SECRET', '').strip()
        self.razorpay_webhook_secret = os.getenv('RAZORPAY_WEBHOOK_SECRET', '').strip()

@lru_cache
def get_settings() -> Settings:
    return Settings()
