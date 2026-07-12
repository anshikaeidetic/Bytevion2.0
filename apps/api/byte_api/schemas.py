from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator


class EndpointCreate(BaseModel):
    label: str = Field(min_length=2, max_length=160)
    endpoint_url: str = Field(min_length=8)
    secret_key: str = Field(min_length=1)
    adapter_profile: str = 'byte_adapter'

class EndpointOut(BaseModel):
    id: int
    label: str
    adapter_profile: str
    status: str
    secret_last4: str
    created_at: str

class AliasCreate(BaseModel):
    endpoint_id: int
    alias: str = Field(min_length=1, max_length=120)
    model_ref: str = Field(min_length=1)
    input_price_per_million: float = 0.0
    output_price_per_million: float = 0.0

class AliasOut(BaseModel):
    id: int
    endpoint_id: int
    alias: str
    enabled: bool
    input_price_per_million: float
    output_price_per_million: float
    created_at: str

class KeyCreate(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    harness: str = Field(min_length=1, max_length=80)
    model_alias: str = Field(min_length=1, max_length=120)
    principal_id: str = Field(default="", max_length=36)
    team_id: str = Field(default="", max_length=36)
    cost_center_id: str = Field(default="", max_length=36)
    key_type: Literal["person", "service"] = "person"

class KeyRotate(BaseModel):
    pass

class KeyOut(BaseModel):
    id: int
    name: str
    key_prefix: str
    harness: str
    model_alias: str
    principal_id: str = ""
    team_id: str = ""
    cost_center_id: str = ""
    key_type: str = "person"
    active: bool
    last_used_at: str | None = None
    expires_at: str | None = None
    created_at: str

class KeyCreateOut(BaseModel):
    key: str
    record: KeyOut

def _parse_inline_image_ref(url: str) -> dict[str, Any] | None:
    """Parse an OpenAI-style image reference into a provider-agnostic descriptor.

    Accepts data URLs (`data:image/png;base64,...`) and remote URLs. Returns a
    `{"b64", "media_type"}` or `{"url"}` dict, or None when the reference is unusable.
    """
    url = (url or '').strip()
    if not url:
        return None
    if url.startswith('data:'):
        header, _, data = url.partition(',')
        if not data or ';base64' not in header:
            return None
        media_type = header[5:].split(';', 1)[0] or 'image/jpeg'
        return {'b64': data, 'media_type': media_type}
    if url.startswith(('http://', 'https://')):
        return {'url': url}
    return None

class ByteMessage(BaseModel):
    role: Literal['system', 'developer', 'user', 'assistant', 'tool', 'function']
    content: str | list[dict[str, Any]] | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    name: str | None = None
    _byte_images: list[dict[str, Any]] = PrivateAttr(default_factory=list)
    _byte_original_content: list[dict[str, Any]] | None = PrivateAttr(default=None)
    _byte_extra_blocks: list[dict[str, Any]] = PrivateAttr(default_factory=list)

    @model_validator(mode='after')
    def _flatten_multimodal_content(self) -> ByteMessage:
        if not isinstance(self.content, list):
            return self
        self._byte_original_content = [dict(item) if isinstance(item, dict) else item for item in self.content]
        texts: list[str] = []
        images: list[dict[str, Any]] = []
        extra: list[dict[str, Any]] = []
        for part in self.content:
            if isinstance(part, str):
                texts.append(part)
                continue
            if not isinstance(part, dict):
                continue
            kind = str(part.get('type') or '')
            if kind in {'text', 'input_text'}:
                texts.append(str(part.get('text') or ''))
            elif kind in {'image_url', 'input_image'}:
                ref = part.get('image_url')
                ref_url = ref.get('url') if isinstance(ref, dict) else ref
                parsed = _parse_inline_image_ref(str(ref_url or ''))
                if parsed:
                    images.append(parsed)
            elif kind == 'image':
                source = part.get('source')
                if isinstance(source, dict):
                    source_type = str(source.get('type') or '')
                    if source_type == 'base64' and source.get('data'):
                        images.append({'b64': str(source['data']), 'media_type': str(source.get('media_type') or 'image/jpeg')})
                    elif source_type == 'url':
                        parsed = _parse_inline_image_ref(str(source.get('url') or ''))
                        if parsed:
                            images.append(parsed)
            else:
                extra.append(part)
                inner = part.get('content') if kind == 'tool_result' else None
                if isinstance(inner, str):
                    texts.append(inner)
                elif isinstance(inner, list):
                    for sub in inner:
                        if isinstance(sub, dict) and sub.get('type') == 'text':
                            texts.append(str(sub.get('text') or ''))
        self.content = '\n'.join(text for text in texts if text).strip()
        self._byte_images = images
        self._byte_extra_blocks = extra
        return self

class AttachmentOut(BaseModel):
    id: str
    filename: str
    mime_type: str
    file_kind: str
    size_bytes: int
    status: str
    error_code: str
    token_estimate: int
    section_count: int
    created_at: str | None = None

class ChatRequest(BaseModel):
    model_config = ConfigDict(extra='allow')
    model: str
    messages: list[ByteMessage] = Field(min_length=1)
    temperature: float | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    stream: bool | None = None
    top_p: float | None = None
    top_k: int | None = None
    stop: str | list[str] | None = None
    response_format: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    parallel_tool_calls: bool | None = None
    seed: int | None = None
    n: int | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    logprobs: bool | None = None
    top_logprobs: int | None = None
    reasoning_effort: str | None = None
    verbosity: str | None = None
    thinking: dict[str, Any] | None = None
    modalities: list[str] | None = None
    audio: dict[str, Any] | None = None
    prediction: dict[str, Any] | str | None = None
    service_tier: str | None = None
    stream_options: dict[str, Any] | None = None
    user: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    store: bool | None = None
    attachment_ids: list[str] = Field(default_factory=list)

    @model_validator(mode='after')
    def _validate_messages_and_token_alias(self) -> ChatRequest:
        if self.max_tokens is None and self.max_completion_tokens is not None:
            self.max_tokens = self.max_completion_tokens
        if self.n is not None and self.n < 1:
            raise ValueError('BYTE_INVALID_COMPLETION_COUNT')
        if not any(message.role in {'user', 'tool'} for message in self.messages):
            raise ValueError('BYTE_MESSAGES_NO_USER_TURN')
        return self

class ChatCompleteOut(BaseModel):
    content: str
    byte: dict[str, Any]

class RequestOut(BaseModel):
    id: int
    surface: str
    alias: str
    selected_alias: str = ''
    status: str
    error_code: str = ''
    latency_ms: int
    ttft_ms: int = 0
    provider_latency_ms: int = 0
    byte_overhead_ms: int = 0
    tokens_in: int
    tokens_out: int
    cost_usd: float
    raw_cost_usd: float = 0.0
    byte_cost_usd: float = 0.0
    savings_usd: float = 0.0
    cost_reduction_pct: float = 0.0
    measurement_basis: str = 'none'
    usage_source: str = 'usage_untrusted'
    quality_gate_state: str = 'not_measured'
    quality_result: str = 'not_measured'
    method_ids: list[str] = Field(default_factory=list)
    method_family: str = 'exact_endpoint'
    opportunity_state: str = 'no_safe_opportunity'
    no_opportunity_reason: str = ''
    attribution: dict[str, Any] = Field(default_factory=dict)
    baseline_alias: str = ''
    byte_alias: str = ''
    endpoint_identity: str = ''
    endpoint_identity_match: bool = True
    harness: str = ''
    provider_call_skipped: bool = False
    physical_input_tokens_removed: int = 0
    cache_skipped_input_tokens: int = 0
    cache_skipped_output_tokens: int = 0
    provider_cached_input_tokens: int = 0
    provider_cache_write_input_tokens: int = 0
    provider_cached_discount_usd: float = 0.0
    cache_layer: str = 'miss'
    coalesced_requests: int = 0
    price_snapshot_id: str = ''
    pricing_status: str = 'pending'
    input_price_per_million: float = 0.0
    output_price_per_million: float = 0.0
    billing_currency: str = 'USD'
    batch_job_id: str = ''
    stage_timings_ms: dict[str, float] = Field(default_factory=dict)
    optimization_layers: list[dict[str, Any]] = Field(default_factory=list)
    forensics: dict[str, Any] = Field(default_factory=dict)
    created_at: str

class WorkflowRunOut(BaseModel):
    id: int
    workflow_key: str
    status: str
    summary: dict[str, Any]
    created_at: str
