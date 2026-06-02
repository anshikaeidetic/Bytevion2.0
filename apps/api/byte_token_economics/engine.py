from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TokenEconomicsResult:
    status: str
    strategy: str
    prefill_tokens: int
    predicted_tokens: int
    estimated_input_cost_ratio: float
    estimated_output_cost_ratio: float
    estimated_savings_pct: float


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(item.get("text") or "") for item in content if isinstance(item, dict))
    return str(content or "")


def _approx_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def _detect_expected_format(messages: list[dict[str, Any]], intent_class: str, has_response_format: bool) -> str:
    if has_response_format:
        return "json"
    prompt = "\n".join(_message_text(m) for m in messages if str(m.get("role") or "") != "system")
    lowered = prompt.lower()
    if any(term in lowered for term in ("json", "return as json", "json format", "json object", "json response")):
        return "json"
    if intent_class in ("code_edit", "code_example"):
        return "code"
    system_text = "\n".join(_message_text(m) for m in messages if str(m.get("role") or "") == "system").lower()
    if "json" in system_text or "respond with json" in system_text:
        return "json"
    if any(term in lowered for term in ("```", "write a function", "implement", "code")):
        return "code"
    if intent_class == "structured_output":
        return "structured"
    return "text"


def _build_json_prefill() -> str:
    return "{"


def _build_code_prefill(messages: list[dict[str, Any]]) -> str:
    prompt = "\n".join(_message_text(m) for m in messages if str(m.get("role") or "") == "user")
    lang_match = re.search(r"```(\w+)", prompt)
    if lang_match:
        return f"```{lang_match.group(1)}\n"
    lowered = prompt.lower()
    if "python" in lowered or "def " in lowered:
        return "```python\n"
    if "javascript" in lowered or "typescript" in lowered or "function " in lowered:
        return "```typescript\n"
    if "rust" in lowered or "fn " in lowered:
        return "```rust\n"
    if "go" in lowered or "func " in lowered:
        return "```go\n"
    return "```\n"


def _build_structured_prefill() -> str:
    return "**"


def _build_prediction_content(messages: list[dict[str, Any]], intent_class: str) -> str:
    assistant_messages = [
        m for m in messages
        if str(m.get("role") or "") == "assistant"
    ]
    if not assistant_messages:
        return ""

    last_assistant = _message_text(assistant_messages[-1])
    if not last_assistant or len(last_assistant) < 60:
        return ""

    if intent_class in ("code_edit", "code_example"):
        code_blocks = re.findall(r"```\w*\n(.*?)```", last_assistant, re.DOTALL)
        if code_blocks:
            largest = max(code_blocks, key=len)
            return largest[:8000]

    return last_assistant[:8000]


def compute_token_economics(
    messages: list[dict[str, Any]],
    *,
    adapter_profile: str = "",
    capability: dict[str, Any] | None = None,
    intent_class: str = "",
    preset: str = "balanced",
    has_response_format: bool = False,
) -> TokenEconomicsResult:
    capability = capability or {}

    supports_prefill = capability.get("family") == "messages"
    supports_prediction = capability.get("supports_prediction", False)

    if not supports_prefill and not supports_prediction:
        return TokenEconomicsResult(
            status="unsupported",
            strategy="none",
            prefill_tokens=0,
            predicted_tokens=0,
            estimated_input_cost_ratio=1.0,
            estimated_output_cost_ratio=1.0,
            estimated_savings_pct=0.0,
        )

    if intent_class == "full_generation" and preset != "max_savings":
        return TokenEconomicsResult(
            status="protected",
            strategy="none",
            prefill_tokens=0,
            predicted_tokens=0,
            estimated_input_cost_ratio=1.0,
            estimated_output_cost_ratio=1.0,
            estimated_savings_pct=0.0,
        )

    expected_format = _detect_expected_format(messages, intent_class, has_response_format)

    if supports_prefill:
        return _compute_prefill_strategy(messages, expected_format)

    if supports_prediction:
        if has_response_format:
            # Predicted Outputs cannot coexist with response_format on OpenAI; the prefill path
            # already handles structured output, so just skip prediction here.
            return TokenEconomicsResult(
                status="response_format_conflict",
                strategy="none",
                prefill_tokens=0,
                predicted_tokens=0,
                estimated_input_cost_ratio=1.0,
                estimated_output_cost_ratio=1.0,
                estimated_savings_pct=0.0,
            )
        return _compute_prediction_strategy(messages, intent_class)

    return TokenEconomicsResult(
        status="no_strategy",
        strategy="none",
        prefill_tokens=0,
        predicted_tokens=0,
        estimated_input_cost_ratio=1.0,
        estimated_output_cost_ratio=1.0,
        estimated_savings_pct=0.0,
    )


def _compute_prefill_strategy(
    messages: list[dict[str, Any]],
    expected_format: str,
) -> TokenEconomicsResult:
    if expected_format == "json":
        prefill = _build_json_prefill()
    elif expected_format == "code":
        prefill = _build_code_prefill(messages)
    elif expected_format == "structured":
        prefill = _build_structured_prefill()
    else:
        return TokenEconomicsResult(
            status="no_eligible_format",
            strategy="none",
            prefill_tokens=0,
            predicted_tokens=0,
            estimated_input_cost_ratio=1.0,
            estimated_output_cost_ratio=1.0,
            estimated_savings_pct=0.0,
        )

    prefill_tokens = _approx_tokens(prefill)
    return TokenEconomicsResult(
        status="prefill_ready",
        strategy="assistant_prefill",
        prefill_tokens=prefill_tokens,
        predicted_tokens=0,
        estimated_input_cost_ratio=0.2,
        estimated_output_cost_ratio=1.0,
        estimated_savings_pct=0.0,
    )


def _compute_prediction_strategy(
    messages: list[dict[str, Any]],
    intent_class: str,
) -> TokenEconomicsResult:
    prediction_content = _build_prediction_content(messages, intent_class)
    if not prediction_content:
        return TokenEconomicsResult(
            status="no_prediction_source",
            strategy="none",
            prefill_tokens=0,
            predicted_tokens=0,
            estimated_input_cost_ratio=1.0,
            estimated_output_cost_ratio=1.0,
            estimated_savings_pct=0.0,
        )

    predicted_tokens = _approx_tokens(prediction_content)
    return TokenEconomicsResult(
        status="prediction_ready",
        strategy="prediction_injection",
        prefill_tokens=0,
        predicted_tokens=predicted_tokens,
        estimated_input_cost_ratio=1.0,
        estimated_output_cost_ratio=0.0625,
        estimated_savings_pct=0.0,
    )


def inject_prefill(
    messages: list[dict[str, Any]],
    result: TokenEconomicsResult,
    expected_format: str,
) -> list[dict[str, Any]]:
    if result.status != "prefill_ready" or result.strategy != "assistant_prefill":
        return messages

    if expected_format == "json":
        prefill = _build_json_prefill()
    elif expected_format == "code":
        prefill = _build_code_prefill(messages)
    elif expected_format == "structured":
        prefill = _build_structured_prefill()
    else:
        return messages

    injected = list(messages)
    injected.append({"role": "assistant", "content": prefill})
    return injected


def inject_prediction(
    payload: dict[str, Any],
    result: TokenEconomicsResult,
    messages: list[dict[str, Any]],
    intent_class: str,
) -> dict[str, Any]:
    if result.status != "prediction_ready" or result.strategy != "prediction_injection":
        return payload
    if "response_format" in payload:
        return payload

    prediction_content = _build_prediction_content(messages, intent_class)
    if not prediction_content:
        return payload

    next_payload = dict(payload)
    next_payload["prediction"] = {"type": "content", "content": prediction_content}
    return next_payload


def token_economics_metrics(result: TokenEconomicsResult) -> dict[str, Any]:
    return {
        "status": result.status,
        "strategy": result.strategy,
        "prefill_tokens": result.prefill_tokens,
        "predicted_tokens": result.predicted_tokens,
        "estimated_input_cost_ratio": result.estimated_input_cost_ratio,
        "estimated_output_cost_ratio": result.estimated_output_cost_ratio,
        "estimated_savings_pct": result.estimated_savings_pct,
    }
