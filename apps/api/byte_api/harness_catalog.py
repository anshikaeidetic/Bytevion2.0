from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Literal

HarnessProtocol = Literal["chat", "messages"]
NativeHarnessProtocol = Literal["openai", "anthropic"]


@dataclass(frozen=True, slots=True)
class HarnessDefinition:
    key: str
    title: str
    protocol: HarnessProtocol
    file_name: str
    content_type: str
    instructions: tuple[str, ...]
    template: str


_OPENAI_ENV = "OPENAI_BASE_URL={base_url}/v1\nOPENAI_API_KEY={api_key}\nOPENAI_MODEL={model}\n"
_ANTHROPIC_ENV = "ANTHROPIC_BASE_URL={base_url}\nANTHROPIC_AUTH_TOKEN={api_key}\nANTHROPIC_MODEL={model}\nANTHROPIC_SMALL_FAST_MODEL={model}\n"

_HARNESS_ROWS: tuple[tuple[str, str, NativeHarnessProtocol], ...] = (
    ("claude-code", "Claude Code", "anthropic"),
    ("codex", "Codex CLI", "openai"),
    ("opencode", "opencode", "openai"),
    ("crush", "Crush", "openai"),
    ("droid", "Factory Droid", "openai"),
    ("cursor", "Cursor", "openai"),
    ("cline", "Cline (VS Code)", "openai"),
    ("aider", "Aider", "openai"),
    ("continue", "Continue.dev", "openai"),
    ("roo", "Roo Code", "openai"),
    ("windsurf", "Windsurf", "openai"),
    ("zed", "Zed", "openai"),
    ("goose", "Goose (Block)", "openai"),
    ("kilo", "Kilo Code", "openai"),
    ("open-interpreter", "Open Interpreter", "openai"),
    ("tabby", "Tabby", "openai"),
    ("cody", "Cody (Sourcegraph)", "openai"),
    ("copilot", "GitHub Copilot (BYOK)", "openai"),
    ("copilot-cli", "GitHub Copilot CLI (BYOK)", "openai"),
    ("qwen-code", "Qwen Code", "openai"),
    ("kimi-cli", "Kimi CLI (Moonshot)", "anthropic"),
    ("gemini-cli", "Gemini CLI", "openai"),
    ("openai", "OpenAI SDK", "openai"),
    ("anthropic", "Anthropic SDK", "anthropic"),
    ("plandex", "Plandex", "openai"),
    ("gptme", "gptme", "openai"),
    ("shell-gpt", "Shell GPT (sgpt)", "openai"),
    ("llm", "LLM (Simon Willison)", "openai"),
    ("mods", "mods (Charm)", "openai"),
    ("fabric", "Fabric", "openai"),
    ("chatblade", "Chatblade", "openai"),
    ("cody-cli", "Cody CLI (Sourcegraph)", "openai"),
    ("tabnine", "Tabnine", "openai"),
    ("refact", "Refact.ai", "openai"),
    ("pieces", "Pieces", "openai"),
    ("mentat", "Mentat", "openai"),
    ("sweep", "Sweep", "openai"),
    ("amazon-q", "Amazon Q Developer CLI", "openai"),
    ("jetbrains-ai", "JetBrains AI Assistant", "openai"),
    ("void", "Void", "openai"),
    ("pearai", "PearAI", "openai"),
    ("melty", "Melty", "openai"),
    ("bolt-diy", "bolt.diy", "openai"),
    ("gpt-engineer", "GPT Engineer", "openai"),
    ("smol-developer", "smol developer", "openai"),
    ("librechat", "LibreChat", "openai"),
    ("litellm-proxy", "LiteLLM Proxy", "openai"),
    ("avante-nvim", "avante.nvim", "openai"),
    ("codecompanion-nvim", "codecompanion.nvim", "openai"),
    ("gen-nvim", "gen.nvim", "openai"),
    ("aichat", "AIChat", "openai"),
    ("tgpt", "tgpt", "openai"),
    ("chatgpt-cli", "ChatGPT CLI (kardolus)", "openai"),
)


def _json_template(value: dict) -> str:
    return json.dumps(value, indent=2, ensure_ascii=True) + "\n"


_SPECIAL_TEMPLATES: dict[str, tuple[str, str, str, tuple[str, ...]]] = {
    "claude-code": (
        "byte-claude-settings.json",
        "application/json",
        _json_template(
            {
                "env": {
                    "ANTHROPIC_BASE_URL": "{base_url}",
                    "ANTHROPIC_AUTH_TOKEN": "{api_key}",
                    "ANTHROPIC_MODEL": "{model}",
                    "ANTHROPIC_SMALL_FAST_MODEL": "{model}",
                }
            }
        ),
        ("Merge the downloaded env block into ~/.claude/settings.json.", "Start Claude Code with the scoped Byte key."),
    ),
    "codex": (
        "byte-codex-config.toml",
        "text/plain",
        'model_provider = "byte"\nmodel = "{model}"\n\n[model_providers.byte]\nname = "Byte"\nbase_url = "{base_url}/v1"\nwire_api = "chat"\nenv_key = "BYTE_API_KEY"\n',
        ("Merge the provider block into ~/.codex/config.toml.", "Set BYTE_API_KEY to the scoped Byte key before starting Codex."),
    ),
    "opencode": (
        "byte-opencode.json",
        "application/json",
        _json_template(
            {
                "$schema": "https://opencode.ai/config.json",
                "provider": {
                    "byte": {
                        "npm": "@ai-sdk/openai-compatible",
                        "name": "Byte",
                        "options": {"baseURL": "{base_url}/v1", "apiKey": "{api_key}"},
                        "models": {"{model}": {"name": "{model}"}},
                    }
                },
                "model": "byte/{model}",
            }
        ),
        ("Merge the Byte provider into ~/.config/opencode/opencode.json.", "Select byte/{model} in opencode."),
    ),
    "crush": (
        "byte-crush.json",
        "application/json",
        _json_template(
            {
                "providers": {
                    "byte": {
                        "type": "openai-compat",
                        "name": "Byte",
                        "base_url": "{base_url}/v1",
                        "api_key": "{api_key}",
                        "models": [{"id": "{model}", "name": "{model}"}],
                    }
                }
            }
        ),
        ("Merge the Byte provider into ~/.config/crush/crush.json.", "Select Byte from Crush's model menu."),
    ),
    "aider": (
        "byte-aider.yml",
        "text/yaml",
        'openai-api-base: "{base_url}/v1"\nopenai-api-key: "{api_key}"\nmodel: "openai/{model}"\n',
        ("Merge these values into ~/.aider.conf.yml.", "Run aider with model openai/{model}."),
    ),
    "continue": (
        "byte-continue.yaml",
        "text/yaml",
        'models:\n  - name: Byte\n    provider: openai\n    model: "{model}"\n    apiBase: "{base_url}/v1"\n    apiKey: "{api_key}"\n',
        ("Merge the model entry into ~/.continue/config.yaml.", "Select Byte in Continue."),
    ),
    "zed": (
        "byte-zed-settings.json",
        "application/json",
        _json_template({"language_models": {"openai_compatible": {"byte": {"api_url": "{base_url}/v1", "available_models": [{"name": "{model}"}]}}}}),
        ("Merge the provider into Zed settings.json.", "Enter the scoped Byte key when Zed prompts."),
    ),
    "goose": (
        "byte-goose-config.yaml",
        "text/yaml",
        'GOOSE_PROVIDER: openai\nGOOSE_MODEL: "{model}"\nOPENAI_HOST: "{base_url}"\n',
        ("Merge the values into ~/.config/goose/config.yaml.", "Set OPENAI_API_KEY to the scoped Byte key."),
    ),
    "gptme": (
        "byte-gptme-config.toml",
        "text/plain",
        '[env]\nOPENAI_BASE_URL = "{base_url}/v1"\nOPENAI_API_KEY = "{api_key}"\nOPENAI_MODEL = "{model}"\n',
        ("Merge the env table into ~/.config/gptme/config.toml.", "Run gptme with model openai/{model}."),
    ),
    "mods": (
        "byte-mods.yml",
        "text/yaml",
        'apis:\n  byte:\n    base-url: "{base_url}/v1"\n    api-key-env: BYTE_API_KEY\n    models:\n      "{model}":\n        aliases: [byte]\n',
        ("Merge the Byte API into ~/.config/mods/mods.yml.", "Set BYTE_API_KEY and select the byte API."),
    ),
    "pearai": (
        "byte-pearai.json",
        "application/json",
        _json_template({"models": [{"title": "Byte", "provider": "openai", "model": "{model}", "apiBase": "{base_url}/v1", "apiKey": "{api_key}"}]}),
        ("Merge the model entry into ~/.pearai/config.json.", "Select Byte in PearAI."),
    ),
    "litellm-proxy": (
        "byte-litellm.yaml",
        "text/yaml",
        'model_list:\n  - model_name: byte\n    litellm_params:\n      model: "openai/{model}"\n      api_base: "{base_url}/v1"\n      api_key: "{api_key}"\n',
        ("Merge the model into the LiteLLM proxy config.", "Use model byte through LiteLLM."),
    ),
    "librechat": (
        "byte-librechat.yaml",
        "text/yaml",
        'endpoints:\n  custom:\n    - name: Byte\n      apiKey: "{api_key}"\n      baseURL: "{base_url}/v1"\n      models:\n        default: ["{model}"]\n',
        ("Merge the custom endpoint into librechat.yaml.", "Restart LibreChat and select Byte."),
    ),
}


def _default_definition(key: str, title: str, protocol: HarnessProtocol) -> HarnessDefinition:
    template = _ANTHROPIC_ENV if protocol == "messages" else _OPENAI_ENV
    endpoint = "{base_url}" if protocol == "messages" else "{base_url}/v1"
    instructions = (
        f"Choose the Byte {protocol.title()} protocol in {title}.",
        f"Set the base URL to {endpoint}, the API key to the scoped Byte key, and the model to {{model}}.",
    )
    return HarnessDefinition(key, title, protocol, f"byte-{key}.env", "text/plain", instructions, template)


def _build_catalog() -> tuple[HarnessDefinition, ...]:
    definitions: list[HarnessDefinition] = []
    for key, title, native_protocol in _HARNESS_ROWS:
        protocol: HarnessProtocol = (
            "messages" if native_protocol == "anthropic" else "chat"
        )
        special = _SPECIAL_TEMPLATES.get(key)
        if special is None:
            definitions.append(_default_definition(key, title, protocol))
            continue
        file_name, content_type, template, instructions = special
        definitions.append(HarnessDefinition(key, title, protocol, file_name, content_type, instructions, template))
    return tuple(definitions)


HARNESS_CATALOG = _build_catalog()
HARNESS_BY_KEY = {item.key: item for item in HARNESS_CATALOG}


def is_supported_harness(value: str) -> bool:
    return str(value or "").strip().lower() in HARNESS_BY_KEY


def catalog_payload() -> list[dict[str, object]]:
    return [asdict(item) for item in HARNESS_CATALOG]


def render_configuration(harness: str, *, base_url: str, api_key: str, model: str) -> tuple[HarnessDefinition, str]:
    definition = HARNESS_BY_KEY.get(str(harness or "").strip().lower())
    if definition is None:
        raise LookupError("BYTE_HARNESS_NOT_FOUND")
    rendered = definition.template
    for name, value in {
        "base_url": str(base_url or "").rstrip("/"),
        "api_key": str(api_key or "BYTE_API_KEY"),
        "model": str(model or "BYTE_MODEL"),
    }.items():
        rendered = rendered.replace("{" + name + "}", value)
    return definition, rendered
