//! Registry of trusted external AI providers, model catalogs, and non-secret configuration.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Wire protocol family used when communicating with an external provider endpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WireProtocol {
    /// OpenAI `/v1/chat/completions`-style multimodal & tool-calling JSON schema.
    OpenAiCompatible,
    /// Anthropic `/v1/messages` API schema.
    AnthropicMessages,
    /// Google Gemini `generateContent` REST API schema.
    GoogleGemini,
}

/// Authentication mechanism supported by a provider.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AuthKind {
    /// Supports both browser OAuth 2.0 PKCE and manual API Key entry.
    OAuthPkceOrApiKey,
    /// Standard API key (Bearer or provider-specific key header).
    ApiKey,
    /// Azure OpenAI deployment URL + `api-key` header.
    AzureApiKey,
    /// Custom OpenAI-compatible endpoint where an API key may be optional.
    OptionalApiKey,
}

/// Curated model metadata displayed in Arunika's AI Director selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelOption {
    pub id: &'static str,
    pub label: &'static str,
    pub supports_vision: bool,
    pub recommended: bool,
}

fn default_true() -> bool {
    true
}

fn default_max_tokens() -> u32 {
    2048
}

/// Model entry discovered live from a provider's `/models` endpoint.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredModel {
    pub id: String,
    pub label: String,
    pub supports_vision: bool,
    #[serde(default = "default_true")]
    pub supports_tools: bool,
    #[serde(default)]
    pub is_free: bool,
}

/// Heuristic fallback for dynamically scanned or custom model IDs.
pub fn infer_model_vision(provider: ProviderId, model_id: &str) -> bool {
    let id = model_id.trim().to_ascii_lowercase();
    if id.is_empty() {
        return true;
    }
    if id.contains("text-only") || (id.ends_with("-chat") && provider == ProviderId::DeepSeek) {
        return false;
    }
    if provider == ProviderId::CustomOpenAiCompatible {
        return true;
    }
    if matches!(provider, ProviderId::NousResearch | ProviderId::DeepSeek)
        && !id.contains("vl")
        && !id.contains("vision")
    {
        return false;
    }
    // Known multimodal families & keywords (including free & local vision models).
    id.contains("vision")
        || id.contains("-vl")
        || id.contains("vl-")
        || id.contains("vl:")
        || id.contains("pixtral")
        || id.contains("gemini")
        || id.contains("claude")
        || id.contains("gpt-4")
        || id.contains("gpt-5")
        || id.contains("o1")
        || id.contains("o3")
        || id.contains("o4")
        || id.contains("grok-2-vision")
        || id.contains("grok-4")
        || id.contains("llama-4")
        || id.contains("gemma-3")
        || id.contains("gemma3")
        || id.contains("llava")
        || id.contains("bakllava")
        || id.contains("minicpm")
        || id.contains("internvl")
        || id.contains("qwen2.5-vl")
        || id.contains("qwen2.5vl")
        || id.contains("qwen3-vl")
        || id.contains("qwen3vl")
        || id.contains("multimodal")
        || id.contains("omni")
        || id.contains("glm-4v")
        || id.contains("glm-4.5v")
        || id.contains("glm-4.6v")
        || id.contains("kimi-vl")
        || id.contains("molmo")
        || id.contains("step-1v")
        || id.contains("openrouter/free")
        || id.contains("stealth/")
        || id.contains("mistral-medium")
        || id.contains("mistral-large")
        || id.contains("mistral-small")
}

/// Returns true if the given provider + model selection runs on a $0 free cloud tier or local loopback server.
pub fn is_free_model_id(provider: ProviderId, model_id: &str, custom_endpoint: &str) -> bool {
    let id = model_id.trim().to_ascii_lowercase();
    if id.ends_with(":free") || id == "openrouter/free" || id.starts_with("stealth/") {
        return true;
    }
    if provider == ProviderId::CustomOpenAiCompatible {
        let ep = custom_endpoint.trim().to_ascii_lowercase();
        if ep.contains("127.0.0.1") || ep.contains("localhost") || ep.contains("[::1]") {
            return true;
        }
    }
    match provider {
        ProviderId::GoogleGemini => {
            id.contains("gemini-2.5-flash")
                || id.contains("gemini-2.0-flash")
                || id.contains("gemma-3")
        }
        ProviderId::Groq => {
            id.contains("llama-4-scout") || id.contains("llama-4-maverick")
        }
        ProviderId::Mistral => id.contains("pixtral-12b") || id.contains("mistral-small"),
        _ => false,
    }
}

/// Metadata describing one supported AI provider.
#[derive(Clone, Copy, Debug)]
pub struct ProviderSpec {
    pub id: ProviderId,
    pub display_name: &'static str,
    pub short_badge: &'static str,
    pub protocol: WireProtocol,
    pub auth_kind: AuthKind,
    pub endpoint_template: &'static str,
    pub oauth_supported: bool,
    pub oauth_note: &'static str,
    pub key_help_url: &'static str,
    pub storage_key: &'static str,
    pub requires_custom_endpoint: bool,
    pub models: &'static [ModelOption],
}

/// All 14 trusted vision/tool-calling AI providers supported inside Arunika.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum ProviderId {
    #[default]
    OpenRouter,
    GoogleGemini,
    AnthropicClaude,
    OpenAi,
    NousResearch,
    XaiGrok,
    Mistral,
    Groq,
    TogetherAi,
    FireworksAi,
    DeepSeek,
    AlibabaQwen,
    AzureOpenAi,
    CustomOpenAiCompatible,
}

const OPENROUTER_MODELS: &[ModelOption] = &[
    ModelOption { id: "google/gemini-2.5-flash", label: "Gemini 2.5 Flash", supports_vision: true, recommended: true },
    ModelOption { id: "openrouter/free", label: "OpenRouter Free Auto-Router (Free)", supports_vision: true, recommended: false },
    ModelOption { id: "google/gemma-3-27b-it:free", label: "Gemma 3 27B (Free)", supports_vision: true, recommended: false },
    ModelOption { id: "qwen/qwen2.5-vl-72b-instruct:free", label: "Qwen 2.5 VL 72B (Free)", supports_vision: true, recommended: false },
    ModelOption { id: "mistralai/mistral-small-3.1-24b-instruct:free", label: "Mistral Small 3.1 24B (Free)", supports_vision: true, recommended: false },
    ModelOption { id: "google/gemini-2.5-pro", label: "Gemini 2.5 Pro", supports_vision: true, recommended: false },
    ModelOption { id: "anthropic/claude-sonnet-4", label: "Claude Sonnet 4", supports_vision: true, recommended: false },
    ModelOption { id: "openai/gpt-4.1-mini", label: "GPT-4.1 Mini", supports_vision: true, recommended: false },
    ModelOption { id: "openai/gpt-4.1", label: "GPT-4.1", supports_vision: true, recommended: false },
    ModelOption { id: "qwen/qwen2.5-vl-72b-instruct", label: "Qwen 2.5 VL 72B", supports_vision: true, recommended: false },
    ModelOption { id: "nousresearch/hermes-4-70b", label: "Nous Hermes 4 70B", supports_vision: false, recommended: false },
];

const GEMINI_MODELS: &[ModelOption] = &[
    ModelOption { id: "gemini-2.5-flash", label: "Gemini 2.5 Flash (Free Tier)", supports_vision: true, recommended: true },
    ModelOption { id: "gemini-2.5-pro", label: "Gemini 2.5 Pro", supports_vision: true, recommended: false },
    ModelOption { id: "gemini-2.0-flash", label: "Gemini 2.0 Flash (Free Tier)", supports_vision: true, recommended: false },
];

const CLAUDE_MODELS: &[ModelOption] = &[
    ModelOption { id: "claude-sonnet-4-20250514", label: "Claude Sonnet 4", supports_vision: true, recommended: true },
    ModelOption { id: "claude-opus-4-20250514", label: "Claude Opus 4", supports_vision: true, recommended: false },
    ModelOption { id: "claude-3-7-sonnet-20250219", label: "Claude 3.7 Sonnet", supports_vision: true, recommended: false },
    ModelOption { id: "claude-3-5-sonnet-20241022", label: "Claude 3.5 Sonnet", supports_vision: true, recommended: false },
];

const OPENAI_MODELS: &[ModelOption] = &[
    ModelOption { id: "gpt-4.1", label: "GPT-4.1", supports_vision: true, recommended: true },
    ModelOption { id: "gpt-4.1-mini", label: "GPT-4.1 Mini", supports_vision: true, recommended: false },
    ModelOption { id: "gpt-4o", label: "GPT-4o", supports_vision: true, recommended: false },
    ModelOption { id: "o4-mini", label: "o4-mini", supports_vision: true, recommended: false },
];

const NOUS_MODELS: &[ModelOption] = &[
    ModelOption { id: "Hermes-4-70B", label: "Hermes 4 70B", supports_vision: false, recommended: true },
    ModelOption { id: "Hermes-4-405B", label: "Hermes 4 405B", supports_vision: false, recommended: false },
    ModelOption { id: "Hermes-3-Llama-3.1-70B", label: "Hermes 3 Llama 3.1 70B", supports_vision: false, recommended: false },
];

const XAI_MODELS: &[ModelOption] = &[
    ModelOption { id: "grok-2-vision-1212", label: "Grok 2 Vision", supports_vision: true, recommended: true },
    ModelOption { id: "grok-4", label: "Grok 4", supports_vision: true, recommended: false },
    ModelOption { id: "grok-3", label: "Grok 3", supports_vision: false, recommended: false },
];

const MISTRAL_MODELS: &[ModelOption] = &[
    ModelOption { id: "pixtral-large-latest", label: "Pixtral Large", supports_vision: true, recommended: true },
    ModelOption { id: "mistral-medium-latest", label: "Mistral Medium", supports_vision: true, recommended: false },
    ModelOption { id: "mistral-small-latest", label: "Mistral Small", supports_vision: true, recommended: false },
];

const GROQ_MODELS: &[ModelOption] = &[
    ModelOption { id: "meta-llama/llama-4-scout-17b-16e-instruct", label: "Llama 4 Scout (Free Tier)", supports_vision: true, recommended: true },
    ModelOption { id: "meta-llama/llama-4-maverick-17b-128e-instruct", label: "Llama 4 Maverick (Free Tier)", supports_vision: true, recommended: false },
];

const TOGETHER_MODELS: &[ModelOption] = &[
    ModelOption { id: "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8", label: "Llama 4 Maverick FP8", supports_vision: true, recommended: true },
    ModelOption { id: "Qwen/Qwen2.5-VL-72B-Instruct", label: "Qwen 2.5 VL 72B", supports_vision: true, recommended: false },
];

const FIREWORKS_MODELS: &[ModelOption] = &[
    ModelOption { id: "accounts/fireworks/models/llama4-maverick-instruct-basic", label: "Llama 4 Maverick", supports_vision: true, recommended: true },
    ModelOption { id: "accounts/fireworks/models/qwen2p5-vl-32b-instruct", label: "Qwen 2.5 VL 32B", supports_vision: true, recommended: false },
];

const DEEPSEEK_MODELS: &[ModelOption] = &[
    ModelOption { id: "deepseek-chat", label: "DeepSeek Chat", supports_vision: false, recommended: true },
    ModelOption { id: "deepseek-reasoner", label: "DeepSeek Reasoner", supports_vision: false, recommended: false },
];

const ALIBABA_QWEN_MODELS: &[ModelOption] = &[
    ModelOption { id: "qwen-vl-max", label: "Qwen VL Max", supports_vision: true, recommended: true },
    ModelOption { id: "qwen-vl-plus", label: "Qwen VL Plus", supports_vision: true, recommended: false },
    ModelOption { id: "qwen2.5-vl-72b-instruct", label: "Qwen 2.5 VL 72B", supports_vision: true, recommended: false },
];

const AZURE_MODELS: &[ModelOption] = &[
    ModelOption { id: "gpt-4.1", label: "Azure GPT-4.1", supports_vision: true, recommended: true },
    ModelOption { id: "gpt-4o", label: "Azure GPT-4o", supports_vision: true, recommended: false },
];

const CUSTOM_MODELS: &[ModelOption] = &[
    ModelOption { id: "custom-model", label: "Custom Vision / Chat Model", supports_vision: true, recommended: true },
];

pub const ALL_PROVIDERS: [ProviderId; 14] = [
    ProviderId::OpenRouter,
    ProviderId::GoogleGemini,
    ProviderId::AnthropicClaude,
    ProviderId::OpenAi,
    ProviderId::NousResearch,
    ProviderId::XaiGrok,
    ProviderId::Mistral,
    ProviderId::Groq,
    ProviderId::TogetherAi,
    ProviderId::FireworksAi,
    ProviderId::DeepSeek,
    ProviderId::AlibabaQwen,
    ProviderId::AzureOpenAi,
    ProviderId::CustomOpenAiCompatible,
];

impl ProviderId {
    pub fn all() -> &'static [ProviderId] {
        &ALL_PROVIDERS
    }

    pub fn spec(self) -> ProviderSpec {
        match self {
            ProviderId::OpenRouter => ProviderSpec {
                id: self,
                display_name: "OpenRouter ($0 Free Pool + Gemini/Claude/GPT)",
                short_badge: "OpenRouter",
                protocol: WireProtocol::OpenAiCompatible,
                auth_kind: AuthKind::OAuthPkceOrApiKey,
                endpoint_template: "https://openrouter.ai/api/v1/chat/completions",
                oauth_supported: true,
                oauth_note: "Sign in free in 1 click (OAuth) & pick `:free` or `openrouter/free` vision models with $0 spend.",
                key_help_url: "https://openrouter.ai/keys",
                storage_key: "openrouter",
                requires_custom_endpoint: false,
                models: OPENROUTER_MODELS,
            },
            ProviderId::GoogleGemini => ProviderSpec {
                id: self,
                display_name: "Google Gemini ($0 Free API Tier)",
                short_badge: "Gemini",
                protocol: WireProtocol::GoogleGemini,
                auth_kind: AuthKind::OAuthPkceOrApiKey,
                endpoint_template: "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                oauth_supported: true,
                oauth_note: "Free Google AI Studio API key unlocks Gemini 2.5 Flash/Pro vision + tools at $0/month (no card).",
                key_help_url: "https://aistudio.google.com/apikey",
                storage_key: "google_gemini",
                requires_custom_endpoint: false,
                models: GEMINI_MODELS,
            },
            ProviderId::AnthropicClaude => ProviderSpec {
                id: self,
                display_name: "Anthropic Claude",
                short_badge: "Claude",
                protocol: WireProtocol::AnthropicMessages,
                auth_kind: AuthKind::ApiKey,
                endpoint_template: "https://api.anthropic.com/v1/messages",
                oauth_supported: false,
                oauth_note: "Requires an Anthropic Console API key (or sign in via OpenRouter OAuth).",
                key_help_url: "https://console.anthropic.com/settings/keys",
                storage_key: "anthropic_claude",
                requires_custom_endpoint: false,
                models: CLAUDE_MODELS,
            },
            ProviderId::OpenAi => ProviderSpec {
                id: self,
                display_name: "OpenAI",
                short_badge: "OpenAI",
                protocol: WireProtocol::OpenAiCompatible,
                auth_kind: AuthKind::ApiKey,
                endpoint_template: "https://api.openai.com/v1/chat/completions",
                oauth_supported: false,
                oauth_note: "Uses an OpenAI Platform API key.",
                key_help_url: "https://platform.openai.com/api-keys",
                storage_key: "openai",
                requires_custom_endpoint: false,
                models: OPENAI_MODELS,
            },
            ProviderId::NousResearch => ProviderSpec {
                id: self,
                display_name: "Nous Research (Hermes)",
                short_badge: "Nous",
                protocol: WireProtocol::OpenAiCompatible,
                auth_kind: AuthKind::ApiKey,
                endpoint_template: "https://inference-api.nousresearch.com/v1/chat/completions",
                oauth_supported: false,
                oauth_note: "Uses a Nous Research Inference API key (telemetry mode, no image blocks).",
                key_help_url: "https://portal.nousresearch.com/",
                storage_key: "nous_research",
                requires_custom_endpoint: false,
                models: NOUS_MODELS,
            },
            ProviderId::XaiGrok => ProviderSpec {
                id: self,
                display_name: "xAI Grok",
                short_badge: "Grok",
                protocol: WireProtocol::OpenAiCompatible,
                auth_kind: AuthKind::ApiKey,
                endpoint_template: "https://api.x.ai/v1/chat/completions",
                oauth_supported: false,
                oauth_note: "Uses an xAI API key.",
                key_help_url: "https://console.x.ai/",
                storage_key: "xai_grok",
                requires_custom_endpoint: false,
                models: XAI_MODELS,
            },
            ProviderId::Mistral => ProviderSpec {
                id: self,
                display_name: "Mistral AI ($0 Free Experiment / Pixtral)",
                short_badge: "Mistral",
                protocol: WireProtocol::OpenAiCompatible,
                auth_kind: AuthKind::ApiKey,
                endpoint_template: "https://api.mistral.ai/v1/chat/completions",
                oauth_supported: false,
                oauth_note: "Free La Plateforme API tier includes Pixtral / Mistral Small vision models.",
                key_help_url: "https://console.mistral.ai/api-keys",
                storage_key: "mistral",
                requires_custom_endpoint: false,
                models: MISTRAL_MODELS,
            },
            ProviderId::Groq => ProviderSpec {
                id: self,
                display_name: "Groq ($0 Free Fast Llama 4 Vision)",
                short_badge: "Groq",
                protocol: WireProtocol::OpenAiCompatible,
                auth_kind: AuthKind::ApiKey,
                endpoint_template: "https://api.groq.com/openai/v1/chat/completions",
                oauth_supported: false,
                oauth_note: "Free GroqCloud developer tier runs fast Llama 4 Scout/Maverick vision with no card.",
                key_help_url: "https://console.groq.com/keys",
                storage_key: "groq",
                requires_custom_endpoint: false,
                models: GROQ_MODELS,
            },
            ProviderId::TogetherAi => ProviderSpec {
                id: self,
                display_name: "Together AI",
                short_badge: "Together",
                protocol: WireProtocol::OpenAiCompatible,
                auth_kind: AuthKind::ApiKey,
                endpoint_template: "https://api.together.xyz/v1/chat/completions",
                oauth_supported: false,
                oauth_note: "Uses a Together AI API key.",
                key_help_url: "https://api.together.xyz/settings/api-keys",
                storage_key: "together_ai",
                requires_custom_endpoint: false,
                models: TOGETHER_MODELS,
            },
            ProviderId::FireworksAi => ProviderSpec {
                id: self,
                display_name: "Fireworks AI",
                short_badge: "Fireworks",
                protocol: WireProtocol::OpenAiCompatible,
                auth_kind: AuthKind::ApiKey,
                endpoint_template: "https://api.fireworks.ai/inference/v1/chat/completions",
                oauth_supported: false,
                oauth_note: "Uses a Fireworks AI API key.",
                key_help_url: "https://fireworks.ai/account/api-keys",
                storage_key: "fireworks_ai",
                requires_custom_endpoint: false,
                models: FIREWORKS_MODELS,
            },
            ProviderId::DeepSeek => ProviderSpec {
                id: self,
                display_name: "DeepSeek",
                short_badge: "DeepSeek",
                protocol: WireProtocol::OpenAiCompatible,
                auth_kind: AuthKind::ApiKey,
                endpoint_template: "https://api.deepseek.com/v1/chat/completions",
                oauth_supported: false,
                oauth_note: "Uses a DeepSeek API key (HDR photometric telemetry + tool mode).",
                key_help_url: "https://platform.deepseek.com/api_keys",
                storage_key: "deepseek",
                requires_custom_endpoint: false,
                models: DEEPSEEK_MODELS,
            },
            ProviderId::AlibabaQwen => ProviderSpec {
                id: self,
                display_name: "Alibaba Qwen (DashScope)",
                short_badge: "Qwen VL",
                protocol: WireProtocol::OpenAiCompatible,
                auth_kind: AuthKind::ApiKey,
                endpoint_template: "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions",
                oauth_supported: false,
                oauth_note: "Uses a DashScope International API key.",
                key_help_url: "https://dashscope.console.aliyun.com/",
                storage_key: "alibaba_qwen",
                requires_custom_endpoint: false,
                models: ALIBABA_QWEN_MODELS,
            },
            ProviderId::AzureOpenAi => ProviderSpec {
                id: self,
                display_name: "Azure OpenAI",
                short_badge: "Azure",
                protocol: WireProtocol::OpenAiCompatible,
                auth_kind: AuthKind::AzureApiKey,
                endpoint_template: "",
                oauth_supported: false,
                oauth_note: "Enter your full HTTPS Azure deployment chat/completions URL + api-key.",
                key_help_url: "https://portal.azure.com/",
                storage_key: "azure_openai",
                requires_custom_endpoint: true,
                models: AZURE_MODELS,
            },
            ProviderId::CustomOpenAiCompatible => ProviderSpec {
                id: self,
                display_name: "Local / Custom (Ollama, LM Studio, $0 Offline)",
                short_badge: "Custom",
                protocol: WireProtocol::OpenAiCompatible,
                auth_kind: AuthKind::OptionalApiKey,
                endpoint_template: "",
                oauth_supported: false,
                oauth_note: "100% free & offline with Ollama (`http://localhost:11434/v1/chat/completions`) or LM Studio (no API key needed).",
                key_help_url: "",
                storage_key: "custom_openai_compatible",
                requires_custom_endpoint: true,
                models: CUSTOM_MODELS,
            },
        }
    }

    pub fn display_name(self) -> &'static str {
        self.spec().display_name
    }

    pub fn storage_key(self) -> &'static str {
        self.spec().storage_key
    }

    pub fn default_model(self) -> &'static str {
        let models = self.spec().models;
        models
            .iter()
            .find(|m| m.recommended)
            .or_else(|| models.first())
            .map(|m| m.id)
            .unwrap_or("custom-model")
    }
}

/// How Arunika asks the selected AI model to apply scene edits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ToolCallingMode {
    /// Use native tool calling when supported, or automatically switch to Universal JSON Actions for regular vision models.
    #[default]
    Auto,
    /// Always use Universal JSON Actions in prompt text (works with virtually every vision/chat model).
    JsonActionsOnly,
    /// Require native provider tool/function schemas.
    NativeToolsOnly,
}

impl ToolCallingMode {
    pub const ALL: [Self; 3] = [Self::Auto, Self::JsonActionsOnly, Self::NativeToolsOnly];

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto (Recommended)",
            Self::JsonActionsOnly => "JSON Actions (Any Vision Model)",
            Self::NativeToolsOnly => "Native Tools Only",
        }
    }
}

/// Non-secret user preferences persisted to `%APPDATA%\ArunikaRender\ai_config.json`.
/// API keys and OAuth tokens are NEVER stored in this struct or file.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ProviderConfig {
    pub provider: ProviderId,
    pub model: String,
    pub custom_endpoint: String,
    pub google_oauth_client_id: String,
    pub mask_paths: bool,
    pub max_iterations: u8,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
    pub autopilot_render: bool,
    pub send_images: bool,
    pub use_bearer_oauth: bool,
    #[serde(default)]
    pub tool_mode: ToolCallingMode,
    #[serde(default)]
    pub budget_mode: bool,
    #[serde(default)]
    pub free_models_only: bool,
}

impl Default for ProviderConfig {
    fn default() -> Self {
        Self {
            provider: ProviderId::OpenRouter,
            model: ProviderId::OpenRouter.default_model().to_string(),
            custom_endpoint: String::new(),
            google_oauth_client_id: String::new(),
            mask_paths: true,
            max_iterations: 4,
            max_tokens: default_max_tokens(),
            autopilot_render: false,
            send_images: true,
            use_bearer_oauth: false,
            tool_mode: ToolCallingMode::Auto,
            budget_mode: false,
            free_models_only: false,
        }
    }
}

impl ProviderConfig {
    /// Switch active provider cleanly while selecting its recommended model if the
    /// previous model belonged to another provider.
    pub fn set_provider(&mut self, next: ProviderId) {
        if self.provider != next {
            self.provider = next;
            self.model = next.default_model().to_string();
            if next != ProviderId::GoogleGemini {
                self.use_bearer_oauth = false;
            }
        }
    }

    /// True if image attachments should be sent for the active model/settings.
    pub fn effective_vision_enabled(&self) -> bool {
        if !self.send_images {
            return false;
        }
        let spec = self.provider.spec();
        let active = self.active_model();
        if let Some(found) = spec.models.iter().find(|m| m.id == active) {
            found.supports_vision
        } else {
            infer_model_vision(self.provider, active)
        }
    }

    /// Resolve and validate the provider's model discovery (`GET`) URL, or `None` if unsupported (e.g. Azure deployment URL).
    pub fn resolve_models_url(&self) -> Result<Option<String>, String> {
        if self.provider == ProviderId::AzureOpenAi {
            return Ok(None);
        }
        let spec = self.provider.spec();
        let custom = self.custom_endpoint.trim();
        let base = if !custom.is_empty() {
            custom.to_string()
        } else if !spec.endpoint_template.is_empty() {
            spec.endpoint_template.to_string()
        } else {
            return Ok(None);
        };

        let models_url = match spec.protocol {
            WireProtocol::GoogleGemini => {
                if let Some((prefix, _)) = base.split_once("/models/") {
                    format!("{prefix}/models?pageSize=100")
                } else {
                    let trimmed = base.trim_end_matches('/');
                    if trimmed.ends_with("/models") {
                        format!("{trimmed}?pageSize=100")
                    } else {
                        format!("{trimmed}/models?pageSize=100")
                    }
                }
            }
            WireProtocol::AnthropicMessages => {
                let (path_part, query_part) = base
                    .split_once('?')
                    .map_or((base.as_str(), None), |(p, q)| (p, Some(q)));
                let trimmed = path_part.trim_end_matches('/');
                let root = trimmed
                    .strip_suffix("/messages")
                    .unwrap_or(trimmed);
                let out = format!("{root}/models");
                if let Some(q) = query_part {
                    format!("{out}?{q}")
                } else {
                    out
                }
            }
            WireProtocol::OpenAiCompatible => {
                let (path_part, query_part) = base
                    .split_once('?')
                    .map_or((base.as_str(), None), |(p, q)| (p, Some(q)));
                let trimmed = path_part.trim_end_matches('/');
                let out = if let Some(prefix) = trimmed.strip_suffix("/chat/completions") {
                    format!("{prefix}/models")
                } else if let Some(prefix) = trimmed.strip_suffix("/completions") {
                    format!("{prefix}/models")
                } else if trimmed.ends_with("/models") {
                    trimmed.to_string()
                } else {
                    format!("{trimmed}/models")
                };
                if let Some(q) = query_part {
                    format!("{out}?{q}")
                } else {
                    out
                }
            }
        };

        validate_endpoint_url(&models_url)?;
        Ok(Some(models_url))
    }

    /// Resolve and validate the destination endpoint URL (requires HTTPS for non-loopback hosts).
    pub fn resolve_endpoint_url(&self) -> Result<String, String> {
        let spec = self.provider.spec();
        let raw = if spec.requires_custom_endpoint || !self.custom_endpoint.trim().is_empty() {
            let trimmed = self.custom_endpoint.trim();
            if trimmed.is_empty() {
                return Err(format!(
                    "{} requires an explicit HTTPS endpoint URL.",
                    spec.display_name
                ));
            }
            trimmed.replace("{model}", self.active_model())
        } else {
            spec.endpoint_template.replace("{model}", self.active_model())
        };
        validate_endpoint_url(&raw)?;
        Ok(raw)
    }

    pub fn active_model(&self) -> &str {
        let m = self.model.trim();
        if m.is_empty() {
            self.provider.default_model()
        } else {
            m
        }
    }
}

/// Validate that an endpoint URL uses HTTPS (allowing loopback HTTP only for local testing).
pub fn validate_endpoint_url(raw: &str) -> Result<url::Url, String> {
    let parsed = url::Url::parse(raw.trim()).map_err(|e| format!("Invalid URL: {e}"))?;
    let host = parsed.host_str().unwrap_or("");
    let is_loopback = host.eq_ignore_ascii_case("127.0.0.1")
        || host.eq_ignore_ascii_case("localhost")
        || host == "[::1]";
    match parsed.scheme() {
        "https" => {
            if host.is_empty() {
                return Err("HTTPS endpoint URL is missing a hostname.".to_string());
            }
            Ok(parsed)
        }
        "http" if is_loopback => Ok(parsed),
        other => Err(format!(
            "Endpoint must use https:// for security (found '{other}://')."
        )),
    }
}

/// Default location for non-secret AI settings (`%APPDATA%\ArunikaRender\ai_config.json` on Windows,
/// `$XDG_CONFIG_HOME/ArunikaRender/ai_config.json` or `$HOME/.config/ArunikaRender/ai_config.json` on Unix).
pub fn default_config_path() -> PathBuf {
    if let Ok(appdata) = std::env::var("APPDATA") {
        if !appdata.trim().is_empty() {
            return PathBuf::from(appdata).join("ArunikaRender").join("ai_config.json");
        }
    }
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("ArunikaRender").join("ai_config.json");
        }
    }
    if let Ok(home) = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")) {
        if !home.trim().is_empty() {
            return PathBuf::from(home)
                .join(".config")
                .join("ArunikaRender")
                .join("ai_config.json");
        }
    }
    PathBuf::from("arunika_ai_config.json")
}

/// Load non-secret AI provider preferences; falls back to `Default` if missing/corrupt.
pub fn load_config(path: &Path) -> ProviderConfig {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return ProviderConfig::default();
    };
    let mut cfg: ProviderConfig = serde_json::from_str(&raw).unwrap_or_default();
    cfg.max_iterations = cfg.max_iterations.clamp(1, 8);
    cfg.max_tokens = cfg.max_tokens.clamp(256, 8192);
    if cfg.model.trim().is_empty() {
        cfg.model = cfg.provider.default_model().to_string();
    }
    cfg
}

/// Save non-secret AI provider preferences atomically.
pub fn save_config(path: &Path, cfg: &ProviderConfig) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed creating AI config dir: {e}"))?;
        }
    }
    let json = serde_json::to_string_pretty(cfg)
        .map_err(|e| format!("Failed serializing AI config: {e}"))?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, json).map_err(|e| format!("Failed writing AI config: {e}"))?;
    if path.exists() {
        let _ = std::fs::remove_file(path);
    }
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("Failed replacing AI config: {e}")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_14_providers_have_unique_keys_and_valid_specs() {
        assert_eq!(ProviderId::all().len(), 14);
        let mut seen_keys = std::collections::HashSet::new();
        for &pid in ProviderId::all() {
            let spec = pid.spec();
            assert!(!spec.display_name.is_empty());
            assert!(!spec.models.is_empty(), "{pid:?} must have at least 1 model");
            assert!(
                seen_keys.insert(spec.storage_key),
                "duplicate storage_key {}",
                spec.storage_key
            );
            if !spec.requires_custom_endpoint {
                let sample = spec.endpoint_template.replace("{model}", pid.default_model());
                validate_endpoint_url(&sample).expect("curated provider endpoint must be valid HTTPS");
            }
        }
    }

    #[test]
    fn https_validation_blocks_remote_plaintext_http() {
        assert!(validate_endpoint_url("https://api.openai.com/v1/chat/completions").is_ok());
        assert!(validate_endpoint_url("http://127.0.0.1:49152/v1/chat/completions").is_ok());
        assert!(validate_endpoint_url("http://localhost:8080/v1/chat/completions").is_ok());
        assert!(validate_endpoint_url("http://example.com/v1/chat/completions").is_err());
        assert!(validate_endpoint_url("not-a-url").is_err());
    }

    #[test]
    fn effective_vision_respects_model_capability_and_toggle() {
        let mut cfg = ProviderConfig::default();
        cfg.set_provider(ProviderId::NousResearch);
        assert!(!cfg.effective_vision_enabled());

        cfg.set_provider(ProviderId::GoogleGemini);
        assert!(cfg.effective_vision_enabled());
        cfg.send_images = false;
        assert!(!cfg.effective_vision_enabled());

        cfg.send_images = true;
        cfg.model = "my-custom-vlm".to_string();
        assert!(cfg.effective_vision_enabled());
    }

    #[test]
    fn infer_model_vision_detects_free_and_local_vision_models() {
        for model in [
            "google/gemma-3-27b-it:free",
            "openrouter/free",
            "stealth/tinsel-alpha",
            "qwen2.5vl:7b",
            "minicpm-v:8b",
            "llava:13b",
        ] {
            assert!(
                infer_model_vision(ProviderId::OpenRouter, model),
                "expected vision=true for {model}"
            );
        }
        assert!(infer_model_vision(
            ProviderId::CustomOpenAiCompatible,
            "local-vlm"
        ));
        assert!(!infer_model_vision(
            ProviderId::CustomOpenAiCompatible,
            "llama3-text-only"
        ));
        assert!(is_free_model_id(
            ProviderId::OpenRouter,
            "google/gemma-3-27b-it:free",
            ""
        ));
        assert!(is_free_model_id(
            ProviderId::OpenRouter,
            "openrouter/free",
            ""
        ));
        assert!(is_free_model_id(
            ProviderId::CustomOpenAiCompatible,
            "qwen2.5vl:7b",
            "http://localhost:11434/v1/chat/completions"
        ));
        assert!(!is_free_model_id(
            ProviderId::OpenAi,
            "gpt-4.1",
            ""
        ));
    }

    #[test]
    fn provider_config_deserializes_legacy_json_without_budget_flags() {
        let legacy = r#"{"provider":"OpenRouter","model":"google/gemini-2.5-flash"}"#;
        let cfg: ProviderConfig = serde_json::from_str(legacy).unwrap();
        assert!(!cfg.budget_mode);
        assert!(!cfg.free_models_only);
        assert_eq!(cfg.tool_mode, ToolCallingMode::Auto);
    }
}
