//! Wire protocol adapters (OpenAI-compatible, Anthropic Messages, Google Gemini) over pure-Rust HTTPS.

use crate::privacy::assert_no_source_leak;
use crate::providers::{infer_model_vision, AuthKind, DiscoveredModel, ProviderConfig, ProviderId, WireProtocol};
use crate::tools::ToolDefinition;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::time::Duration;

#[derive(Clone, Debug)]
pub struct ImageAttachment {
    pub label: String,
    pub mime_type: String,
    pub base64_data: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ToolCallRequest {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatRole {
    User,
    Assistant,
    Tool,
}

#[derive(Clone, Debug)]
pub struct ChatTurn {
    pub role: ChatRole,
    pub text: String,
    pub images: Vec<ImageAttachment>,
    pub tool_calls: Vec<ToolCallRequest>,
    pub tool_call_id: Option<String>,
    pub tool_name: Option<String>,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct TokenUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
}

impl TokenUsage {
    pub fn add(&mut self, other: Self) {
        self.input_tokens = self.input_tokens.saturating_add(other.input_tokens);
        self.output_tokens = self.output_tokens.saturating_add(other.output_tokens);
    }
}

#[derive(Clone, Debug)]
pub struct ModelTurnResponse {
    pub assistant_text: String,
    pub tool_calls: Vec<ToolCallRequest>,
    pub usage: TokenUsage,
    pub used_prompt_tools: bool,
    pub used_text_only_fallback: bool,
    pub finish_reason: Option<String>,
    pub reasoning_text: Option<String>,
}

#[derive(Clone, Copy, Debug)]
pub struct TurnOptions {
    pub max_tokens: u32,
    pub force_prompt_tools: bool,
    pub force_text_only: bool,
    pub vision_override: Option<bool>,
    pub rate_limit_retries: u8,
}

impl Default for TurnOptions {
    fn default() -> Self {
        Self {
            max_tokens: 2048,
            force_prompt_tools: false,
            force_text_only: false,
            vision_override: None,
            rate_limit_retries: 2,
        }
    }
}

fn build_http_agent(timeout_secs: u64) -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(timeout_secs)))
        .http_status_as_error(false)
        .build()
        .into()
}

/// Send one multimodal tool-calling conversation turn to any of the 14 configured providers.
pub fn call_model_turn(
    cfg: &ProviderConfig,
    secret: Option<&str>,
    system_prompt: &str,
    turns: &[ChatTurn],
    tools: &[ToolDefinition],
) -> Result<ModelTurnResponse, String> {
    call_model_turn_with_options(
        cfg,
        secret,
        system_prompt,
        turns,
        tools,
        TurnOptions {
            max_tokens: cfg.max_tokens.clamp(256, 8192),
            ..TurnOptions::default()
        },
    )
}

/// Send one conversation turn with explicit output token budget and fallback flags.
pub fn call_model_turn_with_options(
    cfg: &ProviderConfig,
    secret: Option<&str>,
    system_prompt: &str,
    turns: &[ChatTurn],
    tools: &[ToolDefinition],
    opts: TurnOptions,
) -> Result<ModelTurnResponse, String> {
    let endpoint = cfg.resolve_endpoint_url()?;
    let spec = cfg.provider.spec();
    let trimmed_secret = secret.map(str::trim).filter(|s| !s.is_empty());

    if trimmed_secret.is_none() && spec.auth_kind != AuthKind::OptionalApiKey {
        return Err(format!(
            "No API key or OAuth token saved for {}. Open Settings in AI Director to sign in or add a key.",
            spec.display_name
        ));
    }

    let initial_vision = if opts.force_text_only || !cfg.send_images {
        false
    } else {
        opts.vision_override
            .unwrap_or_else(|| cfg.effective_vision_enabled())
    };
    let mut active_max_tokens = opts.max_tokens.clamp(64, 8192);
    let mut use_prompt_tools = opts.force_prompt_tools;
    let mut vision_enabled = initial_vision;
    let mut rate_retries_used: u8 = 0;
    let mut last_transient_error: Option<String> = None;
    let is_loopback_ep =
        endpoint.contains("127.0.0.1") || endpoint.contains("localhost") || endpoint.contains("[::1]");

    for _attempt in 0..6 {
        let payload_val = match spec.protocol {
            WireProtocol::OpenAiCompatible => build_openai_payload(
                cfg.provider,
                cfg.active_model(),
                system_prompt,
                turns,
                tools,
                vision_enabled,
                active_max_tokens,
                use_prompt_tools,
            ),
            WireProtocol::AnthropicMessages => build_anthropic_payload(
                cfg.active_model(),
                system_prompt,
                turns,
                tools,
                vision_enabled,
                active_max_tokens,
                use_prompt_tools,
            ),
            WireProtocol::GoogleGemini => build_gemini_payload(
                system_prompt,
                turns,
                tools,
                vision_enabled,
                active_max_tokens,
                use_prompt_tools,
            ),
        };

        let payload_str = serde_json::to_string(&payload_val)
            .map_err(|e| format!("Failed encoding AI request JSON: {e}"))?;
        assert_no_source_leak(&payload_str)?;

        let agent = build_http_agent(90);
        let mut req = agent.post(&endpoint).header("Content-Type", "application/json");

        match spec.protocol {
            WireProtocol::OpenAiCompatible => {
                if let Some(key) = trimmed_secret {
                    if cfg.provider == ProviderId::AzureOpenAi {
                        req = req.header("api-key", key);
                    } else {
                        req = req.header("Authorization", &format!("Bearer {key}"));
                    }
                }
                if cfg.provider == ProviderId::OpenRouter {
                    req = req
                        .header("HTTP-Referer", "https://arunika.app")
                        .header("X-Title", "Arunika Render");
                }
            }
            WireProtocol::AnthropicMessages => {
                if let Some(key) = trimmed_secret {
                    req = req
                        .header("x-api-key", key)
                        .header("anthropic-version", "2023-06-01");
                }
            }
            WireProtocol::GoogleGemini => {
                if let Some(key) = trimmed_secret {
                    if cfg.use_bearer_oauth {
                        req = req.header("Authorization", &format!("Bearer {key}"));
                    } else {
                        req = req.header("x-goog-api-key", key);
                    }
                }
            }
        }

        let mut resp = match req.send(payload_str.as_bytes()) {
            Ok(r) => r,
            Err(e) => {
                if let Some(prev_err) = last_transient_error {
                    return Err(prev_err);
                }
                return Err(format!("{} network error: {e}", spec.short_badge));
            }
        };
        let status = resp.status().as_u16();
        let retry_after_secs = resp
            .headers()
            .get("retry-after")
            .and_then(|h| h.to_str().ok())
            .and_then(|s| s.trim().parse::<u64>().ok());
        let body = resp
            .body_mut()
            .read_to_string()
            .map_err(|e| format!("{} response read error: {e}", spec.short_badge))?;

        if !(200..300).contains(&status) {
            if matches!(status, 429 | 502 | 503 | 529)
                && rate_retries_used < opts.rate_limit_retries
            {
                last_transient_error = Some(format_provider_http_error(spec.short_badge, status, &body));
                let delay = if is_loopback_ep {
                    Duration::from_millis(50)
                } else {
                    let secs = retry_after_secs
                        .unwrap_or_else(|| (2u64 << rate_retries_used.min(3)).min(10))
                        .clamp(1, 10);
                    Duration::from_secs(secs)
                };
                rate_retries_used = rate_retries_used.saturating_add(1);
                std::thread::sleep(delay);
                continue;
            }
            if status == 402 {
                if let Some(afforded) = parse_afforded_tokens(&body) {
                    if afforded >= 128 && afforded < active_max_tokens {
                        active_max_tokens = ((afforded * 85) / 100).clamp(128, active_max_tokens - 1);
                        continue;
                    }
                }
            }
            if !tools.is_empty()
                && !use_prompt_tools
                && is_tool_use_unsupported_error(status, &body)
            {
                use_prompt_tools = true;
                continue;
            }
            if vision_enabled && is_vision_unsupported_error(status, &body) {
                vision_enabled = false;
                continue;
            }
            return Err(format_provider_http_error(spec.short_badge, status, &body));
        }

        let json_resp: Value = serde_json::from_str(&body)
            .map_err(|e| format!("{} returned invalid JSON: {e}", spec.short_badge))?;

        let mut parsed = match spec.protocol {
            WireProtocol::OpenAiCompatible => parse_openai_response(&json_resp)?,
            WireProtocol::AnthropicMessages => parse_anthropic_response(&json_resp)?,
            WireProtocol::GoogleGemini => parse_gemini_response(&json_resp)?,
        };
        if parsed.tool_calls.is_empty() && !tools.is_empty() {
            let mut recovered = extract_prompt_tool_calls(&parsed.assistant_text, tools);
            if recovered.is_empty() {
                if let Some(ref reasoning) = parsed.reasoning_text {
                    recovered = extract_prompt_tool_calls(reasoning, tools);
                }
            }
            if !recovered.is_empty() {
                parsed.tool_calls = recovered;
            }
        }
        parsed.used_prompt_tools = use_prompt_tools;
        parsed.used_text_only_fallback = initial_vision && !vision_enabled;
        return Ok(parsed);
    }

    Err(format!(
        "{} request did not succeed after compatibility retries.",
        spec.short_badge
    ))
}

/// Lightweight connectivity probe sending a tiny no-tool hello prompt against the configured provider.
pub fn test_provider_connection(
    cfg: &ProviderConfig,
    secret: Option<&str>,
) -> Result<String, String> {
    let turns = vec![ChatTurn {
        role: ChatRole::User,
        text: "Reply with the single word OK.".to_string(),
        images: Vec::new(),
        tool_calls: Vec::new(),
        tool_call_id: None,
        tool_name: None,
    }];
    let resp = call_model_turn_with_options(
        cfg,
        secret,
        "You are connecting to Arunika Render (a real-time architectural 3D renderer & path tracer). On requests you adjust Sun/Sky (set_environment), Light Objects (manage_lights), PBR Materials (set_materials), Camera/Views, Post-FX, and Render settings. Reply concisely with the word OK.",
        &turns,
        &[],
        TurnOptions {
            max_tokens: 64,
            force_text_only: true,
            ..TurnOptions::default()
        },
    )?;
    let snippet: String = resp.assistant_text.trim().chars().take(60).collect();
    Ok(format!(
        "{} ({}) connected cleanly: {}",
        cfg.provider.spec().short_badge,
        cfg.active_model(),
        if snippet.is_empty() { "OK" } else { &snippet }
    ))
}

/// Filter out non-chat models (embeddings, audio, image generation, moderation, etc.).
pub fn is_chat_model_id(provider: ProviderId, id: &str) -> bool {
    let lower = id.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    const BLOCKED_SUBSTRINGS: &[&str] = &[
        "embedding",
        "embed-",
        "text-embedding",
        "whisper",
        "tts-",
        "-tts",
        "transcribe",
        "moderation",
        "dall-e",
        "imagen",
        "flux",
        "stable-diffusion",
        "sdxl",
        "rerank",
        "realtime",
        "sora",
        "veo",
        "babbage",
        "davinci",
        "computer-use-preview",
        "lyria",
        "aqa",
    ];
    if BLOCKED_SUBSTRINGS.iter().any(|b| lower.contains(b)) {
        return false;
    }
    if provider == ProviderId::OpenAi && (lower.starts_with("ft:") || lower.contains("audio-preview")) {
        return false;
    }
    true
}

/// Parse raw JSON from a provider `/models` response into deduplicated, prioritized `DiscoveredModel`s.
pub fn parse_models_response(provider: ProviderId, body: &str) -> Result<Vec<DiscoveredModel>, String> {
    let v: Value = serde_json::from_str(body)
        .map_err(|e| format!("{} models JSON invalid: {e}", provider.spec().short_badge))?;
    let spec = provider.spec();
    let mut seen = HashSet::<String>::new();
    let mut out = Vec::<DiscoveredModel>::new();

    match spec.protocol {
        WireProtocol::GoogleGemini => {
            let arr = v
                .get("models")
                .and_then(|m| m.as_array())
                .ok_or_else(|| "Gemini /models response missing 'models' array".to_string())?;
            for item in arr {
                let raw_name = item.get("name").and_then(|s| s.as_str()).unwrap_or("");
                let id = raw_name.strip_prefix("models/").unwrap_or(raw_name).trim();
                if id.is_empty() || !is_chat_model_id(provider, id) {
                    continue;
                }
                if let Some(methods) = item
                    .get("supportedGenerationMethods")
                    .and_then(|m| m.as_array())
                {
                    let supports_gen = methods
                        .iter()
                        .any(|m| m.as_str() == Some("generateContent"));
                    if !supports_gen {
                        continue;
                    }
                }
                if !seen.insert(id.to_string()) {
                    continue;
                }
                let label = item
                    .get("displayName")
                    .and_then(|s| s.as_str())
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                    .unwrap_or(id)
                    .to_string();
                let supports_vision = infer_model_vision(provider, id);
                let lower_id = id.to_ascii_lowercase();
                let is_free = lower_id.contains("gemini-2.5-flash")
                    || lower_id.contains("gemini-2.0-flash")
                    || lower_id.contains("gemini-2.5-pro");
                out.push(DiscoveredModel {
                    id: id.to_string(),
                    label,
                    supports_vision,
                    supports_tools: true,
                    is_free,
                });
            }
        }
        WireProtocol::AnthropicMessages => {
            let arr = v
                .get("data")
                .and_then(|d| d.as_array())
                .ok_or_else(|| "Anthropic /models response missing 'data' array".to_string())?;
            for item in arr {
                let id = item.get("id").and_then(|s| s.as_str()).unwrap_or("").trim();
                if id.is_empty() || !is_chat_model_id(provider, id) {
                    continue;
                }
                if !seen.insert(id.to_string()) {
                    continue;
                }
                let label = item
                    .get("display_name")
                    .and_then(|s| s.as_str())
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                    .unwrap_or(id)
                    .to_string();
                let supports_vision = infer_model_vision(provider, id);
                let lower_id = id.to_ascii_lowercase();
                let is_free = lower_id.contains("gemini-2.5-flash")
                    || lower_id.contains("gemini-2.0-flash")
                    || lower_id.contains("gemini-2.5-pro");
                out.push(DiscoveredModel {
                    id: id.to_string(),
                    label,
                    supports_vision,
                    supports_tools: true,
                    is_free,
                });
            }
        }
        WireProtocol::OpenAiCompatible => {
            let arr = v
                .get("data")
                .and_then(|d| d.as_array())
                .or_else(|| v.as_array())
                .ok_or_else(|| format!("{} /models response missing model list", spec.short_badge))?;
            for item in arr {
                let id = item.get("id").and_then(|s| s.as_str()).unwrap_or("").trim();
                if id.is_empty() || !is_chat_model_id(provider, id) {
                    continue;
                }
                if let Some(mtype) = item.get("type").and_then(|t| t.as_str()) {
                    let t_low = mtype.to_ascii_lowercase();
                    if matches!(
                        t_low.as_str(),
                        "image" | "embedding" | "moderation" | "audio" | "rerank"
                    ) {
                        continue;
                    }
                }
                let supports_tools = if provider == ProviderId::OpenRouter && id == "openrouter/free" {
                    true
                } else if provider == ProviderId::CustomOpenAiCompatible {
                    // Local Ollama / LM Studio VLMs work most reliably with Universal JSON Actions.
                    false
                } else {
                    item.get("supported_parameters")
                        .and_then(|p| p.as_array())
                        .map(|params| params.iter().any(|x| x.as_str() == Some("tools")))
                        .unwrap_or(true)
                };
                if !seen.insert(id.to_string()) {
                    continue;
                }
                let label = item
                    .get("name")
                    .or_else(|| item.get("display_name"))
                    .and_then(|s| s.as_str())
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                    .unwrap_or(id)
                    .to_string();

                let mut supports_vision = infer_model_vision(provider, id);
                if provider == ProviderId::OpenRouter && id == "openrouter/free" {
                    supports_vision = true;
                } else if let Some(mods) = item
                    .get("architecture")
                    .and_then(|a| a.get("input_modalities"))
                    .and_then(|m| m.as_array())
                {
                    supports_vision = mods.iter().any(|x| x.as_str() == Some("image"));
                } else if let Some(mod_str) = item
                    .get("architecture")
                    .and_then(|a| a.get("modality"))
                    .and_then(|m| m.as_str())
                {
                    let lhs = mod_str.split("->").next().unwrap_or("");
                    if !lhs.is_empty() {
                        supports_vision = lhs.contains("image");
                    }
                } else if let Some(b) = item.get("supports_vision").and_then(|v| v.as_bool()) {
                    supports_vision = b;
                }

                // Keep regular vision models even without native OpenRouter `tools` routing
                // (they run via Universal JSON Actions). Drop non-vision text-only models lacking tools.
                if !supports_tools && !supports_vision {
                    seen.remove(id);
                    continue;
                }

                let is_free = id.ends_with(":free")
                    || id == "openrouter/free"
                    || matches!(
                        provider,
                        ProviderId::CustomOpenAiCompatible | ProviderId::Groq | ProviderId::Mistral
                    )
                    || pricing_is_free(item.get("pricing"));

                out.push(DiscoveredModel {
                    id: id.to_string(),
                    label,
                    supports_vision,
                    supports_tools,
                    is_free,
                });
            }
        }
    }

    // Prioritize curated known models -> (vision + native tools) -> regular vision (JSON) -> free -> A-Z.
    out.sort_by(|a, b| {
        let curated_a = spec.models.iter().position(|m| m.id == a.id);
        let curated_b = spec.models.iter().position(|m| m.id == b.id);
        match (curated_a, curated_b) {
            (Some(ia), Some(ib)) => ia.cmp(&ib),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => (
                a.supports_vision && a.supports_tools,
                a.supports_vision,
                a.supports_tools,
                a.is_free,
            )
                .cmp(&(
                    b.supports_vision && b.supports_tools,
                    b.supports_vision,
                    b.supports_tools,
                    b.is_free,
                ))
                .reverse()
                .then_with(|| a.id.to_ascii_lowercase().cmp(&b.id.to_ascii_lowercase())),
        }
    });

    Ok(out)
}

fn pricing_is_free(pricing: Option<&Value>) -> bool {
    let Some(p) = pricing else {
        return false;
    };
    let parse_price = |k: &str| -> Option<f64> {
        match p.get(k)? {
            Value::Number(n) => n.as_f64(),
            Value::String(s) => s.trim().parse::<f64>().ok(),
            _ => None,
        }
    };
    matches!(
        (parse_price("prompt"), parse_price("completion")),
        (Some(pr), Some(co)) if pr == 0.0 && co == 0.0
    )
}

/// Fetch live available chat/vision models from the selected provider's `/models` endpoint.
pub fn fetch_available_models(
    cfg: &ProviderConfig,
    secret: Option<&str>,
) -> Result<Vec<DiscoveredModel>, String> {
    let spec = cfg.provider.spec();
    let Some(url) = cfg.resolve_models_url()? else {
        return Err(format!(
            "{} uses deployment-specific URLs; enter your deployment model ID manually.",
            spec.short_badge
        ));
    };

    let trimmed_secret = secret.map(|s| s.trim()).filter(|s| !s.is_empty());
    let public_models_ok = cfg.provider == ProviderId::OpenRouter || spec.auth_kind == AuthKind::OptionalApiKey;
    if trimmed_secret.is_none() && !public_models_ok {
        return Err(format!(
            "Connect an API key or OAuth session first to scan {} models.",
            spec.short_badge
        ));
    }

    let agent = build_http_agent(20);
    let mut req = agent.get(&url);
    match spec.protocol {
        WireProtocol::OpenAiCompatible => {
            if let Some(key) = trimmed_secret {
                req = req.header("Authorization", &format!("Bearer {key}"));
            }
            if cfg.provider == ProviderId::OpenRouter {
                req = req
                    .header("HTTP-Referer", "https://arunika.app")
                    .header("X-Title", "Arunika Render");
            }
        }
        WireProtocol::AnthropicMessages => {
            if let Some(key) = trimmed_secret {
                req = req
                    .header("x-api-key", key)
                    .header("anthropic-version", "2023-06-01");
            }
        }
        WireProtocol::GoogleGemini => {
            if let Some(key) = trimmed_secret {
                if cfg.use_bearer_oauth {
                    req = req.header("Authorization", &format!("Bearer {key}"));
                } else {
                    req = req.header("x-goog-api-key", key);
                }
            }
        }
    }

    let mut resp = req
        .call()
        .map_err(|e| format!("{} model scan network error: {e}", spec.short_badge))?;
    let status = resp.status().as_u16();
    let body = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("{} model scan read error: {e}", spec.short_badge))?;

    if !(200..300).contains(&status) {
        return Err(format_provider_http_error(spec.short_badge, status, &body));
    }

    let models = parse_models_response(cfg.provider, &body)?;
    if models.is_empty() {
        return Err(format!("{} returned no usable chat/vision models.", spec.short_badge));
    }
    Ok(models)
}

fn parse_afforded_tokens(body: &str) -> Option<u32> {
    let lower = body.to_ascii_lowercase();
    let rest = lower
        .split_once("can only afford ")
        .or_else(|| lower.split_once("only afford "))?
        .1;
    let digits: String = rest
        .chars()
        .skip_while(|c| !c.is_ascii_digit())
        .take_while(|c| c.is_ascii_digit() || *c == ',')
        .filter(|c| c.is_ascii_digit())
        .collect();
    if digits.is_empty() {
        None
    } else {
        digits.parse::<u32>().ok()
    }
}

fn is_tool_use_unsupported_error(status: u16, body: &str) -> bool {
    if !matches!(status, 400 | 404 | 422) {
        return false;
    }
    let lower = body.to_ascii_lowercase();
    lower.contains("support tool use")
        || lower.contains("tool use is not supported")
        || lower.contains("tools are not supported")
        || lower.contains("tools is not supported")
        || lower.contains("does not support tools")
        || lower.contains("does not support tool")
        || lower.contains("no endpoints found that support tool")
        || lower.contains("function calling is not")
        || lower.contains("does not support function")
        || lower.contains("tool choice")
        || lower.contains("tool_choice")
        || lower.contains("cannot use tools")
        || lower.contains("unsupported parameter: tools")
}

/// Returns true when an HTTP error indicates a congested/unavailable free-tier model that should auto-rotate.
pub fn is_retryable_free_fallback_error(err: &str) -> bool {
    let lower = err.to_ascii_lowercase();
    lower.contains("http 429")
        || lower.contains("http 502")
        || lower.contains("http 503")
        || lower.contains("http 404")
        || lower.contains("http 402")
        || lower.contains("rate limit")
        || lower.contains("quota")
        || lower.contains("no endpoints found")
        || lower.contains("overloaded")
}

fn is_vision_unsupported_error(status: u16, body: &str) -> bool {
    if !matches!(status, 400 | 404 | 422) {
        return false;
    }
    let lower = body.to_ascii_lowercase();
    lower.contains("support image")
        || lower.contains("image input")
        || lower.contains("does not support images")
        || lower.contains("not support vision")
        || lower.contains("multimodal")
}

fn extract_error_message(body: &str) -> String {
    if let Ok(v) = serde_json::from_str::<Value>(body) {
        if let Some(msg) = v
            .get("error")
            .and_then(|e| e.get("message"))
            .and_then(|m| m.as_str())
            .or_else(|| v.get("message").and_then(|m| m.as_str()))
            .or_else(|| v.get("error").and_then(|e| e.as_str()))
        {
            return msg.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(260).collect();
        }
    }
    body.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(260).collect()
}

fn format_provider_http_error(badge: &str, status: u16, body: &str) -> String {
    let msg = extract_error_message(body);
    match status {
        401 | 403 => format!("{badge} authentication failed (HTTP {status}). Check API key / OAuth token: {msg}"),
        402 => format!("{badge} insufficient credits / max_tokens too high (HTTP 402): {msg}. Top up credits, lower Max tokens, or search 'free' in Scan Models."),
        404 => format!("{badge} model or tool endpoint unavailable (HTTP 404): {msg}. Click Scan Models to switch to a supported tool-capable model."),
        429 => format!("{badge} rate limit / quota reached (HTTP 429). Retry shortly or switch model: {msg}"),
        _ => format!("{badge} API error HTTP {status}: {msg}"),
    }
}

fn build_prompt_tools_system(system_prompt: &str, tools: &[ToolDefinition]) -> String {
    if tools.is_empty() {
        return system_prompt.to_string();
    }
    let available: Vec<&str> = tools.iter().map(|t| t.name).collect();
    let _ = available;
    format!(
        "{system_prompt}\n\n\
[Universal JSON Actions Mode — Works With Every Vision Model]\n\
Reply ONLY with one JSON object of Arunika actions (no prose needed while editing):\n\
{{\"actions\": [\n\
  {{\"tool\": \"set_environment\", \"args\": {{\"time_of_day_preset\": \"Noon|Blazing|Overcast|Dusk|Night\", \"sun_azimuth_deg\": 0..360, \"sun_elevation_deg\": 5..85, \"sun_intensity\": 1.0, \"sun_kelvin\": 5500, \"exposure_ev\": 0.0, \"auto_exposure\": true, \"shadow_brightness\": 1.0, \"bounce_gi\": 1.2, \"cloud_on\": true, \"fog_on\": false}}}},\n\
  {{\"tool\": \"batch_update_materials\", \"args\": {{\"updates\": [{{\"material_name\": \"M01\", \"template_preset\": \"Arch:OakWood\", \"roughness\": 0.45, \"metallic\": 0.0, \"specular\": 0.5, \"albedo\": [0.8, 0.8, 0.8], \"emissive\": false, \"emissive_intensity\": 0.0, \"emissive_light_only\": false, \"cast_shadow\": true, \"triplanar_uv\": false, \"edge_bevel_mm\": 1.5, \"double_sided\": false}}]}}}},\n\
  {{\"tool\": \"manage_lights\", \"args\": {{\"ops\": [{{\"action\": \"add|update|delete\", \"name\": \"KeyLight\", \"kind\": \"Point|Spot|Rect|Strip|Disc\", \"screen_uv\": [0.5, 0.25], \"surface_offset_m\": 0.08, \"aim_at\": [0.0, 0.8, 0.0], \"temperature_kelvin\": 3000, \"intensity_lumens\": 1800, \"size\": 0.25, \"cast_shadow\": true, \"light_only\": false, \"on\": true}}]}}}},\n\
  {{\"tool\": \"set_post_fx\", \"args\": {{\"tonemapping\": \"AgX|ACES Fitted|Reinhard\", \"bloom_intensity\": 0.18, \"grade_contrast\": 1.05, \"grade_saturation\": 1.02, \"ssao_enabled\": true, \"dof_enabled\": false}}}},\n\
  {{\"tool\": \"manage_scene\", \"args\": {{\"hide_layers\": [], \"show_layers\": [], \"show_light_source\": true}}}},\n\
  {{\"tool\": \"manage_views\", \"args\": {{\"action\": \"save_view\", \"name\": \"AI Look\"}}}},\n\
  {{\"tool\": \"capture_preview\", \"args\": {{}}}},\n\
  {{\"tool\": \"capture_material_swatches\", \"args\": {{\"max_materials\": 16}}}},\n\
  {{\"tool\": \"get_scene_summary\", \"args\": {{}}}},\n\
  {{\"tool\": \"configure_and_render\", \"args\": {{\"engine\": \"StudioPathTrace\", \"resolution\": \"1080p\", \"quality\": \"High\", \"denoise\": true, \"action\": \"configure_only\"}}}}\n\
]}}\n\
Keep the current camera untouched (never call `set_camera` to move eye/target/FOV). Include ONLY the tools and fields you actually want to change. Combine multiple tools in one `actions` array on your VERY FIRST reply using visible viewport anchors (`screen_uv` / `viewport_surface_anchors`) and materials (`M01..`) listed in the Scene Brief.\n\
ONLY when all edits look right and you have nothing left to change, reply in plain English prose with NO JSON."
    )
}

fn push_extracted_call(
    out: &mut Vec<ToolCallRequest>,
    allowed: &HashSet<&'static str>,
    raw_name: &str,
    obj: &serde_json::Map<String, Value>,
    explicit_args: Option<Value>,
) {
    let Some(canon) = crate::tools::canonical_tool_name(raw_name) else {
        return;
    };
    if !allowed.contains(canon) {
        return;
    }
    let arguments = if let Some(a) = explicit_args {
        if let Some(s) = a.as_str() {
            serde_json::from_str::<Value>(s).unwrap_or(a)
        } else {
            a
        }
    } else {
        let mut flat = serde_json::Map::new();
        for (k, v) in obj {
            if !matches!(k.as_str(), "tool" | "name" | "function" | "type") {
                flat.insert(k.clone(), v.clone());
            }
        }
        Value::Object(flat)
    };
    out.push(ToolCallRequest {
        id: format!("prompt_call_{}", out.len()),
        name: canon.to_string(),
        arguments,
    });
}

fn collect_calls_from_value(
    val: &Value,
    allowed: &HashSet<&'static str>,
    out: &mut Vec<ToolCallRequest>,
) {
    let Some(obj) = val.as_object() else {
        if let Some(arr) = val.as_array() {
            for item in arr {
                collect_calls_from_value(item, allowed, out);
            }
        }
        return;
    };

    if let Some(arr) = obj
        .get("actions")
        .or_else(|| obj.get("tool_calls"))
        .or_else(|| obj.get("calls"))
        .and_then(|c| c.as_array())
    {
        for tc in arr {
            if let Some(tc_obj) = tc.as_object() {
                let raw_name = tc_obj
                    .get("tool")
                    .or_else(|| tc_obj.get("name"))
                    .or_else(|| tc_obj.get("function").and_then(|f| f.get("name")))
                    .and_then(|n| n.as_str());
                if let Some(raw_name) = raw_name {
                    let explicit_args = tc_obj
                        .get("args")
                        .or_else(|| tc_obj.get("arguments"))
                        .or_else(|| tc_obj.get("input"))
                        .or_else(|| tc_obj.get("params"))
                        .or_else(|| tc_obj.get("function").and_then(|f| f.get("arguments")))
                        .cloned();
                    push_extracted_call(out, allowed, raw_name, tc_obj, explicit_args);
                } else if tc_obj.len() == 1 {
                    // Handles `{ "set_environment": { ... } }` shorthand
                    if let Some((k, v)) = tc_obj.iter().next() {
                        push_extracted_call(out, allowed, k, tc_obj, Some(v.clone()));
                    }
                }
            }
        }
        return;
    }

    if let Some(raw_name) = obj
        .get("tool")
        .or_else(|| obj.get("name"))
        .or_else(|| obj.get("function").and_then(|f| f.get("name")))
        .and_then(|n| n.as_str())
    {
        let explicit_args = obj
            .get("args")
            .or_else(|| obj.get("arguments"))
            .or_else(|| obj.get("input"))
            .or_else(|| obj.get("params"))
            .or_else(|| obj.get("function").and_then(|f| f.get("arguments")))
            .cloned();
        push_extracted_call(out, allowed, raw_name, obj, explicit_args);
    }
}

fn extract_prompt_tool_calls(text: &str, tools: &[ToolDefinition]) -> Vec<ToolCallRequest> {
    let allowed: HashSet<&'static str> = tools
        .iter()
        .filter_map(|t| crate::tools::canonical_tool_name(t.name))
        .collect();
    let mut out = Vec::new();

    // 1. Parse XML-style `<tool_call>...</tool_call>` blocks used by Qwen/Hermes/local VLMs.
    let mut cursor = text;
    while let Some(start) = cursor.find("<tool_call>") {
        let after_start = &cursor[start + "<tool_call>".len()..];
        if let Some(end) = after_start.find("</tool_call>") {
            let inner = after_start[..end].trim();
            if let Ok(val) = serde_json::from_str::<Value>(inner) {
                collect_calls_from_value(&val, &allowed, &mut out);
            }
            cursor = &after_start[end + "</tool_call>".len()..];
        } else {
            break;
        }
    }
    if !out.is_empty() {
        return out;
    }

    // 2. Scan balanced `{...}` and `[...]` JSON blocks anywhere in prose or ```json fences.
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let open = bytes[i];
        if open != b'{' && open != b'[' {
            i += 1;
            continue;
        }
        let close = if open == b'{' { b'}' } else { b']' };
        let mut depth = 0i32;
        let mut in_str = false;
        let mut esc = false;
        let mut end = None;
        let mut j = i;
        while j < bytes.len() {
            let b = bytes[j];
            if in_str {
                if esc {
                    esc = false;
                } else if b == b'\\' {
                    esc = true;
                } else if b == b'"' {
                    in_str = false;
                }
            } else if b == b'"' {
                in_str = true;
            } else if b == open {
                depth += 1;
            } else if b == close {
                depth -= 1;
                if depth == 0 {
                    end = Some(j + 1);
                    break;
                }
            }
            j += 1;
        }
        let Some(stop) = end else {
            break;
        };
        if let Ok(val) = serde_json::from_str::<Value>(&text[i..stop]) {
            collect_calls_from_value(&val, &allowed, &mut out);
        }
        i = stop;
    }
    out
}

fn is_openai_reasoning_model(provider: ProviderId, model: &str) -> bool {
    if !matches!(provider, ProviderId::OpenAi | ProviderId::AzureOpenAi) {
        return false;
    }
    let m = model.trim().to_ascii_lowercase();
    m.starts_with("o1") || m.starts_with("o3") || m.starts_with("o4") || m.starts_with("gpt-5")
}

fn build_openai_payload(
    provider: ProviderId,
    model: &str,
    system_prompt: &str,
    turns: &[ChatTurn],
    tools: &[ToolDefinition],
    vision_enabled: bool,
    max_tokens: u32,
    prompt_tools: bool,
) -> Value {
    let sys_text = if prompt_tools && !tools.is_empty() {
        build_prompt_tools_system(system_prompt, tools)
    } else {
        system_prompt.to_string()
    };
    let mut messages = vec![json!({
        "role": "system",
        "content": sys_text
    })];

    for turn in turns {
        match turn.role {
            ChatRole::User => {
                if vision_enabled && !turn.images.is_empty() {
                    let mut parts = vec![json!({"type": "text", "text": turn.text})];
                    for img in &turn.images {
                        if !img.label.is_empty() {
                            parts.push(json!({"type": "text", "text": format!("[Image: {}]", img.label)}));
                        }
                        parts.push(json!({
                            "type": "image_url",
                            "image_url": {
                                "url": format!("data:{};base64,{}", img.mime_type, img.base64_data)
                            }
                        }));
                    }
                    messages.push(json!({"role": "user", "content": parts}));
                } else {
                    let mut text = turn.text.clone();
                    if !turn.images.is_empty() && !vision_enabled {
                        text.push_str("\n[Note: active model is text/telemetry-only; inspect JSON photometric metrics & texture analysis.]");
                    }
                    messages.push(json!({"role": "user", "content": text}));
                }
            }
            ChatRole::Assistant => {
                if prompt_tools && !tools.is_empty() {
                    let mut text = turn.text.clone();
                    if !turn.tool_calls.is_empty() {
                        let tcs: Vec<Value> = turn
                            .tool_calls
                            .iter()
                            .map(|tc| json!({"name": tc.name, "arguments": tc.arguments}))
                            .collect();
                        let serialized = serde_json::to_string(&json!({ "tool_calls": tcs }))
                            .unwrap_or_else(|_| "{}".to_string());
                        if !text.trim().is_empty() {
                            text.push('\n');
                        }
                        text.push_str(&serialized);
                    }
                    messages.push(json!({"role": "assistant", "content": text}));
                } else {
                    let mut msg = json!({
                        "role": "assistant",
                        "content": if turn.text.is_empty() { Value::Null } else { Value::String(turn.text.clone()) }
                    });
                    if !turn.tool_calls.is_empty() {
                        let tcs: Vec<Value> = turn
                            .tool_calls
                            .iter()
                            .map(|tc| {
                                json!({
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.name,
                                        "arguments": serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".to_string())
                                    }
                                })
                            })
                            .collect();
                        msg.as_object_mut().unwrap().insert("tool_calls".to_string(), Value::Array(tcs));
                    }
                    messages.push(msg);
                }
            }
            ChatRole::Tool => {
                let mut tool_text = turn.text.clone();
                if !turn.images.is_empty() && !vision_enabled {
                    tool_text.push_str(" (images omitted for text-only model)");
                }
                if prompt_tools && !tools.is_empty() {
                    let fn_name = turn.tool_name.as_deref().unwrap_or("tool");
                    let prompt_msg = format!("[Tool result for {fn_name}]: {tool_text}");
                    if vision_enabled && !turn.images.is_empty() {
                        let mut parts = vec![json!({"type": "text", "text": prompt_msg})];
                        for img in &turn.images {
                            if !img.label.is_empty() {
                                parts.push(json!({"type": "text", "text": format!("[{}]", img.label)}));
                            }
                            parts.push(json!({
                                "type": "image_url",
                                "image_url": {
                                    "url": format!("data:{};base64,{}", img.mime_type, img.base64_data)
                                }
                            }));
                        }
                        messages.push(json!({"role": "user", "content": parts}));
                    } else {
                        messages.push(json!({"role": "user", "content": prompt_msg}));
                    }
                } else {
                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": turn.tool_call_id.clone().unwrap_or_else(|| "call_0".to_string()),
                        "content": tool_text
                    }));
                    if vision_enabled && !turn.images.is_empty() {
                        let mut parts = vec![json!({
                            "type": "text",
                            "text": "Visual capture(s) returned from previous tool execution:"
                        })];
                        for img in &turn.images {
                            if !img.label.is_empty() {
                                parts.push(json!({"type": "text", "text": format!("[{}]", img.label)}));
                            }
                            parts.push(json!({
                                "type": "image_url",
                                "image_url": {
                                    "url": format!("data:{};base64,{}", img.mime_type, img.base64_data)
                                }
                            }));
                        }
                        messages.push(json!({"role": "user", "content": parts}));
                    }
                }
            }
        }
    }

    let mut root = if is_openai_reasoning_model(provider, model) {
        json!({
            "model": model,
            "messages": messages,
            "max_completion_tokens": max_tokens
        })
    } else {
        json!({
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.25
        })
    };
    if provider == ProviderId::OpenRouter {
        let m = model.trim().to_ascii_lowercase();
        let is_openrouter_thinking = m.contains("thinking")
            || m.contains("reasoning")
            || m.contains("deepseek-r1")
            || m.contains("qwq")
            || m.contains("gemini-2.5")
            || m.contains("claude-3.7")
            || m.contains("claude-sonnet-4")
            || m.contains("claude-opus-4");
        if is_openrouter_thinking {
            root.as_object_mut()
                .unwrap()
                .insert("reasoning".to_string(), json!({"effort": "low"}));
        }
    }
    if !prompt_tools && !tools.is_empty() {
        let tool_defs: Vec<Value> = tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters
                    }
                })
            })
            .collect();
        root.as_object_mut().unwrap().insert("tools".to_string(), Value::Array(tool_defs));
        root.as_object_mut().unwrap().insert("tool_choice".to_string(), json!("auto"));
    }
    root
}

fn parse_openai_response(v: &Value) -> Result<ModelTurnResponse, String> {
    let choice0 = v
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|arr| arr.first())
        .ok_or_else(|| "OpenAI-compatible response missing choices[0]".to_string())?;
    let finish_reason = choice0
        .get("finish_reason")
        .and_then(|f| f.as_str())
        .map(|s| s.to_string());
    let msg = choice0
        .get("message")
        .ok_or_else(|| "OpenAI-compatible response missing choices[0].message".to_string())?;
    let reasoning_text = msg
        .get("reasoning")
        .or_else(|| msg.get("reasoning_content"))
        .and_then(|r| r.as_str())
        .map(|s| s.to_string())
        .filter(|s| !s.trim().is_empty());

    let assistant_text = match msg.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    };

    let mut tool_calls = Vec::new();
    if let Some(arr) = msg.get("tool_calls").and_then(|tc| tc.as_array()) {
        for (idx, tc) in arr.iter().enumerate() {
            let id = tc
                .get("id")
                .and_then(|x| x.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("call_{idx}"));
            let func = tc.get("function").unwrap_or(&Value::Null);
            let name = func
                .get("name")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            let arguments = match func.get("arguments") {
                Some(Value::String(raw)) if !raw.trim().is_empty() => {
                    serde_json::from_str(raw).unwrap_or_else(|_| json!({}))
                }
                Some(other @ Value::Object(_)) => other.clone(),
                _ => json!({}),
            };
            if !name.is_empty() {
                tool_calls.push(ToolCallRequest { id, name, arguments });
            }
        }
    }

    let usage = TokenUsage {
        input_tokens: v
            .get("usage")
            .and_then(|u| u.get("prompt_tokens"))
            .and_then(|n| n.as_u64())
            .unwrap_or(0),
        output_tokens: v
            .get("usage")
            .and_then(|u| u.get("completion_tokens"))
            .and_then(|n| n.as_u64())
            .unwrap_or(0),
    };

    Ok(ModelTurnResponse {
        assistant_text,
        tool_calls,
        usage,
        used_prompt_tools: false,
        used_text_only_fallback: false,
        finish_reason,
        reasoning_text,
    })
}

fn build_anthropic_payload(
    model: &str,
    system_prompt: &str,
    turns: &[ChatTurn],
    tools: &[ToolDefinition],
    vision_enabled: bool,
    max_tokens: u32,
    prompt_tools: bool,
) -> Value {
    let sys_text = if prompt_tools && !tools.is_empty() {
        build_prompt_tools_system(system_prompt, tools)
    } else {
        system_prompt.to_string()
    };
    let mut messages: Vec<Value> = Vec::new();

    for turn in turns {
        match turn.role {
            ChatRole::User => {
                let mut blocks = vec![json!({"type": "text", "text": turn.text})];
                if vision_enabled {
                    for img in &turn.images {
                        if !img.label.is_empty() {
                            blocks.push(json!({"type": "text", "text": format!("[Image: {}]", img.label)}));
                        }
                        blocks.push(json!({
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": img.mime_type,
                                "data": img.base64_data
                            }
                        }));
                    }
                }
                messages.push(json!({"role": "user", "content": blocks}));
            }
            ChatRole::Assistant => {
                if prompt_tools && !tools.is_empty() {
                    let mut text = turn.text.clone();
                    if !turn.tool_calls.is_empty() {
                        let tcs: Vec<Value> = turn
                            .tool_calls
                            .iter()
                            .map(|tc| json!({"name": tc.name, "arguments": tc.arguments}))
                            .collect();
                        let serialized = serde_json::to_string(&json!({ "tool_calls": tcs }))
                            .unwrap_or_else(|_| "{}".to_string());
                        if !text.trim().is_empty() {
                            text.push('\n');
                        }
                        text.push_str(&serialized);
                    }
                    messages.push(json!({"role": "assistant", "content": [{"type": "text", "text": text}]}));
                } else {
                    let mut blocks: Vec<Value> = Vec::new();
                    if !turn.text.trim().is_empty() {
                        blocks.push(json!({"type": "text", "text": turn.text}));
                    }
                    for tc in &turn.tool_calls {
                        blocks.push(json!({
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.arguments
                        }));
                    }
                    if blocks.is_empty() {
                        blocks.push(json!({"type": "text", "text": ""}));
                    }
                    messages.push(json!({"role": "assistant", "content": blocks}));
                }
            }
            ChatRole::Tool => {
                if prompt_tools && !tools.is_empty() {
                    let fn_name = turn.tool_name.as_deref().unwrap_or("tool");
                    let mut blocks = vec![json!({
                        "type": "text",
                        "text": format!("[Tool result for {fn_name}]: {}", turn.text)
                    })];
                    if vision_enabled {
                        for img in &turn.images {
                            blocks.push(json!({
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": img.mime_type,
                                    "data": img.base64_data
                                }
                            }));
                        }
                    }
                    messages.push(json!({"role": "user", "content": blocks}));
                } else {
                    let mut tool_content = vec![json!({"type": "text", "text": turn.text})];
                    if vision_enabled {
                        for img in &turn.images {
                            tool_content.push(json!({
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": img.mime_type,
                                    "data": img.base64_data
                                }
                            }));
                        }
                    }
                    let result_block = json!({
                        "type": "tool_result",
                        "tool_use_id": turn.tool_call_id.clone().unwrap_or_else(|| "tool_0".to_string()),
                        "content": tool_content
                    });
                    // Merge consecutive tool results into one user message per Anthropic Messages spec.
                    if let Some(last) = messages.last_mut() {
                        if last.get("role").and_then(|r| r.as_str()) == Some("user") {
                            if let Some(arr) = last.get_mut("content").and_then(|c| c.as_array_mut()) {
                                let all_tool_results = arr.iter().all(|b| {
                                    b.get("type").and_then(|t| t.as_str()) == Some("tool_result")
                                });
                                if all_tool_results {
                                    arr.push(result_block);
                                    continue;
                                }
                            }
                        }
                    }
                    messages.push(json!({"role": "user", "content": [result_block]}));
                }
            }
        }
    }

    let mut root = json!({
        "model": model,
        "max_tokens": max_tokens,
        "system": sys_text,
        "messages": messages,
        "temperature": 0.25
    });
    if !prompt_tools && !tools.is_empty() {
        let tool_defs: Vec<Value> = tools
            .iter()
            .map(|t| {
                json!({
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters
                })
            })
            .collect();
        root.as_object_mut().unwrap().insert("tools".to_string(), Value::Array(tool_defs));
    }
    root
}

fn parse_anthropic_response(v: &Value) -> Result<ModelTurnResponse, String> {
    let content = v
        .get("content")
        .and_then(|c| c.as_array())
        .ok_or_else(|| "Anthropic response missing content array".to_string())?;

    let mut texts = Vec::new();
    let mut tool_calls = Vec::new();
    for block in content {
        match block.get("type").and_then(|t| t.as_str()) {
            Some("text") => {
                if let Some(t) = block.get("text").and_then(|x| x.as_str()) {
                    texts.push(t);
                }
            }
            Some("tool_use") => {
                let id = block
                    .get("id")
                    .and_then(|x| x.as_str())
                    .unwrap_or("toolu_0")
                    .to_string();
                let name = block
                    .get("name")
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .to_string();
                let arguments = block.get("input").cloned().unwrap_or_else(|| json!({}));
                if !name.is_empty() {
                    tool_calls.push(ToolCallRequest { id, name, arguments });
                }
            }
            _ => {}
        }
    }

    let usage = TokenUsage {
        input_tokens: v
            .get("usage")
            .and_then(|u| u.get("input_tokens"))
            .and_then(|n| n.as_u64())
            .unwrap_or(0),
        output_tokens: v
            .get("usage")
            .and_then(|u| u.get("output_tokens"))
            .and_then(|n| n.as_u64())
            .unwrap_or(0),
    };

    Ok(ModelTurnResponse {
        assistant_text: texts.join("\n"),
        tool_calls,
        usage,
        used_prompt_tools: false,
        used_text_only_fallback: false,
        finish_reason: v.get("stop_reason").and_then(|s| s.as_str()).map(|s| s.to_string()),
        reasoning_text: None,
    })
}

fn build_gemini_payload(
    system_prompt: &str,
    turns: &[ChatTurn],
    tools: &[ToolDefinition],
    vision_enabled: bool,
    max_tokens: u32,
    prompt_tools: bool,
) -> Value {
    let sys_text = if prompt_tools && !tools.is_empty() {
        build_prompt_tools_system(system_prompt, tools)
    } else {
        system_prompt.to_string()
    };
    let mut contents: Vec<Value> = Vec::new();

    for turn in turns {
        match turn.role {
            ChatRole::User => {
                let mut parts = vec![json!({"text": turn.text})];
                if vision_enabled {
                    for img in &turn.images {
                        if !img.label.is_empty() {
                            parts.push(json!({"text": format!("[Image: {}]", img.label)}));
                        }
                        parts.push(json!({
                            "inlineData": {
                                "mimeType": img.mime_type,
                                "data": img.base64_data
                            }
                        }));
                    }
                }
                contents.push(json!({"role": "user", "parts": parts}));
            }
            ChatRole::Assistant => {
                if prompt_tools && !tools.is_empty() {
                    let mut text = turn.text.clone();
                    if !turn.tool_calls.is_empty() {
                        let tcs: Vec<Value> = turn
                            .tool_calls
                            .iter()
                            .map(|tc| json!({"name": tc.name, "arguments": tc.arguments}))
                            .collect();
                        let serialized = serde_json::to_string(&json!({ "tool_calls": tcs }))
                            .unwrap_or_else(|_| "{}".to_string());
                        if !text.trim().is_empty() {
                            text.push('\n');
                        }
                        text.push_str(&serialized);
                    }
                    contents.push(json!({"role": "model", "parts": [{"text": text}]}));
                } else {
                    let mut parts: Vec<Value> = Vec::new();
                    if !turn.text.trim().is_empty() {
                        parts.push(json!({"text": turn.text}));
                    }
                    for tc in &turn.tool_calls {
                        parts.push(json!({
                            "functionCall": {
                                "name": tc.name,
                                "args": tc.arguments
                            }
                        }));
                    }
                    if parts.is_empty() {
                        parts.push(json!({"text": ""}));
                    }
                    contents.push(json!({"role": "model", "parts": parts}));
                }
            }
            ChatRole::Tool => {
                if prompt_tools && !tools.is_empty() {
                    let fn_name = turn.tool_name.as_deref().unwrap_or("tool");
                    let mut parts = vec![json!({
                        "text": format!("[Tool result for {fn_name}]: {}", turn.text)
                    })];
                    if vision_enabled {
                        for img in &turn.images {
                            parts.push(json!({
                                "inlineData": {
                                    "mimeType": img.mime_type,
                                    "data": img.base64_data
                                }
                            }));
                        }
                    }
                    contents.push(json!({"role": "user", "parts": parts}));
                } else {
                    let fn_name = turn
                        .tool_name
                        .clone()
                        .unwrap_or_else(|| "tool".to_string());
                    let resp_obj: Value = serde_json::from_str(&turn.text)
                        .unwrap_or_else(|_| json!({"output": turn.text}));
                    let mut parts = vec![json!({
                        "functionResponse": {
                            "name": fn_name,
                            "response": resp_obj
                        }
                    })];
                    if vision_enabled {
                        for img in &turn.images {
                            parts.push(json!({
                                "inlineData": {
                                    "mimeType": img.mime_type,
                                    "data": img.base64_data
                                }
                            }));
                        }
                    }
                    contents.push(json!({"role": "user", "parts": parts}));
                }
            }
        }
    }

    let mut root = json!({
        "systemInstruction": {
            "parts": [{"text": sys_text}]
        },
        "contents": contents,
        "generationConfig": {
            "temperature": 0.25,
            "maxOutputTokens": max_tokens
        }
    });
    if !prompt_tools && !tools.is_empty() {
        let fn_decls: Vec<Value> = tools
            .iter()
            .map(|t| {
                json!({
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters
                })
            })
            .collect();
        root.as_object_mut().unwrap().insert(
            "tools".to_string(),
            json!([{"functionDeclarations": fn_decls}]),
        );
    }
    root
}

fn parse_gemini_response(v: &Value) -> Result<ModelTurnResponse, String> {
    let parts = v
        .get("candidates")
        .and_then(|c| c.as_array())
        .and_then(|arr| arr.first())
        .and_then(|c0| c0.get("content"))
        .and_then(|c| c.get("parts"))
        .and_then(|p| p.as_array())
        .ok_or_else(|| "Gemini response missing candidates[0].content.parts".to_string())?;

    let mut texts = Vec::new();
    let mut tool_calls = Vec::new();
    for (idx, part) in parts.iter().enumerate() {
        if let Some(t) = part.get("text").and_then(|x| x.as_str()) {
            texts.push(t);
        }
        if let Some(fc) = part.get("functionCall") {
            let name = fc
                .get("name")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            let arguments = fc.get("args").cloned().unwrap_or_else(|| json!({}));
            if !name.is_empty() {
                tool_calls.push(ToolCallRequest {
                    id: format!("gem_call_{idx}"),
                    name,
                    arguments,
                });
            }
        }
    }

    let usage = TokenUsage {
        input_tokens: v
            .get("usageMetadata")
            .and_then(|u| u.get("promptTokenCount"))
            .and_then(|n| n.as_u64())
            .unwrap_or(0),
        output_tokens: v
            .get("usageMetadata")
            .and_then(|u| u.get("candidatesTokenCount"))
            .and_then(|n| n.as_u64())
            .unwrap_or(0),
    };

    Ok(ModelTurnResponse {
        assistant_text: texts.join("\n"),
        tool_calls,
        usage,
        used_prompt_tools: false,
        used_text_only_fallback: false,
        finish_reason: v
            .get("candidates")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first())
            .and_then(|c0| c0.get("finishReason"))
            .and_then(|s| s.as_str())
            .map(|s| s.to_string()),
        reasoning_text: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::all_tool_definitions;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    fn serve_one_mock_http(
        status_line: &str,
        response_json: &str,
    ) -> (String, std::thread::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let status = status_line.to_string();
        let body = response_json.to_string();
        let handle = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            loop {
                match s.read(&mut tmp) {
                    Ok(0) => break,
                    Ok(n) => {
                        buf.extend_from_slice(&tmp[..n]);
                        let text = String::from_utf8_lossy(&buf);
                        if let Some(hdr_end) = text.find("\r\n\r\n") {
                            let cl = text[..hdr_end]
                                .lines()
                                .find_map(|l| {
                                    let (k, v) = l.split_once(':')?;
                                    if k.eq_ignore_ascii_case("content-length") {
                                        v.trim().parse::<usize>().ok()
                                    } else {
                                        None
                                    }
                                })
                                .unwrap_or(0);
                            if buf.len() >= hdr_end + 4 + cl {
                                break;
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
            let resp = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = s.write_all(resp.as_bytes());
            String::from_utf8_lossy(&buf).into_owned()
        });
        (format!("http://127.0.0.1:{port}/v1/mock"), handle)
    }

    #[test]
    fn openai_compatible_multimodal_tool_call_and_nous_fallback() {
        let mock_resp = r#"{
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "Inspecting preview.",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_scene_summary", "arguments": "{}"}
                    }]
                }
            }],
            "usage": {"prompt_tokens": 120, "completion_tokens": 25}
        }"#;
        let (url, h) = serve_one_mock_http("200 OK", mock_resp);
        let mut cfg = ProviderConfig::default();
        cfg.set_provider(ProviderId::OpenRouter);
        cfg.custom_endpoint = url;
        let turns = vec![ChatTurn {
            role: ChatRole::User,
            text: "Make this look golden hour.".to_string(),
            images: vec![ImageAttachment {
                label: "viewport".to_string(),
                mime_type: "image/jpeg".to_string(),
                base64_data: "AAAA".to_string(),
            }],
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
        }];
        let out = call_model_turn(&cfg, Some("sk-or-test"), "sys", &turns, &all_tool_definitions()).unwrap();
        let req_raw = h.join().unwrap();
        assert!(req_raw.contains("image_url"));
        assert!(req_raw.to_ascii_lowercase().contains("http-referer: https://arunika.app"));
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].name, "get_scene_summary");
        assert_eq!(out.usage.input_tokens, 120);

        // Now verify text-only Nous omits image_url cleanly.
        let (url2, h2) = serve_one_mock_http("200 OK", mock_resp);
        let mut nous_cfg = ProviderConfig::default();
        nous_cfg.set_provider(ProviderId::NousResearch);
        nous_cfg.custom_endpoint = url2;
        let _ = call_model_turn(&nous_cfg, Some("sk-nous"), "sys", &turns, &all_tool_definitions()).unwrap();
        let req2 = h2.join().unwrap();
        assert!(!req2.contains("image_url"));
    }

    #[test]
    fn anthropic_claude_adapter_parses_tool_use_and_headers() {
        let mock_resp = r#"{
            "content": [
                {"type": "text", "text": "Adjusting lighting."},
                {"type": "tool_use", "id": "toolu_abc", "name": "set_environment", "input": {"exposure_ev": 0.4}}
            ],
            "usage": {"input_tokens": 90, "output_tokens": 30}
        }"#;
        let (url, h) = serve_one_mock_http("200 OK", mock_resp);
        let mut cfg = ProviderConfig::default();
        cfg.set_provider(ProviderId::AnthropicClaude);
        cfg.custom_endpoint = url;
        let turns = vec![ChatTurn {
            role: ChatRole::User,
            text: "Brighten shadows.".to_string(),
            images: Vec::new(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
        }];
        let out = call_model_turn(&cfg, Some("sk-ant-test"), "sys", &turns, &all_tool_definitions()).unwrap();
        let raw = h.join().unwrap();
        assert!(raw.to_ascii_lowercase().contains("x-api-key: sk-ant-test"));
        assert!(raw.to_ascii_lowercase().contains("anthropic-version: 2023-06-01"));
        assert_eq!(out.tool_calls[0].name, "set_environment");
    }

    #[test]
    fn google_gemini_adapter_parses_function_call_and_429_error() {
        let mock_resp = r#"{
            "candidates": [{
                "content": {
                    "parts": [
                        {"text": "Framing facade."},
                        {"functionCall": {"name": "set_camera", "args": {"frame_facade": "Hero", "display_mode": "TwoPoint"}}}
                    ]
                }
            }],
            "usageMetadata": {"promptTokenCount": 55, "candidatesTokenCount": 14}
        }"#;
        let (url, h) = serve_one_mock_http("200 OK", mock_resp);
        let mut cfg = ProviderConfig::default();
        cfg.set_provider(ProviderId::GoogleGemini);
        cfg.custom_endpoint = url;
        let turns = vec![ChatTurn {
            role: ChatRole::User,
            text: "Hero angle".to_string(),
            images: Vec::new(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
        }];
        let out = call_model_turn(&cfg, Some("AIzaTest"), "sys", &turns, &all_tool_definitions()).unwrap();
        let raw = h.join().unwrap();
        assert!(raw.to_ascii_lowercase().contains("x-goog-api-key: aizatest"));
        assert_eq!(out.tool_calls[0].name, "set_camera");

        let (url_err, h_err) = serve_one_mock_http("429 Too Many Requests", r#"{"error":"quota"}"#);
        cfg.custom_endpoint = url_err;
        let err = call_model_turn(&cfg, Some("AIzaTest"), "sys", &turns, &[]).unwrap_err();
        let _ = h_err.join();
        assert!(err.contains("429"));
    }

    #[test]
    fn parse_models_handles_openai_openrouter_together_anthropic_and_gemini() {
        // 1) OpenRouter with architecture.input_modalities & embeddings filtered out
        let or_json = r#"{
            "data": [
                {"id": "openai/text-embedding-3-large", "name": "Embed"},
                {"id": "custom/vision-x", "name": "Vision X", "architecture": {"input_modalities": ["text", "image"]}},
                {"id": "google/gemini-2.5-pro", "name": "Gemini 2.5 Pro", "architecture": {"modality": "text+image->text"}}
            ]
        }"#;
        let or_models = parse_models_response(ProviderId::OpenRouter, or_json).unwrap();
        assert_eq!(or_models.len(), 2);
        assert_eq!(or_models[0].id, "google/gemini-2.5-pro");
        assert!(or_models[0].supports_vision);
        assert_eq!(or_models[1].id, "custom/vision-x");
        assert!(or_models[1].supports_vision);

        // 2) Together top-level array
        let tog_json = r#"[
            {"id": "meta-llama/Llama-Vision-Free", "type": "chat"},
            {"id": "stabilityai/stable-diffusion-xl", "type": "image"}
        ]"#;
        let tog_models = parse_models_response(ProviderId::TogetherAi, tog_json).unwrap();
        assert_eq!(tog_models.len(), 1);
        assert!(tog_models[0].supports_vision);

        // 3) Anthropic /v1/models
        let ant_json = r#"{"data": [{"id": "claude-sonnet-4-20250514", "display_name": "Claude Sonnet 4"}]}"#;
        let ant_models = parse_models_response(ProviderId::AnthropicClaude, ant_json).unwrap();
        assert_eq!(ant_models[0].label, "Claude Sonnet 4");

        // 4) Gemini /v1beta/models filtering generateContent and stripping models/
        let gem_json = r#"{
            "models": [
                {"name": "models/embedding-001", "displayName": "Embedding", "supportedGenerationMethods": ["embedContent"]},
                {"name": "models/gemini-2.5-flash", "displayName": "Gemini 2.5 Flash", "supportedGenerationMethods": ["generateContent", "countTokens"]}
            ]
        }"#;
        let gem_models = parse_models_response(ProviderId::GoogleGemini, gem_json).unwrap();
        assert_eq!(gem_models.len(), 1);
        assert_eq!(gem_models[0].id, "gemini-2.5-flash");
        assert!(gem_models[0].supports_vision);
    }

    #[test]
    fn fetch_available_models_hits_models_endpoint_with_auth() {
        let mock_resp = r#"{"data": [{"id": "gpt-4.1"}, {"id": "dall-e-3"}]}"#;
        let (chat_url, h) = serve_one_mock_http("200 OK", mock_resp);
        // Point custom endpoint at /v1/chat/completions so resolve_models_url transforms it to /v1/models
        let mut cfg = ProviderConfig::default();
        cfg.set_provider(ProviderId::OpenAi);
        cfg.custom_endpoint = format!("{chat_url}/chat/completions");
        let models = fetch_available_models(&cfg, Some("sk-openai-test")).unwrap();
        let req = h.join().unwrap();
        assert!(req.contains("GET /v1/mock/models"));
        assert!(req.to_ascii_lowercase().contains("authorization: bearer sk-openai-test"));
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].id, "gpt-4.1");
    }

    #[test]
    fn test_provider_connection_sends_small_max_tokens() {
        let mock_resp = r#"{
            "choices": [{"message": {"role": "assistant", "content": "OK"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1}
        }"#;
        let (url, h) = serve_one_mock_http("200 OK", mock_resp);
        let mut cfg = ProviderConfig::default();
        cfg.set_provider(ProviderId::OpenRouter);
        cfg.custom_endpoint = url;
        let msg = test_provider_connection(&cfg, Some("sk-or-test")).unwrap();
        let req = h.join().unwrap();
        assert!(msg.contains("connected cleanly"));
        assert!(req.contains("\"max_tokens\":64"));
    }

    #[test]
    fn call_model_turn_retries_402_with_afforded_max_tokens() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let h = std::thread::spawn(move || {
            let mut reqs = Vec::new();
            for idx in 0..2 {
                let (mut s, _) = listener.accept().unwrap();
                let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                loop {
                    match s.read(&mut tmp) {
                        Ok(0) => break,
                        Ok(n) => {
                            buf.extend_from_slice(&tmp[..n]);
                            let text = String::from_utf8_lossy(&buf);
                            if let Some(hdr_end) = text.find("\r\n\r\n") {
                                let cl = text[..hdr_end]
                                    .lines()
                                    .find_map(|l| {
                                        let (k, v) = l.split_once(':')?;
                                        if k.eq_ignore_ascii_case("content-length") {
                                            v.trim().parse::<usize>().ok()
                                        } else {
                                            None
                                        }
                                    })
                                    .unwrap_or(0);
                                if buf.len() >= hdr_end + 4 + cl {
                                    break;
                                }
                            }
                        }
                        Err(_) => break,
                    }
                }
                reqs.push(String::from_utf8_lossy(&buf).into_owned());
                let (status, body) = if idx == 0 {
                    (
                        "402 Payment Required",
                        r#"{"error":{"message":"You requested up to 65536 tokens, but can only afford 500."}}"#,
                    )
                } else {
                    (
                        "200 OK",
                        r#"{"choices":[{"message":{"role":"assistant","content":"Done"}}],"usage":{"prompt_tokens":15,"completion_tokens":4}}"#,
                    )
                };
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = s.write_all(resp.as_bytes());
            }
            reqs
        });

        let mut cfg = ProviderConfig::default();
        cfg.set_provider(ProviderId::OpenRouter);
        cfg.custom_endpoint = format!("http://127.0.0.1:{port}/v1/chat/completions");
        cfg.max_tokens = 2048;
        let turns = vec![ChatTurn {
            role: ChatRole::User,
            text: "Brighten scene".to_string(),
            images: Vec::new(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
        }];
        let out = call_model_turn(&cfg, Some("sk-or-test"), "sys", &turns, &[]).unwrap();
        let reqs = h.join().unwrap();
        assert_eq!(out.assistant_text, "Done");
        assert!(reqs[0].contains("\"max_tokens\":2048"));
        assert!(reqs[1].contains("\"max_tokens\":425"));
    }

    #[test]
    fn call_model_turn_falls_back_to_prompt_tools_on_404_unsupported_tools() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let h = std::thread::spawn(move || {
            let mut reqs = Vec::new();
            for idx in 0..2 {
                let (mut s, _) = listener.accept().unwrap();
                let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                loop {
                    match s.read(&mut tmp) {
                        Ok(0) => break,
                        Ok(n) => {
                            buf.extend_from_slice(&tmp[..n]);
                            let text = String::from_utf8_lossy(&buf);
                            if let Some(hdr_end) = text.find("\r\n\r\n") {
                                let cl = text[..hdr_end]
                                    .lines()
                                    .find_map(|l| {
                                        let (k, v) = l.split_once(':')?;
                                        if k.eq_ignore_ascii_case("content-length") {
                                            v.trim().parse::<usize>().ok()
                                        } else {
                                            None
                                        }
                                    })
                                    .unwrap_or(0);
                                if buf.len() >= hdr_end + 4 + cl {
                                    break;
                                }
                            }
                        }
                        Err(_) => break,
                    }
                }
                reqs.push(String::from_utf8_lossy(&buf).into_owned());
                let (status, body) = if idx == 0 {
                    (
                        "404 Not Found",
                        r#"{"error":{"message":"No endpoints found that support tool use."}}"#,
                    )
                } else {
                    (
                        "200 OK",
                        r#"{"choices":[{"message":{"role":"assistant","content":"{\"tool_calls\":[{\"name\":\"get_scene_summary\",\"arguments\":{}}]}"}}],"usage":{"prompt_tokens":20,"completion_tokens":12}}"#,
                    )
                };
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = s.write_all(resp.as_bytes());
            }
            reqs
        });

        let mut cfg = ProviderConfig::default();
        cfg.set_provider(ProviderId::OpenRouter);
        cfg.custom_endpoint = format!("http://127.0.0.1:{port}/v1/chat/completions");
        let turns = vec![ChatTurn {
            role: ChatRole::User,
            text: "Inspect scene".to_string(),
            images: Vec::new(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
        }];
        let out = call_model_turn(&cfg, Some("sk-or-test"), "sys", &turns, &all_tool_definitions()).unwrap();
        let reqs = h.join().unwrap();
        assert!(out.used_prompt_tools);
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].name, "get_scene_summary");
        assert!(reqs[0].contains("\"tools\""));
        assert!(!reqs[1].contains("\"tool_choice\""));
    }

    #[test]
    fn parse_models_keeps_regular_vision_models_without_native_tools_and_marks_free() {
        let raw = r#"{
            "data": [
                {
                    "id": "no/tools-vision:free",
                    "name": "Regular Free Vision Model",
                    "supported_parameters": ["temperature", "max_tokens"],
                    "architecture": {"input_modalities": ["text", "image"]},
                    "pricing": {"prompt": "0", "completion": "0"}
                },
                {
                    "id": "text/only-no-tools",
                    "name": "Plain Text Only",
                    "supported_parameters": ["temperature"],
                    "architecture": {"input_modalities": ["text"]},
                    "pricing": {"prompt": "0", "completion": "0"}
                },
                {
                    "id": "google/gemma-free:free",
                    "name": "Free Vision Tool Model",
                    "supported_parameters": ["tools", "temperature"],
                    "architecture": {"input_modalities": ["text", "image"]},
                    "pricing": {"prompt": "0", "completion": "0"}
                },
                {
                    "id": "paid/vision-model",
                    "name": "Paid Vision Tool Model",
                    "supported_parameters": ["tools"],
                    "architecture": {"input_modalities": ["text", "image"]},
                    "pricing": {"prompt": "0.000001", "completion": "0.000002"}
                }
            ]
        }"#;
        let models = parse_models_response(ProviderId::OpenRouter, raw).unwrap();
        assert_eq!(models.len(), 3);
        assert_eq!(models[0].id, "google/gemma-free:free");
        assert!(models[0].is_free && models[0].supports_tools && models[0].supports_vision);
        assert_eq!(models[1].id, "paid/vision-model");
        assert!(!models[1].is_free && models[1].supports_tools);
        assert_eq!(models[2].id, "no/tools-vision:free");
        assert!(models[2].supports_vision && !models[2].supports_tools && models[2].is_free);
    }

    #[test]
    fn extract_prompt_tool_calls_supports_universal_actions_xml_and_aliases() {
        let tools = all_tool_definitions();

        let actions_prose = r#"Here are the adjustments for your kitchen:
```json
{
  "actions": [
    {"tool": "set_exposure", "args": {"exposure": 0.45, "sun_kelvin": 5200}},
    {"tool": "set_materials", "args": {"name": "M01", "roughness": 0.35}},
    {"tool": "add_light", "light_name": "IslandSpot", "kind": "Spot", "lumens": 2400}
  ]
}
```"#;
        let calls = extract_prompt_tool_calls(actions_prose, &tools);
        assert_eq!(calls.len(), 3);
        assert_eq!(calls[0].name, "set_environment");
        assert_eq!(calls[1].name, "batch_update_materials");
        assert_eq!(calls[2].name, "manage_lights");

        let xml_tags = r#"<tool_call>{"name": "manage_lights", "arguments": {"ops": [{"action": "add", "name": "Strip01", "kind": "Strip"}]}}</tool_call>"#;
        let xml_calls = extract_prompt_tool_calls(xml_tags, &tools);
        assert_eq!(xml_calls.len(), 1);
        assert_eq!(xml_calls[0].name, "manage_lights");
    }

    #[test]
    fn call_model_turn_retries_429_and_succeeds() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();

        std::thread::spawn(move || {
            for idx in 0..2 {
                let (mut s, _) = listener.accept().unwrap();
                let _ = s.set_read_timeout(Some(std::time::Duration::from_secs(2)));
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                loop {
                    match s.read(&mut tmp) {
                        Ok(0) => break,
                        Ok(n) => {
                            buf.extend_from_slice(&tmp[..n]);
                            let text = String::from_utf8_lossy(&buf);
                            if let Some(hdr_end) = text.find("\r\n\r\n") {
                                let cl = text[..hdr_end]
                                    .lines()
                                    .find_map(|l| {
                                        let (k, v) = l.split_once(':')?;
                                        if k.eq_ignore_ascii_case("content-length") {
                                            v.trim().parse::<usize>().ok()
                                        } else {
                                            None
                                        }
                                    })
                                    .unwrap_or(0);
                                if buf.len() >= hdr_end + 4 + cl {
                                    break;
                                }
                            }
                        }
                        Err(_) => break,
                    }
                }
                if idx == 0 {
                    let body = r#"{"error":{"message":"Rate limit reached on free tier"}}"#;
                    let resp = format!(
                        "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = s.write_all(resp.as_bytes());
                } else {
                    let body = r#"{"choices":[{"message":{"role":"assistant","content":"{\"actions\":[{\"tool\":\"set_environment\",\"args\":{\"exposure_ev\":0.2}}]}"}}],"usage":{"prompt_tokens":20,"completion_tokens":15}}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = s.write_all(resp.as_bytes());
                }
            }
        });

        let mut cfg = ProviderConfig::default();
        cfg.set_provider(ProviderId::OpenRouter);
        cfg.custom_endpoint = format!("http://127.0.0.1:{port}/v1/chat/completions");
        let turns = vec![ChatTurn {
            role: ChatRole::User,
            text: "Adjust lighting".to_string(),
            images: Vec::new(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
        }];
        let out = call_model_turn(&cfg, Some("sk-or-test"), "sys", &turns, &all_tool_definitions()).unwrap();
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].name, "set_environment");
    }

    #[test]
    fn vision_override_enables_images_for_scanned_stealth_model() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            loop {
                match s.read(&mut tmp) {
                    Ok(0) => break,
                    Ok(n) => {
                        buf.extend_from_slice(&tmp[..n]);
                        let t = String::from_utf8_lossy(&buf);
                        if let Some(h) = t.find("\r\n\r\n") {
                            let cl = t[..h]
                                .lines()
                                .find_map(|l| {
                                    let (k, v) = l.split_once(':')?;
                                    if k.eq_ignore_ascii_case("content-length") {
                                        v.trim().parse::<usize>().ok()
                                    } else {
                                        None
                                    }
                                })
                                .unwrap_or(0);
                            if buf.len() >= h + 4 + cl {
                                break;
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
            let body = r#"{"choices":[{"message":{"role":"assistant","content":"{\"actions\":[{\"tool\":\"capture_preview\",\"args\":{}}]}"}}],"usage":{"prompt_tokens":10,"completion_tokens":8}}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = s.write_all(resp.as_bytes());
            String::from_utf8_lossy(&buf).to_string()
        });

        let mut cfg = ProviderConfig::default();
        cfg.set_provider(ProviderId::OpenRouter);
        cfg.model = "vendor/unrecognized-free-vlm".to_string();
        cfg.custom_endpoint = format!("http://127.0.0.1:{port}/v1/chat/completions");
        let turns = vec![ChatTurn {
            role: ChatRole::User,
            text: "Look".to_string(),
            images: vec![ImageAttachment {
                label: "Preview".to_string(),
                mime_type: "image/jpeg".to_string(),
                base64_data: "AAAA".to_string(),
            }],
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
        }];
        let out = call_model_turn_with_options(
            &cfg,
            Some("sk-or-test"),
            "sys",
            &turns,
            &all_tool_definitions(),
            TurnOptions {
                vision_override: Some(true),
                ..TurnOptions::default()
            },
        )
        .unwrap();
        assert_eq!(out.tool_calls.len(), 1);
        let req = handle.join().unwrap();
        assert!(req.contains("image_url"));
    }

    #[test]
    fn parse_models_marks_openrouter_free_router_and_local_ollama_free() {
        let or_raw = r#"{
            "data": [
                {
                    "id": "openrouter/free",
                    "name": "Free Models Router",
                    "supported_parameters": ["temperature"],
                    "architecture": {"input_modalities": ["text"]}
                }
            ]
        }"#;
        let or_models = parse_models_response(ProviderId::OpenRouter, or_raw).unwrap();
        assert_eq!(or_models.len(), 1);
        assert!(or_models[0].is_free && or_models[0].supports_vision && or_models[0].supports_tools);

        let ollama_raw = r#"{
            "data": [
                {"id": "qwen2.5vl:7b"},
                {"id": "nomic-embed-text:latest"}
            ]
        }"#;
        let local_models = parse_models_response(ProviderId::CustomOpenAiCompatible, ollama_raw).unwrap();
        assert_eq!(local_models.len(), 1);
        assert_eq!(local_models[0].id, "qwen2.5vl:7b");
        assert!(local_models[0].is_free && local_models[0].supports_vision && !local_models[0].supports_tools);
    }
}
