//! Floating in-app AI Render Director UI panel (`ai_panel.rs`).
//! Supports 14 trusted AI providers via OAuth PKCE & Windows Credential Manager.

use crate::ai_director::{AiDirectorState, AiLogKind};
use crate::ui_theme::{
    animated_surface_button, animated_tab_button, floating_hud_frame, pal,
};
use arunika_ai::providers::{is_free_model_id, AuthKind, ProviderId, ToolCallingMode};

fn format_model_mode_tag(supports_vision: bool, supports_tools: bool, is_free: bool) -> String {
    let base = match (supports_vision, supports_tools) {
        (true, true) => "Vision · Tools",
        (true, false) => "Vision · JSON",
        (false, true) => "Telemetry · Tools",
        (false, false) => "Telemetry · JSON",
    };
    if is_free {
        format!("{base} · Free")
    } else {
        base.to_string()
    }
}

fn curated_supports_tools(model_id: &str) -> bool {
    !model_id.to_ascii_lowercase().contains("qwen2.5-vl")
}

fn apply_budget_preset(
    ai: &mut AiDirectorState,
    provider: ProviderId,
    endpoint: &str,
    model: &str,
    free_only: bool,
    tool_mode: ToolCallingMode,
    auto_scan: bool,
) {
    ai.config.provider = provider;
    ai.config.custom_endpoint = endpoint.to_string();
    ai.config.model = model.to_string();
    ai.config.budget_mode = true;
    ai.config.free_models_only = free_only;
    ai.config.tool_mode = tool_mode;
    ai.config.max_iterations = 2;
    ai.api_key_draft.clear();
    ai.test_status = None;
    ai.scan_status = None;
    ai.model_search.clear();
    ai.save_config_now();
    if auto_scan {
        ai.scan_models_req = true;
    }
}
use bevy::prelude::*;
use bevy_egui::{egui, EguiContexts};

const QUICK_GOALS: &[(&str, &str)] = &[
    (
        "Detect Textures & PBR",
        "Inspect the material swatch contact sheet and calibrate realistic PBR roughness, metallic, glass IOR/transmission, and surface detail while protecting crisp signage/logos.",
    ),
    (
        "Golden Hour Exterior",
        "Compose a balanced architectural golden-hour exterior mood for the current viewport with warm low sun (22 deg elevation, ~3600K), rich sky fill, and subtle warm interior accent lights visible in the frame.",
    ),
    (
        "Warm Cozy Interior",
        "Create a realistic bright interior atmosphere for the visible room with natural daylight bounce, balanced exposure EV, warm 2800K-3200K downlights/strips on visible ceiling anchors, and soft shadows.",
    ),
    (
        "Twilight Glow",
        "Set an architectural twilight dusk look (-4 deg to 3 deg sun, deep sky) with glowing warm interior lights placed inside visible rooms so windows shine cleanly without blowing out highlights.",
    ),
    (
        "Studio Bright",
        "Configure clean neutral daytime lighting (~5600K) with soft AgX contrast, realistic specular reflections, and balanced highlights/shadows.",
    ),
    (
        "Stage & Balance Shot",
        "Enhance the current viewport composition cleanly with subtle depth-of-field, crisp PBR materials, and balanced lighting without moving the camera.",
    ),
];

pub(crate) fn ai_director_ui(
    mut contexts: EguiContexts,
    mut ai: ResMut<AiDirectorState>,
    mut ui_state: ResMut<crate::arunika_ui::UiState>,
) {
    let Ok(ctx) = contexts.ctx_mut() else {
        return;
    };
    if !ai.panel_open || ai.hide_overlays_for_capture {
        return;
    }

    let vp = if ui_state.safe_viewport_rect.is_positive() {
        ui_state.safe_viewport_rect
    } else {
        return;
    };
    let panel_w = 372.0_f32.min((vp.width() - 24.0).max(280.0));
    let top_clear = (vp.top() + 50.0).max(96.0);
    let bottom_clear = (vp.bottom() - 56.0).max(top_clear + 240.0);
    let max_h = (bottom_clear - top_clear).max(240.0);
    let default_pos = egui::pos2((vp.right() - panel_w - 12.0).max(vp.left() + 8.0), top_clear);

    let mut open = ai.panel_open;
    egui::Window::new("AI Render Director")
        .id(egui::Id::new("arunika-ai-director-window"))
        .open(&mut open)
        .default_pos(default_pos)
        .constrain_to(egui::Rect::from_min_max(
            egui::pos2(vp.left() + 4.0, top_clear),
            egui::pos2(vp.right() - 4.0, bottom_clear),
        ))
        .default_width(panel_w)
        .max_height(max_h)
        .resizable(true)
        .collapsible(false)
        .frame(floating_hud_frame())
        .show(ctx, |ui| {
            let p = pal();
            let spec = ai.config.provider.spec();
            let has_secret = ai.current_provider_has_secret();
            let ready = has_secret || spec.auth_kind == AuthKind::OptionalApiKey;

            // Header bar: provider status + Settings toggle.
            ui.horizontal(|ui| {
                let dot_col = if ready { p.accent } else { egui::Color32::from_rgb(235, 175, 58) };
                let (dot_rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                ui.painter().circle_filled(dot_rect.center(), 4.2, dot_col);

                ui.vertical(|ui| {
                    ui.label(
                        egui::RichText::new(spec.short_badge)
                            .strong()
                            .size(12.5)
                            .color(p.text),
                    );
                    ui.label(
                        egui::RichText::new(ai.config.active_model())
                            .size(10.5)
                            .color(p.text_dim),
                    );
                });

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if animated_tab_button(
                        ui,
                        "ai-settings-toggle",
                        if ai.settings_open { "Hide Setup" } else { "Provider Setup" },
                        ai.settings_open,
                        egui::vec2(96.0, 24.0),
                    )
                    .clicked()
                    {
                        ai.settings_open = !ai.settings_open;
                    }
                });
            });

            ui.add_space(4.0);
            ui.separator();

            let body_max_h = (ui.available_height() - 40.0).max(160.0);
            egui::ScrollArea::vertical()
                .id_salt("ai-director-body-scroll")
                .max_height(body_max_h)
                .show(ui, |ui| {
            // Collapsible Provider, Auth (OAuth / API Key), & Privacy Settings.
            if ai.settings_open {
                egui::Frame::group(ui.style())
                    .fill(p.panel2)
                    .corner_radius(egui::CornerRadius::same(8))
                    .inner_margin(egui::Margin::same(8))
                    .show(ui, |ui| {
                        let vault_notice = if cfg!(windows) {
                            "Zero Arunika source code is ever sent. Keys stay in Windows Credential Manager."
                        } else {
                            "Zero Arunika source code is ever sent. Keys stay in local secure vault (~/.config/arunika-render/vault.json)."
                        };
                        ui.label(
                            egui::RichText::new(vault_notice)
                                .size(10.5)
                                .color(p.text_dim),
                        );
                        ui.add_space(4.0);

                        // 1-Click $0 Free & Budget Setup Strip
                        ui.label(
                            egui::RichText::new("Free & Budget Setup ($0):")
                                .size(10.5)
                                .color(p.accent),
                        );
                        ui.horizontal_wrapped(|ui| {
                            if ui
                                .small_button("OpenRouter Free")
                                .on_hover_text("Uses openrouter/free auto-router ($0, free browser OAuth or free API key)")
                                .clicked()
                            {
                                apply_budget_preset(
                                    &mut *ai,
                                    ProviderId::OpenRouter,
                                    "",
                                    "openrouter/free",
                                    true,
                                    ToolCallingMode::Auto,
                                    true,
                                );
                            }
                            if ui
                                .small_button("Gemini Free")
                                .on_hover_text("Google AI Studio Free API tier ($0, no credit card)")
                                .clicked()
                            {
                                apply_budget_preset(
                                    &mut *ai,
                                    ProviderId::GoogleGemini,
                                    "",
                                    "gemini-2.5-flash",
                                    false,
                                    ToolCallingMode::Auto,
                                    false,
                                );
                            }
                            if ui
                                .small_button("Groq Free")
                                .on_hover_text("GroqCloud Free Tier with Llama 4 Scout Vision ($0)")
                                .clicked()
                            {
                                apply_budget_preset(
                                    &mut *ai,
                                    ProviderId::Groq,
                                    "",
                                    "meta-llama/llama-4-scout-17b-16e-instruct",
                                    false,
                                    ToolCallingMode::Auto,
                                    false,
                                );
                            }
                            if ui
                                .small_button("Ollama (Local)")
                                .on_hover_text("100% Free & Offline local vision models via Ollama on port 11434 (no API key)")
                                .clicked()
                            {
                                apply_budget_preset(
                                    &mut *ai,
                                    ProviderId::CustomOpenAiCompatible,
                                    "http://localhost:11434/v1/chat/completions",
                                    "qwen2.5vl:7b",
                                    true,
                                    ToolCallingMode::JsonActionsOnly,
                                    true,
                                );
                            }
                            if ui
                                .small_button("LM Studio (Local)")
                                .on_hover_text("100% Free & Offline local vision models via LM Studio on port 1234 (no API key)")
                                .clicked()
                            {
                                apply_budget_preset(
                                    &mut *ai,
                                    ProviderId::CustomOpenAiCompatible,
                                    "http://localhost:1234/v1/chat/completions",
                                    "qwen2.5-vl-7b-instruct",
                                    true,
                                    ToolCallingMode::JsonActionsOnly,
                                    true,
                                );
                            }
                        });
                        ui.add_space(4.0);

                        // Provider ComboBox (14 trusted providers)
                        let prev_pid = ai.config.provider;
                        egui::ComboBox::from_id_salt("ai-provider-select")
                            .width(ui.available_width())
                            .selected_text(spec.display_name)
                            .show_ui(ui, |ui| {
                                for &pid in ProviderId::all() {
                                    let ps = pid.spec();
                                    let badge = if ai.stored_keys.contains(&pid) {
                                        format!("[Ready] {}", ps.display_name)
                                    } else {
                                        ps.display_name.to_string()
                                    };
                                    ui.selectable_value(&mut ai.config.provider, pid, badge);
                                }
                            });
                        if ai.config.provider != prev_pid {
                            let next = ai.config.provider;
                            ai.config.provider = prev_pid;
                            ai.config.set_provider(next);
                            ai.api_key_draft.clear();
                            ai.test_status = None;
                            ai.scan_status = None;
                            ai.model_search.clear();
                            ai.save_config_now();
                            if (ai.stored_keys.contains(&next) || next == ProviderId::OpenRouter)
                                && !ai.scanned_models.contains_key(&next)
                            {
                                ai.scan_models_req = true;
                            }
                        }

                        let spec = ai.config.provider.spec();
                        ui.add_space(3.0);
                        ui.label(egui::RichText::new(spec.oauth_note).size(10.5).color(p.text_dim));

                        // Model dropdown + live Auto-Scan + search filter + Free-only filter
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Model:").size(11.0).color(p.text_dim));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui
                                    .checkbox(&mut ai.config.free_models_only, "Free only ($0)")
                                    .on_hover_text("Show only $0 / :free / local models in the selector")
                                    .changed()
                                {
                                    ai.save_config_now();
                                }
                            });
                        });
                        let scanned_for_provider = ai.scanned_models.get(&ai.config.provider).cloned();
                        let active_model_label = scanned_for_provider
                            .as_ref()
                            .and_then(|list| list.iter().find(|m| m.id == ai.config.active_model()))
                            .map(|m| {
                                let tag = format_model_mode_tag(
                                    m.supports_vision,
                                    m.supports_tools,
                                    m.is_free,
                                );
                                format!("{} ({tag})", m.label)
                            })
                            .or_else(|| {
                                spec.models
                                    .iter()
                                    .find(|m| m.id == ai.config.active_model())
                                    .map(|m| {
                                        let is_free = is_free_model_id(
                                            ai.config.provider,
                                            m.id,
                                            &ai.config.custom_endpoint,
                                        );
                                        let tag = format_model_mode_tag(
                                            m.supports_vision,
                                            curated_supports_tools(m.id),
                                            is_free,
                                        );
                                        format!("{} ({tag})", m.label)
                                    })
                            })
                            .unwrap_or_else(|| ai.config.active_model().to_string());

                        ui.horizontal(|ui| {
                            let scan_btn_label = if ai.scan_rx.is_some() {
                                "Scanning..."
                            } else {
                                "Scan Models"
                            };
                            let combo_w = (ui.available_width() - 92.0).max(120.0);
                            egui::ComboBox::from_id_salt("ai-model-select")
                                .width(combo_w)
                                .selected_text(active_model_label)
                                .show_ui(ui, |ui| {
                                    if let Some(list) = scanned_for_provider.as_ref() {
                                        if list.len() > 12 {
                                            ui.horizontal(|ui| {
                                                ui.label(egui::RichText::new("Filter:").size(10.5).color(p.text_dim));
                                                ui.add(
                                                    egui::TextEdit::singleline(&mut ai.model_search)
                                                        .hint_text("free / gemini / claude / gpt...")
                                                        .desired_width(150.0),
                                                );
                                            });
                                            ui.separator();
                                        }
                                        let q = ai.model_search.trim().to_ascii_lowercase();
                                        let mut shown = 0usize;
                                        for m in list {
                                            if ai.config.free_models_only
                                                && !m.is_free
                                                && ai.config.provider != ProviderId::CustomOpenAiCompatible
                                            {
                                                continue;
                                            }
                                            let matches_free = q == "free" && m.is_free;
                                            if !q.is_empty()
                                                && !matches_free
                                                && !m.id.to_ascii_lowercase().contains(&q)
                                                && !m.label.to_ascii_lowercase().contains(&q)
                                            {
                                                continue;
                                            }
                                            let tag = format_model_mode_tag(
                                                m.supports_vision,
                                                m.supports_tools,
                                                m.is_free,
                                            );
                                            let label = if m.label == m.id {
                                                format!("{} [{}]", m.id, tag)
                                            } else {
                                                format!("{} ({}) [{}]", m.label, m.id, tag)
                                            };
                                            if ui
                                                .selectable_label(ai.config.model == m.id, label)
                                                .clicked()
                                            {
                                                ai.config.model = m.id.clone();
                                                ai.save_config_now();
                                            }
                                            shown += 1;
                                            if shown >= 120 {
                                                ui.label(
                                                    egui::RichText::new("Refine filter to view more models...")
                                                        .size(10.0)
                                                        .color(p.text_dim),
                                                );
                                                break;
                                            }
                                        }
                                    } else {
                                        for m in spec.models {
                                            let is_free = is_free_model_id(
                                                ai.config.provider,
                                                m.id,
                                                &ai.config.custom_endpoint,
                                            );
                                            if ai.config.free_models_only
                                                && !is_free
                                                && ai.config.provider != ProviderId::CustomOpenAiCompatible
                                            {
                                                continue;
                                            }
                                            let tag = format_model_mode_tag(
                                                m.supports_vision,
                                                curated_supports_tools(m.id),
                                                is_free,
                                            );
                                            let label = format!("{} [{}]", m.label, tag);
                                            if ui
                                                .selectable_label(ai.config.model == m.id, label)
                                                .clicked()
                                            {
                                                ai.config.model = m.id.to_string();
                                                ai.save_config_now();
                                            }
                                        }
                                    }
                                });

                            if ui
                                .add_enabled(
                                    ai.scan_rx.is_none(),
                                    egui::Button::new(scan_btn_label).min_size(egui::vec2(84.0, 22.0)),
                                )
                                .on_hover_text("Query the provider's /models endpoint to populate available models and auto-pick one if the current model is missing")
                                .clicked()
                            {
                                ai.scan_models_req = true;
                            }
                        });

                        if let Some(status) = &ai.scan_status {
                            ui.label(
                                egui::RichText::new(status)
                                    .size(10.5)
                                    .color(p.text_dim),
                            );
                        }

                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Model ID:").size(11.0).color(p.text_dim));
                            if ui
                                .add(
                                    egui::TextEdit::singleline(&mut ai.config.model)
                                        .desired_width(ui.available_width()),
                                )
                                .changed()
                            {
                                ai.save_config_now();
                            }
                        });

                        if spec.requires_custom_endpoint || !ai.config.custom_endpoint.trim().is_empty() {
                            ui.horizontal(|ui| {
                                ui.label(egui::RichText::new("Endpoint URL:").size(11.0).color(p.text_dim));
                                if ui
                                    .add(
                                        egui::TextEdit::singleline(&mut ai.config.custom_endpoint)
                                            .hint_text("http://localhost:11434/v1/chat/completions or https://...")
                                            .desired_width(ui.available_width()),
                                    )
                                    .changed()
                                {
                                    ai.save_config_now();
                                }
                            });
                        }

                        // OAuth PKCE Section (OpenRouter & Gemini)
                        if spec.oauth_supported {
                            ui.add_space(4.0);
                            if ai.config.provider == ProviderId::GoogleGemini {
                                ui.horizontal(|ui| {
                                    ui.label(egui::RichText::new("Client ID:").size(10.5).color(p.text_dim));
                                    if ui
                                        .add(
                                            egui::TextEdit::singleline(&mut ai.config.google_oauth_client_id)
                                                .hint_text("Optional Google Desktop OAuth Client ID")
                                                .desired_width(ui.available_width()),
                                        )
                                        .changed()
                                    {
                                        ai.save_config_now();
                                    }
                                });
                            }
                            ui.horizontal(|ui| {
                                if let Some(auth_url) = ai.oauth.as_ref().map(|f| f.auth_url.clone()) {
                                    if animated_surface_button(
                                        ui,
                                        "ai-oauth-cancel",
                                        "Cancel Browser Sign-In",
                                        true,
                                        egui::vec2(170.0, 24.0),
                                    )
                                    .clicked()
                                    {
                                        ai.cancel_oauth_req = true;
                                    }
                                    if ui.button("Copy URL").clicked() {
                                        ctx.copy_text(auth_url);
                                    }
                                } else if animated_surface_button(
                                    ui,
                                    "ai-oauth-start",
                                    "Sign in in Browser (OAuth)",
                                    false,
                                    egui::vec2(190.0, 26.0),
                                )
                                .clicked()
                                {
                                    ai.start_oauth_req = Some(ai.config.provider);
                                }
                            });
                        }

                        // API Key Entry & Credential Manager Controls
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("API Key:").size(11.0).color(p.text_dim));
                            ui.add(
                                egui::TextEdit::singleline(&mut ai.api_key_draft)
                                    .password(true)
                                    .hint_text(if has_secret {
                                        if cfg!(windows) {
                                            "Saved in Credential Manager (paste new to replace)"
                                        } else {
                                            "Saved in local secure vault (paste new to replace)"
                                        }
                                    } else if spec.auth_kind == AuthKind::OptionalApiKey {
                                        "Optional for local Ollama / LM Studio"
                                    } else {
                                        "Paste provider API key..."
                                    })
                                    .desired_width(ui.available_width()),
                            );
                        });
                        ui.horizontal(|ui| {
                            if animated_surface_button(
                                ui,
                                "ai-save-key",
                                "Save Key",
                                false,
                                egui::vec2(72.0, 24.0),
                            )
                            .clicked()
                            {
                                ai.save_key_req = Some((ai.config.provider, ai.api_key_draft.clone()));
                            }
                            if has_secret
                                && animated_surface_button(
                                    ui,
                                    "ai-clear-key",
                                    "Clear",
                                    false,
                                    egui::vec2(54.0, 24.0),
                                )
                                .clicked()
                            {
                                ai.clear_key_req = Some(ai.config.provider);
                            }
                            if animated_surface_button(
                                ui,
                                "ai-test-conn",
                                "Test",
                                false,
                                egui::vec2(52.0, 24.0),
                            )
                            .clicked()
                            {
                                ai.test_connection_req = true;
                            }
                            if !spec.key_help_url.is_empty() && ui.link("Get key").clicked() {
                                ui.ctx().open_url(egui::OpenUrl::new_tab(spec.key_help_url));
                            }
                        });

                        if let Some(status) = &ai.test_status {
                            ui.label(egui::RichText::new(status).size(10.5).color(p.text_dim));
                        }

                        ui.add_space(4.0);
                        let mut changed = false;
                        changed |= ui
                            .checkbox(
                                &mut ai.config.mask_paths,
                                "Mask local paths & client filenames (M01, L01)",
                            )
                            .changed();
                        changed |= ui
                            .checkbox(
                                &mut ai.config.send_images,
                                "Send compressed viewport & texture swatches",
                            )
                            .changed();
                        changed |= ui
                            .checkbox(
                                &mut ai.config.autopilot_render,
                                "Autopilot final renders (skip approval prompt)",
                            )
                            .changed();
                        changed |= ui
                            .checkbox(
                                &mut ai.config.budget_mode,
                                "Budget / Free Mode (640px previews, 1-shot batch, 429 auto-fallback)",
                            )
                            .on_hover_text("Optimizes requests for $0 free tiers: smaller 640px previews, 1-shot edits, rate-limit backoff, and automatic backup free model switching.")
                            .changed();
                        ui.checkbox(
                            &mut ai.lock_camera,
                            "Lock camera view (keep current framing)",
                        )
                        .on_hover_text("Prevents AI Director from orbiting, moving, or changing camera lens/mode; all placements stay strictly in this viewport.");
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Control mode:").size(11.0).color(p.text_dim));
                            egui::ComboBox::from_id_salt("ai-tool-mode-select")
                                .width(220.0)
                                .selected_text(ai.config.tool_mode.label())
                                .show_ui(ui, |ui| {
                                    for mode in ToolCallingMode::ALL {
                                        if ui
                                            .selectable_label(ai.config.tool_mode == mode, mode.label())
                                            .clicked()
                                        {
                                            ai.config.tool_mode = mode;
                                            changed = true;
                                        }
                                    }
                                });
                        });
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Max steps:").size(11.0).color(p.text_dim));
                            let mut steps = ai.config.max_iterations as i32;
                            if ui.add(egui::Slider::new(&mut steps, 1..=8)).changed() {
                                ai.config.max_iterations = steps as u8;
                                changed = true;
                            }
                        });
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Max tokens:").size(11.0).color(p.text_dim));
                            let mut tok = ai.config.max_tokens.clamp(256, 8192);
                            if ui
                                .add(egui::Slider::new(&mut tok, 256..=8192).step_by(128.0))
                                .on_hover_text("Output token budget per request (auto-lowers on HTTP 402 credit limits)")
                                .changed()
                            {
                                ai.config.max_tokens = tok;
                                changed = true;
                            }
                        });
                        if ai.config.max_tokens < 1536 {
                            ui.label(
                                egui::RichText::new("Tip: 2048+ Max tokens recommended so thinking/vision models can output full scene actions.")
                                    .size(10.0)
                                    .color(p.text_dim),
                            );
                        }
                        if changed {
                            ai.save_config_now();
                        }
                    });
                ui.add_space(6.0);
            }

            // 1-Click Architectural Goals
            ui.label(egui::RichText::new("Quick Goals").size(11.0).color(p.text_dim));
            ui.horizontal_wrapped(|ui| {
                for (chip, goal) in QUICK_GOALS {
                    if ui
                        .add_enabled(!ai.running, egui::Button::new(*chip).small())
                        .clicked()
                    {
                        ai.prompt_draft = (*goal).to_string();
                        ai.start_run_req = Some((*goal).to_string());
                    }
                }
            });

            ui.add_space(6.0);
            ui.add_enabled(
                !ai.running,
                egui::TextEdit::multiline(&mut ai.prompt_draft)
                    .desired_rows(3)
                    .desired_width(ui.available_width())
                    .hint_text("Describe your target lighting, PBR textures, framing, or render goal..."),
            );

            ui.add_space(3.0);
            ui.add_enabled_ui(!ai.running, |ui| {
                ui.checkbox(
                    &mut ai.lock_camera,
                    "Lock camera view (keep current framing)",
                )
                .on_hover_text("Prevents AI Director from orbiting, moving, or changing camera lens/mode; all placements stay strictly in this viewport.");
            });

            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ai.running {
                    if animated_surface_button(
                        ui,
                        "ai-cancel-run",
                        "Cancel Run",
                        true,
                        egui::vec2(104.0, 28.0),
                    )
                    .clicked()
                    {
                        ai.cancel_run_req = true;
                    }
                    ui.label(
                        egui::RichText::new(format!(
                            "Step {}/{} · {}",
                            ai.iter_progress.0, ai.iter_progress.1, ai.status_text
                        ))
                        .size(11.0)
                        .color(p.accent),
                    );
                } else {
                    if animated_tab_button(
                        ui,
                        "ai-direct-scene",
                        "Direct Scene",
                        true,
                        egui::vec2(116.0, 28.0),
                    )
                    .clicked()
                    {
                        ai.start_run_req = Some(ai.prompt_draft.clone());
                    }
                    ui.label(
                        egui::RichText::new(&ai.status_text)
                            .size(11.0)
                            .color(p.text_dim),
                    );
                }
            });

            // Pending heavy render confirmation card
            if let Some(approval) = ai.pending_render_approval.clone() {
                ui.add_space(6.0);
                egui::Frame::group(ui.style())
                    .fill(p.input)
                    .stroke(egui::Stroke::new(1.0, p.accent))
                    .corner_radius(egui::CornerRadius::same(8))
                    .inner_margin(egui::Margin::same(8))
                    .show(ui, |ui| {
                        ui.label(
                            egui::RichText::new("Render Ready for Approval")
                                .strong()
                                .size(11.5)
                                .color(p.text),
                        );
                        ui.label(
                            egui::RichText::new(format!(
                                "{} · {:?} · {} · {} SPP",
                                approval.engine.label(),
                                approval.resolution,
                                approval.quality.name(),
                                approval.studio_spp
                            ))
                            .size(11.0)
                            .color(p.text_dim),
                        );
                        ui.horizontal(|ui| {
                            if animated_tab_button(
                                ui,
                                "ai-approve-render",
                                "Approve & Render Now",
                                true,
                                egui::vec2(158.0, 26.0),
                            )
                            .clicked()
                            {
                                ai.approve_render_req = true;
                            }
                            if ui.button("Dismiss").clicked() {
                                ai.pending_render_approval = None;
                            }
                        });
                    });
            }

            // Action Log
            if !ai.logs.is_empty() {
                ui.add_space(6.0);
                ui.label(
                    egui::RichText::new(format!(
                        "Action Log (tokens: {} in / {} out)",
                        ai.last_usage.input_tokens, ai.last_usage.output_tokens
                    ))
                    .size(10.5)
                    .color(p.text_dim),
                );
                egui::ScrollArea::vertical()
                    .id_salt("ai-director-log-scroll")
                    .max_height(155.0)
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        for entry in &ai.logs {
                            let col = match entry.kind {
                                AiLogKind::Error => egui::Color32::from_rgb(235, 95, 95),
                                AiLogKind::Warning => egui::Color32::from_rgb(235, 175, 58),
                                AiLogKind::ToolCall => p.accent,
                                AiLogKind::ToolResult | AiLogKind::Info => p.text_dim,
                                AiLogKind::Assistant => p.text,
                            };
                            ui.label(egui::RichText::new(&entry.message).size(11.0).color(col));
                        }
                    });
            }

            }); // end ai-director-body-scroll

            // Footer: Revert Checkpoint + Before/After A/B Compare
            ui.add_space(6.0);
            ui.separator();
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(
                        ai.checkpoint.is_some() && !ai.running,
                        egui::Button::new("Revert AI Changes"),
                    )
                    .clicked()
                {
                    ai.revert_checkpoint_req = true;
                }
                if ui
                    .add_enabled(
                        ai.before_preview.is_some() && ai.after_preview.is_some(),
                        egui::Button::new("Before / After Compare"),
                    )
                    .clicked()
                {
                    ui_state.open_hdr_compare_ai_req = true;
                    ai.panel_open = false;
                    ai.reopen_panel_after_compare = true;
                    ai.compare_was_open = false;
                }
            });
        });

    ai.panel_open = open;
}
