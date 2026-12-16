//! Interactive Post-Render HDR Studio & Before/After A/B Split Compare (`hdr_studio.rs`).
//! Operates non-destructively on the cached linear `HdrImage` in `LatestRenderBuffer`, plus
//! side-by-side Before / After preview comparisons from `AiDirectorState`.

use crate::ai_director::AiDirectorState;
use crate::arunika_ui::{notify, screenshot_path, ModelPath, UiState};
use crate::render_engine::buffer::{HdrImage, ToneMapMode};
use crate::render_engine::{dither_bayer_4x4, LatestRenderBuffer};
use crate::ui_theme::{animated_tab_button, floating_hud_frame, pal};
use arunika_ai::telemetry::analyze_linear_rgba;
use bevy::prelude::*;
use bevy_egui::{egui, EguiContexts};
use std::path::PathBuf;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum CompareSource {
    #[default]
    LatestHdrRender,
    AiBeforeAfterPreview,
}

#[derive(Resource)]
pub(crate) struct HdrStudioState {
    pub open: bool,
    pub source: CompareSource,
    pub ab_compare: bool,
    pub ab_split: f32,
    pub exposure_offset_ev: f32,
    pub tonemap: ToneMapMode,
    pub saturation: f32,
    pub contrast: f32,
    pub sharpen: f32,
    pub cached_generation: u64,
    pub cached_preview_hdr: Option<HdrImage>,
    pub before_tex: Option<egui::TextureHandle>,
    pub after_tex: Option<egui::TextureHandle>,
    pub last_render_sig: u64,
}

impl Default for HdrStudioState {
    fn default() -> Self {
        Self {
            open: false,
            source: CompareSource::LatestHdrRender,
            ab_compare: true,
            ab_split: 0.5,
            exposure_offset_ev: 0.0,
            tonemap: ToneMapMode::AgX,
            saturation: 1.0,
            contrast: 1.0,
            sharpen: 0.0,
            cached_generation: u64::MAX,
            cached_preview_hdr: None,
            before_tex: None,
            after_tex: None,
            last_render_sig: 0,
        }
    }
}

impl HdrStudioState {
    pub fn reset_adjustments(&mut self, default_tm: ToneMapMode) {
        self.exposure_offset_ev = 0.0;
        self.tonemap = default_tm;
        self.saturation = 1.0;
        self.contrast = 1.0;
        self.sharpen = 0.0;
    }

    fn params_signature(&self, buf_gen: u64, ai_gen: u64) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (self.source as u8).hash(&mut h);
        buf_gen.hash(&mut h);
        ai_gen.hash(&mut h);
        self.exposure_offset_ev.to_bits().hash(&mut h);
        (self.tonemap as u8).hash(&mut h);
        self.saturation.to_bits().hash(&mut h);
        self.contrast.to_bits().hash(&mut h);
        self.sharpen.to_bits().hash(&mut h);
        h.finish()
    }
}

/// Non-destructive linear HDR -> sRGB RGBA8 pipeline (clone -> linear grade -> tonemap+EV -> sharpen -> dither).
pub(crate) fn grade_hdr_to_rgba(
    hdr: &HdrImage,
    exposure_offset_ev: f32,
    tonemap: ToneMapMode,
    saturation: f32,
    contrast: f32,
    sharpen: f32,
) -> image::RgbaImage {
    let mut work = hdr.clone();
    work.apply_grade_hdr(saturation, contrast);
    let mut rgba = work.to_rgba8_srgb(tonemap, exposure_offset_ev);
    if sharpen > 0.01 {
        rgba = crate::post::sharpen_image(rgba, sharpen.clamp(0.0, 1.0));
    }
    dither_bayer_4x4(&mut rgba);
    rgba
}

fn rgba_to_egui_texture(
    ctx: &egui::Context,
    name: &str,
    img: &image::RgbaImage,
) -> egui::TextureHandle {
    let color = egui::ColorImage::from_rgba_unmultiplied(
        [img.width() as usize, img.height() as usize],
        img.as_raw(),
    );
    ctx.load_texture(name, color, egui::TextureOptions::LINEAR)
}

fn graded_export_path(buf: &LatestRenderBuffer, model_path: &std::path::Path, ui: &UiState, exr: bool) -> PathBuf {
    if let Some(orig) = buf.output_path.as_ref() {
        let stem = orig
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("arunika");
        let ext = if exr { "exr" } else { "png" };
        let parent = orig.parent().unwrap_or_else(|| std::path::Path::new("."));
        return crate::arunika_ui::unique_output_path(&parent.join(format!("{stem}-graded.{ext}")));
    }
    screenshot_path(model_path, &ui.render_output_dir, exr)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn hdr_studio_ui(
    mut contexts: EguiContexts,
    mut studio: ResMut<HdrStudioState>,
    mut ui_state: ResMut<UiState>,
    latest_buf: Option<Res<LatestRenderBuffer>>,
    ai: Res<AiDirectorState>,
    model_path: Res<ModelPath>,
) {
    if ui_state.toggle_hdr_studio_req {
        ui_state.toggle_hdr_studio_req = false;
        studio.open = !studio.open;
    }
    if ui_state.open_hdr_compare_ai_req {
        ui_state.open_hdr_compare_ai_req = false;
        studio.open = true;
        studio.source = CompareSource::AiBeforeAfterPreview;
        studio.ab_compare = true;
    }
    ui_state.hdr_studio_open_mirror = studio.open;

    if !studio.open || ai.hide_overlays_for_capture {
        return;
    }
    let Ok(ctx) = contexts.ctx_mut() else {
        return;
    };

    let buf_gen = latest_buf.as_ref().map(|b| b.generation).unwrap_or(0);
    let ai_gen = ai.preview_pair_generation;

    // Refresh downscaled cached HDR buffer whenever a new render finishes.
    if studio.cached_generation != buf_gen {
        studio.cached_generation = buf_gen;
        studio.cached_preview_hdr = latest_buf.as_ref().and_then(|b| {
            b.hdr.as_ref().map(|h| {
                let max_side = h.width.max(h.height);
                if max_side > 1120 {
                    let scale = 1120.0 / max_side as f32;
                    h.resize_area(
                        ((h.width as f32 * scale).round() as u32).max(1),
                        ((h.height as f32 * scale).round() as u32).max(1),
                    )
                } else {
                    h.clone()
                }
            })
        });
        if let Some(b) = latest_buf.as_ref() {
            studio.reset_adjustments(b.tonemap);
        }
        studio.last_render_sig = 0;
    }

    let sig = studio.params_signature(buf_gen, ai_gen);
    if sig != studio.last_render_sig {
        studio.last_render_sig = sig;
        match studio.source {
            CompareSource::LatestHdrRender => {
                if let Some(prev_hdr) = studio.cached_preview_hdr.as_ref() {
                    let orig_tm = latest_buf
                        .as_ref()
                        .map(|b| b.tonemap)
                        .unwrap_or(ToneMapMode::AgX);
                    let before_rgba = grade_hdr_to_rgba(prev_hdr, 0.0, orig_tm, 1.0, 1.0, 0.0);
                    let after_rgba = grade_hdr_to_rgba(
                        prev_hdr,
                        studio.exposure_offset_ev,
                        studio.tonemap,
                        studio.saturation,
                        studio.contrast,
                        studio.sharpen,
                    );
                    studio.before_tex = Some(rgba_to_egui_texture(ctx, "hdr_before", &before_rgba));
                    studio.after_tex = Some(rgba_to_egui_texture(ctx, "hdr_after", &after_rgba));
                } else {
                    studio.before_tex = None;
                    studio.after_tex = None;
                }
            }
            CompareSource::AiBeforeAfterPreview => {
                studio.before_tex = ai
                    .before_preview
                    .as_ref()
                    .map(|img| rgba_to_egui_texture(ctx, "ai_before", img));
                studio.after_tex = ai
                    .after_preview
                    .as_ref()
                    .map(|img| rgba_to_egui_texture(ctx, "ai_after", img));
            }
        }
    }

    let vp = ctx.viewport_rect();
    let win_w = (vp.width() - 160.0).clamp(520.0, 1060.0);
    let win_h = (vp.height() - 190.0).clamp(360.0, 680.0);
    let default_pos = egui::pos2(
        (vp.center().x - win_w * 0.5).max(vp.left() + 16.0),
        (vp.top() + 98.0).max(98.0),
    );
    let mut open = studio.open;
    let mut back_to_ai = false;

    egui::Window::new("HDR Studio & A/B Compare")
        .id(egui::Id::new("arunika-hdr-studio-window"))
        .open(&mut open)
        .default_pos(default_pos)
        .default_size([win_w, win_h])
        .resizable(true)
        .collapsible(false)
        .frame(floating_hud_frame())
        .show(ctx, |ui| {
            let p = pal();

            // Top switcher bar: Latest HDR Render vs AI Before/After Preview + A/B split toggle.
            ui.horizontal(|ui| {
                if animated_tab_button(
                    ui,
                    "hdr-src-latest",
                    "Latest HDR Render",
                    studio.source == CompareSource::LatestHdrRender,
                    egui::vec2(142.0, 26.0),
                )
                .clicked()
                {
                    studio.source = CompareSource::LatestHdrRender;
                }
                if animated_tab_button(
                    ui,
                    "hdr-src-ai",
                    "AI Before / After",
                    studio.source == CompareSource::AiBeforeAfterPreview,
                    egui::vec2(138.0, 26.0),
                )
                .clicked()
                {
                    studio.source = CompareSource::AiBeforeAfterPreview;
                }
                ui.separator();
                ui.checkbox(&mut studio.ab_compare, "A/B Split Compare");
                if studio.source == CompareSource::AiBeforeAfterPreview {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("Back to AI Director").clicked() {
                            back_to_ai = true;
                        }
                    });
                }
            });

            ui.add_space(6.0);
            ui.separator();

            let avail_h = (ui.available_height() - 8.0).max(240.0);
            ui.horizontal(|ui| {
                let side_w = 246.0;
                let canvas_w = (ui.available_width() - side_w - 14.0).max(240.0);

                // Left: Preview & Interactive A/B Split Compare Canvas
                egui::Frame::group(ui.style())
                    .fill(egui::Color32::from_rgb(14, 16, 20))
                    .corner_radius(egui::CornerRadius::same(8))
                    .show(ui, |ui| {
                        ui.set_min_size(egui::vec2(canvas_w, avail_h));
                        if let Some((after_id, tex_size)) = studio
                            .after_tex
                            .as_ref()
                            .map(|t| (t.id(), t.size_vec2().max(egui::vec2(1.0, 1.0))))
                        {
                            let fit = (canvas_w / tex_size.x).min((avail_h - 12.0) / tex_size.y);
                            let draw_size = tex_size * fit;
                            let (rect, resp) = ui.allocate_exact_size(
                                egui::vec2(canvas_w, avail_h),
                                egui::Sense::click_and_drag(),
                            );
                            let img_rect = egui::Rect::from_center_size(rect.center(), draw_size);

                            // Paint After across full rect.
                            ui.painter().image(
                                after_id,
                                img_rect,
                                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                                egui::Color32::WHITE,
                            );

                            if studio.ab_compare {
                                if let Some(before_id) = studio.before_tex.as_ref().map(|t| t.id()) {
                                    if resp.dragged() || resp.clicked() {
                                        if let Some(pos) = resp.interact_pointer_pos() {
                                            studio.ab_split = ((pos.x - img_rect.left())
                                                / img_rect.width().max(1.0))
                                            .clamp(0.02, 0.98);
                                        }
                                    }
                                    let split = studio.ab_split.clamp(0.02, 0.98);
                                    let split_x = img_rect.left() + img_rect.width() * split;
                                    let left_rect = egui::Rect::from_min_max(
                                        img_rect.min,
                                        egui::pos2(split_x, img_rect.max.y),
                                    );
                                    ui.painter().image(
                                        before_id,
                                        left_rect,
                                        egui::Rect::from_min_max(
                                            egui::pos2(0.0, 0.0),
                                            egui::pos2(split, 1.0),
                                        ),
                                        egui::Color32::WHITE,
                                    );
                                    ui.painter().line_segment(
                                        [
                                            egui::pos2(split_x, img_rect.top()),
                                            egui::pos2(split_x, img_rect.bottom()),
                                        ],
                                        egui::Stroke::new(2.0, egui::Color32::WHITE),
                                    );
                                    ui.painter().circle_filled(
                                        egui::pos2(split_x, img_rect.center().y),
                                        9.0,
                                        p.accent,
                                    );
                                    ui.painter().text(
                                        img_rect.left_top() + egui::vec2(10.0, 8.0),
                                        egui::Align2::LEFT_TOP,
                                        "Before",
                                        egui::FontId::proportional(12.0),
                                        egui::Color32::WHITE,
                                    );
                                    ui.painter().text(
                                        img_rect.right_top() + egui::vec2(-10.0, 8.0),
                                        egui::Align2::RIGHT_TOP,
                                        "After",
                                        egui::FontId::proportional(12.0),
                                        egui::Color32::WHITE,
                                    );
                                }
                            }
                        } else {
                            ui.centered_and_justified(|ui| {
                                let msg = if studio.source == CompareSource::LatestHdrRender {
                                    "No cached HDR render yet.\nRun Render Image (Realtime Tiled or Studio Path Trace) first."
                                } else {
                                    "No AI Before/After previews captured yet.\nRun an AI Director session first."
                                };
                                ui.label(egui::RichText::new(msg).color(p.text_dim));
                            });
                        }
                    });

                // Right: Live Non-Destructive HDR Sliders & Export
                ui.vertical(|ui| {
                    ui.set_width(side_w);
                    if studio.source == CompareSource::LatestHdrRender {
                        if let Some(buf) = latest_buf.as_ref().filter(|b| b.hdr.is_some()) {
                            let hdr = buf.hdr.as_ref().unwrap();
                            let tel = analyze_linear_rgba(&hdr.data, hdr.width, hdr.height);
                            ui.label(
                                egui::RichText::new(format!(
                                    "{} · {}×{}",
                                    buf.engine.label(),
                                    hdr.width,
                                    hdr.height
                                ))
                                .strong()
                                .size(11.5)
                                .color(p.text),
                            );
                            ui.label(
                                egui::RichText::new(format!(
                                    "p50 {:.2} · clip {:.1}% · crush {:.1}%",
                                    tel.p50_luma, tel.clipped_pct, tel.crushed_pct
                                ))
                                .size(10.5)
                                .color(p.text_dim),
                            );
                            ui.add_space(6.0);

                            ui.label(egui::RichText::new("Exposure Offset (EV)").size(11.0).color(p.text_dim));
                            ui.add(egui::Slider::new(&mut studio.exposure_offset_ev, -3.0..=3.0).step_by(0.05));

                            ui.label(egui::RichText::new("Tone Mapping").size(11.0).color(p.text_dim));
                            let tm_label = match studio.tonemap {
                                ToneMapMode::AgX => "AgX",
                                ToneMapMode::AcesFitted => "ACES Fitted",
                                ToneMapMode::Reinhard => "Reinhard",
                                ToneMapMode::None => "None",
                            };
                            egui::ComboBox::from_id_salt("hdr-studio-tonemap")
                                .width(side_w)
                                .selected_text(tm_label)
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(&mut studio.tonemap, ToneMapMode::AgX, "AgX");
                                    ui.selectable_value(&mut studio.tonemap, ToneMapMode::AcesFitted, "ACES Fitted");
                                    ui.selectable_value(&mut studio.tonemap, ToneMapMode::Reinhard, "Reinhard");
                                    ui.selectable_value(&mut studio.tonemap, ToneMapMode::None, "None");
                                });

                            ui.label(egui::RichText::new("Saturation").size(11.0).color(p.text_dim));
                            ui.add(egui::Slider::new(&mut studio.saturation, 0.0..=2.0).step_by(0.02));

                            ui.label(egui::RichText::new("Contrast").size(11.0).color(p.text_dim));
                            ui.add(egui::Slider::new(&mut studio.contrast, 0.5..=2.0).step_by(0.02));

                            ui.label(egui::RichText::new("Sharpen").size(11.0).color(p.text_dim));
                            ui.add(egui::Slider::new(&mut studio.sharpen, 0.0..=1.0).step_by(0.05));

                            ui.add_space(8.0);
                            if ui.button("Reset Sliders").clicked() {
                                studio.reset_adjustments(buf.tonemap);
                            }

                            ui.add_space(8.0);
                            if animated_tab_button(
                                ui,
                                "hdr-save-png",
                                "Save Graded PNG",
                                true,
                                egui::vec2(side_w, 28.0),
                            )
                            .clicked()
                            {
                                let full_rgba = grade_hdr_to_rgba(
                                    hdr,
                                    studio.exposure_offset_ev,
                                    studio.tonemap,
                                    studio.saturation,
                                    studio.contrast,
                                    studio.sharpen,
                                );
                                let dest = graded_export_path(buf, &model_path.0, &ui_state, false);
                                if let Some(parent) = dest.parent() {
                                    let _ = std::fs::create_dir_all(parent);
                                }
                                let tmp = dest.with_extension("graded-tmp.png");
                                match full_rgba
                                    .save(&tmp)
                                    .map_err(|e| e.to_string())
                                    .and_then(|()| std::fs::rename(&tmp, &dest).map_err(|e| e.to_string()))
                                {
                                    Ok(()) => {
                                        notify(
                                            &mut ui_state,
                                            format!("Saved graded PNG: {}", dest.display()),
                                        );
                                    }
                                    Err(e) => {
                                        let _ = std::fs::remove_file(&tmp);
                                        notify(&mut ui_state, format!("Failed saving PNG: {e}"));
                                    }
                                }
                            }
                            ui.add_space(4.0);
                            if animated_tab_button(
                                ui,
                                "hdr-save-exr",
                                "Save Linear EXR",
                                false,
                                egui::vec2(side_w, 26.0),
                            )
                            .clicked()
                            {
                                let dest = graded_export_path(buf, &model_path.0, &ui_state, true);
                                if let Some(parent) = dest.parent() {
                                    let _ = std::fs::create_dir_all(parent);
                                }
                                match hdr.save_exr(&dest) {
                                    Ok(()) => notify(
                                        &mut ui_state,
                                        format!("Saved linear EXR: {}", dest.display()),
                                    ),
                                    Err(e) => notify(&mut ui_state, format!("EXR export failed: {e}")),
                                }
                            }
                        } else {
                            ui.label(egui::RichText::new("Render a frame to enable live HDR controls.").color(p.text_dim));
                        }
                    } else {
                        ui.label(
                            egui::RichText::new("AI Director Comparison")
                                .strong()
                                .size(12.0)
                                .color(p.text),
                        );
                        ui.label(
                            egui::RichText::new("Drag the vertical slider across the frame to compare Before vs. After look-dev.")
                                .size(11.0)
                                .color(p.text_dim),
                        );
                        ui.add(egui::Slider::new(&mut studio.ab_split, 0.02..=0.98).text("Split"));
                    }
                });
            });
        });

    if back_to_ai {
        open = false;
    }
    studio.open = open;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grade_hdr_to_rgba_is_non_destructive_and_responds_to_ev() {
        let mut hdr = HdrImage::new(16, 16);
        for px in &mut hdr.data {
            *px = [0.18, 0.18, 0.18, 1.0];
        }
        let baseline = hdr.data[0][0];
        let dark = grade_hdr_to_rgba(&hdr, -1.5, ToneMapMode::AgX, 1.0, 1.0, 0.0);
        let bright = grade_hdr_to_rgba(&hdr, 1.5, ToneMapMode::AgX, 1.0, 1.0, 0.3);

        assert!((hdr.data[0][0] - baseline).abs() < 1e-6, "source HdrImage must stay untouched");
        assert!(bright.get_pixel(8, 8).0[0] > dark.get_pixel(8, 8).0[0]);
    }
}
