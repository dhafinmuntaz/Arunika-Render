//! Arunika UI theme + widgets v0.3.1 - Obsidian Dark + Arunika Lime.
//!
//! Phase 4A.1 revision features:
//! - Full-area hover (`contains_pointer`) on all cards, menu rows,
//!   buttons, and section headers (no longer only near the border).
//! - Adaptive text/icon contrast on hover: on the dark theme, the hover background
//!   bright (Arunika Lime / silver) automatically flips the text & icon colour
//!   to dark (`hover_fg`) so it stays crisp, readable, and does not blend in.
//! - Zero RwLock self-deadlock: all pointer/focus state is always hoisted
//!   to local variables before `ctx.data_mut`.

use bevy_egui::egui;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::Arc;

// ---------------------------------------------------------------------------
// Triple Studio Theme System: Arunika (Obsidian Dark + Lime), Light, Dark
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum ThemeMode {
    Arunika = 0,
    Light = 1,
    Dark = 2,
}

static THEME_MODE: AtomicU8 = AtomicU8::new(ThemeMode::Arunika as u8);

pub fn theme_mode() -> ThemeMode {
    match THEME_MODE.load(Ordering::Relaxed) {
        1 => ThemeMode::Light,
        2 => ThemeMode::Dark,
        _ => ThemeMode::Arunika,
    }
}

pub fn is_light_theme() -> bool {
    theme_mode() == ThemeMode::Light
}

pub fn set_theme_mode(mode: ThemeMode) {
    THEME_MODE.store(mode as u8, Ordering::Relaxed);
}

pub fn toggle_theme() -> ThemeMode {
    let next = match theme_mode() {
        ThemeMode::Arunika => ThemeMode::Light,
        ThemeMode::Light => ThemeMode::Dark,
        ThemeMode::Dark => ThemeMode::Arunika,
    };
    set_theme_mode(next);
    next
}

impl ThemeMode {
    pub fn name(self) -> &'static str {
        match self {
            ThemeMode::Arunika => "Arunika",
            ThemeMode::Light => "Light",
            ThemeMode::Dark => "Dark",
        }
    }

    pub fn display_label(self) -> &'static str {
        match self {
            ThemeMode::Arunika => "Obsidian",
            ThemeMode::Light => "Light",
            ThemeMode::Dark => "Dark",
        }
    }

    pub fn from_name(name: &str) -> Self {
        match name {
            "Light" => ThemeMode::Light,
            "Dark" | "Mono" => ThemeMode::Dark,
            _ => ThemeMode::Arunika,
        }
    }
}

#[derive(Clone, Copy)]
pub struct ThemePalette {
    pub canvas: egui::Color32,
    pub top_bar: egui::Color32,
    pub panel: egui::Color32,
    pub panel2: egui::Color32,
    pub input: egui::Color32,
    pub button: egui::Color32,
    /// Subtly raised background (for a selected card whose text stays bright).
#[allow(dead_code)]
    pub hover: egui::Color32,
    /// Full interactive hover background (high contrast with `hover_fg`).
    pub hover_bg: egui::Color32,
    /// Text/icon colour on top of `hover_bg` (dark on Lime/bright; white on dark).
    pub hover_fg: egui::Color32,
    pub border: egui::Color32,
    pub accent: egui::Color32,
    pub on_accent: egui::Color32,
    pub text: egui::Color32,
    pub text_dim: egui::Color32,
    pub text_faint: egui::Color32,
    pub toggle_off: egui::Color32,
    pub selection: egui::Color32,
    pub stats_fill: egui::Color32,
    pub material_hover: egui::Color32,
    pub scene_checked: egui::Color32,
    pub template_active: egui::Color32,
#[allow(dead_code)]
    pub template_idle: egui::Color32,
    pub knob: egui::Color32,
}

/// Default Arunika theme v0.3: Obsidian Dark + Arunika Lime (#ABD968).
pub const ARUNIKA_PALETTE: ThemePalette = ThemePalette {
    canvas: egui::Color32::from_rgb(0x0B, 0x0C, 0x0F),
    top_bar: egui::Color32::from_rgb(0x10, 0x12, 0x17),
    panel: egui::Color32::from_rgb(0x13, 0x15, 0x1B),
    panel2: egui::Color32::from_rgb(0x19, 0x1C, 0x24),
    input: egui::Color32::from_rgb(0x0D, 0x0F, 0x14),
    button: egui::Color32::from_rgb(0x1E, 0x22, 0x2C),
    hover: egui::Color32::from_rgb(0x28, 0x2D, 0x3A),
    hover_bg: egui::Color32::from_rgb(0x9E, 0xD0, 0x58),
    hover_fg: egui::Color32::from_rgb(0x0B, 0x0E, 0x09),
    border: egui::Color32::from_rgb(0x26, 0x2B, 0x36),
    accent: egui::Color32::from_rgb(0xAB, 0xD9, 0x68),
    on_accent: egui::Color32::from_rgb(0x0B, 0x0E, 0x09),
    text: egui::Color32::from_rgb(0xF3, 0xF5, 0xF8),
    text_dim: egui::Color32::from_rgb(0x9A, 0xA1, 0xB0),
    text_faint: egui::Color32::from_rgb(0x63, 0x6A, 0x79),
    toggle_off: egui::Color32::from_rgb(0x2B, 0x30, 0x3C),
    selection: egui::Color32::from_rgb(0x24, 0x34, 0x1A),
    stats_fill: egui::Color32::from_rgba_premultiplied(15, 17, 23, 224),
    material_hover: egui::Color32::from_rgba_premultiplied(0xAB, 0xD9, 0x68, 24),
    scene_checked: egui::Color32::from_rgba_premultiplied(0xAB, 0xD9, 0x68, 52),
    template_active: egui::Color32::from_rgb(0x22, 0x36, 0x18),
    template_idle: egui::Color32::from_rgb(0x20, 0x24, 0x2E),
    knob: egui::Color32::from_rgb(0xFF, 0xFF, 0xFF),
};

pub const LIGHT_PALETTE: ThemePalette = ThemePalette {
    canvas: egui::Color32::from_rgb(0xEE, 0xF0, 0xF4),
    top_bar: egui::Color32::from_rgb(0xFF, 0xFF, 0xFF),
    panel: egui::Color32::from_rgb(0xFF, 0xFF, 0xFF),
    panel2: egui::Color32::from_rgb(0xF7, 0xF8, 0xFA),
    input: egui::Color32::from_rgb(0xF1, 0xF2, 0xF6),
    button: egui::Color32::from_rgb(0xF2, 0xF3, 0xF7),
    hover: egui::Color32::from_rgb(0xE7, 0xE9, 0xF0),
    hover_bg: egui::Color32::from_rgb(0x22, 0x25, 0x2E),
    hover_fg: egui::Color32::from_rgb(0xFF, 0xFF, 0xFF),
    border: egui::Color32::from_rgb(0xE0, 0xE3, 0xEA),
    accent: egui::Color32::from_rgb(0x14, 0x15, 0x18),
    on_accent: egui::Color32::from_rgb(0xFF, 0xFF, 0xFF),
    text: egui::Color32::from_rgb(0x16, 0x17, 0x1B),
    text_dim: egui::Color32::from_rgb(0x63, 0x68, 0x74),
    text_faint: egui::Color32::from_rgb(0x98, 0x9D, 0xA8),
    toggle_off: egui::Color32::from_rgb(0xD2, 0xD5, 0xDF),
    selection: egui::Color32::from_rgb(0xDC, 0xE0, 0xEA),
    stats_fill: egui::Color32::from_rgba_premultiplied(231, 232, 234, 240),
    material_hover: egui::Color32::from_rgba_premultiplied(12, 13, 16, 12),
    scene_checked: egui::Color32::from_rgba_premultiplied(12, 13, 16, 28),
    template_active: egui::Color32::from_rgb(0xE4, 0xE6, 0xEE),
    template_idle: egui::Color32::from_rgb(0xF3, 0xF4, 0xF8),
    knob: egui::Color32::from_rgb(0xFF, 0xFF, 0xFF),
};

pub const DARK_PALETTE: ThemePalette = ThemePalette {
    canvas: egui::Color32::from_rgb(0x0D, 0x0E, 0x11),
    top_bar: egui::Color32::from_rgb(0x17, 0x18, 0x1D),
    panel: egui::Color32::from_rgb(0x17, 0x18, 0x1D),
    panel2: egui::Color32::from_rgb(0x1F, 0x21, 0x28),
    input: egui::Color32::from_rgb(0x11, 0x12, 0x16),
    button: egui::Color32::from_rgb(0x25, 0x27, 0x30),
    hover: egui::Color32::from_rgb(0x30, 0x33, 0x3F),
    hover_bg: egui::Color32::from_rgb(0xDF, 0xE3, 0xEC),
    hover_fg: egui::Color32::from_rgb(0x0E, 0x0F, 0x12),
    border: egui::Color32::from_rgb(0x2A, 0x2D, 0x37),
    accent: egui::Color32::from_rgb(0xF4, 0xF5, 0xF8),
    on_accent: egui::Color32::from_rgb(0x0E, 0x0F, 0x12),
    text: egui::Color32::from_rgb(0xEE, 0xF0, 0xF4),
    text_dim: egui::Color32::from_rgb(0x9E, 0xA2, 0xAD),
    text_faint: egui::Color32::from_rgb(0x5E, 0x62, 0x6D),
    toggle_off: egui::Color32::from_rgb(0x2D, 0x30, 0x3A),
    selection: egui::Color32::from_rgb(0x3E, 0x42, 0x50),
    stats_fill: egui::Color32::from_rgba_premultiplied(15, 16, 20, 210),
    material_hover: egui::Color32::from_rgba_premultiplied(240, 240, 245, 16),
    scene_checked: egui::Color32::from_rgba_premultiplied(240, 240, 245, 36),
    template_active: egui::Color32::from_rgb(0x34, 0x37, 0x42),
    template_idle: egui::Color32::from_rgb(0x23, 0x25, 0x2C),
    knob: egui::Color32::from_rgb(0xFF, 0xFF, 0xFF),
};

#[inline]
pub fn pal() -> ThemePalette {
    match theme_mode() {
        ThemeMode::Arunika => ARUNIKA_PALETTE,
        ThemeMode::Light => LIGHT_PALETTE,
        ThemeMode::Dark => DARK_PALETTE,
    }
}

// ---------------------------------------------------------------------------
// Animation & Color Interpolation Helpers
// ---------------------------------------------------------------------------

#[inline]
pub fn ease_out_cubic(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    1.0 - (1.0 - t).powi(3)
}

#[inline]
pub fn lerp_color(a: egui::Color32, b: egui::Color32, t: f32) -> egui::Color32 {
    let t = t.clamp(0.0, 1.0);
    let mix = |x: u8, y: u8| -> u8 { (x as f32 + (y as f32 - x as f32) * t).round() as u8 };
    egui::Color32::from_rgba_unmultiplied(
        mix(a.r(), b.r()),
        mix(a.g(), b.g()),
        mix(a.b(), b.b()),
        mix(a.a(), b.a()),
    )
}

#[inline]
pub fn with_alpha(c: egui::Color32, alpha: u8) -> egui::Color32 {
    egui::Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), alpha)
}

// ---------------------------------------------------------------------------
// Responsive Breakpoint System (Wide / Compact / Narrow)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Breakpoint {
    Wide,
    Compact,
    Narrow,
}

#[derive(Clone, Copy, Debug)]
pub struct LayoutMetrics {
    pub breakpoint: Breakpoint,
    pub left_w: f32,
    pub right_w: f32,
    pub render_left_w: f32,
    pub render_right_w: f32,
    pub margin: f32,
    #[allow(dead_code)]
    pub compact_top: bool,
}

impl LayoutMetrics {
    pub fn from_viewport(width: f32, _height: f32) -> Self {
        if width >= 1440.0 {
            Self {
                breakpoint: Breakpoint::Wide,
                left_w: 300.0,
                right_w: 312.0,
                render_left_w: 236.0,
                render_right_w: 268.0,
                margin: 10.0,
                compact_top: false,
            }
        } else if width >= 1080.0 {
            Self {
                breakpoint: Breakpoint::Compact,
                left_w: 274.0,
                right_w: 294.0,
                render_left_w: 212.0,
                render_right_w: 248.0,
                margin: 8.0,
                compact_top: true,
            }
        } else {
            Self {
                breakpoint: Breakpoint::Narrow,
                left_w: 254.0,
                right_w: 282.0,
                render_left_w: 196.0,
                render_right_w: 232.0,
                margin: 8.0,
                compact_top: true,
            }
        }
    }
}

pub fn card_frame() -> egui::Frame {
    let p = pal();
    egui::Frame::new()
        .fill(p.panel)
        .stroke(egui::Stroke::new(1.0, p.border))
        .corner_radius(12.0)
}

pub fn floating_panel_frame() -> egui::Frame {
    let p = pal();
    let alpha = if is_light_theme() { 248 } else { 242 };
    egui::Frame::new()
        .fill(with_alpha(p.panel, alpha))
        .stroke(egui::Stroke::new(1.0, p.border))
        .corner_radius(12.0)
}

pub fn floating_hud_frame() -> egui::Frame {
    let p = pal();
    let alpha = if is_light_theme() { 244 } else { 234 };
    egui::Frame::new()
        .fill(with_alpha(p.top_bar, alpha))
        .stroke(egui::Stroke::new(1.0, p.border))
        .corner_radius(10.0)
}

// ---------------------------------------------------------------------------
// Secondary colours & widgets
// ---------------------------------------------------------------------------

pub const THEME_AXIS_X: egui::Color32 = egui::Color32::from_rgb(0xEE, 0x5D, 0x50);
pub const THEME_AXIS_Y: egui::Color32 = egui::Color32::from_rgb(0x5C, 0xC4, 0x72);
pub const THEME_AXIS_Z: egui::Color32 = egui::Color32::from_rgb(0x4C, 0x98, 0xF0);
pub const THEME_AXIS_CENTER: egui::Color32 = egui::Color32::from_rgb(0x90, 0x93, 0x9C);
pub const THEME_SUN_FACE: egui::Color32 = egui::Color32::from_rgb(0x14, 0x16, 0x1C);
pub const THEME_SUN_DOT: egui::Color32 = egui::Color32::from_rgb(0xFF, 0xFF, 0xFF);
pub const THEME_DELETE_RED: egui::Color32 = egui::Color32::from_rgb(156, 44, 48);
pub const THEME_RECT_SELECT: egui::Color32 =
    egui::Color32::from_rgba_premultiplied(171, 217, 104, 24);
pub const THEME_SPHERE_OUTLINE: egui::Color32 = egui::Color32::from_black_alpha(95);

// ---------------------------------------------------------------------------
// Sizes & spacing
// ---------------------------------------------------------------------------

pub const SLIDER_TRACK_W: f32 = 78.0;
pub const SLIDER_VALUE_W: f32 = 50.0;
pub const SLIDER_TRACK_W_NARROW: f32 = 56.0;
pub const SLIDER_TRACK_W_LOOK: f32 = 44.0;
pub const SLIDER_VALUE_W_LOOK: f32 = 64.0;
pub const SLIDER_TRACK_W_MAIN: f32 = 72.0;
pub const SLIDER_VALUE_W_MAIN: f32 = 40.0;
pub const SLIDER_VALUE_W_LIGHT: f32 = 56.0;
pub const SLIDER_ROW_H: f32 = 18.0;
#[allow(dead_code)]
pub const SLIDER_TRACK_H: f32 = 6.0;
#[allow(dead_code)]
pub const SLIDER_KNOB_R: f32 = 6.5;

pub const TOGGLE_W: f32 = 28.0;
pub const TOGGLE_H: f32 = 16.0;
pub const TOGGLE_RADIUS: f32 = 8.0;
pub const TOGGLE_KNOB_R: f32 = 5.8;

pub const WINDOW_HISTORY_W: f32 = 360.0;
pub const WINDOW_HISTORY_LIST_W: f32 = 420.0;
pub const WINDOW_LOADING_W: f32 = 460.0;

pub const MENU_W_WIDE: f32 = 240.0;
pub const MENU_W_MEDIUM: f32 = 220.0;
pub const MENU_W_STD: f32 = 200.0;
pub const MENU_W_NARROW: f32 = 180.0;
pub const MENU_W_TINY: f32 = 120.0;
pub const MENU_W_CARD: f32 = 170.0;

static FONTS_INIT: AtomicBool = AtomicBool::new(false);

pub fn apply_arunika_theme(ctx: &egui::Context) {
    let target_theme = if is_light_theme() {
        egui::Theme::Light
    } else {
        egui::Theme::Dark
    };
    ctx.set_theme(target_theme);
    ctx.set_visuals_of(target_theme, arunika_visuals());
    if !FONTS_INIT.swap(true, Ordering::Relaxed) {
        let mut fonts = egui::FontDefinitions::default();
        fonts.font_data.insert(
            "RustTrendForma".to_owned(),
            Arc::new(egui::FontData::from_static(include_bytes!(
                "../assets/fonts/RustTrendForma.ttf"
            ))),
        );
        fonts.font_data.insert(
            "InstrumentSans".to_owned(),
            Arc::new(egui::FontData::from_static(include_bytes!(
                "../assets/fonts/InstrumentSans.ttf"
            ))),
        );
        let prop = fonts.families.entry(egui::FontFamily::Proportional).or_default();
        prop.insert(0, "InstrumentSans".to_owned());
        prop.insert(0, "RustTrendForma".to_owned());
        ctx.set_fonts(fonts);

        for th in [egui::Theme::Dark, egui::Theme::Light] {
            let mut style = (*ctx.style_of(th)).clone();
            style.text_styles = [
                (
                    egui::TextStyle::Small,
                    egui::FontId::new(11.0, egui::FontFamily::Proportional),
                ),
                (
                    egui::TextStyle::Body,
                    egui::FontId::new(12.5, egui::FontFamily::Proportional),
                ),
                (
                    egui::TextStyle::Button,
                    egui::FontId::new(12.0, egui::FontFamily::Proportional),
                ),
                (
                    egui::TextStyle::Heading,
                    egui::FontId::new(14.0, egui::FontFamily::Proportional),
                ),
                (
                    egui::TextStyle::Monospace,
                    egui::FontId::new(11.5, egui::FontFamily::Monospace),
                ),
            ]
            .into();
            style.spacing.button_padding = egui::vec2(8.0, 4.0);
            style.spacing.item_spacing = egui::vec2(6.0, 5.0);
            style.spacing.indent = 14.0;
            style.spacing.menu_margin = egui::Margin::same(8);
            style.animation_time = 0.14;
            ctx.set_style_of(th, style);
        }
    }
}

pub fn arunika_visuals() -> egui::Visuals {
    let p = pal();
    let mut v = if is_light_theme() {
        egui::Visuals::light()
    } else {
        egui::Visuals::dark()
    };
    // Do not use `override_text_color` so standard egui widgets (Button,
    // Menu, ComboBox, SelectableLabel, Checkbox) automatically follow
    // `widgets.hovered.fg_stroke` (dark text on a bright hover!).
    v.override_text_color = None;
    v.panel_fill = p.canvas;
    v.window_fill = p.panel;
    v.window_stroke = egui::Stroke::new(1.0, p.border);
    v.extreme_bg_color = p.input;
    v.faint_bg_color = p.panel2;
    v.code_bg_color = p.input;
    v.selection.bg_fill = p.selection;
    v.selection.stroke = egui::Stroke::new(1.0, p.accent);
    v.widgets.noninteractive.bg_fill = p.panel;
    v.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0, p.border);
    v.widgets.noninteractive.fg_stroke = egui::Stroke::new(1.0, p.text);
    v.widgets.inactive.bg_fill = p.button;
    v.widgets.inactive.weak_bg_fill = egui::Color32::TRANSPARENT;
    v.widgets.inactive.bg_stroke = egui::Stroke::NONE;
    v.widgets.inactive.fg_stroke = egui::Stroke::new(1.0, p.text);
    v.widgets.inactive.corner_radius = egui::CornerRadius::same(7);
    // HOVER: high-contrast bright background + dark text (hover_fg) across the whole area!
    v.widgets.hovered.bg_fill = p.hover_bg;
    v.widgets.hovered.weak_bg_fill = p.hover_bg;
    v.widgets.hovered.bg_stroke = egui::Stroke::new(1.0, p.accent);
    v.widgets.hovered.fg_stroke = egui::Stroke::new(1.0, p.hover_fg);
    v.widgets.hovered.corner_radius = egui::CornerRadius::same(7);
    // Note for egui 0.36: `Visuals::strong_text_color()` reads `widgets.active.fg_stroke`,
    // so `active.fg_stroke` must stay `p.text` on top of the dark `p.selection` background.
    v.widgets.active.bg_fill = p.selection;
    v.widgets.active.weak_bg_fill = p.selection;
    v.widgets.active.bg_stroke = egui::Stroke::new(1.0, p.accent);
    v.widgets.active.fg_stroke = egui::Stroke::new(1.0, p.text);
    v.widgets.active.corner_radius = egui::CornerRadius::same(7);
    v.widgets.open.bg_fill = p.panel2;
    v.widgets.open.weak_bg_fill = p.panel2;
    v.widgets.open.bg_stroke = egui::Stroke::new(1.0, p.accent);
    v.widgets.open.fg_stroke = egui::Stroke::new(1.0, p.text);
    v.window_corner_radius = egui::CornerRadius::same(12);
    v.menu_corner_radius = egui::CornerRadius::same(10);
    v
}

// ---------------------------------------------------------------------------
// Smoothly Animated Widgets (Full-Area Hover + Dark-on-Hover Text Contrast)
// ---------------------------------------------------------------------------

pub(crate) fn toggle(ui: &mut egui::Ui, on: &mut bool) -> egui::Response {
    let p = pal();
    let size = egui::vec2(TOGGLE_W, TOGGLE_H);
    let (rect, mut resp) = ui.allocate_exact_size(size, egui::Sense::click());
    let hovered = resp.hovered() || resp.contains_pointer();
    if hovered {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    if resp.clicked() {
        *on = !*on;
        resp.mark_changed();
    }
    let t = ease_out_cubic(ui.ctx().animate_bool_with_time(resp.id.with("tgl"), *on, 0.16));
    let hov = ui.ctx().animate_bool_with_time(resp.id.with("hov"), hovered, 0.12);
    let press = ui
        .ctx()
        .animate_bool_with_time(resp.id.with("prs"), resp.is_pointer_button_down_on(), 0.08);

    let painter = ui.painter();
    let draw_rect = rect.shrink(0.5 * press);
    let off_bg = lerp_color(p.toggle_off, p.hover_bg, 0.45 * hov);
    let bg = lerp_color(off_bg, p.accent, t);
    let border_col = lerp_color(p.border, p.accent, (0.75 * hov).max(0.45 * t));
    let knob_color = lerp_color(lerp_color(p.knob, p.hover_fg, 0.6 * hov), p.on_accent, t);

    painter.rect_filled(draw_rect, TOGGLE_RADIUS, bg);
    painter.rect_stroke(
        draw_rect,
        TOGGLE_RADIUS,
        egui::Stroke::new(1.0, border_col),
        egui::StrokeKind::Inside,
    );
    let cx = egui::lerp((draw_rect.left() + 8.0)..=(draw_rect.right() - 8.0), t);
    let kr = TOGGLE_KNOB_R + 0.55 * hov - 0.35 * press;
    if hov > 0.05 {
        painter.circle_filled(
            egui::pos2(cx, draw_rect.center().y),
            kr + 2.2 * hov,
            with_alpha(p.accent, (52.0 * hov) as u8),
        );
    }
    painter.circle_filled(egui::pos2(cx, draw_rect.center().y), kr, knob_color);
    resp
}

/// Plain number format (no unit) for prefill when inline-editing the Scrub-Bar.
pub(crate) fn format_scrub_edit_value(v: f32, range: &std::ops::RangeInclusive<f32>) -> String {
    let span = (*range.end() - *range.start()).abs();
    if span >= 100.0 {
        format!("{v:.0}")
    } else if span >= 10.0 {
        format!("{v:.1}")
    } else if span >= 0.5 {
        format!("{v:.2}")
    } else {
        format!("{v:.3}")
    }
}

/// Parsing the user's number text (accepts a decimal comma or spaces) and clamping to `range`.
pub(crate) fn parse_scrub_input(text: &str, range: &std::ops::RangeInclusive<f32>) -> Option<f32> {
    let cleaned = text.trim().replace(',', ".");
    let parsed = cleaned.parse::<f32>().ok()?;
    if !parsed.is_finite() {
        return None;
    }
    Some(parsed.clamp(*range.start(), *range.end()))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn slider_row_pow(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    fill: egui::Color32,
    log: bool,
    power: f32,
    fmt: &dyn Fn(f32) -> String,
    track_w: f32,
    value_w: f32,
) -> bool {
    let p = pal();
    let lbl_id = ui.id().with(("sldr-lbl", label));
    let edit_id = ui.id().with(("sldr-edit", label));
    let buf_id = ui.id().with(("sldr-buf", label));
    let prev_active: bool = ui.ctx().data(|d| d.get_temp(lbl_id).unwrap_or(false));
    let mut is_editing: bool = ui.ctx().data(|d| d.get_temp(edit_id).unwrap_or(false));

    let lbl_col = if prev_active || is_editing { p.text } else { p.text_dim };
    let lbl_resp = ui.add(
        egui::Label::new(egui::RichText::new(label).color(lbl_col))
            .truncate(),
    );
    let (rect, resp) = ui.allocate_exact_size(
        egui::vec2(track_w, SLIDER_ROW_H),
        egui::Sense::click_and_drag(),
    );

    let pow_k = power.max(0.01);
    let linear_curve = (pow_k - 1.0).abs() < 1e-4;
    let to_t = |v: f32| {
        if log {
            (v.max(1e-6).ln() - range.start().max(1e-6).ln())
                / (range.end().max(1e-6).ln() - range.start().max(1e-6).ln()).max(1e-6)
        } else {
            let lin = ((v - *range.start()) / (*range.end() - *range.start()).max(1e-6)).clamp(0.0, 1.0);
            if linear_curve { lin } else { lin.powf(1.0 / pow_k) }
        }
    };
    let from_t = |t: f32| {
        let tc = t.clamp(0.0, 1.0);
        if log {
            (range.start().max(1e-6).ln()
                + tc * (range.end().max(1e-6).ln() - range.start().max(1e-6).ln()))
            .exp()
        } else {
            let lin = if linear_curve { tc } else { tc.powf(pow_k) };
            range.start() + lin * (range.end() - range.start())
        }
    };

    let mut changed = false;
    let shift_held = ui.input(|i| i.modifiers.shift);
    if resp.double_clicked() {
        is_editing = true;
        let init_buf = format_scrub_edit_value(*value, &range);
        ui.ctx().data_mut(|d| {
            d.insert_temp(edit_id, true);
            d.insert_temp(buf_id, init_buf);
        });
    } else if resp.dragged() {
        if shift_held {
            let cur_t = to_t(*value).clamp(0.0, 1.0);
            let dt = resp.drag_delta().x / (rect.width().max(1.0) * 8.0);
            let nv = from_t((cur_t + dt).clamp(0.0, 1.0));
            if (nv - *value).abs() > f32::EPSILON {
                *value = nv;
                changed = true;
            }
        } else if let Some(pos) = resp.interact_pointer_pos() {
            let t = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
            let nv = from_t(t);
            if (nv - *value).abs() > f32::EPSILON {
                *value = nv;
                changed = true;
            }
        }
    } else if resp.clicked() {
        if let Some(pos) = resp.interact_pointer_pos() {
            let t = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
            let nv = from_t(t);
            if (nv - *value).abs() > f32::EPSILON {
                *value = nv;
                changed = true;
            }
        }
    }

    let is_active = resp.hovered() || resp.contains_pointer() || resp.dragged() || lbl_resp.hovered();
    ui.ctx().data_mut(|d| d.insert_temp(lbl_id, is_active));

    if resp.dragged() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
    } else if resp.hovered() || resp.contains_pointer() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }

    let hov = ui.ctx().animate_bool_with_time(resp.id.with("hov"), is_active, 0.12);
    let act = ui.ctx().animate_bool_with_time(resp.id.with("act"), resp.dragged(), 0.10);

    // Modern Scrub-Bar capsule (full row height, transparent fill + Lime end line)
    let painter = ui.painter();
    let bar = rect.shrink2(egui::vec2(0.0, 1.0));
    let radius = 5.0;
    let well_bg = lerp_color(p.input, p.panel, 0.30 * hov);
    painter.rect_filled(bar, radius, well_bg);

    let t = to_t(*value).clamp(0.0, 1.0);
    let fill_w = bar.width() * t;
    if fill_w > 1.5 {
        let fill_alpha = if is_light_theme() {
            (48.0 + 36.0 * hov + 24.0 * act) as u8
        } else {
            (72.0 + 52.0 * hov + 44.0 * act) as u8
        };
        let fill_rect = egui::Rect::from_min_size(bar.min, egui::vec2(fill_w, bar.height()));
        painter.rect_filled(fill_rect, radius, with_alpha(fill, fill_alpha));
        // Sharp end indicator line (2px) marking the scrub position
        let tip_x = (bar.left() + fill_w).clamp(bar.left() + 2.0, bar.right() - 1.5);
        let tip_w = 2.0 + 0.8 * act;
        let tip_rect = egui::Rect::from_center_size(
            egui::pos2(tip_x, bar.center().y),
            egui::vec2(tip_w, bar.height() - 3.0),
        );
        painter.rect_filled(tip_rect, 1.5, fill);
    }
    let border_col = lerp_color(p.border, fill, (0.65 * hov).max(act));
    painter.rect_stroke(
        bar,
        radius,
        egui::Stroke::new(1.0, border_col),
        egui::StrokeKind::Inside,
    );

    // Right value column: single click (or double-click the scrub bar) -> direct number input
    if is_editing {
        let mut buf: String = ui
            .ctx()
            .data(|d| d.get_temp(buf_id))
            .unwrap_or_else(|| format_scrub_edit_value(*value, &range));
        let te = ui.add_sized(
            [value_w, SLIDER_ROW_H],
            egui::TextEdit::singleline(&mut buf)
                .font(egui::TextStyle::Monospace)
                .horizontal_align(egui::Align::RIGHT),
        );
        if !te.has_focus() && !te.lost_focus() {
            te.request_focus();
        }
        let enter_pressed = ui.input(|i| i.key_pressed(egui::Key::Enter));
        let esc_pressed = ui.input(|i| i.key_pressed(egui::Key::Escape));
        let lost = te.lost_focus();
        if esc_pressed {
            ui.ctx().data_mut(|d| d.insert_temp(edit_id, false));
        } else if enter_pressed || lost {
            if let Some(parsed) = parse_scrub_input(&buf, &range) {
                if (parsed - *value).abs() > f32::EPSILON {
                    *value = parsed;
                    changed = true;
                }
            }
            ui.ctx().data_mut(|d| d.insert_temp(edit_id, false));
        } else {
            ui.ctx().data_mut(|d| d.insert_temp(buf_id, buf));
        }
    } else {
        let val_col = lerp_color(p.text, fill, 0.85 * act);
        let val_resp = ui.add_sized(
            [value_w, SLIDER_ROW_H],
            egui::Label::new(egui::RichText::new(fmt(*value)).color(val_col))
                .halign(egui::Align::RIGHT)
                .truncate()
                .sense(egui::Sense::click()),
        );
        if val_resp.hovered() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Text);
        }
        if val_resp.clicked() {
            let init_buf = format_scrub_edit_value(*value, &range);
            ui.ctx().data_mut(|d| {
                d.insert_temp(edit_id, true);
                d.insert_temp(buf_id, init_buf);
            });
        }
    }

    ui.end_row();
    changed
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn slider_row(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    fill: egui::Color32,
    log: bool,
    fmt: &dyn Fn(f32) -> String,
    track_w: f32,
    value_w: f32,
) -> bool {
    slider_row_pow(ui, label, value, range, fill, log, 1.0, fmt, track_w, value_w)
}

/// Full-width modern Blender/Figma-style Scrub-Bar:
/// 1 full bar (`22 px`), left-aligned label, right-aligned value, Lime fill bar.
/// Drag horizontally to scrub (hold Shift = 8x finer), click to type a number!
#[allow(clippy::too_many_arguments)]
pub(crate) fn scrub_bar_sized(
    ui: &mut egui::Ui,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    label: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    log: bool,
    fmt: &dyn Fn(f32) -> String,
    width: f32,
) -> egui::Response {
    let p = pal();
    let base_id = ui.id().with(("scrub-bar", id_salt));
    let edit_id = base_id.with("edit");
    let buf_id = base_id.with("buf");
    let is_editing: bool = ui.ctx().data(|d| d.get_temp(edit_id).unwrap_or(false));

    let bar_h = 22.0;
    let w = width.clamp(76.0, 480.0);

    if is_editing {
        let mut buf: String = ui
            .ctx()
            .data(|d| d.get_temp(buf_id))
            .unwrap_or_else(|| format_scrub_edit_value(*value, &range));
        let mut te = ui.add_sized(
            [w, bar_h],
            egui::TextEdit::singleline(&mut buf)
                .font(egui::TextStyle::Monospace)
                .horizontal_align(egui::Align::RIGHT),
        );
        if !te.has_focus() && !te.lost_focus() {
            te.request_focus();
        }
        let enter_pressed = ui.input(|i| i.key_pressed(egui::Key::Enter));
        let esc_pressed = ui.input(|i| i.key_pressed(egui::Key::Escape));
        let lost = te.lost_focus();
        if esc_pressed {
            ui.ctx().data_mut(|d| d.insert_temp(edit_id, false));
        } else if enter_pressed || lost {
            if let Some(parsed) = parse_scrub_input(&buf, &range) {
                if (parsed - *value).abs() > f32::EPSILON {
                    *value = parsed;
                    te.mark_changed();
                }
            }
            ui.ctx().data_mut(|d| d.insert_temp(edit_id, false));
        } else {
            ui.ctx().data_mut(|d| d.insert_temp(buf_id, buf));
        }
        return te;
    }

    let (rect, mut resp) = ui.allocate_exact_size(egui::vec2(w, bar_h), egui::Sense::click_and_drag());
    let hovered = resp.hovered() || resp.contains_pointer();
    if resp.dragged() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
    } else if hovered {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }

    let to_t = |v: f32| {
        if log {
            (v.max(1e-6).ln() - range.start().max(1e-6).ln())
                / (range.end().max(1e-6).ln() - range.start().max(1e-6).ln()).max(1e-6)
        } else {
            (v - *range.start()) / (*range.end() - *range.start()).max(1e-6)
        }
    };
    let from_t = |t: f32| {
        if log {
            (range.start().max(1e-6).ln()
                + t * (range.end().max(1e-6).ln() - range.start().max(1e-6).ln()))
            .exp()
        } else {
            range.start() + t * (range.end() - range.start())
        }
    };

    let shift_held = ui.input(|i| i.modifiers.shift);
    if resp.dragged() {
        let cur_t = to_t(*value).clamp(0.0, 1.0);
        let sens = if shift_held { 8.0 } else { 1.0 };
        let dt = resp.drag_delta().x / (rect.width().max(1.0) * sens);
        let nv = from_t((cur_t + dt).clamp(0.0, 1.0));
        if (nv - *value).abs() > f32::EPSILON {
            *value = nv;
            resp.mark_changed();
        }
    } else if resp.clicked() {
        let init_buf = format_scrub_edit_value(*value, &range);
        ui.ctx().data_mut(|d| {
            d.insert_temp(edit_id, true);
            d.insert_temp(buf_id, init_buf);
        });
    }

    let hov = ui.ctx().animate_bool_with_time(base_id.with("hov"), hovered || resp.dragged(), 0.12);
    let act = ui.ctx().animate_bool_with_time(base_id.with("act"), resp.dragged(), 0.10);

    let painter = ui.painter();
    let radius = 6.0;
    let well_bg = lerp_color(p.input, p.panel, 0.35 * hov);
    painter.rect_filled(rect, radius, well_bg);

    let t = to_t(*value).clamp(0.0, 1.0);
    let fill_w = rect.width() * t;
    if fill_w > 1.5 {
        let fill_alpha = if is_light_theme() {
            (38.0 + 30.0 * hov + 24.0 * act) as u8
        } else {
            (58.0 + 42.0 * hov + 36.0 * act) as u8
        };
        let fill_rect = egui::Rect::from_min_size(rect.min, egui::vec2(fill_w, rect.height()));
        painter.rect_filled(fill_rect, radius, with_alpha(p.accent, fill_alpha));
        let tip_x = (rect.left() + fill_w).clamp(rect.left() + 2.0, rect.right() - 1.5);
        painter.rect_filled(
            egui::Rect::from_center_size(
                egui::pos2(tip_x, rect.center().y),
                egui::vec2(2.0 + 0.8 * act, rect.height() - 4.0),
            ),
            1.0,
            p.accent,
        );
    }

    let border_col = lerp_color(p.border, p.accent, (0.65 * hov).max(act));
    painter.rect_stroke(
        rect,
        radius,
        egui::Stroke::new(1.0, border_col),
        egui::StrokeKind::Inside,
    );

    let lbl_col = lerp_color(p.text_dim, p.text, hov.max(act));
    let val_col = lerp_color(p.text, p.accent, 0.75 * act);
    painter.text(
        egui::pos2(rect.left() + 8.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        label,
        egui::FontId::new(11.8, egui::FontFamily::Proportional),
        lbl_col,
    );
    painter.text(
        egui::pos2(rect.right() - 8.0, rect.center().y),
        egui::Align2::RIGHT_CENTER,
        fmt(*value),
        egui::FontId::new(11.5, egui::FontFamily::Monospace),
        val_col,
    );
    resp
}

/// Full-width Scrub-Bar that automatically adapts to the current container width.
pub(crate) fn scrub_bar(
    ui: &mut egui::Ui,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    label: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    log: bool,
    fmt: &dyn Fn(f32) -> String,
) -> egui::Response {
    let w = ui.available_width().clamp(80.0, 420.0);
    scrub_bar_sized(ui, id_salt, label, value, range, log, fmt, w)
}

pub(crate) fn sun_slider_row(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    log: bool,
    fmt: &dyn Fn(f32) -> String,
) -> bool {
    slider_row(ui, label, value, range, pal().accent, log, fmt, SLIDER_TRACK_W, SLIDER_VALUE_W)
}

pub(crate) fn sun_slider_row_narrow(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    log: bool,
    fmt: &dyn Fn(f32) -> String,
) -> bool {
    slider_row(ui, label, value, range, pal().accent, log, fmt, SLIDER_TRACK_W_NARROW, SLIDER_VALUE_W)
}

pub(crate) fn sun_slider_row_look(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    log: bool,
    fmt: &dyn Fn(f32) -> String,
) -> bool {
    slider_row(ui, label, value, range, pal().accent, log, fmt, SLIDER_TRACK_W_LOOK, SLIDER_VALUE_W_LOOK)
}

pub(crate) fn sun_slider_row_compact(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    log: bool,
    fmt: &dyn Fn(f32) -> String,
) -> bool {
    slider_row(ui, label, value, range, pal().accent, log, fmt, SLIDER_TRACK_W_MAIN, SLIDER_VALUE_W_LIGHT)
}

pub fn mat_slider_row(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    fmt: &dyn Fn(f32) -> String,
) -> bool {
    slider_row(ui, label, value, range, pal().accent, false, fmt, SLIDER_TRACK_W, SLIDER_VALUE_W)
}

pub fn mat_slider_row_disabled_narrow(
    ui: &mut egui::Ui,
    label: &str,
    value: f32,
    fmt: &dyn Fn(f32) -> String,
) {
    mat_slider_row_disabled_sized(ui, label, value, fmt, SLIDER_TRACK_W_MAIN, SLIDER_VALUE_W_MAIN);
}

pub(crate) fn mat_slider_row_disabled_sized(
    ui: &mut egui::Ui,
    label: &str,
    value: f32,
    fmt: &dyn Fn(f32) -> String,
    track_w: f32,
    value_w: f32,
) {
    let p = pal();
    ui.add(egui::Label::new(egui::RichText::new(label).color(p.text_faint)).truncate());
    let (rect, _) = ui.allocate_exact_size(egui::vec2(track_w, SLIDER_ROW_H), egui::Sense::hover());
    let bar = rect.shrink2(egui::vec2(0.0, 1.0));
    ui.painter().rect_filled(bar, 5.0, p.input);
    let fill_w = bar.width() * value.clamp(0.0, 1.0);
    if fill_w > 1.5 {
        ui.painter().rect_filled(
            egui::Rect::from_min_size(bar.min, egui::vec2(fill_w, bar.height())),
            5.0,
            with_alpha(p.text_faint, 55),
        );
    }
    ui.painter().rect_stroke(
        bar,
        5.0,
        egui::Stroke::new(1.0, with_alpha(p.border, 120)),
        egui::StrokeKind::Inside,
    );
    ui.add_sized(
        [value_w, SLIDER_ROW_H],
        egui::Label::new(egui::RichText::new(fmt(value)).color(p.text_faint))
            .halign(egui::Align::RIGHT)
            .truncate(),
    );
    ui.end_row();
}

pub fn mat_slider_row_narrow(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    fmt: &dyn Fn(f32) -> String,
) -> bool {
    slider_row(ui, label, value, range, pal().accent, false, fmt, SLIDER_TRACK_W_MAIN, SLIDER_VALUE_W_MAIN)
}

/// Nonlinear power-curve slider row so small values occupy more track travel without shrinking `range`.
pub fn mat_slider_row_narrow_pow(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    power: f32,
    fmt: &dyn Fn(f32) -> String,
) -> bool {
    slider_row_pow(
        ui,
        label,
        value,
        range,
        pal().accent,
        false,
        power,
        fmt,
        SLIDER_TRACK_W_MAIN,
        SLIDER_VALUE_W_MAIN,
    )
}

/// Raised Obsidian card section: hover active across the WHOLE card area
/// (`contains_pointer`), and the section header automatically flips the text colour
/// to dark (`hover_fg`) when hovered.
pub(crate) fn section(ui: &mut egui::Ui, title: &str, open: bool, body: impl FnOnce(&mut egui::Ui)) {
    section_salt(ui, title, title, open, body);
}

pub(crate) fn section_salt(
    ui: &mut egui::Ui,
    salt: &str,
    title: &str,
    open: bool,
    body: impl FnOnce(&mut egui::Ui),
) {
    let p = pal();
    let hov_key = ui.id().with(("sec-hov", salt));
    let hdr_key = ui.id().with(("sec-hdr", salt));
    let was_hov: bool = ui.ctx().data(|d| d.get_temp(hov_key).unwrap_or(false));
    let was_hdr: bool = ui.ctx().data(|d| d.get_temp(hdr_key).unwrap_or(false));
    let hov_t = ui.ctx().animate_bool_with_time(hov_key.with("anim"), was_hov, 0.14);
    let hdr_t = ui.ctx().animate_bool_with_time(hdr_key.with("anim"), was_hdr, 0.12);
    let border_col = lerp_color(p.border, p.accent, 0.45 * hov_t);
    let title_col = lerp_color(p.text, p.hover_fg, hdr_t);

    let mut hdr_hovered = false;
    let frame_resp = egui::Frame::new()
        .fill(p.panel2)
        .stroke(egui::Stroke::new(1.0, border_col))
        .corner_radius(10.0)
        .inner_margin(10.0)
        .show(ui, |ui| {
            let w = ui.available_width();
            ui.set_width(w);
            ui.set_max_width(w);
            let ch = egui::CollapsingHeader::new(
                egui::RichText::new(title).strong().color(title_col),
            )
            .id_salt(salt)
            .default_open(open)
            .show(ui, body);
            hdr_hovered = ch.header_response.hovered() || ch.header_response.contains_pointer();
            if hdr_hovered {
                ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
            }
        });
    let is_hov = frame_resp.response.contains_pointer();
    ui.ctx().data_mut(|d| {
        d.insert_temp(hov_key, is_hov);
        d.insert_temp(hdr_key, hdr_hovered);
    });
}

/// Animated tab button: full hover across the whole area -> `hover_bg` background + dark `hover_fg` text.
pub(crate) fn animated_tab_button(
    ui: &mut egui::Ui,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    label: &str,
    active: bool,
    min_size: egui::Vec2,
) -> egui::Response {
    let p = pal();
    let font_id = egui::FontId::new(12.0, egui::FontFamily::Proportional);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), font_id.clone(), p.text);
    let desired = egui::vec2(
        (galley.rect.width() + 16.0).max(min_size.x),
        min_size.y.max(24.0),
    );
    let (rect, resp) = ui.allocate_exact_size(desired, egui::Sense::click());
    let hovered = resp.hovered() || resp.contains_pointer();
    if hovered {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }

    let id = ui.id().with(id_salt);
    let act_t = ease_out_cubic(ui.ctx().animate_bool_with_time(id.with("act"), active, 0.16));
    let hov_t = ui.ctx().animate_bool_with_time(id.with("hov"), hovered, 0.12);
    let prs_t = ui
        .ctx()
        .animate_bool_with_time(id.with("prs"), resp.is_pointer_button_down_on(), 0.08);

    let draw_rect = rect.shrink(0.9 * prs_t);
    let idle_bg = lerp_color(egui::Color32::TRANSPARENT, p.hover_bg, hov_t);
    let active_bg = lerp_color(p.accent, egui::Color32::WHITE, 0.14 * hov_t);
    let bg = lerp_color(idle_bg, active_bg, act_t);
    let text_col = lerp_color(lerp_color(p.text_dim, p.hover_fg, hov_t), p.on_accent, act_t);

    if bg.a() > 0 {
        ui.painter().rect_filled(draw_rect, 7.0, bg);
    }
    if act_t > 0.05 || hov_t > 0.05 {
        let stroke_a = (180.0 * act_t.max(hov_t)) as u8;
        ui.painter().rect_stroke(
            draw_rect,
            7.0,
            egui::Stroke::new(1.0, with_alpha(p.accent, stroke_a)),
            egui::StrokeKind::Inside,
        );
    }
    ui.painter().text(
        draw_rect.center(),
        egui::Align2::CENTER_CENTER,
        label,
        font_id,
        text_col,
    );
    resp
}

/// Animated surface button: full hover -> `hover_bg` background + dark `hover_fg` text.
pub(crate) fn animated_surface_button(
    ui: &mut egui::Ui,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    label: &str,
    active: bool,
    min_size: egui::Vec2,
) -> egui::Response {
    let p = pal();
    let font_id = egui::FontId::new(12.0, egui::FontFamily::Proportional);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), font_id.clone(), p.text);
    let desired = egui::vec2(
        (galley.rect.width() + 16.0).max(min_size.x),
        min_size.y.max(25.0),
    );
    let (rect, resp) = ui.allocate_exact_size(desired, egui::Sense::click());
    let hovered = resp.hovered() || resp.contains_pointer();
    if hovered {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }

    let id = ui.id().with(id_salt);
    let act_t = ease_out_cubic(ui.ctx().animate_bool_with_time(id.with("act"), active, 0.16));
    let hov_t = ui.ctx().animate_bool_with_time(id.with("hov"), hovered, 0.12);
    let prs_t = ui
        .ctx()
        .animate_bool_with_time(id.with("prs"), resp.is_pointer_button_down_on(), 0.08);

    let draw_rect = rect.shrink(0.9 * prs_t);
    let base_bg = lerp_color(p.button, p.hover_bg, hov_t);
    let active_bg = lerp_color(p.accent, egui::Color32::WHITE, 0.14 * hov_t);
    let bg = lerp_color(base_bg, active_bg, act_t);
    let border_col = lerp_color(p.border, p.accent, hov_t.max(act_t));
    let text_col = lerp_color(lerp_color(p.text, p.hover_fg, hov_t), p.on_accent, act_t);

    ui.painter().rect_filled(draw_rect, 7.0, bg);
    ui.painter().rect_stroke(
        draw_rect,
        7.0,
        egui::Stroke::new(1.0, border_col),
        egui::StrokeKind::Inside,
    );
    ui.painter().text(
        draw_rect.center(),
        egui::Align2::CENTER_CENTER,
        label,
        font_id,
        text_col,
    );
    resp
}

/// Main Lime accent button (+ Import, Render Now) with hover glow + text stays dark.
pub(crate) fn animated_accent_button(
    ui: &mut egui::Ui,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    label: &str,
    min_size: egui::Vec2,
) -> egui::Response {
    let p = pal();
    let font_id = egui::FontId::new(12.0, egui::FontFamily::Proportional);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), font_id.clone(), p.on_accent);
    let desired = egui::vec2(
        (galley.rect.width() + 18.0).max(min_size.x),
        min_size.y.max(26.0),
    );
    let (rect, resp) = ui.allocate_exact_size(desired, egui::Sense::click());
    let hovered = resp.hovered() || resp.contains_pointer();
    if hovered {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }

    let id = ui.id().with(id_salt);
    let hov_t = ui.ctx().animate_bool_with_time(id.with("hov"), hovered, 0.12);
    let prs_t = ui
        .ctx()
        .animate_bool_with_time(id.with("prs"), resp.is_pointer_button_down_on(), 0.08);

    let draw_rect = rect.shrink(1.0 * prs_t);
    if hov_t > 0.05 {
        ui.painter().rect_filled(
            draw_rect.expand(2.0 * hov_t),
            8.0,
            with_alpha(p.accent, (48.0 * hov_t) as u8),
        );
    }
    let fill = lerp_color(p.accent, egui::Color32::WHITE, 0.16 * hov_t);
    ui.painter().rect_filled(draw_rect, 7.0, fill);
    ui.painter().text(
        draw_rect.center(),
        egui::Align2::CENTER_CENTER,
        label,
        font_id,
        p.on_accent,
    );
    resp
}

pub(crate) fn edge_restore_button(
    ui: &mut egui::Ui,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    arrow: &str,
    size: egui::Vec2,
) -> egui::Response {
    let p = pal();
    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click());
    let hovered = resp.hovered() || resp.contains_pointer();
    if hovered {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    let id = ui.id().with(id_salt);
    let hov_t = ui.ctx().animate_bool_with_time(id.with("hov"), hovered, 0.12);
    let prs_t = ui
        .ctx()
        .animate_bool_with_time(id.with("prs"), resp.is_pointer_button_down_on(), 0.08);

    let draw_rect = rect.shrink(0.8 * prs_t);
    let bg = lerp_color(with_alpha(p.panel, 234), p.hover_bg, hov_t);
    let border_col = lerp_color(p.border, p.accent, hov_t);
    let fg = lerp_color(p.text, p.hover_fg, hov_t);

    ui.painter().rect_filled(draw_rect, 8.0, bg);
    ui.painter().rect_stroke(
        draw_rect,
        8.0,
        egui::Stroke::new(1.0, border_col),
        egui::StrokeKind::Inside,
    );
    ui.painter().text(
        draw_rect.center(),
        egui::Align2::CENTER_CENTER,
        arrow,
        egui::FontId::new(12.5, egui::FontFamily::Proportional),
        fg,
    );
    resp
}

pub(crate) fn truncate_middle(ui: &egui::Ui, text: &str, max_w: f32) -> String {
    if max_w <= 0.0 {
        return "\u{2026}".to_string();
    }
    let font_id = egui::TextStyle::Body.resolve(ui.style()).clone();
    let width_of = |t: &str| -> f32 {
        ui.painter()
            .layout_no_wrap(t.to_string(), font_id.clone(), egui::Color32::WHITE)
            .rect
            .width()
    };
    if width_of(text) <= max_w {
        return text.to_string();
    }
    let chars: Vec<char> = text.chars().collect();
    let mut lo = 0usize;
    let mut hi = chars.len();
    while lo < hi {
        let mid = (lo + hi + 1) / 2;
        let head: String = chars.iter().take(mid / 2).collect();
        let tail: String = chars.iter().skip(chars.len() - (mid - mid / 2)).collect();
        if width_of(&format!("{head}\u{2026}{tail}")) <= max_w {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    if lo == 0 {
        return "\u{2026}".to_string();
    }
    let head: String = chars.iter().take(lo / 2).collect();
    let tail: String = chars.iter().skip(chars.len() - (lo - lo / 2)).collect();
    format!("{head}\u{2026}{tail}")
}

pub(crate) fn menu_section(ui: &mut egui::Ui, title: &str) {
    let p = pal();
    egui::Frame::NONE
        .inner_margin(egui::Margin {
            left: 8,
            right: 8,
            top: 3,
            bottom: 1,
        })
        .show(ui, |ui| {
            ui.label(egui::RichText::new(title).small().color(p.text_faint));
        });
}

/// Expandable submenu (`Recent >`, `Render >`, `Flip >`, etc.) with padding
/// left/right 8px and 24px height so it is 100% vertically aligned with `menu_item`,
/// `menu_check`, and `menu_section` across all dropdowns & context menus.
pub(crate) fn menu_submenu<R>(
    ui: &mut egui::Ui,
    label: impl Into<egui::WidgetText>,
    add_contents: impl FnOnce(&mut egui::Ui) -> R,
) -> egui::InnerResponse<Option<R>> {
    ui.scope(|ui| {
        ui.spacing_mut().button_padding = egui::vec2(8.0, 4.0);
        ui.spacing_mut().interact_size.y = 24.0;
        let v = ui.visuals_mut();
        v.widgets.inactive.corner_radius = egui::CornerRadius::same(6);
        v.widgets.hovered.corner_radius = egui::CornerRadius::same(6);
        v.widgets.active.corner_radius = egui::CornerRadius::same(6);
        v.widgets.open.corner_radius = egui::CornerRadius::same(6);
        ui.menu_button(label, |ui| {
            ui.spacing_mut().button_padding = egui::vec2(8.0, 4.0);
            ui.spacing_mut().interact_size.y = 24.0;
            add_contents(ui)
        })
    })
    .inner
}

/// Full menu row (click & hover across the WHOLE row width, not just the border)
/// with text & shortcut automatically turning dark (`hover_fg`) when hovered.
pub(crate) fn menu_item(ui: &mut egui::Ui, label: &str, shortcut: &str) -> bool {
    let p = pal();
    let w = ui.available_width().max(130.0);
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, 24.0), egui::Sense::click());
    let hovered = resp.hovered() || resp.contains_pointer();
    if hovered {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    let hov_t = ui.ctx().animate_bool_with_time(resp.id.with("hov"), hovered, 0.10);
    if hov_t > 0.01 {
        ui.painter().rect_filled(
            rect,
            6.0,
            lerp_color(egui::Color32::TRANSPARENT, p.hover_bg, hov_t),
        );
    }
    let lbl_col = lerp_color(p.text, p.hover_fg, hov_t);
    let key_col = lerp_color(p.text_faint, p.hover_fg, hov_t);
    ui.painter().text(
        egui::pos2(rect.left() + 8.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        label,
        egui::FontId::new(12.2, egui::FontFamily::Proportional),
        lbl_col,
    );
    if !shortcut.is_empty() {
        ui.painter().text(
            egui::pos2(rect.right() - 8.0, rect.center().y),
            egui::Align2::RIGHT_CENTER,
            shortcut,
            egui::FontId::new(11.0, egui::FontFamily::Proportional),
            key_col,
        );
    }
    resp.clicked()
}

pub(crate) fn menu_check(ui: &mut egui::Ui, label: &str, shortcut: &str, checked: &mut bool) -> bool {
    let p = pal();
    let w = ui.available_width().max(130.0);
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, 24.0), egui::Sense::click());
    let hovered = resp.hovered() || resp.contains_pointer();
    if hovered {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    let hov_t = ui.ctx().animate_bool_with_time(resp.id.with("hov"), hovered, 0.10);
    if hov_t > 0.01 {
        ui.painter().rect_filled(
            rect,
            6.0,
            lerp_color(egui::Color32::TRANSPARENT, p.hover_bg, hov_t),
        );
    }
    let mark = if *checked { "\u{2022}  " } else { "   " };
    let base_col = if *checked { p.accent } else { p.text_dim };
    let lbl_col = lerp_color(base_col, p.hover_fg, hov_t);
    let key_col = lerp_color(p.text_faint, p.hover_fg, hov_t);
    ui.painter().text(
        egui::pos2(rect.left() + 8.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        format!("{mark}{label}"),
        egui::FontId::new(12.2, egui::FontFamily::Proportional),
        lbl_col,
    );
    if !shortcut.is_empty() {
        ui.painter().text(
            egui::pos2(rect.right() - 8.0, rect.center().y),
            egui::Align2::RIGHT_CENTER,
            shortcut,
            egui::FontId::new(11.0, egui::FontFamily::Proportional),
            key_col,
        );
    }
    if resp.clicked() {
        *checked = !*checked;
        true
    } else {
        false
    }
}

pub(crate) fn pill_button(ui: &mut egui::Ui, label: &str, active: bool) -> egui::Response {
    animated_tab_button(ui, ("pill", label), label, active, egui::vec2(44.0, 24.0))
}

pub(crate) fn search_box(ui: &mut egui::Ui, buf: &mut String, hint: &str) -> egui::Response {
    let p = pal();
    let foc_key = ui.id().with(("search-foc", hint));
    let was_foc: bool = ui.ctx().data(|d| d.get_temp(foc_key).unwrap_or(false));
    let foc_t = ui.ctx().animate_bool_with_time(foc_key.with("anim"), was_foc, 0.14);
    let border_col = lerp_color(p.border, p.accent, 0.85 * foc_t);

    let resp = egui::Frame::new()
        .fill(p.input)
        .stroke(egui::Stroke::new(1.0, border_col))
        .corner_radius(8.0)
        .inner_margin(egui::Margin::symmetric(8, 4))
        .show(ui, |ui| {
            ui.add_sized(
                [ui.available_width().clamp(60.0, 600.0), 20.0],
                egui::TextEdit::singleline(buf)
                    .hint_text(egui::RichText::new(hint).color(p.text_faint))
                    .frame(egui::Frame::NONE),
            )
        })
        .inner;
    let has_focus = resp.has_focus();
    ui.ctx().data_mut(|d| d.insert_temp(foc_key, has_focus));
    resp
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum RailIcon {
    Scene,
    Material,
    Asset,
    Environment,
    Tour,
    Interact,
    Template,
    Theme,
}

#[allow(dead_code)]
pub(crate) fn rail_button(ui: &mut egui::Ui, icon: RailIcon, label: &str, active: bool) -> egui::Response {
    let p = pal();
    let size = egui::vec2(46.0, 44.0);
    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click());
    let hovered = resp.hovered() || resp.contains_pointer();
    if hovered {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    let hov_t = ui.ctx().animate_bool_with_time(resp.id.with("hov"), hovered, 0.12);
    let act_t = ui.ctx().animate_bool_with_time(resp.id.with("act"), active, 0.16);
    let prs_t = ui
        .ctx()
        .animate_bool_with_time(resp.id.with("prs"), resp.is_pointer_button_down_on(), 0.08);
    let draw_rect = rect.shrink(0.9 * prs_t);
    let bg = lerp_color(lerp_color(egui::Color32::TRANSPARENT, p.hover_bg, hov_t), p.accent, act_t);
    let fg = lerp_color(lerp_color(p.text_dim, p.hover_fg, hov_t), p.on_accent, act_t);
    let painter = ui.painter();
    if bg.a() > 0 {
        painter.rect_filled(draw_rect, 9.0, bg);
    }
    let ic = egui::pos2(draw_rect.center().x, draw_rect.top() + 17.0);
    let s = egui::Stroke::new(1.4, fg);
    match icon {
        RailIcon::Scene => {
            let r = 7.0;
            let pts = [
                egui::pos2(ic.x, ic.y - r),
                egui::pos2(ic.x + r * 0.86, ic.y - r * 0.4),
                egui::pos2(ic.x + r * 0.86, ic.y + r * 0.5),
                egui::pos2(ic.x, ic.y + r),
                egui::pos2(ic.x - r * 0.86, ic.y + r * 0.5),
                egui::pos2(ic.x - r * 0.86, ic.y - r * 0.4),
                egui::pos2(ic.x, ic.y - r),
            ];
            painter.add(egui::Shape::line(pts.to_vec(), s));
            painter.line_segment([egui::pos2(ic.x, ic.y), pts[1]], s);
            painter.line_segment([egui::pos2(ic.x, ic.y), pts[5]], s);
            painter.line_segment([egui::pos2(ic.x, ic.y), pts[3]], s);
        }
        RailIcon::Material => {
            painter.circle_stroke(ic, 7.0, s);
            painter.line_segment([egui::pos2(ic.x - 4.5, ic.y - 4.5), egui::pos2(ic.x + 4.5, ic.y + 4.5)], s);
            painter.line_segment([egui::pos2(ic.x - 6.0, ic.y), egui::pos2(ic.x, ic.y + 6.0)], s);
        }
        RailIcon::Asset => {
            for dy in [-4.0, 0.0, 4.0] {
                painter.line_segment([egui::pos2(ic.x - 6.0, ic.y + dy), egui::pos2(ic.x + 6.0, ic.y + dy)], s);
            }
        }
        RailIcon::Environment => {
            painter.circle_stroke(ic, 4.5, s);
            for (dx, dy) in [(0.0, -7.5), (0.0, 7.5), (-7.5, 0.0), (7.5, 0.0)] {
                painter.line_segment([egui::pos2(ic.x + dx * 0.78, ic.y + dy * 0.78), egui::pos2(ic.x + dx, ic.y + dy)], s);
            }
        }
        RailIcon::Tour => {
            let pts = [
                egui::pos2(ic.x - 4.0, ic.y - 6.0),
                egui::pos2(ic.x + 6.0, ic.y),
                egui::pos2(ic.x - 4.0, ic.y + 6.0),
                egui::pos2(ic.x - 4.0, ic.y - 6.0),
            ];
            painter.add(egui::Shape::line(pts.to_vec(), s));
        }
        RailIcon::Interact => {
            let pts = [
                egui::pos2(ic.x - 4.0, ic.y - 6.0),
                egui::pos2(ic.x - 4.0, ic.y + 5.0),
                egui::pos2(ic.x - 0.5, ic.y + 2.0),
                egui::pos2(ic.x + 4.5, ic.y + 2.0),
                egui::pos2(ic.x - 4.0, ic.y - 6.0),
            ];
            painter.add(egui::Shape::line(pts.to_vec(), s));
        }
        RailIcon::Template => {
            for dx in [-4.5, 1.0] {
                for dy in [-4.5, 1.0] {
                    let r = egui::Rect::from_min_size(egui::pos2(ic.x + dx, ic.y + dy), egui::vec2(4.0, 4.0));
                    painter.rect_stroke(r, 1.0, s, egui::StrokeKind::Inside);
                }
            }
        }
        RailIcon::Theme => {
            painter.circle_stroke(ic, 6.5, s);
            painter.circle_filled(egui::pos2(ic.x + 2.0, ic.y), 3.0, fg);
        }
    }
    painter.text(
        egui::pos2(draw_rect.center().x, draw_rect.bottom() - 9.0),
        egui::Align2::CENTER_CENTER,
        label,
        egui::FontId::new(10.0, egui::FontFamily::Proportional),
        fg,
    );
    resp
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum WindowCtrl {
    Minimize,
    Maximize,
    Close,
}

pub(crate) fn window_ctrl_button(ui: &mut egui::Ui, kind: WindowCtrl) -> egui::Response {
    let p = pal();
    let size = egui::vec2(30.0, 26.0);
    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click());
    let hovered = resp.hovered() || resp.contains_pointer();
    if hovered {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    let hov_t = ui.ctx().animate_bool_with_time(resp.id.with("hov"), hovered, 0.12);
    let prs_t = ui
        .ctx()
        .animate_bool_with_time(resp.id.with("prs"), resp.is_pointer_button_down_on(), 0.08);
    let draw_rect = rect.shrink(0.8 * prs_t);

    let (target_bg, target_fg) = if kind == WindowCtrl::Close {
        (egui::Color32::from_rgb(0xD2, 0x3A, 0x3F), egui::Color32::WHITE)
    } else {
        (p.hover_bg, p.hover_fg)
    };
    let bg = lerp_color(egui::Color32::TRANSPARENT, target_bg, hov_t);
    let fg = lerp_color(p.text_dim, target_fg, hov_t);

    let painter = ui.painter();
    if bg.a() > 0 {
        painter.rect_filled(draw_rect, 6.0, bg);
    }
    let c = draw_rect.center();
    let s = egui::Stroke::new(1.3, fg);
    match kind {
        WindowCtrl::Minimize => {
            painter.line_segment([egui::pos2(c.x - 5.0, c.y + 1.0), egui::pos2(c.x + 5.0, c.y + 1.0)], s);
        }
        WindowCtrl::Maximize => {
            let r = egui::Rect::from_center_size(c, egui::vec2(9.0, 9.0));
            painter.rect_stroke(r, 1.0, s, egui::StrokeKind::Inside);
        }
        WindowCtrl::Close => {
            painter.line_segment([egui::pos2(c.x - 4.5, c.y - 4.5), egui::pos2(c.x + 4.5, c.y + 4.5)], s);
            painter.line_segment([egui::pos2(c.x + 4.5, c.y - 4.5), egui::pos2(c.x - 4.5, c.y + 4.5)], s);
        }
    }
    resp
}

pub fn draw_brand_logo(painter: &egui::Painter, rect: egui::Rect) {
    let pt = |nx: f32, ny: f32| {
        egui::pos2(rect.left() + nx * rect.width(), rect.top() + ny * rect.height())
    };
    let poly = |pts: &[(f32, f32)], col: egui::Color32| {
        painter.add(egui::Shape::convex_polygon(
            pts.iter().map(|&(x, y)| pt(x, y)).collect(),
            col,
            egui::Stroke::NONE,
        ));
    };
    poly(
        &[(0.14, 0.26), (0.30, 0.17), (0.30, 0.84), (0.14, 0.94)],
        egui::Color32::from_rgb(0x44, 0x7C, 0x15),
    );
    poly(
        &[(0.22, 0.56), (0.42, 0.44), (0.42, 0.76), (0.22, 0.88)],
        egui::Color32::from_rgb(0xF2, 0xF6, 0xEA),
    );
    poly(
        &[(0.14, 0.26), (0.48, 0.07), (0.56, 0.12), (0.24, 0.31)],
        egui::Color32::from_rgb(0x6E, 0xB0, 0x1C),
    );
    poly(
        &[(0.48, 0.07), (0.83, 0.27), (0.68, 0.36), (0.38, 0.18)],
        egui::Color32::from_rgb(0x7E, 0xC4, 0x20),
    );
    poly(
        &[(0.14, 0.44), (0.48, 0.25), (0.56, 0.30), (0.24, 0.49)],
        egui::Color32::from_rgb(0x9A, 0xE0, 0x1D),
    );
    poly(
        &[(0.48, 0.25), (0.83, 0.45), (0.68, 0.54), (0.38, 0.36)],
        egui::Color32::from_rgb(0xA6, 0xE6, 0x1E),
    );
    poly(
        &[(0.68, 0.36), (0.83, 0.45), (0.48, 0.65), (0.34, 0.56)],
        egui::Color32::from_rgb(0x96, 0xDC, 0x1B),
    );
    poly(
        &[(0.37, 0.58), (0.54, 0.58), (0.84, 0.85), (0.64, 0.85)],
        egui::Color32::from_rgb(0xB0, 0xEB, 0x1E),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pal_switches_with_theme() {
        set_theme_mode(ThemeMode::Arunika);
        assert_eq!(pal().accent, egui::Color32::from_rgb(0xAB, 0xD9, 0x68));
        assert_eq!(pal().canvas, egui::Color32::from_rgb(0x0B, 0x0C, 0x0F));
        assert_eq!(pal().hover_fg, egui::Color32::from_rgb(0x0B, 0x0E, 0x09));
        set_theme_mode(ThemeMode::Light);
        assert_eq!(pal().accent, egui::Color32::from_rgb(0x14, 0x15, 0x18));
        assert_eq!(pal().canvas, egui::Color32::from_rgb(0xEE, 0xF0, 0xF4));
        assert_eq!(pal().panel, egui::Color32::from_rgb(0xFF, 0xFF, 0xFF));
        assert_eq!(pal().hover_fg, egui::Color32::from_rgb(0xFF, 0xFF, 0xFF));
        set_theme_mode(ThemeMode::Dark);
        assert_eq!(pal().accent, egui::Color32::from_rgb(0xF4, 0xF5, 0xF8));
        assert_eq!(pal().canvas, egui::Color32::from_rgb(0x0D, 0x0E, 0x11));
        set_theme_mode(ThemeMode::Arunika);
    }

    #[test]
    fn theme_mode_round_trips_by_name() {
        assert_eq!(ThemeMode::from_name("Light"), ThemeMode::Light);
        assert_eq!(ThemeMode::from_name("Dark"), ThemeMode::Dark);
        assert_eq!(ThemeMode::from_name("anything"), ThemeMode::Arunika);
        assert_eq!(ThemeMode::Light.name(), "Light");
        assert_eq!(ThemeMode::Arunika.name(), "Arunika");
    }

    #[test]
    fn layout_metrics_breakpoints_scale_panels() {
        let wide = LayoutMetrics::from_viewport(1920.0, 1080.0);
        assert_eq!(wide.breakpoint, Breakpoint::Wide);
        assert!(!wide.compact_top);

        let compact = LayoutMetrics::from_viewport(1280.0, 720.0);
        assert_eq!(compact.breakpoint, Breakpoint::Compact);
        assert!(compact.left_w < wide.left_w);
        assert!(compact.right_w < wide.right_w);

        let narrow = LayoutMetrics::from_viewport(900.0, 640.0);
        assert_eq!(narrow.breakpoint, Breakpoint::Narrow);
        assert!(narrow.left_w < compact.left_w);
    }

    #[test]
    fn truncate_middle_keeps_both_ends() {
        let ctx = egui::Context::default();
        let mut input = egui::RawInput::default();
        input.screen_rect = Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(800.0, 600.0),
        ));
        ctx.begin_pass(input);
        let ui = egui::Ui::new(
            ctx.clone(),
            "truncate-test".into(),
            egui::UiBuilder::new().max_rect(egui::Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                egui::vec2(400.0, 600.0),
            )),
        );
        let font_id = egui::TextStyle::Body.resolve(ui.style()).clone();
        let width_of = |t: &str| -> f32 {
            ui.painter()
                .layout_no_wrap(t.to_string(), font_id.clone(), egui::Color32::WHITE)
                .rect
                .width()
        };
        let text = "08_LANDSCAPE :: Trees & Plants";
        let out = truncate_middle(&ui, text, 80.0);
        assert!(out.contains('\u{2026}'), "not truncated: {out}");
        let (head, tail) = out.split_once('\u{2026}').expect("ellipsis in the middle");
        assert!(text.starts_with(head), "start is cut off: {out}");
        assert!(text.ends_with(tail), "end is cut off: {out}");
        assert!(!head.is_empty() && !tail.is_empty(), "ends are empty: {out}");
        assert!(width_of(&out) <= 80.0 + 0.5, "still {} wide", width_of(&out));
        assert_eq!(truncate_middle(&ui, "Short", 80.0), "Short");
        let mut o = ctx.end_pass();
        o.textures_delta.clear();
    }

    #[test]
    fn search_box_and_animated_widgets_do_not_deadlock() {
        let ctx = egui::Context::default();
        let mut input = egui::RawInput::default();
        input.screen_rect = Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(800.0, 600.0),
        ));
        ctx.begin_pass(input);
        let mut ui = egui::Ui::new(
            ctx.clone(),
            "deadlock-regression-test".into(),
            egui::UiBuilder::new().max_rect(egui::Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                egui::vec2(280.0, 500.0),
            )),
        );
        let mut buf = String::new();
        let _ = search_box(&mut ui, &mut buf, "Search scene...");
        let mut on = true;
        let _ = toggle(&mut ui, &mut on);
        let _ = animated_tab_button(&mut ui, "t1", "Outliner", true, egui::vec2(70.0, 22.0));
        let _ = animated_surface_button(&mut ui, "b1", "Assets", false, egui::vec2(70.0, 24.0));
        let _ = menu_item(&mut ui, "Open Project", "Ctrl + O");
        let _ = menu_check(&mut ui, "VSync", "", &mut on);
        section(&mut ui, "Test Section", true, |ui| {
            let mut v = 0.5f32;
            egui::Grid::new("t-grid").num_columns(3).show(ui, |ui| {
                let _ = mat_slider_row_narrow(ui, "Roughness", &mut v, 0.0..=1.0, &|x| format!("{x:.2}"));
            });
        });
        let mut sv = 1.25f32;
        let _ = scrub_bar(&mut ui, "sb1", "Exposure", &mut sv, -3.0..=3.0, false, &|x| format!("{x:.2} EV"));
        let mut o = ctx.end_pass();
        o.textures_delta.clear();
    }

    #[test]
    fn parse_scrub_input_clamps_and_accepts_comma() {
        assert_eq!(parse_scrub_input("1.5", &(0.0..=5.0)), Some(1.5));
        assert_eq!(parse_scrub_input(" 2,75 ", &(0.0..=5.0)), Some(2.75));
        assert_eq!(parse_scrub_input("999", &(0.0..=5.0)), Some(5.0));
        assert_eq!(parse_scrub_input("-10", &(0.0..=5.0)), Some(0.0));
        assert_eq!(parse_scrub_input("abc", &(0.0..=5.0)), None);
    }

    #[test]
    fn menu_items_and_submenus_align_on_same_left_axis() {
        let ctx = egui::Context::default();
        let mut input = egui::RawInput::default();
        input.screen_rect = Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(800.0, 600.0),
        ));
        ctx.begin_pass(input);
        let mut ui = egui::Ui::new(
            ctx.clone(),
            "menu-align-test".into(),
            egui::UiBuilder::new()
                .max_rect(egui::Rect::from_min_size(
                    egui::pos2(20.0, 20.0),
                    egui::vec2(240.0, 400.0),
                ))
                .layout(egui::Layout::top_down_justified(egui::Align::LEFT)),
        );
        // Simulate the default egui Popup::menu style (button_padding = 2,0)
        ui.spacing_mut().button_padding = egui::vec2(2.0, 0.0);
        menu_section(&mut ui, "Project");
        let _ = menu_item(&mut ui, "New Project", "Ctrl + N");
        let mut chk = true;
        let _ = menu_check(&mut ui, "Show Grid", "G", &mut chk);
        let _ = menu_submenu(&mut ui, "Recent", |_ui| {});
        let mut out = ctx.end_pass();
        out.textures_delta.clear();

        let mut x_of = std::collections::HashMap::<String, f32>::new();
        fn collect_shape(shape: &egui::Shape, map: &mut std::collections::HashMap<String, f32>) {
            match shape {
                egui::Shape::Text(t) => {
                    let txt = t.galley.text().trim().to_string();
                    map.entry(txt).or_insert(t.pos.x);
                }
                egui::Shape::Vec(v) => {
                    for s in v {
                        collect_shape(s, map);
                    }
                }
                _ => {}
            }
        }
        for cs in &out.shapes {
            collect_shape(&cs.shape, &mut x_of);
        }
        let x_sec = *x_of.get("Project").expect("Project text");
        let x_item = *x_of.get("New Project").expect("New Project text");
        let x_sub = *x_of.get("Recent").expect("Recent text");
        assert!(
            (x_sec - x_item).abs() <= 1.0,
            "section ({x_sec}) != item ({x_item})"
        );
        assert!(
            (x_sub - x_item).abs() <= 1.5,
            "submenu ({x_sub}) != item ({x_item})"
        );
    }
}
