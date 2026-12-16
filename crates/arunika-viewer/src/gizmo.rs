//! 3D gizmo for added lights (Move/Rotate/Scale toolbar) and
//! mesh objects (Move/Scale only).
//!
//! Lights added via the Lights menu and top-level mesh objects
//! (Group/Component `.skp`) can both be moved/scaled with the
//! gizmo. The gizmo writes to `LightState` in `UiState` (lights) or
//! to `UiState.object_moves` (objects, per name — applied
//! by `sync_object_moves` to the parent entity, stored in `.anka`).
//! Rotate is for lights only: objects have no per-object rotation state
//! in the UI (rotation is stored in `ObjectMove` for future
//! use, but there is no handle for it yet).
//!
//! Usage: pick a light (left panel, or click the light in the
//! viewport) or an object (click its name in the Objects tree, or click
//! its centroid in the viewport), then pick Move/Rotate/Scale in the
//! toolbar. Drag a handle:
//! - Move: X/Y/Z arrows move along that axis; the center sphere moves
//!   freely in the camera view plane.
//! - Rotate: direction arrow + THREE axis rings (red X, green Y, blue
//!   Z) — drag the arrow to aim the light at the mouse point on the
//!   camera view plane, or drag a ring to rotate the light
//!   direction around that axis only (Spot/Rect/Strip only;
//!   Point/Disc have no direction). The ring angle is measured from the
//!   cursor circling the light ON SCREEN (not from a ray–plane hit),
//!   so the rotation stays stable from any camera angle — a ring
//!   seen from the side (edge-on) no longer stalls/jumps.
//! - Scale: any arrow changes the size (lights 0.1..3 m, same
//!   as the Size slider in the Inspector; objects 0.1..3× file size);
//!   the wire cube shows the size.
//! The gizmo is drawn with `Gizmos` (depth_bias -1, always in front)
//! and its size is constant on screen: length = 0.18 × camera distance.
//! Move/Scale/direction-arrow drags use the mouse ray (closest point
//! ray–axis-line, or a ray–plane hit); ring drags use the screen
//! angle (`screen_ring_angle`). `orbit_camera` does not orbit
//! while a drag is running (it drops its motion events so the camera
//! does not jump when the drag ends).

use bevy::gizmos::config::{DefaultGizmoConfigGroup, GizmoConfigGroup, GizmoConfigStore, GizmoLineJoint};
use bevy::prelude::*;
use bevy::window::PrimaryWindow;
use bevy_egui::EguiContexts;

use crate::arunika_ui::{mouse_in_viewport, notify, push_undo, ModelInfo, TransformTool, UiState, ViewportTool};

/// Hover/click handle distance on screen (pixels) — update 31: 12 -> 16.
/// A Bevy arrow head juts sideways up to ~0.07× the arrow length
/// on screen, so a 12 px threshold can miss a click on the head tip
/// (on a 1440p screen, its flare is ~16 px from the shaft); 16 px covers it
/// without making neighbouring handles overlap (the
/// nearest-handle-wins rule still applies).
const HOVER_PX: f32 = 16.0;
/// Hover/click distance for rotation RINGS (pixels) — looser than for
/// arrows, because a ring is a thin line and its projection narrows
/// when seen at an angle; 20 px still feels precise on screen
/// (update 31: 16 -> 20, in line with HOVER_PX).
const RING_HOVER_PX: f32 = 20.0;
/// "Near gizmo" distance (pixels, update 31): a click landing within
/// this distance of the selected target's gizmo handle counts as a
/// gizmo click, NOT a selection click — `select_target_at_cursor` must
/// not move the selection to another object (before: a click on an arrow
/// tip far from the light center would select a nearby object instead).
/// Larger than the pick threshold (16/20 px) so near misses are
/// covered too, but small enough that a click on another object far
/// from the gizmo still selects that object.
const GIZMO_NEAR_PX: f32 = 28.0;
/// Fixture/indicator click distance for selecting a light (pixels).
const SELECT_PX: f32 = 20.0;
/// Centroid click distance for selecting a mesh object (pixels) — looser
/// than for lights, because the centroid is not a visible point
/// (the object itself is clicked via the projection of its centroid).
const OBJECT_SELECT_PX: f32 = 24.0;
/// Gizmo length = this factor × camera–light distance.
const LEN_FACTOR: f32 = 0.18;
/// Size change per metre dragged along the axis (Scale).
const SCALE_PER_M: f32 = 0.5;

const AXIS_X: Color = Color::srgb(0.88, 0.33, 0.25);
const AXIS_Y: Color = Color::srgb(0.48, 0.79, 0.31);
const AXIS_Z: Color = Color::srgb(0.29, 0.56, 0.85);
const HIGHLIGHT: Color = Color::srgb(1.0, 0.85, 0.2);
const DIRECTION_COLOR: Color = Color::srgb(0.3, 0.82, 0.88);
const CENTER_COLOR: Color = Color::srgb(0.95, 0.95, 0.95);

/// Gizmo handle reachable by the cursor.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GizmoHandle {
    AxisX,
    AxisY,
    AxisZ,
    /// Center sphere (free Move in the camera view plane).
    Center,
    /// Direction arrow (Rotate).
    Direction,
    /// Rotation ring around the X axis (Rotate).
    RotX,
    /// Rotation ring around the Y axis (Rotate).
    RotY,
    /// Rotation ring around the Z axis (Rotate).
    RotZ,
}

impl GizmoHandle {
    /// World axis of this handle (None for Center/Direction).
    pub fn axis(self) -> Option<Vec3> {
        match self {
            GizmoHandle::AxisX | GizmoHandle::RotX => Some(Vec3::X),
            GizmoHandle::AxisY | GizmoHandle::RotY => Some(Vec3::Y),
            GizmoHandle::AxisZ | GizmoHandle::RotZ => Some(Vec3::Z),
            GizmoHandle::Center | GizmoHandle::Direction => None,
        }
    }
}

/// Gizmo target: added light (`added_lights` index), object
/// (`ModelInfo.nodes` index), or object group (`UiState.groups`
/// index — `object_name` stores the group name).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GizmoTarget {
    Light(usize),
    Object(usize),
    Group(usize),
}

/// Gizmo drag in progress.
#[derive(Clone, Debug)]
pub struct GizmoDrag {
    pub target: GizmoTarget,
    /// Object name (`object_moves` key) — empty for lights.
    pub object_name: String,
    pub tool: TransformTool,
    pub handle: GizmoHandle,
    /// Target position when the drag started (world).
    pub start_pos: Vec3,
    /// Object/Group translation when the drag started (offset relative to centroid).
    pub start_translation: Vec3,
    /// Drag axis (Move/Scale).
    pub axis: Vec3,
    /// Light direction when the drag started (Rotate).
    pub start_dir: Vec3,
    /// Object rotation when the drag started (ring Rotate) — new
    /// rotation = ring × initial rotation (not absolute from 0).
    pub start_rotation: Quat,
    /// Drag-plane direction = camera view direction at grab.
    pub plane_normal: Vec3,
    /// Hit point on the drag plane at grab (free Move).
    pub grab_hit: Vec3,
    /// Cursor position ON SCREEN at grab (viewport pixels) — for
    /// ring drags (`screen_ring_angle`).
    pub grab_cursor: Vec2,
    /// Size when the drag started (Scale).
    pub start_size: f32,
}

/// Gizmo state: hovered handle + drag in progress.
/// `orbit_camera` reads `drag` to hold orbit during a drag.
#[derive(Resource, Default)]
pub struct GizmoState {
    pub hover: Option<GizmoHandle>,
    pub drag: Option<GizmoDrag>,
    pub light_drag_origins: Vec<(usize, Vec3)>,
}

/// Depth-tested studio light indicator gizmos (sit naturally inside rooms).
#[derive(Default, Reflect, GizmoConfigGroup)]
pub struct LightGizmoGroup;

/// Always-on-top overlay gizmos for selected / multi-selected lights and hover previews.
#[derive(Default, Reflect, GizmoConfigGroup)]
pub struct SelectedLightGizmoGroup;

/// Configure transform gizmos (always in front) and depth-tested vs overlay light indicator groups.
pub fn setup_gizmo_config(mut store: ResMut<GizmoConfigStore>) {
    let (config, _) = store.config_mut::<DefaultGizmoConfigGroup>();
    config.depth_bias = -1.0;
    config.line.width = 2.0;
    config.line.joints = GizmoLineJoint::Round(4);

    let (light_cfg, _) = store.config_mut::<LightGizmoGroup>();
    light_cfg.depth_bias = -0.003;
    light_cfg.line.width = 1.6;
    light_cfg.line.joints = GizmoLineJoint::Round(4);

    let (sel_cfg, _) = store.config_mut::<SelectedLightGizmoGroup>();
    sel_cfg.depth_bias = -1.0;
    sel_cfg.line.width = 2.1;
    sel_cfg.line.joints = GizmoLineJoint::Round(4);
}

/// Distance t along the ray to the hit point on the plane
/// (plane_point, plane_normal). None when the ray is parallel to the plane or
/// the hit is behind the camera.
pub fn ray_plane_hit(
    ray_origin: Vec3,
    ray_dir: Vec3,
    plane_point: Vec3,
    plane_normal: Vec3,
) -> Option<f32> {
    let denom = ray_dir.dot(plane_normal);
    if denom.abs() < 1e-6 {
        return None;
    }
    let t = (plane_point - ray_origin).dot(plane_normal) / denom;
    if t < 0.0 {
        None
    } else {
        Some(t)
    }
}

/// Delta along the drag axis from the camera view-plane hit:
/// the projection of (hit − grab_hit) onto the axis. Used by axis drags
/// for Move/Scale (lights, objects, groups) — REPLACEMENT for the old ray-line
/// calculation formerly used here (removed in update 30): the ray-line t
/// explodes when the ray is nearly parallel to the axis, t_line ~ |w0|/sin θ
/// (measured: ray 0.06° off the axis → t = 1000 m; moving the mouse 1 px →
/// hits the ±50 m clamp = "teleport"); when the ray is exactly parallel it
/// returns None (light "tidak bisa digerakkan"). The plane
/// projection is stable from every viewing angle: the plane hit is always
/// defined (plane ⊥ view direction) and its delta follows the
/// mouse 1:1. When the camera looks exactly along the axis, delta = 0
/// (the axis has no screen direction) — the drag stops gracefully,
/// instead of jumping. `grab_hit` is computed in `start_drag` from the
/// same ray, so delta = 0 exactly at grab.
fn axis_drag_delta(ray: Ray3d, drag: &GizmoDrag) -> Option<f32> {
    let t = ray_plane_hit(
        ray.origin,
        ray.direction.as_vec3(),
        drag.start_pos,
        drag.plane_normal,
    )?;
    let hit = ray.origin + ray.direction.as_vec3() * t;
    Some((hit - drag.grab_hit).dot(drag.axis))
}

/// Gizmo axis basis for this target: World = identity (world
/// axes); Local = the object/group's current rotation — the X arrow points
/// along the object's local X (tilting along as the object rotates). Added
/// lights have no stored rotation, so their gizmo is always World.
fn gizmo_basis(ui_state: &UiState, info: &ModelInfo, target: GizmoTarget) -> Quat {
    if ui_state.coord_system != crate::arunika_ui::CoordSystem::Local {
        return Quat::IDENTITY;
    }
    match target {
        GizmoTarget::Object(node) => info
            .nodes
            .get(node)
            .and_then(|(n, _, _)| ui_state.object_moves.get(n))
            .map(|m| Quat::from_array(m.rotation))
            .unwrap_or(Quat::IDENTITY),
        GizmoTarget::Group(gi) => ui_state
            .groups
            .get(gi)
            .map(|g| Quat::from_array(g.transform.rotation))
            .unwrap_or(Quat::IDENTITY),
        GizmoTarget::Light(_) => Quat::IDENTITY,
    }
}

/// Cursor distance (pixels) to the ring of radius `radius` around
/// `pos` on the plane spanned by (u, v); f32::MAX when not a single
/// ring point projects onto the screen.
fn ring_screen_distance(
    camera: &Camera,
    cam_t: &GlobalTransform,
    cursor: Vec2,
    pos: Vec3,
    u: Vec3,
    v: Vec3,
    radius: f32,
) -> f32 {
    let mut prev: Option<Vec2> = None;
    let mut best = f32::MAX;
    // 48 segments: the screen polyline hugs the true circle, which matters
    // when the ring is large on screen (at 24, the corners jut inward
    // and grabs feel off).
    for i in 0..=48 {
        let a = i as f32 / 48.0 * std::f32::consts::TAU;
        let p = pos + (u * a.cos() + v * a.sin()) * radius;
        let Ok(sp) = camera.world_to_viewport(cam_t, p) else {
            prev = None;
            continue;
        };
        if let Some(pr) = prev {
            best = best.min(screen_segment_distance(cursor, pr, sp));
        }
        prev = Some(sp);
    }
    best
}

/// Cursor distance to a screen segment (pixels).
pub fn screen_segment_distance(cursor: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let len2 = ab.length_squared();
    if len2 < 1e-8 {
        return cursor.distance(a);
    }
    let t = ((cursor - a).dot(ab) / len2).clamp(0.0, 1.0);
    cursor.distance(a + ab * t)
}

/// Gizmo length (metres) so it appears constant on screen.
pub fn gizmo_len(cam_distance: f32) -> f32 {
    (cam_distance * LEN_FACTOR).clamp(0.25, 5.0)
}

/// New size from a Scale drag: linear, clamped to the slider range
/// of the Inspector (0.1..3 m).
pub fn scale_from_drag(start_size: f32, delta_along_axis: f32) -> f32 {
    (start_size + delta_along_axis * SCALE_PER_M).clamp(0.1, 3.0)
}

/// Rotation angle (radians, world) from a ring drag, measured ON SCREEN:
/// the angle between the vectors (grab − center) and (cursor − center), with
/// screen y flipped (viewport y points down → CCW angle positive).
/// `view_dir` = camera view direction (into the scene).
///
/// Why the screen, not a ray–ring-plane hit: when the ring is seen
/// from the side (edge-on) the ray is nearly parallel to the ring plane, so
/// `ray_plane_hit` returns None (rotation stalls) or a very large t
/// (rotation jumps) — that is what makes "memutar orbitnya
/// kadang susah". The screen angle has no such singularity: a cursor
/// circling the light on screen always rotates the light direction
/// along with the cursor motion.
///
/// Sign: when the axis faces the camera (dot(axis, view_dir) < 0,
/// we see the +axis side), a CCW rotation on screen = a
/// positive rotation around the axis (right-hand rule); when the axis
/// points away, the sign flips. Exactly edge-on (dot = 0) the sign is
/// arbitrary but stable (else branch).
/// None when the cursor/grab is too close to the center (< 8 px) — the angle
/// is undefined there (division by a ~0 length).
pub fn screen_ring_angle(
    center: Vec2,
    grab: Vec2,
    cursor: Vec2,
    axis: Vec3,
    view_dir: Vec3,
) -> Option<f32> {
    let g = grab - center;
    let m = cursor - center;
    if g.length() < 8.0 || m.length() < 8.0 {
        return None;
    }
    let phi = |v: Vec2| (-v.y).atan2(v.x);
    let mut delta = phi(m) - phi(g);
    while delta > std::f32::consts::PI {
        delta -= std::f32::consts::TAU;
    }
    while delta < -std::f32::consts::PI {
        delta += std::f32::consts::TAU;
    }
    let facing = axis.dot(view_dir) < 0.0;
    Some(if facing { delta } else { -delta })
}

/// World gizmo position for one mesh object: centroid + stored
/// gizmo offset. None when the index is outside `nodes`.
pub fn object_gizmo_pos(info: &ModelInfo, ui_state: &UiState, node: usize) -> Option<Vec3> {
    let centroid = Vec3::from(*info.node_centroids.get(node)?);
    let name = &info.nodes.get(node)?.0;
    let t = ui_state
        .object_moves
        .get(name)
        .map(|m| Vec3::from(m.translation))
        .unwrap_or(Vec3::ZERO);
    Some(centroid + t)
}

/// Object gizmo scale (file-size multiplier, 1.0 = original).
pub fn object_gizmo_scale(info: &ModelInfo, ui_state: &UiState, node: usize) -> f32 {
    let Some(name) = info.nodes.get(node).map(|(n, _, _)| n) else {
        return 1.0;
    };
    ui_state.object_moves.get(name).map(|m| m.scale).unwrap_or(1.0)
}

/// Apply a ring-rotation drag: light direction = start direction rotated
/// by `screen_ring_angle` around the drag axis. Objects:
/// rotation = ring × initial rotation (written to `object_moves`).
/// `center` = target screen position (the `world_to_viewport` result).
fn apply_ring_drag(
    ui_state: &mut UiState,
    drag: &GizmoDrag,
    center: Vec2,
    cursor: Vec2,
    view_dir: Vec3,
) {
    let Some(angle) = screen_ring_angle(center, drag.grab_cursor, cursor, drag.axis, view_dir)
    else {
        return;
    };
    match drag.target {
        GizmoTarget::Light(li) => {
            let Some(light) = ui_state.added_lights.get_mut(li) else {
                return;
            };
            let new_dir = Quat::from_axis_angle(drag.axis, angle) * drag.start_dir;
            light.state.direction = new_dir.normalize().to_array();
            light.state.right_axis = None;
        }
        GizmoTarget::Object(_) => {
            let mv = ui_state.object_moves.entry(drag.object_name.clone()).or_default();
            mv.rotation =
                (Quat::from_axis_angle(drag.axis, angle) * drag.start_rotation).to_array();
        }
        GizmoTarget::Group(gi) => {
            let Some(g) = ui_state.groups.get_mut(gi) else {
                return;
            };
            if g.name != drag.object_name {
                return;
            }
            g.transform.rotation =
                (Quat::from_axis_angle(drag.axis, angle) * drag.start_rotation).to_array();
        }
    }
}

fn start_drag(
    target: GizmoTarget,
    object_name: String,
    tool: TransformTool,
    handle: GizmoHandle,
    // Drag axis in world coordinates — already accounts for
    // the gizmo coordinate system (World = world axes, Local =
    // the target's local axes rotated into the world).
    axis: Vec3,
    pos: Vec3,
    start_translation: Vec3,
    dir: Vec3,
    start_rotation: Quat,
    size: f32,
    ray: Ray3d,
    cam_t: &GlobalTransform,
    cursor: Vec2,
) -> GizmoDrag {
    let (_, cam_rot, _) = cam_t.to_scale_rotation_translation();
    let forward = cam_rot * Vec3::NEG_Z;
    // Drag plane: the direction arrow uses the camera view plane
    // (forward); rings use their own plane (axis as the plane direction)
    // for `grab_hit` — but the ring angle itself is now measured on
    // screen (`screen_ring_angle`), not from `grab_hit`.
    let plane_normal = if matches!(
        tool,
        TransformTool::Rotate
    ) && matches!(
        handle,
        GizmoHandle::RotX | GizmoHandle::RotY | GizmoHandle::RotZ
    ) {
        axis
    } else {
        forward
    };
    let grab_hit = ray_plane_hit(ray.origin, ray.direction.as_vec3(), pos, plane_normal)
        .map(|t| ray.origin + ray.direction.as_vec3() * t)
        .unwrap_or(pos);
    GizmoDrag {
        target,
        object_name,
        tool,
        handle,
        start_pos: pos,
        start_translation,
        axis,
        start_dir: dir,
        start_rotation,
        plane_normal,
        grab_hit,
        grab_cursor: cursor,
        start_size: size,
    }
}

fn apply_drag_with_origins(
    ui_state: &mut UiState,
    drag: &GizmoDrag,
    light_origins: &[(usize, Vec3)],
    ray: Ray3d,
) {
    match drag.target {
        GizmoTarget::Light(li) => {
            if drag.tool == TransformTool::Move && light_origins.len() > 1 {
                let o = ray.origin;
                let d = ray.direction.as_vec3();
                let new_pos = if drag.handle == GizmoHandle::Center {
                    ray_plane_hit(o, d, drag.start_pos, drag.plane_normal)
                        .map(|t| drag.start_pos + (o + d * t - drag.grab_hit))
                } else {
                    axis_drag_delta(ray, drag).map(|delta| drag.start_pos + drag.axis * delta)
                };
                if let Some(p) = new_pos {
                    let delta = p - drag.start_pos;
                    for &(idx, start_p) in light_origins {
                        if let Some(light) = ui_state.added_lights.get_mut(idx) {
                            light.state.position = (start_p + delta)
                                .clamp(Vec3::splat(-5000.0), Vec3::splat(5000.0))
                                .to_array();
                        }
                    }
                }
            } else {
                apply_drag_light(ui_state, drag, li, ray);
            }
        }
        GizmoTarget::Object(_) => apply_drag_object(ui_state, drag, ray),
        GizmoTarget::Group(_) => apply_drag_group(ui_state, drag, ray),
    }
}

#[allow(dead_code)]
fn apply_drag(ui_state: &mut UiState, drag: &GizmoDrag, ray: Ray3d) {
    apply_drag_with_origins(ui_state, drag, &[], ray);
}

/// Drag for an object group: move/scale is written to
/// `groups[i].transform` (group root position in the world — see
/// `sync_groups`); members follow as children of the group root.
fn apply_drag_group(ui_state: &mut UiState, drag: &GizmoDrag, ray: Ray3d) {
    let GizmoTarget::Group(gi) = drag.target else {
        return;
    };
    let Some(g) = ui_state.groups.get_mut(gi) else {
        return;
    };
    if g.name != drag.object_name {
        return;
    }
    let o = ray.origin;
    let d = ray.direction.as_vec3();
    match drag.tool {
        TransformTool::Move => {
            let new_pos = if drag.handle == GizmoHandle::Center {
                ray_plane_hit(o, d, drag.start_pos, drag.plane_normal)
                    .map(|t| drag.start_pos + (o + d * t - drag.grab_hit))
            } else {
                axis_drag_delta(ray, drag)
                    .map(|delta| drag.start_pos + drag.axis * delta)
            };
            if let Some(p) = new_pos {
                g.transform.translation = (drag.start_translation + (p - drag.start_pos))
                    .clamp(Vec3::splat(-50.0), Vec3::splat(50.0))
                    .to_array();
            }
        }
        TransformTool::Scale => {
            if let Some(delta) = axis_drag_delta(ray, drag) {
                g.transform.scale = scale_from_drag(drag.start_size, delta);
            }
        }
        _ => {}
    }
}

/// Drag for a mesh object: move/scale/rotate is written to
/// `object_moves[name]` (relative to the centroid — see
/// `sync_object_moves`).
fn apply_drag_object(ui_state: &mut UiState, drag: &GizmoDrag, ray: Ray3d) {
    let o = ray.origin;
    let d = ray.direction.as_vec3();
    match drag.tool {
        TransformTool::Move => {
            let new_pos = if drag.handle == GizmoHandle::Center {
                ray_plane_hit(o, d, drag.start_pos, drag.plane_normal)
                    .map(|t| drag.start_pos + (o + d * t - drag.grab_hit))
            } else {
                axis_drag_delta(ray, drag)
                    .map(|delta| drag.start_pos + drag.axis * delta)
            };
            if let Some(p) = new_pos {
                // Absolute offset from `start_translation` so multi-frame drags
                // never compound quadratically (clamped to ±50 m).
                let mv = ui_state.object_moves.entry(drag.object_name.clone()).or_default();
                mv.translation = (drag.start_translation + (p - drag.start_pos))
                    .clamp(Vec3::splat(-50.0), Vec3::splat(50.0))
                    .to_array();
            }
        }
        TransformTool::Scale => {
            if let Some(delta) = axis_drag_delta(ray, drag) {
                let mv = ui_state.object_moves.entry(drag.object_name.clone()).or_default();
                mv.scale = scale_from_drag(drag.start_size, delta);
            }
        }
        _ => {}
    }
}

fn apply_drag_light(ui_state: &mut UiState, drag: &GizmoDrag, li: usize, ray: Ray3d) {
    let Some(light) = ui_state.added_lights.get_mut(li) else {
        return;
    };
    let o = ray.origin;
    let d = ray.direction.as_vec3();
    match drag.tool {
        TransformTool::Move => {
            let new_pos = if drag.handle == GizmoHandle::Center {
                ray_plane_hit(o, d, drag.start_pos, drag.plane_normal)
                    .map(|t| drag.start_pos + (o + d * t - drag.grab_hit))
            } else {
                axis_drag_delta(ray, drag)
                    .map(|delta| drag.start_pos + drag.axis * delta)
            };
            if let Some(p) = new_pos {
                light.state.position = p
                    .clamp(Vec3::splat(-5000.0), Vec3::splat(5000.0))
                    .to_array();
            }
        }
        TransformTool::Rotate => {
            // Direction arrow: aim the light at the mouse point on the
            // camera view plane. Rings (RotX/RotY/RotZ) do NOT go
            // through here — they are handled by `apply_ring_drag` (screen angle),
            // because ray–ring-plane hits stall/jump when the ring
            // is seen from the side (edge-on).
            if let Some(t) = ray_plane_hit(o, d, drag.start_pos, drag.plane_normal) {
                let v = o + d * t - drag.start_pos;
                if v.length() > 0.02 {
                    light.state.direction = v.normalize().to_array();
                    light.state.right_axis = None;
                }
            }
        }
        TransformTool::Scale => {
            if let Some(delta) = axis_drag_delta(ray, drag) {
                light.state.size = scale_from_drag(drag.start_size, delta);
            }
        }
        _ => {}
    }
}

/// Bevy arrow-head tip points (`gizmos.arrow`, update 31):
/// 4 lines from the arrow tip to `tip + rot * v * tip_length`,
/// tip_length = len/10, v = (-1,±1,0)/(-1,0,±1) — the head juts
/// sideways and back past the tip, so a click on the head tip can be
/// far from the shaft segment. Projected onto the screen; None when any point
/// fails to project (behind the camera).
fn arrow_head_tips_screen(
    camera: &Camera,
    cam_t: &GlobalTransform,
    pos: Vec3,
    axis: Vec3,
    len: f32,
) -> Option<[Vec2; 4]> {
    let tip = pos + axis * len;
    let rot = Quat::from_rotation_arc(Vec3::X, axis);
    let tip_length = len / 10.0;
    let mut out = [Vec2::ZERO; 4];
    for (i, v) in [
        Vec3::new(-1.0, 1.0, 0.0),
        Vec3::new(-1.0, 0.0, 1.0),
        Vec3::new(-1.0, -1.0, 0.0),
        Vec3::new(-1.0, 0.0, -1.0),
    ]
    .into_iter()
    .enumerate()
    {
        let p = tip + rot * (v.normalize() * tip_length);
        out[i] = camera.world_to_viewport(cam_t, p).ok()?;
    }
    Some(out)
}

/// Cursor distance (px) to one gizmo arrow: shaft (center -> tip)
/// PLUS 4 arrow-head lines — so a click on a visible arrow head
/// always counts as an arrow click (update 31).
fn arrow_screen_distance(cursor: Vec2, start: Vec2, tip: Vec2, head: &[Vec2; 4]) -> f32 {
    let mut best = screen_segment_distance(cursor, start, tip);
    for ht in head {
        best = best.min(screen_segment_distance(cursor, tip, *ht));
    }
    best
}

/// Cursor distance (px) to the nearest gizmo part — center, axis arrow
/// (shaft + head), direction arrow, or ring — with no threshold. Used
/// for the "click near the gizmo" decision (update 31): a click near the gizmo
/// is not a selection click, even when it misses the handle-pick threshold.
fn nearest_handle_distance(
    camera: &Camera,
    cam_t: &GlobalTransform,
    cursor: Vec2,
    tool: TransformTool,
    pos: Vec3,
    dir: Vec3,
    len: f32,
    has_direction: bool,
    axes: [Vec3; 3],
) -> f32 {
    let Some(screen_pos) = camera.world_to_viewport(cam_t, pos).ok() else {
        return f32::MAX;
    };
    match tool {
        TransformTool::Rotate => {
            let radius = len * 0.7;
            let mut best = f32::MAX;
            for i in 0..3 {
                let (u, v) = (axes[(i + 1) % 3], axes[(i + 2) % 3]);
                best = best.min(ring_screen_distance(camera, cam_t, cursor, pos, u, v, radius));
            }
            if has_direction {
                if let Ok(tip) = camera.world_to_viewport(cam_t, pos + dir * len) {
                    let mut d = screen_segment_distance(cursor, screen_pos, tip);
                    if let Some(head) = arrow_head_tips_screen(camera, cam_t, pos, dir, len) {
                        d = d.min(arrow_screen_distance(cursor, screen_pos, tip, &head));
                    }
                    best = best.min(d);
                }
            }
            best
        }
        _ => {
            let mut best = cursor.distance(screen_pos);
            for axis in axes {
                let Some(tip) = camera.world_to_viewport(cam_t, pos + axis * len).ok() else {
                    continue;
                };
                let mut d = screen_segment_distance(cursor, screen_pos, tip);
                if let Some(head) = arrow_head_tips_screen(camera, cam_t, pos, axis, len) {
                    d = d.min(arrow_screen_distance(cursor, screen_pos, tip, &head));
                }
                best = best.min(d);
            }
            best
        }
    }
}

fn pick_handle(
    camera: &Camera,
    cam_t: &GlobalTransform,
    cursor: Vec2,
    tool: TransformTool,
    pos: Vec3,
    dir: Vec3,
    len: f32,
    // Direction arrow present (lights) or not (objects — rings only).
    has_direction: bool,
    // Gizmo axes in world coordinates [X, Y, Z] — already
    // accounts for the coordinate system (World/Local).
    axes: [Vec3; 3],
) -> Option<GizmoHandle> {
    let screen_pos = camera.world_to_viewport(cam_t, pos).ok()?;
    match tool {
        TransformTool::Rotate => {
            // Axis rings FIRST, then the direction arrow: the arrow pierces
            // the ring circle (its tip at `len`, the ring at 0.7·len),
            // so a grab near an arrow–ring crossing used to always
            // get the arrow — the light aimed at the mouse instead of
            // rotating about the axis ("rotate light bugged"). The arrow
            // tip outside the ring stays reachable.
            // Axis rings: sample 48 points, cursor distance to the
            // nearest screen polyline. The RING_HOVER_PX threshold (20 px)
            // is looser than for arrows — a ring is a thin line.
            // Each ring plane is spanned by the other two axes.
            let radius = len * 0.7;
            let mut best: Option<(GizmoHandle, f32)> = None;
            for (i, handle) in [
                GizmoHandle::RotX,
                GizmoHandle::RotY,
                GizmoHandle::RotZ,
            ]
            .into_iter()
            .enumerate()
            {
                let (u, v) = (axes[(i + 1) % 3], axes[(i + 2) % 3]);
                let d = ring_screen_distance(camera, cam_t, cursor, pos, u, v, radius);
                if d < RING_HOVER_PX && best.map_or(true, |(_, bd)| d < bd) {
                    best = Some((handle, d));
                }
            }
            if let Some((h, _)) = best {
                return Some(h);
            }
            if has_direction {
                let tip = camera.world_to_viewport(cam_t, pos + dir * len).ok()?;
                let mut d = screen_segment_distance(cursor, screen_pos, tip);
                if let Some(head) = arrow_head_tips_screen(camera, cam_t, pos, dir, len) {
                    d = d.min(arrow_screen_distance(cursor, screen_pos, tip, &head));
                }
                if d < HOVER_PX {
                    return Some(GizmoHandle::Direction);
                }
            }
            None
        }
        _ => {
            // Center sphere first (all axes meet there).
            if cursor.distance(screen_pos) < HOVER_PX + 2.0 {
                return Some(GizmoHandle::Center);
            }
            let mut best: Option<(GizmoHandle, f32)> = None;
            for (handle, axis) in [
                (GizmoHandle::AxisX, axes[0]),
                (GizmoHandle::AxisY, axes[1]),
                (GizmoHandle::AxisZ, axes[2]),
            ] {
                let Some(tip) = camera.world_to_viewport(cam_t, pos + axis * len).ok() else {
                    continue;
                };
                let mut d = screen_segment_distance(cursor, screen_pos, tip);
                if let Some(head) = arrow_head_tips_screen(camera, cam_t, pos, axis, len) {
                    d = d.min(arrow_screen_distance(cursor, screen_pos, tip, &head));
                }
                if d < HOVER_PX && best.map_or(true, |(_, bd)| d < bd) {
                    best = Some((handle, d));
                }
            }
            best.map(|(h, _)| h)
        }
    }
}

/// Click in the viewport with no handle: pick the nearest light (fixture,
/// 14 px), nearest group (group root position, 24 px), or nearest mesh object
/// (projected centroid, 24 px) — whichever is closest to the
/// cursor wins. Locked / hidden objects cannot be picked
/// from the viewport. An empty click clears the selection only
/// in Select mode (in Move/Rotate/Scale mode, an empty click does not
/// change the selection, so the gizmo does not vanish on a miss).
fn select_target_at_cursor(
    ui_state: &mut UiState,
    info: &ModelInfo,
    camera: &Camera,
    cam_t: &GlobalTransform,
    cursor: Vec2,
    ctrl_held: bool,
) {
    let mut best_light: Option<(usize, f32)> = None;
    if ui_state.show_all_sources && ui_state.show_light_source {
        for (i, l) in ui_state.added_lights.iter().enumerate() {
            let Some(sp) = camera
                .world_to_viewport(cam_t, Vec3::from(l.state.position))
                .ok()
            else {
                continue;
            };
            let d = cursor.distance(sp);
            if d < SELECT_PX && best_light.map_or(true, |(_, bd)| d < bd) {
                best_light = Some((i, d));
            }
        }
    }
    let mut best_group: Option<(usize, f32)> = None;
    for (gi, g) in ui_state.groups.iter().enumerate() {
        let pos = Vec3::from(g.transform.translation);
        let Some(sp) = camera.world_to_viewport(cam_t, pos).ok() else {
            continue;
        };
        let d = cursor.distance(sp);
        if d < OBJECT_SELECT_PX && best_group.map_or(true, |(_, bd)| d < bd) {
            best_group = Some((gi, d));
        }
    }
    let mut best_object: Option<(usize, f32)> = None;
    for node in 0..info.nodes.len() {
        let Some((name, _, _)) = info.nodes.get(node) else {
            continue;
        };
        if ui_state.locked_objects.contains(name) || ui_state.hidden_objects.contains(name) {
            continue;
        }
        let Some(pos) = object_gizmo_pos(info, ui_state, node) else {
            continue;
        };
        let Some(sp) = camera.world_to_viewport(cam_t, pos).ok() else {
            continue;
        };
        let d = cursor.distance(sp);
        if d < OBJECT_SELECT_PX && best_object.map_or(true, |(_, bd)| d < bd) {
            best_object = Some((node, d));
        }
    }
    // Lights use a tight icon radius; otherwise whichever target (group / object centroid)
    // is closest to the cursor wins.
    let best_non_light_dist = [best_group.map(|(_, d)| d), best_object.map(|(_, d)| d)]
        .into_iter()
        .flatten()
        .reduce(f32::min);
    let pick_light = match (best_light, best_non_light_dist) {
        (Some((_, dl)), Some(do_)) => dl <= do_ || dl < SELECT_PX,
        (Some(_), None) => true,
        _ => false,
    };
    let pick_group = !pick_light
        && match (best_group, best_object) {
            (Some((_, dg)), Some((_, dob))) => dg <= dob,
            (Some(_), None) => true,
            _ => false,
        };
    if pick_light {
        let (i, _) = best_light.expect("lampu terpilih");
        if ctrl_held {
            ui_state.toggle_light_selection(i);
        } else {
            ui_state.select_single_light(i);
        }
        ui_state.selected_object = None;
        ui_state.selected_group = None;
        ui_state.selected = None;
        ui_state.tab = crate::arunika_ui::RightTab::Inspector;
        ui_state.right_visible = true;
    } else if pick_group {
        let (gi, _) = best_group.expect("grup terpilih");
        let g = ui_state.groups[gi].clone();
        ui_state.selected_group = Some(g.name.clone());
        ui_state.selected_object = None;
        ui_state.selected_objects = g
            .members
            .iter()
            .filter_map(|m| info.nodes.iter().position(|(n, _, _)| n == m))
            .collect();
        ui_state.clear_light_selection();
        ui_state.selected = None;
        notify(ui_state, format!("Group selected: {} ({} objects)", g.name, g.members.len()));
    } else if let Some((node, _)) = best_object {
        ui_state.selected_object = Some(node);
        ui_state.selected_group = None;
        ui_state.clear_light_selection();
        ui_state.selected = None;
        if let Some((name, _, tris)) = info.nodes.get(node) {
            notify(ui_state, format!("{name} — {tris} triangles"));
        }
    } else if ui_state.transform_tool == TransformTool::Select {
        ui_state.clear_light_selection();
        ui_state.selected_object = None;
        ui_state.selected_group = None;
    }
}

fn studio_light_color(rgb: [f32; 3], on: bool, primary_sel: bool, multi_sel: bool) -> Color {
    if primary_sel {
        Color::srgba(1.0, 0.80, 0.28, 0.96)
    } else if multi_sel {
        Color::srgba(0.98, 0.72, 0.32, 0.88)
    } else if on {
        let r = (rgb[0] * 0.78 + 0.22).clamp(0.0, 1.0);
        let g = (rgb[1] * 0.78 + 0.22).clamp(0.0, 1.0);
        let b = (rgb[2] * 0.78 + 0.22).clamp(0.0, 1.0);
        Color::srgba(r, g, b, 0.80)
    } else {
        Color::srgba(0.50, 0.54, 0.60, 0.42)
    }
}

fn with_alpha(col: Color, alpha: f32) -> Color {
    let s = col.to_srgba();
    Color::srgba(s.red, s.green, s.blue, alpha.clamp(0.0, 1.0))
}

fn draw_studio_aim_ray<T: GizmoConfigGroup>(
    gizmos: &mut Gizmos<T>,
    origin: Vec3,
    fwd: Vec3,
    right: Vec3,
    up: Vec3,
    len: f32,
    col: Color,
) {
    let head_col = with_alpha(col, (col.alpha() * 0.92).min(1.0));
    let tail_col = with_alpha(col, (col.alpha() * 0.28).max(0.10));
    let tip = origin + fwd * len;
    gizmos.line_gradient(origin, tip, head_col, tail_col);
    let barb_back = (len * 0.18).clamp(0.025, 0.085);
    let barb_w = barb_back * 0.62;
    let base = tip - fwd * barb_back;
    gizmos.line(tip, base + right * barb_w, head_col);
    gizmos.line(tip, base - right * barb_w, head_col);
    gizmos.line(tip, base + up * barb_w, with_alpha(col, col.alpha() * 0.55));
    gizmos.line(tip, base - up * barb_w, with_alpha(col, col.alpha() * 0.55));
}

fn draw_rect_loop<T: GizmoConfigGroup>(
    gizmos: &mut Gizmos<T>,
    center: Vec3,
    right: Vec3,
    up: Vec3,
    hx: f32,
    hy: f32,
    col: Color,
) {
    let c0 = center - right * hx - up * hy;
    let c1 = center + right * hx - up * hy;
    let c2 = center + right * hx + up * hy;
    let c3 = center - right * hx + up * hy;
    gizmos.line(c0, c1, col);
    gizmos.line(c1, c2, col);
    gizmos.line(c2, c3, col);
    gizmos.line(c3, c0, col);
}

#[allow(clippy::too_many_arguments)]
fn draw_light_silhouette<T: GizmoConfigGroup>(
    gizmos: &mut Gizmos<T>,
    kind: crate::lights::LightKind,
    pos: Vec3,
    rot: Quat,
    cam_pos: Vec3,
    size: f32,
    range: f32,
    inner_deg: f32,
    outer_deg: f32,
    col: Color,
    selected: bool,
) {
    let right = rot * Vec3::X;
    let up = rot * Vec3::Y;
    let fwd = (rot * Vec3::NEG_Z).normalize_or_zero();
    let dist = cam_pos.distance(pos);
    let icon_r = (dist * 0.022).clamp(0.055, 0.20);
    let aim_len = (dist * 0.075).clamp(0.24, 0.78);
    let base_a = col.alpha();
    let secondary_col = with_alpha(col, base_a * 0.45);
    let soft_col = with_alpha(col, base_a * 0.24);
    let zero_col = with_alpha(col, 0.0);

    match kind {
        crate::lights::LightKind::Point => {
            let to_cam = (cam_pos - pos).normalize_or_zero();
            let billboard_rot = if to_cam.length_squared() > 0.25 {
                Quat::from_rotation_arc(Vec3::Z, to_cam)
            } else {
                Quat::IDENTITY
            };
            gizmos.circle(Isometry3d::new(pos, billboard_rot), icon_r * 0.62, col);
            gizmos.circle(Isometry3d::new(pos, billboard_rot), icon_r * 1.15, secondary_col);
            let tick_in = icon_r * 1.30;
            let tick_out = icon_r * if selected { 2.05 } else { 1.75 };
            for i in 0..6 {
                let a = (i as f32) * std::f32::consts::TAU / 6.0;
                let ray_dir = billboard_rot * Vec3::new(a.cos(), a.sin(), 0.0);
                gizmos.line_gradient(
                    pos + ray_dir * tick_in,
                    pos + ray_dir * tick_out,
                    secondary_col,
                    zero_col,
                );
            }
        }
        crate::lights::LightKind::Spot => {
            let ring_rot = Quat::from_rotation_arc(Vec3::Z, fwd);
            let can_r = (size * 0.5).max(icon_r * 0.62);
            let top_pos = pos - fwd * (can_r * 0.85);
            let top_r = can_r * 0.72;
            gizmos.circle(Isometry3d::new(top_pos, ring_rot), top_r, secondary_col);
            gizmos.circle(Isometry3d::new(pos, ring_rot), can_r, col);
            for v in [right, -right, up, -up] {
                gizmos.line(top_pos + v * top_r, pos + v * can_r, secondary_col);
            }
            let cone_len = if selected {
                (range * 0.14).clamp(0.55, 1.8)
            } else {
                (range * 0.08).clamp(0.32, 0.95)
            };
            let (in_d, out_d) = crate::lights::normalize_spot_angles(inner_deg, outer_deg);
            let end_r = (cone_len * out_d.to_radians().tan()).clamp(can_r * 1.15, cone_len * 1.45);
            let end_pos = pos + fwd * cone_len;
            gizmos.circle(Isometry3d::new(end_pos, ring_rot), end_r, secondary_col);
            if selected && in_d > 1.0 {
                let inner_r =
                    (cone_len * in_d.to_radians().tan()).clamp(can_r * 0.5, end_r * 0.95);
                gizmos.circle(Isometry3d::new(end_pos, ring_rot), inner_r, soft_col);
            }
            for v in [right, -right, up, -up] {
                gizmos.line_gradient(
                    pos + v * can_r,
                    end_pos + v * end_r,
                    secondary_col,
                    soft_col,
                );
            }
            if selected {
                draw_studio_aim_ray(gizmos, pos, fwd, right, up, cone_len * 0.62, col);
            }
        }
        crate::lights::LightKind::Rect => {
            let hx = (size * 0.5).max(icon_r);
            let hy = (size * 0.33).max(icon_r * 0.66);
            draw_rect_loop(gizmos, pos, right, up, hx, hy, col);
            draw_rect_loop(gizmos, pos, right, up, hx * 0.84, hy * 0.84, secondary_col);
            draw_studio_aim_ray(gizmos, pos, fwd, right, up, aim_len, col);
            if selected {
                let tick = aim_len * 0.32;
                for (sx, sy) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                    let corner = pos + right * (hx * 0.84 * sx) + up * (hy * 0.84 * sy);
                    gizmos.line_gradient(corner, corner + fwd * tick, secondary_col, zero_col);
                }
            }
        }
        crate::lights::LightKind::Strip => {
            let hx = (size * 0.5).max(icon_r * 1.4);
            let hy = 0.045_f32.max(icon_r * 0.20);
            draw_rect_loop(gizmos, pos, right, up, hx, hy, col);
            gizmos.line(
                pos - right * (hx * 0.90),
                pos + right * (hx * 0.90),
                secondary_col,
            );
            draw_studio_aim_ray(gizmos, pos, fwd, right, up, aim_len * 0.78, col);
            if selected {
                for frac in [-0.38_f32, 0.38] {
                    let p = pos + right * (hx * frac * 2.0);
                    gizmos.line_gradient(
                        p,
                        p + fwd * (aim_len * 0.45),
                        secondary_col,
                        zero_col,
                    );
                }
            }
        }
        crate::lights::LightKind::Disc => {
            let r = (size * 0.5).max(icon_r);
            let disc_rot = Quat::from_rotation_arc(Vec3::Z, fwd);
            gizmos.circle(Isometry3d::new(pos, disc_rot), r, col);
            gizmos.circle(Isometry3d::new(pos, disc_rot), r * 0.78, secondary_col);
            draw_studio_aim_ray(gizmos, pos, fwd, right, up, aim_len * 0.82, col);
            if selected {
                let spread_len = aim_len * 0.72;
                let spread_r = (spread_len * (outer_deg.clamp(15.0, 75.0)).to_radians().tan())
                    .clamp(r * 1.15, spread_len * 1.4);
                gizmos.circle(
                    Isometry3d::new(pos + fwd * spread_len, disc_rot),
                    spread_r,
                    soft_col,
                );
            }
        }
    }
}

/// Studio placement ghost preview while `ui_state.placing_light` is armed.
pub fn draw_light_placement_preview(
    sel_gizmos: &mut Gizmos<SelectedLightGizmoGroup>,
    kind: crate::lights::LightKind,
    point: Vec3,
    normal: Vec3,
    cam_pos: Vec3,
) {
    let pos = point + normal * 0.05;
    let dir = if kind.has_direction() {
        normal.normalize_or_zero()
    } else {
        Vec3::NEG_Y
    };
    let rot = crate::lights::rotation_for_light(dir, None);
    let def = crate::lights::default_state(kind, pos);
    let col = Color::srgba(0.67, 0.85, 0.41, 0.90);
    draw_light_silhouette(
        sel_gizmos,
        kind,
        pos,
        rot,
        cam_pos,
        def.size,
        def.range,
        def.inner_angle_deg,
        def.outer_angle_deg,
        col,
        true,
    );
}

fn draw_light_indicators(
    light_gizmos: &mut Gizmos<LightGizmoGroup>,
    sel_gizmos: &mut Gizmos<SelectedLightGizmoGroup>,
    ui_state: &UiState,
    cam_t: &GlobalTransform,
) {
    if !(ui_state.show_all_sources && ui_state.show_light_source) {
        return;
    }
    let (_, _, cam_pos) = cam_t.to_scale_rotation_translation();
    for (idx, light) in ui_state.added_lights.iter().enumerate() {
        let s = &light.state;
        let pos = Vec3::from_array(s.position);
        let dir = Vec3::from_array(s.direction).normalize_or_zero();
        let dir = if dir.length_squared() < 0.25 {
            Vec3::NEG_Y
        } else {
            dir
        };
        let primary_sel = ui_state.selected_light == Some(idx);
        let multi_sel = !primary_sel && ui_state.selected_lights.contains(&idx);
        let selected = primary_sel || multi_sel;
        let col = studio_light_color(s.color, s.on, primary_sel, multi_sel);
        let rot = crate::lights::rotation_for_light(dir, s.right_axis.map(Vec3::from));
        let (inner_deg, outer_deg) =
            if let Some(prof) = s.ies_profile.as_deref().and_then(crate::ies::resolve_ies_profile) {
                (prof.suggested_inner_deg, prof.suggested_outer_deg)
            } else {
                (s.inner_angle_deg, s.outer_angle_deg)
            };

        if selected {
            draw_light_silhouette(
                sel_gizmos,
                s.kind,
                pos,
                rot,
                cam_pos,
                s.size,
                s.range,
                inner_deg,
                outer_deg,
                col,
                true,
            );
        } else {
            draw_light_silhouette(
                light_gizmos,
                s.kind,
                pos,
                rot,
                cam_pos,
                s.size,
                s.range,
                inner_deg,
                outer_deg,
                col,
                false,
            );
        }
    }
}

fn wire_cube(gizmos: &mut Gizmos, center: Vec3, half: f32, color: Color) {
    let c = [
        Vec3::new(-half, -half, -half),
        Vec3::new(half, -half, -half),
        Vec3::new(half, half, -half),
        Vec3::new(-half, half, -half),
        Vec3::new(-half, -half, half),
        Vec3::new(half, -half, half),
        Vec3::new(half, half, half),
        Vec3::new(-half, half, half),
    ];
    for (a, b) in [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ] {
        gizmos.line(center + c[a], center + c[b], color);
    }
}

fn draw_gizmo(
    gizmos: &mut Gizmos,
    ui_state: &UiState,
    info: &ModelInfo,
    state: &GizmoState,
    cam_t: &GlobalTransform,
) {
    let tool = ui_state.transform_tool;
    if !matches!(tool, TransformTool::Move | TransformTool::Rotate | TransformTool::Scale) {
        return;
    }
    // Target: the selected group takes priority, then the selected object
    // (clicking an object in the tree clears selected_light; vice versa
    // too). Groups/objects have Rotate rings (no direction arrow —
    // neither has a direction).
    let is_object = ui_state.selected_object.is_some()
        || ui_state.selected_group.is_some();
    let (pos, dir, size) = if let Some(name) = &ui_state.selected_group {
        let Some(g) = ui_state.groups.iter().find(|g| &g.name == name) else {
            return;
        };
        let (p, _, s) = g.transform.apply_to([0.0; 3]);
        (p, Vec3::NEG_Y, s.x.max(0.1))
    } else if let Some(node) = ui_state.selected_object {
        // Locked / hidden objects get no gizmo drawn —
        // they cannot be moved from the viewport.
        let blocked = info
            .nodes
            .get(node)
            .map(|(name, _, _)| {
                ui_state.locked_objects.contains(name) || ui_state.hidden_objects.contains(name)
            })
            .unwrap_or(false);
        if blocked {
            return;
        }
        let Some(pos) = object_gizmo_pos(info, ui_state, node) else {
            return;
        };
        (pos, Vec3::NEG_Y, object_gizmo_scale(info, ui_state, node))
    } else {
        let light_sel = ui_state.light_selection_indices();
        let Some(&li) = light_sel.first() else {
            return;
        };
        let Some(light) = ui_state.added_lights.get(li) else {
            return;
        };
        if tool == TransformTool::Rotate && !light.state.kind.has_direction() {
            return;
        }
        let mut sum = Vec3::ZERO;
        let mut cnt = 0usize;
        for &idx in &light_sel {
            if let Some(l) = ui_state.added_lights.get(idx) {
                sum += Vec3::from(l.state.position);
                cnt += 1;
            }
        }
        let centroid = if cnt > 0 {
            sum / cnt as f32
        } else {
            Vec3::from(light.state.position)
        };
        (
            centroid,
            Vec3::from(light.state.direction),
            light.state.size,
        )
    };
    let (_, _, cam_pos) = cam_t.to_scale_rotation_translation();
    let len = gizmo_len(cam_pos.distance(pos));
    let active = state.drag.as_ref().map(|d| d.handle).or(state.hover);
    let hl = |h: GizmoHandle| active == Some(h);
    // Axis basis: World = world axes; Local = the target's rotation
    // (object/group) — arrows and rings follow the object's rotation.
    let basis = match ui_state.coord_system {
        crate::arunika_ui::CoordSystem::World => Quat::IDENTITY,
        crate::arunika_ui::CoordSystem::Local => {
            if let Some(name) = &ui_state.selected_group {
                ui_state
                    .groups
                    .iter()
                    .find(|g| &g.name == name)
                    .map(|g| Quat::from_array(g.transform.rotation))
                    .unwrap_or(Quat::IDENTITY)
            } else if let Some(node) = ui_state.selected_object {
                info.nodes
                    .get(node)
                    .and_then(|(n, _, _)| ui_state.object_moves.get(n))
                    .map(|m| Quat::from_array(m.rotation))
                    .unwrap_or(Quat::IDENTITY)
            } else {
                Quat::IDENTITY
            }
        }
    };
    let axes = [basis * Vec3::X, basis * Vec3::Y, basis * Vec3::Z];

    match tool {
        TransformTool::Move => {
            for (axis, color, handle) in [
                (axes[0], AXIS_X, GizmoHandle::AxisX),
                (axes[1], AXIS_Y, GizmoHandle::AxisY),
                (axes[2], AXIS_Z, GizmoHandle::AxisZ),
            ] {
                let c = if hl(handle) { HIGHLIGHT } else { color };
                gizmos.arrow(pos, pos + axis * len, c);
            }
            let c = if hl(GizmoHandle::Center) { HIGHLIGHT } else { CENTER_COLOR };
            gizmos.sphere(Isometry3d::new(pos, Quat::IDENTITY), len * 0.06, c);
        }
        TransformTool::Rotate => {
            // Direction arrow for lights only (objects have no direction).
            if !is_object {
                let c = if hl(GizmoHandle::Direction) { HIGHLIGHT } else { DIRECTION_COLOR };
                gizmos.arrow(pos, pos + dir * len, c);
            }
            // Three axis rings (X red, Y green, Z blue) — each ring
            // is drawn on the plane whose direction is its axis: the circle
            // gizmos live in the isometric XY plane (direction +Z), so
            // rotate +Z onto the axis in question.
            for (axis, color, handle) in [
                (axes[0], AXIS_X, GizmoHandle::RotX),
                (axes[1], AXIS_Y, GizmoHandle::RotY),
                (axes[2], AXIS_Z, GizmoHandle::RotZ),
            ] {
                let rot = Quat::from_rotation_arc(Vec3::Z, axis);
                let c = if hl(handle) { HIGHLIGHT } else { color };
                gizmos.circle(Isometry3d::new(pos, rot), len * 0.7, c);
            }
            gizmos.sphere(Isometry3d::new(pos, Quat::IDENTITY), len * 0.06, CENTER_COLOR);
        }
        TransformTool::Scale => {
            for (axis, color, handle) in [
                (axes[0], AXIS_X, GizmoHandle::AxisX),
                (axes[1], AXIS_Y, GizmoHandle::AxisY),
                (axes[2], AXIS_Z, GizmoHandle::AxisZ),
            ] {
                let c = if hl(handle) { HIGHLIGHT } else { color };
                gizmos.arrow(pos, pos + axis * len, c);
            }
            // Wire cube sized to the target: light = size metres,
            // object = 1 m × scale (a reference cube, not the true size).
            wire_cube(gizmos, pos, size * 0.5, CENTER_COLOR);
        }
        _ => {}
    }
}

/// Hover + drag + draw the light/object gizmo. Runs BEFORE
/// `orbit_camera` (wired explicitly in `main`, update 31): in
/// the same frame a drag starts, orbit already knows a drag is
/// running and does not rotate the camera along.
pub fn gizmo_system(
    mut state: ResMut<GizmoState>,
    mut ui_state: ResMut<UiState>,
    info: Res<ModelInfo>,
    buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    mut contexts: EguiContexts,
    window_q: Query<&Window, With<PrimaryWindow>>,
    camera_q: Query<(&Camera, &GlobalTransform), (With<Camera3d>, With<crate::MainCamera>)>,
    mut gizmos: Gizmos,
    mut light_gizmos: Gizmos<LightGizmoGroup>,
    mut sel_gizmos: Gizmos<SelectedLightGizmoGroup>,
) {
    // Render Mode (update 15): scene editing off — orbit stays
    // live, renders run from the bottom panel.
    // Loading (update 20): all editing also off while a mesh
    // is loading — the loading overlay swallows clicks; this holds back the keyboard
    // + systems that do not go through the pointer.
    // Update 31: hover is cleared here so `orbit_camera`
    // does not wrongly think the cursor is still over a handle (stale hover
    // from before render/loading mode).
    if ui_state.render_mode_active || ui_state.loading || ui_state.render_inflight {
        state.hover = None;
        return;
    }
    let Ok(window) = window_q.single() else {
        return;
    };
    let Ok((camera, cam_t)) = camera_q.single() else {
        return;
    };
    let Some(cursor) = window.cursor_position() else {
        state.hover = None;
        draw_light_indicators(&mut light_gizmos, &mut sel_gizmos, &ui_state, cam_t);
        draw_gizmo(&mut gizmos, &ui_state, &info, &state, cam_t);
        return;
    };
    let ctx = contexts.ctx_mut().expect("egui context");
    let over_egui = ctx.egui_is_using_pointer();
    // Overlays inside the viewport (mesh chip, stats) also
    // block: a gizmo drag on top of them must not run.
    let in_viewport =
        mouse_in_viewport(ctx, Some(cursor), window.scale_factor(), ui_state.viewport_rect);

    // Alt + click = pick a material (picking), not the gizmo — no gizmo drag
    // starts while Alt is held.
    let alt_held = keys.pressed(KeyCode::AltLeft) || keys.pressed(KeyCode::AltRight);

    // Light placement armed (placing_light): viewport clicks belong to
    // the placement system — the gizmo must not start a drag or
    // select from that click (but it is still drawn).
    if ui_state.placing_light.is_some() {
        state.hover = None;
        draw_light_indicators(&mut light_gizmos, &mut sel_gizmos, &ui_state, cam_t);
        draw_gizmo(&mut gizmos, &ui_state, &info, &state, cam_t);
        return;
    }

    // 1. Drag in progress: continue even when the pointer moves
    // over a panel — the drag owns the gesture until the button is released.
    // (Clone first: `state.drag` is written in this branch.)
    if let Some(drag) = state.drag.clone() {
        let target_alive = match drag.target {
            GizmoTarget::Light(li) => ui_state.added_lights.get(li).is_some(),
            GizmoTarget::Object(node) => info.nodes.get(node).is_some(),
            GizmoTarget::Group(gi) => ui_state
                .groups
                .get(gi)
                .map(|g| g.name == drag.object_name)
                .unwrap_or(false),
        };
        if !buttons.pressed(MouseButton::Left) {
            state.drag = None;
            state.light_drag_origins.clear();
        } else if !target_alive {
            // Target vanished mid-drag (e.g. New Project).
            state.drag = None;
            state.light_drag_origins.clear();
        } else if matches!(
            drag.handle,
            GizmoHandle::RotX | GizmoHandle::RotY | GizmoHandle::RotZ
        ) {
            // Rings: the angle is measured on screen — it needs the
            // light's screen position + the camera view direction, not a ray.
            if let Ok(center) = camera.world_to_viewport(cam_t, drag.start_pos) {
                let (_, cam_rot, _) = cam_t.to_scale_rotation_translation();
                let view_dir = cam_rot * Vec3::NEG_Z;
                apply_ring_drag(&mut ui_state, &drag, center, cursor, view_dir);
            }
        } else if let Ok(ray) = camera.viewport_to_world(cam_t, cursor) {
            apply_drag_with_origins(&mut ui_state, &drag, &state.light_drag_origins, ray);
        }
    } else if !over_egui && in_viewport && !alt_held && ui_state.viewport_tool != ViewportTool::Picker {
        // 2. Hover + start a drag / click to select. (Picker mode does not
        // come through here: its click belongs to pick_material_on_click, not
        // the gizmo — otherwise a pick click would start a handle drag instead.)
        let tool = ui_state.transform_tool;
        if matches!(tool, TransformTool::Move | TransformTool::Rotate | TransformTool::Scale) {
            // Gizmo target (group > object > light) + the handle under
            // the cursor — as a closure so it can be recomputed
            // after a click selects a new target (see below).
            let pick_target = |ui_state: &UiState| -> Option<(GizmoTarget, Vec3, Vec3, f32, String)> {
                if let Some(name) = &ui_state.selected_group {
                    ui_state
                        .groups
                        .iter()
                        .position(|g| &g.name == name)
                        .map(|gi| {
                            let g = &ui_state.groups[gi];
                            let (p, _, s) = g.transform.apply_to([0.0; 3]);
                            (
                                GizmoTarget::Group(gi),
                                p,
                                Vec3::NEG_Y,
                                s.x.max(0.1),
                                g.name.clone(),
                            )
                        })
                } else if let Some(node) = ui_state.selected_object {
                    let blocked = info
                        .nodes
                        .get(node)
                        .map(|(name, _, _)| {
                            ui_state.locked_objects.contains(name)
                                || ui_state.hidden_objects.contains(name)
                        })
                        .unwrap_or(false);
                    if blocked {
                        None
                    } else {
                        object_gizmo_pos(&info, ui_state, node).map(|pos| {
                            (
                                GizmoTarget::Object(node),
                                pos,
                                Vec3::NEG_Y,
                                object_gizmo_scale(&info, ui_state, node),
                                info.nodes[node].0.clone(),
                            )
                        })
                    }
                } else {
                    let light_sel = ui_state.light_selection_indices();
                    light_sel.first().and_then(|&li| {
                        ui_state.added_lights.get(li).map(|l| {
                            let mut sum = Vec3::ZERO;
                            let mut cnt = 0usize;
                            for &idx in &light_sel {
                                if let Some(item) = ui_state.added_lights.get(idx) {
                                    sum += Vec3::from(item.state.position);
                                    cnt += 1;
                                }
                            }
                            let centroid = if cnt > 0 {
                                sum / cnt as f32
                            } else {
                                Vec3::from(l.state.position)
                            };
                            (
                                GizmoTarget::Light(li),
                                centroid,
                                Vec3::from(l.state.direction),
                                l.state.size,
                                String::new(),
                            )
                        })
                    })
                }
            };
            let pick_hover = |ui_state: &UiState| -> Option<(
                GizmoTarget,
                Vec3,
                Vec3,
                f32,
                String,
                Option<GizmoHandle>,
                // Cursor distance to the nearest gizmo part (px) — for
                // the "click near the gizmo" decision (update 31).
                f32,
            )> {
                let (tgt, pos, dir, size, name) = pick_target(ui_state)?;
                let cam_pos = cam_t.translation();
                let len = gizmo_len(cam_pos.distance(pos));
                let has_direction = matches!(tgt, GizmoTarget::Light(_));
                // Gizmo axes follow the coordinate system (World/Local).
                let basis = gizmo_basis(ui_state, &info, tgt);
                let axes = [basis * Vec3::X, basis * Vec3::Y, basis * Vec3::Z];
                let hover = pick_handle(
                    camera, cam_t, cursor, tool, pos, dir, len, has_direction, axes,
                );
                let near = nearest_handle_distance(
                    camera, cam_t, cursor, tool, pos, dir, len, has_direction, axes,
                );
                Some((tgt, pos, dir, size, name, hover, near))
            };
            let mut picked = pick_hover(&ui_state);
            // Click outside a handle: first select the target under the cursor,
            // then recompute its handle — so a click-drag on a
            // light fixture moves that light right away.
            // Previously `just_pressed` only lasted one frame and
            // was spent on selecting, so a new drag could only start on the
            // NEXT click ("light tidak bisa di-move").
            // Update 31: do NOT reselect when a click lands
            // near the gizmo of the currently selected target (within
            // GIZMO_NEAR_PX of its handle) — that click belongs to the gizmo,
            // not to selection. `select_target_at_cursor` measures
            // from the target CENTER (14/24 px), so a click on an arrow tip
            // far from the center could select another object that
            // happens to be near the cursor: the light selection is lost, the drag
            // never starts, and orbit takes over that click
            // ("kamera loncat" on the first click). When no
            // target is selected, reselection still runs.
            let ctrl_held =
                keys.pressed(KeyCode::ControlLeft) || keys.pressed(KeyCode::ControlRight);
            let reselect = buttons.just_pressed(MouseButton::Left)
                && picked
                    .as_ref()
                    .map_or(true, |p| p.5.is_none() && p.6 > GIZMO_NEAR_PX);
            if reselect {
                select_target_at_cursor(
                    &mut ui_state,
                    &info,
                    camera,
                    cam_t,
                    cursor,
                    ctrl_held,
                );
                picked = pick_hover(&ui_state);
            }
            state.hover = picked.as_ref().and_then(|p| p.5);
            if buttons.just_pressed(MouseButton::Left) {
                if let Some((tgt, pos, dir, size, name, Some(handle), _)) = picked {
                    if let Ok(ray) = camera.viewport_to_world(cam_t, cursor) {
                        let basis = gizmo_basis(&ui_state, &info, tgt);
                        // Initial rotation for a ring drag: the object/
                        // group's current rotation (lights have no rotation).
                        let start_rotation = match tgt {
                            GizmoTarget::Object(node) => info
                                .nodes
                                .get(node)
                                .and_then(|(n, _, _)| ui_state.object_moves.get(n))
                                .map(|m| Quat::from_array(m.rotation))
                                .unwrap_or(Quat::IDENTITY),
                            GizmoTarget::Group(gi) => ui_state
                                .groups
                                .get(gi)
                                .map(|g| Quat::from_array(g.transform.rotation))
                                .unwrap_or(Quat::IDENTITY),
                            GizmoTarget::Light(_) => Quat::IDENTITY,
                        };
                        let start_translation = match tgt {
                            GizmoTarget::Object(_) => ui_state
                                .object_moves
                                .get(&name)
                                .map(|m| Vec3::from_array(m.translation))
                                .unwrap_or(Vec3::ZERO),
                            GizmoTarget::Group(gi) => ui_state
                                .groups
                                .get(gi)
                                .map(|g| Vec3::from_array(g.transform.translation))
                                .unwrap_or(Vec3::ZERO),
                            GizmoTarget::Light(_) => Vec3::ZERO,
                        };
                        if matches!(tgt, GizmoTarget::Light(_)) {
                            state.light_drag_origins = ui_state
                                .light_selection_indices()
                                .into_iter()
                                .filter_map(|idx| {
                                    ui_state
                                        .added_lights
                                        .get(idx)
                                        .map(|l| (idx, Vec3::from(l.state.position)))
                                })
                                .collect();
                        } else {
                            state.light_drag_origins.clear();
                        }
                        // Update 29 item 8: ONCE at drag start —
                        // a snapshot before the move/rotate/scale (object,
                        // group, or light) so Ctrl+Z
                        // restores the pre-drag position.
                        push_undo(&mut ui_state, None);
                        // (update 34, item 5) An edit starting = back
                        // to the live view: the render-result preview is closed.
                        crate::close_render_preview(&mut ui_state);
                        state.drag = Some(start_drag(
                            tgt,
                            name,
                            tool,
                            handle,
                            basis * handle.axis().unwrap_or(Vec3::X),
                            pos,
                            start_translation,
                            dir,
                            start_rotation,
                            size,
                            ray,
                            cam_t,
                            cursor,
                        ));
                    }
                }
            }
        } else {
            // Select tool (or any other): no handle — hover
            // must be cleared so `orbit_camera` does not wrongly
            // think the cursor is over a handle (update 31).
            state.hover = None;
            if tool == TransformTool::Select && buttons.just_pressed(MouseButton::Left) {
                let ctrl_held =
                    keys.pressed(KeyCode::ControlLeft) || keys.pressed(KeyCode::ControlRight);
                select_target_at_cursor(
                    &mut ui_state,
                    &info,
                    camera,
                    cam_t,
                    cursor,
                    ctrl_held,
                );
            }
        }
    } else {
        state.hover = None;
    }

    // 3. Draw studio-grade 3D light indicators (controlled by Display > Show All Sources / Show Light Source)
    // and the active selection transform gizmo + selected asset highlight.
    draw_light_indicators(&mut light_gizmos, &mut sel_gizmos, &ui_state, cam_t);
    draw_gizmo(&mut gizmos, &ui_state, &info, &state, cam_t);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lights::{AddedLight, LightState};

    fn added_light_at(pos: Vec3) -> AddedLight {
        AddedLight {
            state: LightState {
                position: pos.to_array(),
                ..LightState::default()
            },
            entity: Entity::PLACEHOLDER,
            fixture: Entity::PLACEHOLDER,
            fixture_mat: Handle::default(),
        }
    }

    fn drag_for(tool: TransformTool, handle: GizmoHandle) -> GizmoDrag {
        GizmoDrag {
            target: GizmoTarget::Light(0),
            object_name: String::new(),
            tool,
            handle,
            start_pos: Vec3::ZERO,
            start_translation: Vec3::ZERO,
            axis: Vec3::X,
            start_dir: Vec3::NEG_Y,
            start_rotation: Quat::IDENTITY,
            plane_normal: Vec3::NEG_Z,
            grab_hit: Vec3::ZERO,
            grab_cursor: Vec2::new(0.0, -100.0),
            start_size: 0.16,
        }
    }

    fn drag_for_object(tool: TransformTool, handle: GizmoHandle, name: &str) -> GizmoDrag {
        GizmoDrag {
            target: GizmoTarget::Object(0),
            object_name: name.to_string(),
            tool,
            handle,
            start_pos: Vec3::ZERO,
            start_translation: Vec3::ZERO,
            axis: Vec3::X,
            start_dir: Vec3::NEG_Y,
            start_rotation: Quat::IDENTITY,
            plane_normal: Vec3::NEG_Z,
            grab_hit: Vec3::ZERO,
            grab_cursor: Vec2::new(0.0, -100.0),
            start_size: 1.0,
        }
    }

    #[test]
    fn ray_plane_hit_cases() {
        // Ray -Z from z=5 to the z=0 plane: t=5.
        assert_eq!(
            ray_plane_hit(Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z, Vec3::ZERO, Vec3::Z),
            Some(5.0)
        );
        // Ray parallel to the plane: None.
        assert!(ray_plane_hit(Vec3::ZERO, Vec3::X, Vec3::ZERO, Vec3::Z).is_none());
        // Plane behind the camera: None.
        assert!(
            ray_plane_hit(Vec3::ZERO, Vec3::Z, Vec3::new(0.0, 0.0, -1.0), Vec3::Z).is_none()
        );
    }

    #[test]
    fn screen_segment_distance_cases() {
        // Exactly above the segment midpoint.
        assert!(
            (screen_segment_distance(
                Vec2::new(5.0, 3.0),
                Vec2::new(0.0, 0.0),
                Vec2::new(10.0, 0.0)
            ) - 3.0)
                .abs()
                < 1e-6
        );
        // Past a segment end: distance to the nearest end (10,0).
        let d = screen_segment_distance(
            Vec2::new(12.0, 3.0),
            Vec2::new(0.0, 0.0),
            Vec2::new(10.0, 0.0),
        );
        assert!((d - 13.0f32.sqrt()).abs() < 1e-6, "d={d}");
        // Point segment: distance to that point.
        assert!(
            (screen_segment_distance(Vec2::new(3.0, 4.0), Vec2::new(0.0, 0.0), Vec2::new(0.0, 0.0))
                - 5.0)
                .abs()
                < 1e-6
        );
    }

    #[test]
    fn gizmo_len_and_scale() {
        assert!((gizmo_len(10.0) - 1.8).abs() < 1e-6);
        assert!((gizmo_len(0.5) - 0.25).abs() < 1e-6, "lower clamp");
        assert!((gizmo_len(100.0) - 5.0).abs() < 1e-6, "upper clamp");
        assert!((scale_from_drag(0.6, 1.0) - 1.1).abs() < 1e-6);
        assert!((scale_from_drag(0.6, -2.0) - 0.1).abs() < 1e-6, "lower clamp");
        assert!((scale_from_drag(2.5, 2.0) - 3.0).abs() < 1e-6, "upper clamp");
    }

    #[test]
    fn move_drag_along_axis() {
        let mut ui = UiState::default();
        ui.added_lights.push(added_light_at(Vec3::ZERO));
        let drag = drag_for(TransformTool::Move, GizmoHandle::AxisX);
        // New ray: from (1,0,5) looking -Z → closest point on the
        // X axis is t=1 → light moves to x=1.
        let ray = Ray3d::new(Vec3::new(1.0, 0.0, 5.0), Dir3::new(Vec3::NEG_Z).unwrap());
        apply_drag(&mut ui, &drag, ray);
        assert!(
            (ui.added_lights[0].state.position[0] - 1.0).abs() < 1e-5,
            "pos={:?}",
            ui.added_lights[0].state.position
        );
    }

    #[test]
    fn axis_drag_near_parallel_no_teleport() {
        // The "teleport" mechanism (user report 2026-11-26): the camera
        // looks almost along the X axis (forward +X), the mouse ray
        // is nearly parallel to the axis (direction (1,−0.001,0), 0.06° off the axis).
        // The old `ray_line_closest` returned t_line ≈ 1000 m
        // here (and 833 m after the mouse moved slightly) → the light jumped
        // to the ±50 m clamp. The plane projection (`axis_drag_delta`) stays
        // bounded: the mouse does not move along the axis on screen, so
        // the light position does not move along X.
        let mut ui = UiState::default();
        ui.added_lights.push(added_light_at(Vec3::ZERO));
        let mut drag = drag_for(TransformTool::Move, GizmoHandle::AxisX);
        drag.plane_normal = Vec3::X;
        let ray1 = Ray3d::new(
            Vec3::new(-5.0, 1.0, 0.0),
            Dir3::new(Vec3::new(1.0, -0.001, 0.0)).unwrap(),
        );
        let ray2 = Ray3d::new(
            Vec3::new(-5.0, 1.0, 0.0),
            Dir3::new(Vec3::new(1.0, -0.0012, 0.0)).unwrap(),
        );
        apply_drag(&mut ui, &drag, ray1);
        apply_drag(&mut ui, &drag, ray2);
        let p = ui.added_lights[0].state.position;
        assert!(
            p[0].abs() < 1e-3 && p[1].abs() < 1e-3 && p[2].abs() < 1e-3,
            "pos={p:?} (old code: x=50, teleport to clamp)"
        );
    }

    #[test]
    fn move_drag_free_plane() {
        let mut ui = UiState::default();
        ui.added_lights.push(added_light_at(Vec3::ZERO));
        let drag = drag_for(TransformTool::Move, GizmoHandle::Center);
        // New ray: from (1,2,5) looking -Z → plane z=0 hit at
        // (1,2,0); grab at (0,0,0) → light moves to (1,2,0).
        let ray = Ray3d::new(Vec3::new(1.0, 2.0, 5.0), Dir3::new(Vec3::NEG_Z).unwrap());
        apply_drag(&mut ui, &drag, ray);
        let p = ui.added_lights[0].state.position;
        assert!((p[0] - 1.0).abs() < 1e-5 && (p[1] - 2.0).abs() < 1e-5, "pos={p:?}");
    }

    #[test]
    fn rotate_drag_aims_at_mouse() {
        let mut ui = UiState::default();
        ui.added_lights.push(added_light_at(Vec3::ZERO));
        let drag = drag_for(TransformTool::Rotate, GizmoHandle::Direction);
        // Ray from (1,0,5) looking -Z → plane z=0 hit at (1,0,0) →
        // new direction +X.
        let ray = Ray3d::new(Vec3::new(1.0, 0.0, 5.0), Dir3::new(Vec3::NEG_Z).unwrap());
        apply_drag(&mut ui, &drag, ray);
        let d = ui.added_lights[0].state.direction;
        assert!(
            (d[0] - 1.0).abs() < 1e-5 && d[1].abs() < 1e-5 && d[2].abs() < 1e-5,
            "dir={d:?}"
        );
    }

    #[test]
    fn screen_ring_angle_cases() {
        let c = Vec2::new(400.0, 300.0);
        let up = c + Vec2::new(0.0, -100.0); // top of screen
        let left = c + Vec2::new(-100.0, 0.0); // left of screen
        let right = c + Vec2::new(100.0, 0.0); // right of screen
        // Axis facing the camera (dot < 0): top → left = +90°
        // (CCW on screen = positive).
        let a = screen_ring_angle(c, up, left, Vec3::X, Vec3::new(-1.0, 0.0, 0.0)).unwrap();
        assert!((a - std::f32::consts::FRAC_PI_2).abs() < 1e-5, "a={a}");
        // Axis pointing away from the camera (dot > 0): the same screen motion
        // = −90° in the world.
        let a = screen_ring_angle(c, up, left, Vec3::X, Vec3::new(1.0, 0.0, 0.0)).unwrap();
        assert!((a + std::f32::consts::FRAC_PI_2).abs() < 1e-5, "a={a}");
        // Wrap: 170° → −170° = +20°, not −340°.
        let g = c + Vec2::new(-98.0, -17.0); // ~170°
        let m = c + Vec2::new(-98.0, 17.0); // ~−170° (lower screen y)
        let a = screen_ring_angle(c, g, m, Vec3::X, Vec3::new(-1.0, 0.0, 0.0)).unwrap();
        assert!((a - 0.349).abs() < 0.01, "a={a}");
        // Too close to the center: None.
        assert!(screen_ring_angle(
            c,
            c + Vec2::new(0.0, -5.0),
            left,
            Vec3::X,
            Vec3::new(-1.0, 0.0, 0.0)
        )
        .is_none());
        assert!(screen_ring_angle(
            c,
            up,
            c + Vec2::new(3.0, 0.0),
            Vec3::X,
            Vec3::new(-1.0, 0.0, 0.0)
        )
        .is_none());
        // Top → right = −90° when the axis faces the camera.
        let a = screen_ring_angle(c, up, right, Vec3::X, Vec3::new(-1.0, 0.0, 0.0)).unwrap();
        assert!((a + std::f32::consts::FRAC_PI_2).abs() < 1e-5, "a={a}");
    }

    #[test]
    fn rotate_drag_ring_screen_space() {
        // Ring X, camera at (5,0,0) looking at the origin (view −X): grab
        // above the light, drag to the left of the screen = +90° in the world.
        // Start direction (0,−1,0) must become (0,0,−1) — same as
        // the old ray-plane test, but now without a ray.
        let mut ui = UiState::default();
        ui.added_lights.push(added_light_at(Vec3::ZERO));
        let center = Vec2::new(400.0, 300.0);
        let drag = GizmoDrag {
            target: GizmoTarget::Light(0),
            object_name: String::new(),
            tool: TransformTool::Rotate,
            handle: GizmoHandle::RotX,
            start_pos: Vec3::ZERO,
            start_translation: Vec3::ZERO,
            axis: Vec3::X,
            start_dir: Vec3::NEG_Y,
            start_rotation: Quat::IDENTITY,
            plane_normal: Vec3::X,
            grab_hit: Vec3::new(0.0, 1.0, 0.0),
            grab_cursor: center + Vec2::new(0.0, -100.0),
            start_size: 0.16,
        };
        apply_ring_drag(
            &mut ui,
            &drag,
            center,
            center + Vec2::new(-100.0, 0.0),
            Vec3::new(-1.0, 0.0, 0.0),
        );
        let d = ui.added_lights[0].state.direction;
        assert!(
            d[0].abs() < 1e-5 && d[1].abs() < 1e-5 && (d[2] + 1.0).abs() < 1e-5,
            "dir={d:?}"
        );
    }

    #[test]
    fn rotate_drag_ring_edge_on_stable() {
        // The case that used to stall: camera looking −Z, ring X
        // (YZ plane) seen from the side — the ray is nearly parallel
        // to the ring plane so ray_plane_hit = None. The screen angle
        // stays defined: grab above, drag to the right of the screen.
        // dot(axis X, view −Z) = 0 → else branch (minus sign): top →
        // right = −90° on screen → +90° in the world → (0,−1,0) becomes (0,0,−1).
        let mut ui = UiState::default();
        ui.added_lights.push(added_light_at(Vec3::ZERO));
        let center = Vec2::new(400.0, 300.0);
        let drag = GizmoDrag {
            target: GizmoTarget::Light(0),
            object_name: String::new(),
            tool: TransformTool::Rotate,
            handle: GizmoHandle::RotX,
            start_pos: Vec3::ZERO,
            start_translation: Vec3::ZERO,
            axis: Vec3::X,
            start_dir: Vec3::NEG_Y,
            start_rotation: Quat::IDENTITY,
            plane_normal: Vec3::X,
            grab_hit: Vec3::new(0.0, 1.0, 0.0),
            grab_cursor: center + Vec2::new(0.0, -100.0),
            start_size: 0.16,
        };
        apply_ring_drag(
            &mut ui,
            &drag,
            center,
            center + Vec2::new(100.0, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
        );
        let d = ui.added_lights[0].state.direction;
        assert!(
            d[0].abs() < 1e-5 && d[1].abs() < 1e-5 && (d[2] + 1.0).abs() < 1e-5,
            "dir={d:?}"
        );
    }

    #[test]
    fn rotate_drag_ring_y_axis() {
        // Ring Y, camera looking −Z (view_dir −Z): grab above
        // the light, drag to the right of the screen = +90° around Y.
        // Start direction (0,0,−1) must become (−1,0,0).
        let mut ui = UiState::default();
        ui.added_lights.push(added_light_at(Vec3::ZERO));
        let center = Vec2::new(400.0, 300.0);
        let drag = GizmoDrag {
            target: GizmoTarget::Light(0),
            object_name: String::new(),
            tool: TransformTool::Rotate,
            handle: GizmoHandle::RotY,
            start_pos: Vec3::ZERO,
            start_translation: Vec3::ZERO,
            axis: Vec3::Y,
            start_dir: Vec3::new(0.0, 0.0, -1.0),
            start_rotation: Quat::IDENTITY,
            plane_normal: Vec3::Y,
            grab_hit: Vec3::new(0.0, 1.0, 0.0),
            grab_cursor: center + Vec2::new(0.0, -100.0),
            start_size: 0.16,
        };
        apply_ring_drag(
            &mut ui,
            &drag,
            center,
            center + Vec2::new(100.0, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
        );
        let d = ui.added_lights[0].state.direction;
        assert!(
            (d[0] + 1.0).abs() < 1e-5 && d[1].abs() < 1e-5 && d[2].abs() < 1e-5,
            "dir={d:?}"
        );
    }

    #[test]
    fn rotate_drag_ring_z_axis() {
        // Ring Z, camera looking −Z (view_dir −Z): axis facing
        // the camera. Grab above, drag to the left of the screen = +90°
        // around Z. Start direction (0,−1,0) must become (1,0,0).
        let mut ui = UiState::default();
        ui.added_lights.push(added_light_at(Vec3::ZERO));
        let center = Vec2::new(400.0, 300.0);
        let drag = GizmoDrag {
            target: GizmoTarget::Light(0),
            object_name: String::new(),
            tool: TransformTool::Rotate,
            handle: GizmoHandle::RotZ,
            start_pos: Vec3::ZERO,
            start_translation: Vec3::ZERO,
            axis: Vec3::Z,
            start_dir: Vec3::NEG_Y,
            start_rotation: Quat::IDENTITY,
            plane_normal: Vec3::Z,
            grab_hit: Vec3::new(0.0, 1.0, 0.0),
            grab_cursor: center + Vec2::new(0.0, -100.0),
            start_size: 0.16,
        };
        apply_ring_drag(
            &mut ui,
            &drag,
            center,
            center + Vec2::new(-100.0, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
        );
        let d = ui.added_lights[0].state.direction;
        assert!(
            (d[0] - 1.0).abs() < 1e-5 && d[1].abs() < 1e-5 && d[2].abs() < 1e-5,
            "dir={d:?}"
        );
    }

    #[test]
    fn rotate_drag_ring_through_vertical() {
        // Ring X passing through vertical: start direction (0,0,−1) (horizontal),
        // camera at (5,0,0) looking at the origin (view −X). Grab above,
        // drag left = +90° → direction becomes (0,1,0) (straight up);
        // drag 180° → (0,0,1). `apply_ring_drag` itself has no
        // singularity at vertical (pure quaternion rotation, absolute
        // from `start_dir`); the `rotation_for_direction` roll does
        // jump at vertical, but it is invisible: all
        // fixtures/lights are 180° symmetric about their axis.
        let mut ui = UiState::default();
        ui.added_lights.push(added_light_at(Vec3::ZERO));
        let center = Vec2::new(400.0, 300.0);
        let drag = GizmoDrag {
            target: GizmoTarget::Light(0),
            object_name: String::new(),
            tool: TransformTool::Rotate,
            handle: GizmoHandle::RotX,
            start_pos: Vec3::ZERO,
            start_translation: Vec3::ZERO,
            axis: Vec3::X,
            start_dir: Vec3::new(0.0, 0.0, -1.0),
            start_rotation: Quat::IDENTITY,
            plane_normal: Vec3::X,
            grab_hit: Vec3::new(0.0, 1.0, 0.0),
            grab_cursor: center + Vec2::new(0.0, -100.0),
            start_size: 0.16,
        };
        apply_ring_drag(
            &mut ui,
            &drag,
            center,
            center + Vec2::new(-100.0, 0.0),
            Vec3::new(-1.0, 0.0, 0.0),
        );
        let d = ui.added_lights[0].state.direction;
        assert!(
            d[0].abs() < 1e-5 && (d[1] - 1.0).abs() < 1e-5 && d[2].abs() < 1e-5,
            "dir 90={d:?}"
        );
        apply_ring_drag(
            &mut ui,
            &drag,
            center,
            center + Vec2::new(0.0, 100.0),
            Vec3::new(-1.0, 0.0, 0.0),
        );
        let d = ui.added_lights[0].state.direction;
        assert!(
            d[0].abs() < 1e-5 && d[1].abs() < 1e-5 && (d[2] - 1.0).abs() < 1e-5,
            "dir 180={d:?}"
        );
    }

    fn test_camera() -> (Camera, GlobalTransform) {
        // Camera at (0,0,5) looking at the origin, viewport 800×600, FOV 60°
        // (same pattern as the camera test in main.rs).
        use bevy::camera::{CameraProjection, PerspectiveProjection, RenderTargetInfo, Viewport};
        let proj = PerspectiveProjection {
            fov: 60.0f32.to_radians(),
            aspect_ratio: 800.0 / 600.0,
            ..PerspectiveProjection::default()
        };
        let mut cam = Camera::default();
        cam.viewport = Some(Viewport {
            physical_position: UVec2::ZERO,
            physical_size: UVec2::new(800, 600),
            depth: 0.0..1.0,
        });
        cam.computed.target_info = Some(RenderTargetInfo {
            physical_size: UVec2::new(800, 600),
            scale_factor: 1.0,
        });
        cam.computed.clip_from_view = proj.get_clip_from_view();
        let cam_t = GlobalTransform::from(
            Transform::from_translation(Vec3::new(0.0, 0.0, 5.0)).looking_at(Vec3::ZERO, Vec3::Y),
        );
        (cam, cam_t)
    }

    #[test]
    fn pick_handle_ring_wins_over_direction_arrow() {
        // Direction arrow pierces the RotX ring: camera looking −Z,
        // light direction −Y, len = gizmo_len(5) = 0.9 — arrow (400,300)→
        // (400,394) and the RotX ring (vertical segment x=400,
        // y 234–366) overlap on screen. Cursor (400,330) is
        // 0 px from the arrow AND from the ring. The arrow used to be checked first →
        // Direction (light aims at the mouse instead of rotating about
        // the axis — "rotate light bugged"). Now the ring first → RotX.
        let (camera, cam_t) = test_camera();
        let handle = pick_handle(
            &camera,
            &cam_t,
            Vec2::new(400.0, 330.0),
            TransformTool::Rotate,
            Vec3::ZERO,
            Vec3::NEG_Y,
            0.9,
            true,
            [Vec3::X, Vec3::Y, Vec3::Z],
        );
        assert_eq!(handle, Some(GizmoHandle::RotX));
    }

    #[test]
    fn pick_handle_direction_arrow_still_reachable_at_tip() {
        // Arrow tip (400,394) far from all rings (RotX ends
        // at y=366, RotY at y=300, RotZ at r=65 px) → Direction.
        let (camera, cam_t) = test_camera();
        let handle = pick_handle(
            &camera,
            &cam_t,
            Vec2::new(400.0, 394.0),
            TransformTool::Rotate,
            Vec3::ZERO,
            Vec3::NEG_Y,
            0.9,
            true,
            [Vec3::X, Vec3::Y, Vec3::Z],
        );
        assert_eq!(handle, Some(GizmoHandle::Direction));
    }

    #[test]
    fn scale_drag_grows_size() {
        let mut ui = UiState::default();
        ui.added_lights.push(added_light_at(Vec3::ZERO));
        let drag = drag_for(TransformTool::Scale, GizmoHandle::AxisX);
        // Ray from (1,0,5): t=1 along the axis → size 0.16 + 0.5.
        let ray = Ray3d::new(Vec3::new(1.0, 0.0, 5.0), Dir3::new(Vec3::NEG_Z).unwrap());
        apply_drag(&mut ui, &drag, ray);
        assert!(
            (ui.added_lights[0].state.size - 0.66).abs() < 1e-5,
            "size={}",
            ui.added_lights[0].state.size
        );
    }

    #[test]
    fn group_move_drag_writes_translation() {
        let mut ui = UiState::default();
        ui.groups.push(crate::arunika_ui::GroupState {
            name: "Group 1".to_string(),
            members: vec!["Sofa".to_string(), "Meja".to_string()],
            transform: crate::project::ObjectMove::default(),
            entity: None,
        });
        let mut drag = drag_for_object(TransformTool::Move, GizmoHandle::AxisX, "Group 1");
        drag.target = GizmoTarget::Group(0);
        // Ray from (1,1,5): t=1 on the X axis -> move +1 m.
        let ray = Ray3d::new(Vec3::new(1.0, 1.0, 5.0), Dir3::new(Vec3::NEG_Z).unwrap());
        apply_drag(&mut ui, &drag, ray);
        apply_drag(&mut ui, &drag, ray);
        assert!(
            (ui.groups[0].transform.translation[0] - 1.0).abs() < 1e-5,
            "group must not compound across repeated frames: {:?}",
            ui.groups[0].transform
        );
        // Member objects are untouched (group motion goes through the root).
        assert!(ui.object_moves.is_empty());
    }

    #[test]
    fn object_move_drag_writes_translation() {
        let mut ui = UiState::default();
        // Object already moved (0, 1, 0) before; drag +X 1 m more.
        ui.object_moves.insert(
            "Sofa".to_string(),
            crate::project::ObjectMove {
                translation: [0.0, 1.0, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                scale: 1.0,
                mirror: [false; 3],
            },
        );
        let mut drag = drag_for_object(TransformTool::Move, GizmoHandle::AxisX, "Sofa");
        // start_pos = world position at grab = centroid + old offset.
        drag.start_pos = Vec3::new(0.0, 1.0, 0.0);
        drag.start_translation = Vec3::new(0.0, 1.0, 0.0);
        let ray = Ray3d::new(Vec3::new(1.0, 1.0, 5.0), Dir3::new(Vec3::NEG_Z).unwrap());
        apply_drag(&mut ui, &drag, ray);
        apply_drag(&mut ui, &drag, ray);
        let mv = &ui.object_moves["Sofa"];
        assert!(
            (mv.translation[0] - 1.0).abs() < 1e-5 && (mv.translation[1] - 1.0).abs() < 1e-5,
            "object move must not compound: mv={mv:?}"
        );
        // Lights are untouched.
        assert!(ui.added_lights.is_empty());
    }

    #[test]
    fn object_scale_drag_clamps_multiplier() {
        let mut ui = UiState::default();
        let drag = drag_for_object(TransformTool::Scale, GizmoHandle::AxisX, "Meja");
        // Ray from (1,0,5): t=1 -> scale 1.0 + 0.5 = 1.5 (calling twice must stay 1.5).
        let ray = Ray3d::new(Vec3::new(1.0, 0.0, 5.0), Dir3::new(Vec3::NEG_Z).unwrap());
        apply_drag(&mut ui, &drag, ray);
        apply_drag(&mut ui, &drag, ray);
        assert!(
            (ui.object_moves["Meja"].scale - 1.5).abs() < 1e-5,
            "object scale must not compound: scale={}",
            ui.object_moves["Meja"].scale
        );
        // Drag far in the opposite direction: lower clamp 0.1.
        let mut drag2 = drag_for_object(TransformTool::Scale, GizmoHandle::AxisX, "Meja");
        drag2.start_size = 1.5;
        let ray2 = Ray3d::new(Vec3::new(-10.0, 0.0, 5.0), Dir3::new(Vec3::NEG_Z).unwrap());
        apply_drag(&mut ui, &drag2, ray2);
        assert!(
            (ui.object_moves["Meja"].scale - 0.1).abs() < 1e-5,
            "scale={}",
            ui.object_moves["Meja"].scale
        );
    }

    #[test]
    fn object_gizmo_pos_adds_stored_translation() {
        let mut ui = UiState::default();
        ui.object_moves.insert(
            "Kursi".to_string(),
            crate::project::ObjectMove {
                translation: [1.0, 0.0, -2.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                scale: 2.0,
                mirror: [false; 3],
            },
        );
        let info = ModelInfo {
            triangles: 0,
            materials: 0,
            textures: 0,
            texture_bytes: 0,
            layers: Vec::new(),
            nodes: vec![("Kursi".to_string(), true, 10)],
            node_centroids: vec![[3.0, 0.0, 0.0]],
            node_bounds: vec![[2.0, 0.0, -1.0, 4.0, 2.0, 1.0]],
            scenes: Vec::new(),
            file: String::new(),
            bounds_min: [0.0; 3],
            bounds_max: [0.0; 3],
        };
        let pos = object_gizmo_pos(&info, &ui, 0).expect("exists");
        assert!(
            (pos - Vec3::new(4.0, 0.0, -2.0)).length() < 1e-6,
            "pos={pos:?}"
        );
        assert!((object_gizmo_scale(&info, &ui, 0) - 2.0).abs() < 1e-6);
        assert!(object_gizmo_pos(&info, &ui, 3).is_none());
    }

    #[test]
    fn object_rotate_ring_drag_updates_rotation() {
        // Ring Y, camera looking −Z (view_dir −Z): grab above
        // the object, drag to the right of the screen = +90° around Y.
        // Initial rotation identity -> rotation = 90° Y.
        let mut ui = UiState::default();
        let mut drag = drag_for_object(TransformTool::Rotate, GizmoHandle::RotY, "Sofa");
        drag.axis = Vec3::Y;
        let center = Vec2::new(400.0, 300.0);
        drag.grab_cursor = center + Vec2::new(0.0, -100.0);
        apply_ring_drag(
            &mut ui,
            &drag,
            center,
            center + Vec2::new(100.0, 0.0),
            Vec3::NEG_Z,
        );
        let mv = &ui.object_moves["Sofa"];
        let q = Quat::from_array(mv.rotation);
        let expected = Quat::from_axis_angle(Vec3::Y, std::f32::consts::FRAC_PI_2);
        assert!(
            (q * Vec3::X - expected * Vec3::X).length() < 1e-5,
            "rotation 90° Y: {q:?}"
        );
    }

    #[test]
    fn object_rotate_ring_drag_composes_with_existing_rotation() {
        // Initial rotation 90° Y + another 90° Y ring = 180° Y (not
        // back to 0 — new rotation = ring × initial rotation).
        let mut ui = UiState::default();
        let mut drag = drag_for_object(TransformTool::Rotate, GizmoHandle::RotY, "Sofa");
        drag.axis = Vec3::Y;
        drag.start_rotation =
            Quat::from_axis_angle(Vec3::Y, std::f32::consts::FRAC_PI_2);
        let center = Vec2::new(400.0, 300.0);
        drag.grab_cursor = center + Vec2::new(0.0, -100.0);
        apply_ring_drag(
            &mut ui,
            &drag,
            center,
            center + Vec2::new(100.0, 0.0),
            Vec3::NEG_Z,
        );
        let mv = &ui.object_moves["Sofa"];
        let q = Quat::from_array(mv.rotation);
        // 180° Y: +X -> −X.
        assert!(
            (q * Vec3::X - Vec3::NEG_X).length() < 1e-5,
            "rotation 180° Y: {q:?}"
        );
    }

    #[test]
    fn gizmo_basis_world_is_identity_local_follows_object_rotation() {
        // Object "Sofa" already rotated 90° around Y.
        let mut ui = UiState::default();
        ui.object_moves.insert(
            "Sofa".to_string(),
            crate::project::ObjectMove {
                translation: [0.0; 3],
                rotation: Quat::from_rotation_y(std::f32::consts::FRAC_PI_2).to_array(),
                scale: 1.0,
                mirror: [false; 3],
            },
        );
        let info = ModelInfo {
            triangles: 0,
            materials: 0,
            textures: 0,
            texture_bytes: 0,
            layers: Vec::new(),
            nodes: vec![("Sofa".to_string(), true, 10)],
            node_centroids: vec![[0.0; 3]],
            node_bounds: vec![[0.0; 6]],
            scenes: Vec::new(),
            file: String::new(),
            bounds_min: [0.0; 3],
            bounds_max: [0.0; 3],
        };
        // World: identity even though the object is already rotated.
        assert_eq!(
            gizmo_basis(&ui, &info, GizmoTarget::Object(0)),
            Quat::IDENTITY
        );
        // Local: basis = object rotation — the local X axis points to −Z
        // in the world after a 90° rotation around Y.
        ui.coord_system = crate::arunika_ui::CoordSystem::Local;
        let basis = gizmo_basis(&ui, &info, GizmoTarget::Object(0));
        let x = basis * Vec3::X;
        assert!(
            (x - Vec3::new(0.0, 0.0, -1.0)).length() < 1e-6,
            "local X = {x:?}"
        );
        // Lights have no rotation: Local stays identity.
        assert_eq!(
            gizmo_basis(&ui, &info, GizmoTarget::Light(0)),
            Quat::IDENTITY
        );
    }
}
