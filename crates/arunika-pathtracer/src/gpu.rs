//! `wgpu 30` Compute Path Tracer backend for `StudioPathTraceJob`.
//!
//! Shares BVH, emissive CDF, light CDF, and HDRI CDF construction with `studio.rs`
//! and falls back cleanly to CPU whenever a GPU/adapter is unavailable, validation
//! fails, `edge_bevel_mm > 0.0` is used, or scene buffers exceed adapter limits.

use crate::studio::{
    PtCamera, PtLightKind, PtScene, PtSkyMode, StudioBvh, StudioOutput, StudioRenderConfig,
};
use arunika_core::CullMode;
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use std::borrow::Cow;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GpuParams {
    dims: [u32; 4],
    tile_info: [u32; 4],
    counts0: [u32; 4],
    counts1: [u32; 4],
    counts2: [u32; 4],
    aux_offs: [u32; 4],
    cdf_offs: [u32; 4],
    u32_offs: [u32; 4],
    cam_origin: [f32; 4],
    cam_forward: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    cam_lens: [f32; 4],
    sub_rect: [f32; 4],
    sun_dir_has: [f32; 4],
    sun_col_str: [f32; 4],
    env_misc: [f32; 4],
    solid_sky: [f32; 4],
    geo_sun_col: [f32; 4],
    fog0: [f32; 4],
    fog1: [f32; 4],
    section_plane: [f32; 4],
    weights0: [f32; 4],
    portal_info: [u32; 4],
    portal_misc: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GpuBvhNode {
    bmin: [f32; 4],
    bmax: [f32; 4],
    meta: [i32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GpuTri {
    v0_area: [f32; 4],
    e1_mat: [f32; 4],
    e2_pad: [f32; 4],
    n0_uv0x: [f32; 4],
    n1_uv0y: [f32; 4],
    n2_uv1x: [f32; 4],
    geo_n_uv1y: [f32; 4],
    tan_uv2x: [f32; 4],
    bitan_uv2y: [f32; 4],
    c0_c1x: [f32; 4],
    c1yz_c2xy: [f32; 4],
    c2z_pad: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GpuMaterial {
    albedo_rough: [f32; 4],
    spec_tint_metal: [f32; 4],
    pbr_scalars: [f32; 4],
    opt_alpha: [f32; 4],
    emissive_ao: [f32; 4],
    uv_mat: [f32; 4],
    uv_off_ao: [f32; 4],
    tex_ids: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GpuLight {
    pos_kind: [f32; 4],
    dir_power: [f32; 4],
    right_range: [f32; 4],
    up_width: [f32; 4],
    col_height: [f32; 4],
    misc: [f32; 4],
}

struct CachedGpuScene {
    scene_key: u64,
    node_count: u32,
    tri_count: u32,
    mat_count: u32,
    light_count: u32,
    emissive_count: u32,
    tex_count: u32,
    portal_count: u32,
    root_idx: u32,
    sky_kind: u32,
    env_w: u32,
    env_h: u32,
    aux_offs: [u32; 4],
    cdf_offs: [u32; 4],
    u32_offs: [u32; 4],
    portal_tri_off: u32,
    portal_cdf_off: u32,
    emissive_total_wt: f32,
    light_total_wt: f32,
    hdri_total_wt: f32,
    portal_total_area: f32,
    solid_rgb: Vec3,
    geo_sun_vis: f32,
    geo_sun_rgb: [f32; 3],
    nodes_buf: wgpu::Buffer,
    tris_buf: wgpu::Buffer,
    mats_buf: wgpu::Buffer,
    lights_buf: wgpu::Buffer,
    f32_buf: wgpu::Buffer,
    u32_buf: wgpu::Buffer,
}

struct CachedGpuAccum {
    width: u32,
    height: u32,
    accum_rgba_bytes: u64,
    accum_state_bytes: u64,
    uniform_buf: wgpu::Buffer,
    accum_rgba_buf: wgpu::Buffer,
    accum_state_buf: wgpu::Buffer,
    read_rgba_buf: wgpu::Buffer,
    read_state_buf: wgpu::Buffer,
}

#[derive(Default)]
struct GpuResourceCache {
    scene: Option<CachedGpuScene>,
    accum: Option<CachedGpuAccum>,
    bind_group: Option<(u64, u32, u32, wgpu::BindGroup)>,
}

struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    limits: wgpu::Limits,
    cache: Mutex<GpuResourceCache>,
}

static GPU_CTX: OnceLock<Result<GpuContext, String>> = OnceLock::new();
static GPU_RUN_LOCK: Mutex<()> = Mutex::new(());

fn opt_tex_bits(idx: Option<usize>) -> f32 {
    let v = idx.map(|i| i as i32).unwrap_or(-1);
    f32::from_bits(v as u32)
}

fn non_empty_slice<'a, T: Pod>(data: &'a [T], dummy: &'a T) -> &'a [u8] {
    if data.is_empty() {
        bytemuck::bytes_of(dummy)
    } else {
        bytemuck::cast_slice(data)
    }
}

fn init_gpu_context() -> Result<GpuContext, String> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        ..Default::default()
    }))
    .map_err(|e| format!("no suitable GPU adapter: {e}"))?;

    let adapter_limits = adapter.limits();
    if adapter_limits.max_storage_buffers_per_shader_stage < 8 {
        return Err(format!(
            "adapter storage buffer limit ({}) < 8 required",
            adapter_limits.max_storage_buffers_per_shader_stage
        ));
    }

    let mut req_limits = wgpu::Limits::downlevel_defaults().using_resolution(adapter_limits.clone());
    req_limits.max_storage_buffers_per_shader_stage =
        adapter_limits.max_storage_buffers_per_shader_stage.max(8);
    req_limits.max_storage_buffer_binding_size = adapter_limits.max_storage_buffer_binding_size;
    req_limits.max_buffer_size = adapter_limits.max_buffer_size;

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("arunika-pathtracer-gpu"),
        required_features: wgpu::Features::empty(),
        required_limits: req_limits.clone(),
        experimental_features: Default::default(),
        memory_hints: Default::default(),
        trace: Default::default(),
    }))
    .map_err(|e| format!("request_device failed: {e}"))?;

    let err_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("arunika-studio-pt-wgsl"),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("studio_pt.wgsl"))),
    });

    let bgl_entries = [
        wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
        storage_entry(1, true),
        storage_entry(2, true),
        storage_entry(3, true),
        storage_entry(4, true),
        storage_entry(5, true),
        storage_entry(6, true),
        storage_entry(7, false),
        storage_entry(8, false),
    ];
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("arunika-pt-bgl"),
        entries: &bgl_entries,
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("arunika-pt-layout"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("arunika-pt-pipeline"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    if let Some(val_err) = pollster::block_on(err_scope.pop()) {
        return Err(format!("wgpu shader/pipeline validation failed: {val_err}"));
    }

    Ok(GpuContext {
        device,
        queue,
        pipeline,
        bgl,
        limits: req_limits,
        cache: Mutex::new(GpuResourceCache::default()),
    })
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn create_ro_buffer(device: &wgpu::Device, label: &str, bytes: &[u8]) -> wgpu::Buffer {
    use wgpu::util::DeviceExt;
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytes,
        usage: wgpu::BufferUsages::STORAGE,
    })
}

#[cfg(test)]
pub(crate) fn probe_gpu() -> Result<String, String> {
    match GPU_CTX.get_or_init(init_gpu_context) {
        Ok(_) => Ok("GPU (wgpu) ready".to_string()),
        Err(e) => Err(e.clone()),
    }
}

fn build_cached_gpu_scene(
    ctx: &GpuContext,
    scene: &PtScene,
    scene_key: u64,
    bvh: &StudioBvh,
    max_bind: u64,
) -> Result<CachedGpuScene, String> {
    let gpu_nodes: Vec<GpuBvhNode> = bvh
        .nodes
        .iter()
        .map(|n| GpuBvhNode {
            bmin: [n.bounds.min.x, n.bounds.min.y, n.bounds.min.z, 0.0],
            bmax: [n.bounds.max.x, n.bounds.max.y, n.bounds.max.z, 0.0],
            meta: [n.left, n.right, n.first as i32, n.count as i32],
        })
        .collect();

    let gpu_tris: Vec<GpuTri> = bvh
        .tris
        .iter()
        .map(|t| GpuTri {
            v0_area: [t.v0.x, t.v0.y, t.v0.z, t.area],
            e1_mat: [t.e1.x, t.e1.y, t.e1.z, f32::from_bits(t.material as u32)],
            e2_pad: [t.e2.x, t.e2.y, t.e2.z, 0.0],
            n0_uv0x: [t.n0.x, t.n0.y, t.n0.z, t.uv0.x],
            n1_uv0y: [t.n1.x, t.n1.y, t.n1.z, t.uv0.y],
            n2_uv1x: [t.n2.x, t.n2.y, t.n2.z, t.uv1.x],
            geo_n_uv1y: [t.geo_n.x, t.geo_n.y, t.geo_n.z, t.uv1.y],
            tan_uv2x: [t.tan.x, t.tan.y, t.tan.z, t.uv2.x],
            bitan_uv2y: [t.bitan.x, t.bitan.y, t.bitan.z, t.uv2.y],
            c0_c1x: [t.c0.x, t.c0.y, t.c0.z, t.c1.x],
            c1yz_c2xy: [t.c1.y, t.c1.z, t.c2.x, t.c2.y],
            c2z_pad: [t.c2.z, 0.0, 0.0, 0.0],
        })
        .collect();

    let gpu_mats: Vec<GpuMaterial> = scene
        .materials
        .iter()
        .map(|m| {
            let mut flags = 0u32;
            if m.base_has_alpha { flags |= 1; }
            if m.is_ground { flags |= 2; }
            if m.emissive { flags |= 4; }
            if m.emissive_fixture_visible { flags |= 8; }
            if m.unlit { flags |= 16; }
            if m.cull != CullMode::Both { flags |= 32; }
            if m.normal_flip_y { flags |= 64; }
            if m.thin_walled { flags |= 128; }
            GpuMaterial {
                albedo_rough: [m.albedo.x, m.albedo.y, m.albedo.z, m.roughness],
                spec_tint_metal: [
                    m.specular_tint.x,
                    m.specular_tint.y,
                    m.specular_tint.z,
                    m.metallic,
                ],
                pbr_scalars: [m.specular, m.clearcoat, m.opacity, m.transmission],
                opt_alpha: [m.ior, m.alpha_mask, f32::from_bits(flags), m.normal_scale],
                emissive_ao: [
                    m.emissive_color.x,
                    m.emissive_color.y,
                    m.emissive_color.z,
                    m.emissive_intensity,
                ],
                uv_mat: m.uv_mat,
                uv_off_ao: [m.uv_offset[0], m.uv_offset[1], m.ao_strength, 0.0],
                tex_ids: [
                    opt_tex_bits(m.base_tex),
                    opt_tex_bits(m.normal_tex),
                    opt_tex_bits(m.metal_rough_tex),
                    opt_tex_bits(m.ao_tex),
                ],
            }
        })
        .collect();

    let mut f32_aux: Vec<f32> = Vec::new();
    let mut u32_aux: Vec<u32> = Vec::new();

    let emissive_tri_off = u32_aux.len() as u32;
    for e in &bvh.emissives {
        u32_aux.push(e.tri_idx as u32);
    }

    let tex_desc_off = u32_aux.len() as u32;
    let mut tex_pixel_data: Vec<u32> = Vec::new();
    for img in &scene.textures {
        let tw = img.width();
        let th = img.height();
        let off = tex_pixel_data.len() as u32;
        u32_aux.push(off);
        u32_aux.push(tw);
        u32_aux.push(th);
        u32_aux.push(0);
        for px in img.pixels() {
            let p = px.0;
            tex_pixel_data.push(
                (p[0] as u32)
                    | ((p[1] as u32) << 8)
                    | ((p[2] as u32) << 16)
                    | ((p[3] as u32) << 24),
            );
        }
    }
    let tex_pix_off = u32_aux.len() as u32;
    u32_aux.extend_from_slice(&tex_pixel_data);

    let portal_tri_off = u32_aux.len() as u32;
    u32_aux.extend_from_slice(&bvh.portal_tris);

    let env_pixels_off = f32_aux.len() as u32;
    let (sky_kind, env_w, env_h, solid_rgb, geo_sun_vis, geo_sun_rgb) = match &scene.env.sky {
        PtSkyMode::SolidColor(c) => (0u32, 0u32, 0u32, *c, 0.0f32, [0.0f32; 3]),
        PtSkyMode::GeoSky(_) => {
            if let Some(lut) = &bvh.geosky_lut {
                f32_aux.extend_from_slice(&lut.flat);
                (1u32, lut.width, lut.height, Vec3::ZERO, lut.sun_vis, lut.sun_rgb)
            } else {
                (0u32, 0u32, 0u32, Vec3::splat(0.3), 0.0f32, [0.0f32; 3])
            }
        }
        PtSkyMode::Hdri { width, height, data } => {
            for rgb in data {
                f32_aux.extend_from_slice(rgb);
            }
            (2u32, *width, *height, Vec3::ZERO, 0.0f32, [0.0f32; 3])
        }
    };

    let hdri_marg_off = f32_aux.len() as u32;
    let mut hdri_total_weight = 0.0f32;
    let hdri_cond_off = if let Some(cdf) = &bvh.hdri_cdf {
        f32_aux.extend_from_slice(&cdf.marginal);
        let cond_off = f32_aux.len() as u32;
        f32_aux.extend_from_slice(&cdf.conditional);
        hdri_total_weight = cdf.total_weight;
        cond_off
    } else {
        hdri_marg_off
    };

    let ies_base_off = f32_aux.len() as u32;
    let mut ies_count = 0i32;
    let gpu_lights: Vec<GpuLight> = scene
        .lights
        .iter()
        .map(|l| {
            let kind_u = match l.kind {
                PtLightKind::Point => 0u32,
                PtLightKind::Spot => 1u32,
                PtLightKind::Rect => 2u32,
                PtLightKind::Strip => 3u32,
                PtLightKind::Disc => 4u32,
            };
            let mut flags = kind_u;
            if l.cast_shadow { flags |= 8; }
            if l.light_only { flags |= 16; }
            let ies_idx = if let Some(lut) = &l.ies_lut {
                let idx = ies_count;
                ies_count += 1;
                f32_aux.extend_from_slice(lut);
                idx
            } else {
                -1
            };
            GpuLight {
                pos_kind: [l.position.x, l.position.y, l.position.z, f32::from_bits(flags)],
                dir_power: [l.direction.x, l.direction.y, l.direction.z, l.power],
                right_range: [l.right.x, l.right.y, l.right.z, l.range],
                up_width: [l.up.x, l.up.y, l.up.z, l.width],
                col_height: [l.color.x, l.color.y, l.color.z, l.height],
                misc: [l.radius, l.inner_cos, l.outer_cos, f32::from_bits(ies_idx as u32)],
            }
        })
        .collect();

    let light_cdf_off = f32_aux.len() as u32;
    f32_aux.extend_from_slice(&bvh.light_cdf);
    let light_wt_off = f32_aux.len() as u32;
    f32_aux.extend_from_slice(&bvh.light_weights);
    let emissive_cdf_off = f32_aux.len() as u32;
    for e in &bvh.emissives {
        f32_aux.push(e.cdf);
    }
    let emissive_wt_off = f32_aux.len() as u32;
    for e in &bvh.emissives {
        f32_aux.push(e.weight);
    }
    let portal_cdf_off = f32_aux.len() as u32;
    f32_aux.extend_from_slice(&bvh.portal_cdf);

    let dummy_node = GpuBvhNode::zeroed();
    let dummy_tri = GpuTri::zeroed();
    let dummy_mat = GpuMaterial::zeroed();
    let dummy_light = GpuLight::zeroed();
    let dummy_f32 = 0.0f32;
    let dummy_u32 = 0u32;

    let nodes_bytes = non_empty_slice(&gpu_nodes, &dummy_node);
    let tris_bytes = non_empty_slice(&gpu_tris, &dummy_tri);
    let mats_bytes = non_empty_slice(&gpu_mats, &dummy_mat);
    let lights_bytes = non_empty_slice(&gpu_lights, &dummy_light);
    let f32_bytes = non_empty_slice(&f32_aux, &dummy_f32);
    let u32_bytes = non_empty_slice(&u32_aux, &dummy_u32);

    for (label, len) in [
        ("nodes", nodes_bytes.len() as u64),
        ("tris", tris_bytes.len() as u64),
        ("mats", mats_bytes.len() as u64),
        ("lights", lights_bytes.len() as u64),
        ("f32_aux", f32_bytes.len() as u64),
        ("u32_aux", u32_bytes.len() as u64),
    ] {
        if len > max_bind {
            return Err(format!(
                "buffer {label} ({len} bytes) exceeds GPU binding limit ({max_bind})"
            ));
        }
    }

    let nodes_buf = create_ro_buffer(&ctx.device, "pt-nodes", nodes_bytes);
    let tris_buf = create_ro_buffer(&ctx.device, "pt-tris", tris_bytes);
    let mats_buf = create_ro_buffer(&ctx.device, "pt-mats", mats_bytes);
    let lights_buf = create_ro_buffer(&ctx.device, "pt-lights", lights_bytes);
    let f32_buf = create_ro_buffer(&ctx.device, "pt-f32-aux", f32_bytes);
    let u32_buf = create_ro_buffer(&ctx.device, "pt-u32-aux", u32_bytes);

    Ok(CachedGpuScene {
        scene_key,
        node_count: bvh.nodes.len() as u32,
        tri_count: bvh.tris.len() as u32,
        mat_count: scene.materials.len() as u32,
        light_count: scene.lights.len() as u32,
        emissive_count: bvh.emissives.len() as u32,
        tex_count: scene.textures.len() as u32,
        portal_count: bvh.portal_tris.len() as u32,
        root_idx: bvh.root as u32,
        sky_kind,
        env_w,
        env_h,
        aux_offs: [env_pixels_off, hdri_marg_off, hdri_cond_off, ies_base_off],
        cdf_offs: [light_cdf_off, light_wt_off, emissive_cdf_off, emissive_wt_off],
        u32_offs: [emissive_tri_off, tex_desc_off, tex_pix_off, 0],
        portal_tri_off,
        portal_cdf_off,
        emissive_total_wt: bvh.emissive_total_weight,
        light_total_wt: bvh.light_total_weight,
        hdri_total_wt: hdri_total_weight,
        portal_total_area: bvh.portal_total_area,
        solid_rgb,
        geo_sun_vis,
        geo_sun_rgb,
        nodes_buf,
        tris_buf,
        mats_buf,
        lights_buf,
        f32_buf,
        u32_buf,
    })
}

pub(crate) fn try_render_studio_gpu<F>(
    scene: &PtScene,
    scene_key: u64,
    bvh: &StudioBvh,
    camera: &PtCamera,
    config: &StudioRenderConfig,
    cancel: &AtomicBool,
    finish_early: &AtomicBool,
    mut on_progress: F,
) -> Result<Option<StudioOutput>, String>
where
    F: FnMut(u32, u32, &[[f32; 4]]),
{
    if !bvh.edge_bevel_neighbors.is_empty() {
        return Err("edge_bevel_mm uses CPU path".to_string());
    }
    let ctx = match GPU_CTX.get_or_init(init_gpu_context) {
        Ok(c) => c,
        Err(e) => return Err(e.clone()),
    };
    let Ok(_guard) = GPU_RUN_LOCK.lock() else {
        return Err("GPU lock poisoned".to_string());
    };
    let Ok(mut cache) = ctx.cache.lock() else {
        return Err("GPU cache lock poisoned".to_string());
    };
    if cancel.load(Ordering::Relaxed) {
        return Ok(None);
    }

    let w = config.width.max(1);
    let h = config.height.max(1);
    let n_px = (w as usize).saturating_mul(h as usize);
    let target_spp = config.target_spp.max(1);
    let chunk_spp = config.chunk_spp.max(1);
    let max_depth = config.max_depth.clamp(1, 16);

    let accum_rgba_bytes = (n_px * 16) as u64;
    let accum_state_bytes = (n_px * 3 * 16) as u64;
    let max_bind = ctx.limits.max_storage_buffer_binding_size;
    if accum_rgba_bytes > max_bind {
        return Err(format!(
            "buffer accum_rgba ({accum_rgba_bytes} bytes) exceeds GPU binding limit ({max_bind})"
        ));
    }
    if accum_state_bytes > max_bind {
        return Err(format!(
            "buffer accum_state ({accum_state_bytes} bytes) exceeds GPU binding limit ({max_bind})"
        ));
    }

    let err_scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);

    let scene_hit = cache
        .scene
        .as_ref()
        .map(|s| s.scene_key == scene_key)
        .unwrap_or(false);
    if !scene_hit {
        cache.scene = None;
        cache.bind_group = None;
        let built = build_cached_gpu_scene(ctx, scene, scene_key, bvh, max_bind)?;
        cache.scene = Some(built);
    }

    let accum_hit = cache
        .accum
        .as_ref()
        .map(|a| a.width == w && a.height == h)
        .unwrap_or(false);
    if !accum_hit {
        cache.accum = None;
        cache.bind_group = None;
        let uniform_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pt-uniforms"),
            size: std::mem::size_of::<GpuParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let accum_rgba_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pt-accum-rgba"),
            size: accum_rgba_bytes.max(16),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let accum_state_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pt-accum-state"),
            size: accum_state_bytes.max(48),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let read_rgba_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pt-read-rgba"),
            size: accum_rgba_bytes.max(16),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let read_state_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pt-read-state"),
            size: accum_state_bytes.max(48),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        cache.accum = Some(CachedGpuAccum {
            width: w,
            height: h,
            accum_rgba_bytes,
            accum_state_bytes,
            uniform_buf,
            accum_rgba_buf,
            accum_state_buf,
            read_rgba_buf,
            read_state_buf,
        });
    }

    let bg_hit = cache
        .bind_group
        .as_ref()
        .map(|(sk, bw, bh, _)| *sk == scene_key && *bw == w && *bh == h)
        .unwrap_or(false);
    if !bg_hit {
        let cs = cache.scene.as_ref().expect("cached scene present");
        let ca = cache.accum.as_ref().expect("cached accum present");
        let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("arunika-pt-bg"),
            layout: &ctx.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ca.uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: cs.nodes_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: cs.tris_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: cs.mats_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: cs.lights_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: cs.f32_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: cs.u32_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: ca.accum_rgba_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: ca.accum_state_buf.as_entire_binding() },
            ],
        });
        cache.bind_group = Some((scene_key, w, h, bind_group));
    }

    if let Some(val_err) = pollster::block_on(err_scope.pop()) {
        cache.bind_group = None;
        cache.scene = None;
        cache.accum = None;
        return Err(format!("wgpu resource creation validation error: {val_err}"));
    }

    let cs = cache.scene.as_ref().expect("cached scene present");
    let mut u32_offs = cs.u32_offs;
    u32_offs[3] = if camera.ortho_height.is_some() { 1 } else { 0 };

    let mut uniform_data = GpuParams {
        dims: [w, h, 0, 0],
        tile_info: [w, h, 0, max_depth],
        counts0: [cs.node_count, cs.tri_count, cs.mat_count, cs.light_count],
        counts1: [cs.emissive_count, cs.tex_count, cs.sky_kind, cs.env_w],
        counts2: [
            cs.env_h,
            if config.adaptive_sampling { 1 } else { 0 },
            config.adaptive_min_spp.max(4),
            cs.root_idx,
        ],
        aux_offs: cs.aux_offs,
        cdf_offs: cs.cdf_offs,
        u32_offs,
        cam_origin: [camera.origin.x, camera.origin.y, camera.origin.z, camera.vfov_rad],
        cam_forward: [camera.forward.x, camera.forward.y, camera.forward.z, camera.aspect],
        cam_right: [
            camera.right.x,
            camera.right.y,
            camera.right.z,
            camera.ortho_height.unwrap_or(0.0),
        ],
        cam_up: [camera.up.x, camera.up.y, camera.up.z, camera.aperture_radius],
        cam_lens: [
            camera.focal_distance,
            camera.vertical_shift,
            config.adaptive_noise_threshold.clamp(0.002, 0.25),
            0.0,
        ],
        sub_rect: camera.sub_rect.unwrap_or([0.0, 0.0, 1.0, 1.0]),
        sun_dir_has: match scene.env.sun_dir {
            Some(sd) => [sd.x, sd.y, sd.z, 1.0],
            None => [0.0, 1.0, 0.0, 0.0],
        },
        sun_col_str: [
            scene.env.sun_color.x,
            scene.env.sun_color.y,
            scene.env.sun_color.z,
            scene.env.sun_strength,
        ],
        env_misc: [
            scene.env.sun_angular_radius,
            scene.env.env_intensity,
            scene.env.sky_scale,
            scene.env.exposure_gain,
        ],
        solid_sky: [
            cs.solid_rgb.x,
            cs.solid_rgb.y,
            cs.solid_rgb.z,
            if scene.env.transparent_bg { 1.0 } else { 0.0 },
        ],
        geo_sun_col: [cs.geo_sun_rgb[0], cs.geo_sun_rgb[1], cs.geo_sun_rgb[2], cs.geo_sun_vis],
        fog0: [
            if scene.env.fog_enabled { 1.0 } else { 0.0 },
            scene.env.fog_density,
            scene.env.fog_height_falloff,
            scene.env.fog_base_height,
        ],
        fog1: [
            scene.env.fog_color.x,
            scene.env.fog_color.y,
            scene.env.fog_color.z,
            scene.env.fog_mie_g,
        ],
        section_plane: scene.env.section_plane.unwrap_or([0.0; 4]),
        weights0: [
            cs.emissive_total_wt,
            cs.light_total_wt,
            cs.hdri_total_wt,
            if scene.env.section_plane.is_some() { 1.0 } else { 0.0 },
        ],
        portal_info: [cs.portal_count, cs.portal_tri_off, cs.portal_cdf_off, 1],
        portal_misc: [cs.portal_total_area, 0.0, 0.0, 0.0],
    };

    let ca = cache.accum.as_ref().expect("cached accum present");
    let (_, _, _, bind_group) = cache.bind_group.as_ref().expect("cached bind group present");

    // Zero accumulation buffers before starting the progressive pass.
    let mut clr_enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("pt-clear-accum"),
    });
    clr_enc.clear_buffer(&ca.accum_rgba_buf, 0, None);
    clr_enc.clear_buffer(&ca.accum_state_buf, 0, None);
    ctx.queue.submit(Some(clr_enc.finish()));

    const TILE_MAX: u32 = 512;
    const SUB_BATCH_MAX: u32 = 4;
    let mut spp_done = 0u32;
    let mut preview_rgba = vec![[0.0f32; 4]; n_px];

    while spp_done < target_spp {
        if cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }
        if spp_done > 0 && finish_early.load(Ordering::Relaxed) {
            break;
        }
        let batch = chunk_spp.min(target_spp - spp_done);
        let mut rem = batch;
        let mut cur_s = spp_done;
        while rem > 0 {
            let sub_batch = rem.min(SUB_BATCH_MAX);
            let mut ty = 0u32;
            while ty < h {
                let th = TILE_MAX.min(h - ty);
                let mut tx = 0u32;
                while tx < w {
                    if cancel.load(Ordering::Relaxed) {
                        return Ok(None);
                    }
                    let tw = TILE_MAX.min(w - tx);
                    uniform_data.dims = [w, h, tx, ty];
                    uniform_data.tile_info = [tw, th, cur_s, max_depth];
                    uniform_data.portal_info[3] = sub_batch;
                    ctx.queue.write_buffer(&ca.uniform_buf, 0, bytemuck::bytes_of(&uniform_data));

                    let mut encoder = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("pt-tile-enc"),
                    });
                    {
                        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("pt-tile-pass"),
                            timestamp_writes: None,
                        });
                        cpass.set_pipeline(&ctx.pipeline);
                        cpass.set_bind_group(0, bind_group, &[]);
                        cpass.dispatch_workgroups(tw.div_ceil(8), th.div_ceil(8), 1);
                    }
                    ctx.queue.submit(Some(encoder.finish()));
                    ctx.device
                        .poll(wgpu::PollType::wait_indefinitely())
                        .map_err(|e| format!("wgpu poll error: {e}"))?;
                    tx += TILE_MAX;
                }
                ty += TILE_MAX;
            }
            cur_s += sub_batch;
            rem -= sub_batch;
        }
        spp_done += batch;

        // Read back accum_rgba (+ accum_state if adaptive) for progressive preview & early convergence exit
        let mut copy_enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pt-copy-preview"),
        });
        copy_enc.copy_buffer_to_buffer(&ca.accum_rgba_buf, 0, &ca.read_rgba_buf, 0, ca.accum_rgba_bytes);
        if config.adaptive_sampling {
            copy_enc.copy_buffer_to_buffer(&ca.accum_state_buf, 0, &ca.read_state_buf, 0, ca.accum_state_bytes);
        }
        ctx.queue.submit(Some(copy_enc.finish()));
        let slice = ca.read_rgba_buf.slice(..);
        let state_slice_p = ca.read_state_buf.slice(..);
        let (mtx, mrx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = mtx.send(r); });
        let (stx, srx) = std::sync::mpsc::channel();
        if config.adaptive_sampling {
            state_slice_p.map_async(wgpu::MapMode::Read, move |r| { let _ = stx.send(r); });
        }
        ctx.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| format!("wgpu poll preview error: {e}"))?;
        mrx.recv()
            .map_err(|e| format!("preview recv error: {e}"))?
            .map_err(|e| format!("preview map error: {e}"))?;
        let mut all_converged = config.adaptive_sampling;
        if config.adaptive_sampling {
            srx.recv()
                .map_err(|e| format!("preview state recv error: {e}"))?
                .map_err(|e| format!("preview state map error: {e}"))?;
            let mapped = slice.get_mapped_range().map_err(|e| format!("preview range error: {e}"))?;
            let state_mapped = state_slice_p.get_mapped_range().map_err(|e| format!("preview state range error: {e}"))?;
            let raw_f4: &[[f32; 4]] = bytemuck::cast_slice(&mapped);
            let st_f4: &[[f32; 4]] = bytemuck::cast_slice(&state_mapped);
            for i in 0..n_px {
                let sum = raw_f4[i];
                let st = st_f4[i * 3 + 2];
                let px_n = st[2].round().max(1.0);
                if st[3] <= 0.5 {
                    all_converged = false;
                }
                let inv = 1.0 / px_n;
                preview_rgba[i] = [sum[0] * inv, sum[1] * inv, sum[2] * inv, sum[3] * inv];
            }
        } else {
            let mapped = slice.get_mapped_range().map_err(|e| format!("preview range error: {e}"))?;
            let raw_f4: &[[f32; 4]] = bytemuck::cast_slice(&mapped);
            let inv = 1.0 / (spp_done.max(1) as f32);
            for (i, sum) in raw_f4.iter().take(n_px).enumerate() {
                preview_rgba[i] = [sum[0] * inv, sum[1] * inv, sum[2] * inv, sum[3] * inv];
            }
        }
        ca.read_rgba_buf.unmap();
        if config.adaptive_sampling {
            ca.read_state_buf.unmap();
        }

        on_progress(spp_done, target_spp, &preview_rgba);
        if all_converged {
            break;
        }
    }

    // Final readback of both accum_rgba and accum_state (exact per-pixel spp, albedo, normal, convergence)
    let mut final_enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("pt-copy-final"),
    });
    final_enc.copy_buffer_to_buffer(&ca.accum_rgba_buf, 0, &ca.read_rgba_buf, 0, ca.accum_rgba_bytes);
    final_enc.copy_buffer_to_buffer(&ca.accum_state_buf, 0, &ca.read_state_buf, 0, ca.accum_state_bytes);
    ctx.queue.submit(Some(final_enc.finish()));

    let rgba_slice = ca.read_rgba_buf.slice(..);
    let state_slice = ca.read_state_buf.slice(..);
    let (tx1, rx1) = std::sync::mpsc::channel();
    let (tx2, rx2) = std::sync::mpsc::channel();
    rgba_slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx1.send(r); });
    state_slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx2.send(r); });
    ctx.device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| format!("wgpu final poll error: {e}"))?;
    rx1.recv().map_err(|e| format!("{e}"))?.map_err(|e| format!("{e}"))?;
    rx2.recv().map_err(|e| format!("{e}"))?.map_err(|e| format!("{e}"))?;

    let mut rgba_linear = vec![[0.0f32; 4]; n_px];
    let mut albedo = vec![[0.0f32; 3]; n_px];
    let mut normal = vec![[0.0f32; 3]; n_px];
    let mut total_samples_traced = 0u64;
    let mut converged_pixels = 0u32;

    {
        let rgba_mapped = rgba_slice.get_mapped_range().map_err(|e| format!("final rgba range error: {e}"))?;
        let state_mapped = state_slice.get_mapped_range().map_err(|e| format!("final state range error: {e}"))?;
        let sums: &[[f32; 4]] = bytemuck::cast_slice(&rgba_mapped);
        let states: &[[f32; 4]] = bytemuck::cast_slice(&state_mapped);

        for i in 0..n_px {
            let alb_sum = states[i * 3];
            let nrm_sum = states[i * 3 + 1];
            let st = states[i * 3 + 2];
            let px_n = st[2].round().max(1.0) as u32;
            total_samples_traced += px_n as u64;
            if st[3] > 0.5 {
                converged_pixels += 1;
            }
            let inv = 1.0 / px_n as f32;
            let s = sums[i];
            rgba_linear[i] = [s[0] * inv, s[1] * inv, s[2] * inv, s[3] * inv];
            albedo[i] = [alb_sum[0] * inv, alb_sum[1] * inv, alb_sum[2] * inv];
            let nv = Vec3::new(nrm_sum[0], nrm_sum[1], nrm_sum[2]).normalize_or_zero();
            normal[i] = [nv.x, nv.y, nv.z];
        }
    }
    ca.read_rgba_buf.unmap();
    ca.read_state_buf.unmap();

    Ok(Some(StudioOutput {
        width: w,
        height: h,
        spp_done,
        total_samples_traced,
        converged_pixels,
        rgba_linear,
        albedo,
        normal,
        backend_used: "GPU (wgpu)",
    }))
}
