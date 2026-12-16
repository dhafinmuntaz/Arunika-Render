// Arunika Studio Progressive GPU Path Tracer (`wgpu 30` compute shader).
// Matches `crates/arunika-pathtracer/src/studio.rs` BVH, GGX VNDF + clearcoat + glass,
// RIS artificial lighting, HDRI / GeoSky MIS, volumetric fog, thin-lens DOF, and Welford adaptive sampling.

struct GpuParams {
    dims: vec4<u32>,            // [width, height, tile_x, tile_y]
    tile_info: vec4<u32>,       // [tile_w, tile_h, sample_index, max_depth]
    counts0: vec4<u32>,         // [node_count, tri_count, mat_count, light_count]
    counts1: vec4<u32>,         // [emissive_count, tex_count, sky_kind, env_w]
    counts2: vec4<u32>,         // [env_h, use_adaptive, min_adaptive_spp, root_idx]
    aux_offs: vec4<u32>,        // [env_pixels_off, hdri_marg_off, hdri_cond_off, ies_base_off]
    cdf_offs: vec4<u32>,        // [light_cdf_off, light_wt_off, emissive_cdf_off, emissive_wt_off]
    u32_offs: vec4<u32>,        // [emissive_tri_off, tex_desc_off, tex_pix_off, ortho_flag]
    cam_origin: vec4<f32>,      // [xyz, vfov_rad]
    cam_forward: vec4<f32>,     // [xyz, aspect]
    cam_right: vec4<f32>,       // [xyz, ortho_height]
    cam_up: vec4<f32>,          // [xyz, aperture_radius]
    cam_lens: vec4<f32>,        // [focal_distance, vertical_shift, noise_thresh, 0]
    sub_rect: vec4<f32>,        // [u0, v_bot, du, dv]
    sun_dir_has: vec4<f32>,     // [sun_dir.xyz, has_sun]
    sun_col_str: vec4<f32>,     // [sun_color.rgb, sun_strength]
    env_misc: vec4<f32>,        // [sun_angular_radius, env_intensity, sky_scale, exposure_gain]
    solid_sky: vec4<f32>,       // [solid_rgb, transparent_bg]
    geo_sun_col: vec4<f32>,     // [sun_rgb, geo_sun_vis_haze_scaled]
    fog0: vec4<f32>,            // [fog_enabled, fog_density, fog_height_falloff, fog_base_height]
    fog1: vec4<f32>,            // [fog_color.rgb, fog_mie_g]
    section_plane: vec4<f32>,   // [sp.x, sp.y, sp.z, sp.w]
    weights0: vec4<f32>,        // [emissive_total_wt, light_total_wt, hdri_total_wt, has_section_plane]
    portal_info: vec4<u32>,     // [portal_count, portal_tri_off, portal_cdf_off, batch_spp]
    portal_misc: vec4<f32>,     // [portal_total_area, 0, 0, 0]
}

struct GpuBvhNode {
    bmin: vec4<f32>,
    bmax: vec4<f32>,
    node_meta: vec4<i32>, // [left, right, first, count]
}

struct GpuTri {
    v0_area: vec4<f32>,
    e1_mat: vec4<f32>,
    e2_pad: vec4<f32>,
    n0_uv0x: vec4<f32>,
    n1_uv0y: vec4<f32>,
    n2_uv1x: vec4<f32>,
    geo_n_uv1y: vec4<f32>,
    tan_uv2x: vec4<f32>,
    bitan_uv2y: vec4<f32>,
    c0_c1x: vec4<f32>,
    c1yz_c2xy: vec4<f32>,
    c2z_pad: vec4<f32>,
}

struct GpuMaterial {
    albedo_rough: vec4<f32>,
    spec_tint_metal: vec4<f32>,
    pbr_scalars: vec4<f32>,     // [specular, clearcoat, opacity, transmission]
    opt_alpha: vec4<f32>,       // [ior, alpha_mask, bits(flags), normal_scale]
    emissive_ao: vec4<f32>,     // [emissive_color.rgb, emissive_intensity]
    uv_mat: vec4<f32>,          // [m00, m01, m10, m11]
    uv_off_ao: vec4<f32>,       // [ox, oy, ao_strength, 0]
    tex_ids: vec4<f32>,         // bits of [base_tex, normal_tex, metal_rough_tex, ao_tex] (-1 = none)
}

struct GpuLight {
    pos_kind: vec4<f32>,        // [pos.xyz, bits((kind & 7) | flags)]
    dir_power: vec4<f32>,       // [dir.xyz, power]
    right_range: vec4<f32>,     // [right.xyz, range]
    up_width: vec4<f32>,        // [up.xyz, width]
    col_height: vec4<f32>,      // [color.rgb, height]
    misc: vec4<f32>,            // [radius, inner_cos, outer_cos, bits(ies_idx_i32)]
}

@group(0) @binding(0) var<uniform> params: GpuParams;
@group(0) @binding(1) var<storage, read> bvh_nodes: array<GpuBvhNode>;
@group(0) @binding(2) var<storage, read> tris: array<GpuTri>;
@group(0) @binding(3) var<storage, read> materials: array<GpuMaterial>;
@group(0) @binding(4) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(5) var<storage, read> f32_aux: array<f32>;
@group(0) @binding(6) var<storage, read> u32_aux: array<u32>;
@group(0) @binding(7) var<storage, read_write> accum_rgba: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> accum_state: array<vec4<f32>>; // 3*i+0=alb, 3*i+1=nrm, 3*i+2=stats(mean,m2,n,conv)

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;
const FRAC_1_PI: f32 = 0.31830988618;
const FRAC_PI_2: f32 = 1.57079632679;
const FRAC_PI_4: f32 = 0.78539816339;

fn pcg_u32(state: ptr<function, u32>) -> u32 {
    let old = *state;
    *state = old * 747796405u + 2891336453u;
    let word = ((old >> ((old >> 28u) + 4u)) ^ old) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rng_f32(state: ptr<function, u32>) -> f32 {
    return f32(pcg_u32(state) >> 8u) * (1.0 / 16777216.0);
}

fn srgb_to_linear(s: f32) -> f32 {
    if (s <= 0.04045) {
        return s / 12.92;
    }
    return pow((s + 0.055) / 1.055, 2.4);
}

fn max_comp(v: vec3<f32>) -> f32 {
    return max(v.x, max(v.y, v.z));
}

fn normalize_or_zero(v: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    if (l2 > 1e-12) {
        return v * inverseSqrt(l2);
    }
    return vec3<f32>(0.0);
}

fn mat_flags(mat: GpuMaterial) -> u32 {
    return bitcast<u32>(mat.opt_alpha.z);
}

fn mat_base_has_alpha(mat: GpuMaterial) -> bool { return (mat_flags(mat) & 1u) != 0u; }
fn mat_is_ground(mat: GpuMaterial) -> bool { return (mat_flags(mat) & 2u) != 0u; }
fn mat_is_emissive(mat: GpuMaterial) -> bool { return (mat_flags(mat) & 4u) != 0u; }
fn mat_emissive_fixture_visible(mat: GpuMaterial) -> bool { return (mat_flags(mat) & 8u) != 0u; }
fn mat_is_unlit(mat: GpuMaterial) -> bool { return (mat_flags(mat) & 16u) != 0u; }
fn mat_cull_not_both(mat: GpuMaterial) -> bool { return (mat_flags(mat) & 32u) != 0u; }
fn mat_normal_flip_y(mat: GpuMaterial) -> bool { return (mat_flags(mat) & 64u) != 0u; }
fn mat_thin_walled(mat: GpuMaterial) -> bool { return (mat_flags(mat) & 128u) != 0u; }

fn apply_uv_transform(mat: GpuMaterial, uv: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(
        mat.uv_mat.x * uv.x + mat.uv_mat.y * uv.y + mat.uv_off_ao.x,
        mat.uv_mat.z * uv.x + mat.uv_mat.w * uv.y + mat.uv_off_ao.y,
    );
}

fn read_tex_px(pix_off: u32, x: u32, y: u32, w: u32, srgb: bool) -> vec4<f32> {
    let packed = u32_aux[pix_off + y * w + x];
    let r = f32(packed & 255u) / 255.0;
    let g = f32((packed >> 8u) & 255u) / 255.0;
    let b = f32((packed >> 16u) & 255u) / 255.0;
    let a = f32((packed >> 24u) & 255u) / 255.0;
    if (srgb) {
        return vec4<f32>(srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b), a);
    }
    return vec4<f32>(r, g, b, a);
}

fn sample_tex_bilinear(tex_idx: i32, uv: vec2<f32>, srgb: bool) -> vec4<f32> {
    let d_off = params.u32_offs.y + u32(tex_idx) * 4u;
    let pix_off = params.u32_offs.z + u32_aux[d_off];
    let w = u32_aux[d_off + 1u];
    let h = u32_aux[d_off + 2u];
    if (w == 0u || h == 0u) {
        return vec4<f32>(1.0);
    }
    let u = uv.x - floor(uv.x);
    let v = uv.y - floor(uv.y);
    let fx = u * f32(w) - 0.5;
    let fy = v * f32(h) - 0.5;
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let tx = clamp(fx - f32(x0), 0.0, 1.0);
    let ty = clamp(fy - f32(y0), 0.0, 1.0);
    let iw = i32(w);
    let ih = i32(h);
    let x0w = u32(((x0 % iw) + iw) % iw);
    let x1w = u32((((x0 + 1) % iw) + iw) % iw);
    let y0w = u32(((y0 % ih) + ih) % ih);
    let y1w = u32((((y0 + 1) % ih) + ih) % ih);

    let c00 = read_tex_px(pix_off, x0w, y0w, w, srgb);
    let c10 = read_tex_px(pix_off, x1w, y0w, w, srgb);
    let c01 = read_tex_px(pix_off, x0w, y1w, w, srgb);
    let c11 = read_tex_px(pix_off, x1w, y1w, w, srgb);
    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;
    return c00 * w00 + c10 * w10 + c01 * w01 + c11 * w11;
}

fn sample_base_rgba(mat: GpuMaterial, uv: vec2<f32>) -> vec4<f32> {
    let ti = bitcast<i32>(mat.tex_ids.x);
    if (ti < 0) {
        return vec4<f32>(mat.albedo_rough.xyz, 1.0);
    }
    let rgba = sample_tex_bilinear(ti, uv, true);
    return vec4<f32>(rgba.xyz * mat.albedo_rough.xyz, rgba.w);
}

struct HitInfo {
    valid: bool,
    t: f32,
    point: vec3<f32>,
    normal: vec3<f32>,
    geo_normal: vec3<f32>,
    tan: vec3<f32>,
    bitan: vec3<f32>,
    front_face: bool,
    uv: vec2<f32>,
    vcol: vec3<f32>,
    material: u32,
}

fn aabb_hit_dist(bmin: vec3<f32>, bmax: vec3<f32>, origin: vec3<f32>, inv_dir: vec3<f32>, tmin: f32, tmax: f32) -> f32 {
    let t0 = (bmin - origin) * inv_dir;
    let t1 = (bmax - origin) * inv_dir;
    let tmin_v = min(t0, t1);
    let tmax_v = max(t0, t1);
    let near = max(tmin, max(tmin_v.x, max(tmin_v.y, tmin_v.z)));
    let far = min(tmax, min(tmax_v.x, min(tmax_v.y, tmax_v.z)));
    if (far >= near) {
        return near;
    }
    return -1.0;
}

fn bvh_intersect(origin: vec3<f32>, dir: vec3<f32>, max_t: f32) -> HitInfo {
    var best: HitInfo;
    best.valid = false;
    best.t = max_t;
    if (params.counts0.x == 0u || params.counts0.y == 0u) {
        return best;
    }
    let inv_dir = vec3<f32>(
        select(1e12, 1.0 / dir.x, abs(dir.x) > 1e-12),
        select(1e12, 1.0 / dir.y, abs(dir.y) > 1e-12),
        select(1e12, 1.0 / dir.z, abs(dir.z) > 1e-12),
    );
    var best_t = max_t;
    var stack: array<u32, 64>;
    var sp: u32 = 0u;
    stack[0] = params.counts2.w;
    sp = 1u;

    while (sp > 0u) {
        sp = sp - 1u;
        let node = bvh_nodes[stack[sp]];
        if (aabb_hit_dist(node.bmin.xyz, node.bmax.xyz, origin, inv_dir, 1e-4, best_t) < 0.0) {
            continue;
        }
        if (node.node_meta.x < 0) {
            let first = u32(node.node_meta.z);
            let end = first + u32(node.node_meta.w);
            for (var ti = first; ti < end; ti = ti + 1u) {
                let tri = tris[ti];
                let e1 = tri.e1_mat.xyz;
                let e2 = tri.e2_pad.xyz;
                let p = cross(dir, e2);
                let det = dot(e1, p);
                if (abs(det) < 1e-9) {
                    continue;
                }
                let mat_idx = bitcast<u32>(tri.e1_mat.w);
                let mat = materials[mat_idx];
                if (mat_cull_not_both(mat) && det < 0.0) {
                    continue;
                }
                let inv = 1.0 / det;
                let tvec = origin - tri.v0_area.xyz;
                let bu = dot(tvec, p) * inv;
                if (bu < 0.0 || bu > 1.0) {
                    continue;
                }
                let q = cross(tvec, e1);
                let bv = dot(dir, q) * inv;
                if (bv < 0.0 || bu + bv > 1.0) {
                    continue;
                }
                let t = dot(e2, q) * inv;
                if (t <= 1e-4 || t >= best_t) {
                    continue;
                }
                let hit_pt = origin + dir * t;
                if (params.weights0.w > 0.5) {
                    let sp_v = params.section_plane;
                    if (sp_v.x * hit_pt.x + sp_v.y * hit_pt.y + sp_v.z * hit_pt.z + sp_v.w > 0.0) {
                        continue;
                    }
                }
                let bw = 1.0 - bu - bv;
                let uv0 = vec2<f32>(tri.n0_uv0x.w, tri.n1_uv0y.w);
                let uv1 = vec2<f32>(tri.n2_uv1x.w, tri.geo_n_uv1y.w);
                let uv2 = vec2<f32>(tri.tan_uv2x.w, tri.bitan_uv2y.w);
                let raw_uv = uv0 * bw + uv1 * bu + uv2 * bv;
                let uv = apply_uv_transform(mat, raw_uv);
                if (mat_base_has_alpha(mat) || mat.opt_alpha.y > 0.0) {
                    let cutoff = select(0.5, mat.opt_alpha.y, mat.opt_alpha.y > 0.0);
                    let a_s = sample_base_rgba(mat, uv).w;
                    if (a_s < cutoff) {
                        continue;
                    }
                }
                best_t = t;
                let tri_geo_n = tri.geo_n_uv1y.xyz;
                let front_face = dot(tri_geo_n, dir) < 0.0;
                var n = normalize_or_zero(tri.n0_uv0x.xyz * bw + tri.n1_uv0y.xyz * bu + tri.n2_uv1x.xyz * bv);
                if (dot(n, n) < 0.5) {
                    n = tri_geo_n;
                }
                let geo_n = select(-tri_geo_n, tri_geo_n, front_face);
                if (dot(n, geo_n) < 0.0) {
                    n = -n;
                }
                let c0 = tri.c0_c1x.xyz;
                let c1 = vec3<f32>(tri.c0_c1x.w, tri.c1yz_c2xy.x, tri.c1yz_c2xy.y);
                let c2 = vec3<f32>(tri.c1yz_c2xy.z, tri.c1yz_c2xy.w, tri.c2z_pad.x);
                best.valid = true;
                best.t = t;
                best.point = hit_pt;
                best.normal = n;
                best.geo_normal = geo_n;
                best.tan = tri.tan_uv2x.xyz;
                best.bitan = tri.bitan_uv2y.xyz;
                best.front_face = front_face;
                best.uv = uv;
                best.vcol = c0 * bw + c1 * bu + c2 * bv;
                best.material = mat_idx;
            }
        } else {
            let l = u32(node.node_meta.x);
            let r = u32(node.node_meta.y);
            let dl = aabb_hit_dist(bvh_nodes[l].bmin.xyz, bvh_nodes[l].bmax.xyz, origin, inv_dir, 1e-4, best_t);
            let dr = aabb_hit_dist(bvh_nodes[r].bmin.xyz, bvh_nodes[r].bmax.xyz, origin, inv_dir, 1e-4, best_t);
            if (dl >= 0.0 && dr >= 0.0) {
                if (sp + 2u <= 64u) {
                    if (dl < dr) {
                        stack[sp] = r;
                        stack[sp + 1u] = l;
                    } else {
                        stack[sp] = l;
                        stack[sp + 1u] = r;
                    }
                    sp = sp + 2u;
                }
            } else if (dl >= 0.0) {
                if (sp < 64u) {
                    stack[sp] = l;
                    sp = sp + 1u;
                }
            } else if (dr >= 0.0) {
                if (sp < 64u) {
                    stack[sp] = r;
                    sp = sp + 1u;
                }
            }
        }
    }
    return best;
}

struct Onb {
    t: vec3<f32>,
    b: vec3<f32>,
}

fn build_onb(n: vec3<f32>) -> Onb {
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.999);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return Onb(t, b);
}

fn cosine_hemisphere(n: vec3<f32>, rng: ptr<function, u32>) -> vec3<f32> {
    let u1 = rng_f32(rng);
    let u2 = rng_f32(rng);
    let r = sqrt(u1);
    let phi = TAU * u2;
    let x = r * cos(phi);
    let y = r * sin(phi);
    let z = sqrt(max(1.0 - u1, 0.0));
    let onb = build_onb(n);
    return normalize(onb.t * x + onb.b * y + n * z);
}

fn random_in_unit_sphere(rng: ptr<function, u32>) -> vec3<f32> {
    let z = 1.0 - 2.0 * rng_f32(rng);
    let r = sqrt(max(1.0 - z * z, 0.0));
    let phi = TAU * rng_f32(rng);
    let rad = pow(max(rng_f32(rng), 1e-6), 1.0 / 3.0);
    return vec3<f32>(r * cos(phi) * rad, r * sin(phi) * rad, z * rad);
}

fn refract_ray(uv: vec3<f32>, n: vec3<f32>, eta: f32) -> vec4<f32> {
    let cos_t = min(dot(-uv, n), 1.0);
    let sin2_t = eta * eta * (1.0 - cos_t * cos_t);
    if (sin2_t > 1.0) {
        return vec4<f32>(0.0, 0.0, 0.0, -1.0);
    }
    let r_out_perp = eta * (uv + cos_t * n);
    let r_out_para = -sqrt(max(1.0 - dot(r_out_perp, r_out_perp), 0.0)) * n;
    return vec4<f32>(normalize(r_out_perp + r_out_para), 1.0);
}

fn schlick_f32(cos_t: f32, f0: f32) -> f32 {
    let c = pow(1.0 - clamp(cos_t, 0.0, 1.0), 5.0);
    return f0 + (1.0 - f0) * c;
}

fn schlick_vec3(cos_t: f32, f0: vec3<f32>) -> vec3<f32> {
    let c = pow(1.0 - clamp(cos_t, 0.0, 1.0), 5.0);
    return f0 + (vec3<f32>(1.0) - f0) * c;
}

fn power_heuristic(pdf_a: f32, pdf_b: f32) -> f32 {
    let a2 = pdf_a * pdf_a;
    let b2 = pdf_b * pdf_b;
    let denom = a2 + b2;
    if (denom > 1e-12) {
        return a2 / denom;
    }
    return 0.0;
}

fn ggx_d(ndoth: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-8);
}

fn smith_g1_ggx(ndotx: f32, alpha: f32) -> f32 {
    let nx = clamp(ndotx, 0.0, 1.0);
    let a2 = alpha * alpha;
    let denom = nx + sqrt(max(a2 + (1.0 - a2) * nx * nx, 0.0));
    return clamp(2.0 * nx / max(denom, 1e-6), 0.0, 1.0);
}

fn smith_g2_ggx(ndotl: f32, ndotv: f32, alpha: f32) -> f32 {
    let nl = clamp(ndotl, 0.0, 1.0);
    let nv = clamp(ndotv, 0.0, 1.0);
    let a2 = alpha * alpha;
    let gl = nv * sqrt(max(a2 + (1.0 - a2) * nl * nl, 0.0));
    let gv = nl * sqrt(max(a2 + (1.0 - a2) * nv * nv, 0.0));
    return clamp(2.0 * nl * nv / max(gl + gv, 1e-6), 0.0, 1.0);
}

fn sample_ggx_vndf(n: vec3<f32>, wo: vec3<f32>, alpha: f32, u1: f32, u2: f32) -> vec3<f32> {
    let onb = build_onb(n);
    let t = onb.t;
    let b = onb.b;
    let wo_local = normalize(vec3<f32>(dot(t, wo), dot(b, wo), max(dot(n, wo), 1e-4)));
    let vh = normalize(vec3<f32>(alpha * wo_local.x, alpha * wo_local.y, wo_local.z));
    let lensq = vh.x * vh.x + vh.y * vh.y;
    let t1 = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(-vh.y, vh.x, 0.0) / sqrt(lensq), lensq > 1e-7);
    let t2 = cross(vh, t1);
    let r = sqrt(clamp(u1, 0.0, 0.99999));
    let phi = TAU * u2;
    let t_p1 = r * cos(phi);
    var t_p2 = r * sin(phi);
    let s = 0.5 * (1.0 + vh.z);
    t_p2 = (1.0 - s) * sqrt(max(1.0 - t_p1 * t_p1, 0.0)) + s * t_p2;
    let nh = t1 * t_p1 + t2 * t_p2 + vh * sqrt(max(1.0 - t_p1 * t_p1 - t_p2 * t_p2, 0.0));
    let h_local = normalize_or_zero(vec3<f32>(alpha * nh.x, alpha * nh.y, max(nh.z, 0.0)));
    return normalize_or_zero(t * h_local.x + b * h_local.y + n * h_local.z);
}

fn sample_shading_normal(mat: GpuMaterial, hit: HitInfo) -> vec3<f32> {
    let ni = bitcast<i32>(mat.tex_ids.y);
    if (ni < 0) {
        return hit.normal;
    }
    let nrm = sample_tex_bilinear(ni, hit.uv, false);
    let n = hit.normal;
    var t = normalize_or_zero(hit.tan - n * dot(n, hit.tan));
    if (dot(t, t) < 0.25) {
        t = build_onb(n).t;
    }
    var b = normalize_or_zero(cross(n, t));
    if (dot(b, hit.bitan) > 0.0) {
        b = -b;
    }
    let tx = (nrm.x * 2.0 - 1.0) * mat.opt_alpha.w;
    let ty_raw = select(nrm.y * 2.0 - 1.0, -(nrm.y * 2.0 - 1.0), mat_normal_flip_y(mat));
    let ty = ty_raw * mat.opt_alpha.w;
    let tz = max(nrm.z * 2.0 - 1.0, 0.05);
    var perturbed = normalize_or_zero(t * tx + b * ty + n * tz);
    if (dot(perturbed, perturbed) < 0.5) {
        return n;
    }
    let dg = dot(perturbed, hit.geo_normal);
    if (dg < 0.05) {
        perturbed = normalize_or_zero(perturbed - hit.geo_normal * (dg - 0.05));
    }
    return perturbed;
}

fn sample_metal_rough_ao(mat: GpuMaterial, uv: vec2<f32>) -> vec3<f32> {
    var rough = mat.albedo_rough.w;
    var metallic = mat.spec_tint_metal.w;
    let mri = bitcast<i32>(mat.tex_ids.z);
    if (mri >= 0) {
        let mr = sample_tex_bilinear(mri, uv, false);
        rough = rough * mr.y;
        metallic = metallic * mr.z;
    }
    var ao = 1.0;
    let aoi = bitcast<i32>(mat.tex_ids.w);
    if (aoi >= 0) {
        let ap = sample_tex_bilinear(aoi, uv, false);
        ao = 1.0 - clamp(mat.uv_off_ao.z, 0.0, 1.0) * (1.0 - clamp(ap.x, 0.0, 1.0));
    }
    return vec3<f32>(clamp(rough, 0.005, 1.0), clamp(metallic, 0.0, 1.0), clamp(ao, 0.0, 1.0));
}

fn eval_env_pixel(idx: u32) -> vec3<f32> {
    let base = params.aux_offs.x + idx * 3u;
    return vec3<f32>(f32_aux[base], f32_aux[base + 1u], f32_aux[base + 2u]);
}

fn eval_sky(dir: vec3<f32>) -> vec3<f32> {
    var base = vec3<f32>(0.3);
    if (params.counts1.z == 0u) {
        base = params.solid_sky.xyz;
    } else {
        let ew = params.counts1.w;
        let eh = params.counts2.x;
        if (ew > 0u && eh > 0u) {
            let lon = atan2(dir.x, dir.z);
            let lat = asin(clamp(dir.y, -1.0, 1.0));
            let u_raw = lon / TAU + 0.5;
            let u = u_raw - floor(u_raw);
            let v = clamp(0.5 - lat / PI, 0.0, 1.0);
            let fw = f32(ew);
            let fh = f32(eh);
            let fx = u * fw - 0.5;
            let fy = clamp(v * fh - 0.5, 0.0, max(fh - 1.0, 0.0));
            let x0 = i32(floor(fx));
            let y0 = i32(floor(fy));
            let tx = clamp(fx - f32(x0), 0.0, 1.0);
            let ty = clamp(fy - f32(y0), 0.0, 1.0);
            let iw = i32(ew);
            let x0w = u32(((x0 % iw) + iw) % iw);
            let x1w = u32((((x0 + 1) % iw) + iw) % iw);
            let y0w = u32(clamp(y0, 0, i32(eh) - 1));
            let y1w = u32(clamp(y0 + 1, 0, i32(eh) - 1));
            let p00 = eval_env_pixel(y0w * ew + x0w);
            let p10 = eval_env_pixel(y0w * ew + x1w);
            let p01 = eval_env_pixel(y1w * ew + x0w);
            let p11 = eval_env_pixel(y1w * ew + x1w);
            base = p00 * ((1.0 - tx) * (1.0 - ty))
                 + p10 * (tx * (1.0 - ty))
                 + p01 * ((1.0 - tx) * ty)
                 + p11 * (tx * ty);
            if (params.counts1.z == 1u && params.geo_sun_col.w > 0.0 && params.sun_dir_has.w > 0.5) {
                let d = max(dot(dir, params.sun_dir_has.xyz), 0.0);
                let disc = smoothstep(0.99975, 0.99994, d) * 14.0 * params.geo_sun_col.w;
                base = base + params.geo_sun_col.xyz * disc;
            }
        }
    }
    return base * (params.env_misc.y * params.env_misc.z);
}

fn eval_surface_brdf_and_pdf(
    n: vec3<f32>,
    wo: vec3<f32>,
    wi: vec3<f32>,
    albedo: vec3<f32>,
    rough: f32,
    metallic: f32,
    specular: f32,
    specular_tint: vec3<f32>,
    clearcoat: f32,
) -> vec4<f32> {
    let ndotl = max(dot(n, wi), 0.0);
    let ndotv = max(dot(n, wo), 1e-4);
    if (ndotl <= 0.0) {
        return vec4<f32>(0.0);
    }
    let h = normalize_or_zero(wo + wi);
    let ndoth = max(dot(n, h), 0.0);
    let vdoth = max(dot(wo, h), 0.0);

    let dielectric_f0 = vec3<f32>(clamp(0.08 * specular, 0.01, 0.16)) * specular_tint;
    let f0 = mix(dielectric_f0, albedo, metallic);
    let f_spec = schlick_vec3(vdoth, f0);
    let alpha = max(rough * rough, 0.004);
    let d = ggx_d(ndoth, alpha);
    let g2 = smith_g2_ggx(ndotl, ndotv, alpha);
    let g1v = smith_g1_ggx(ndotv, alpha);
    let brdf_spec = f_spec * (d * g2 / max(4.0 * ndotl * ndotv, 1e-4));
    let pdf_spec = (d * g1v) / max(4.0 * ndotv, 1e-4);

    let coat_weight = select(0.0, clamp(clearcoat, 0.0, 1.0), clearcoat > 0.02);
    var brdf_coat = vec3<f32>(0.0);
    var coat_f = 0.0;
    var pdf_coat = 0.0;
    if (coat_weight > 0.0) {
        coat_f = schlick_f32(vdoth, 0.04) * coat_weight;
        let c_alpha = 0.025;
        let cd = ggx_d(ndoth, c_alpha);
        let cg2 = smith_g2_ggx(ndotl, ndotv, c_alpha);
        let cg1v = smith_g1_ggx(ndotv, c_alpha);
        brdf_coat = vec3<f32>(coat_f * cd * cg2 / max(4.0 * ndotl * ndotv, 1e-4));
        pdf_coat = (cd * cg1v) / max(4.0 * ndotv, 1e-4);
    }

    let kd = (vec3<f32>(1.0) - f_spec) * (1.0 - metallic) * (1.0 - coat_f);
    let brdf_diff = kd * albedo * FRAC_1_PI;
    let pdf_diff = ndotl * FRAC_1_PI;

    let coat_prob = select(0.0, clamp(schlick_f32(ndotv, 0.04) * coat_weight, 0.0, 0.9), coat_weight > 0.0);
    let spec_prob = clamp(metallic + (1.0 - metallic) * schlick_f32(ndotv, clamp(0.08 * specular, 0.01, 0.16)), 0.05, 0.98);
    let w_coat = coat_prob;
    let w_spec = (1.0 - coat_prob) * spec_prob;
    let w_diff = (1.0 - coat_prob) * (1.0 - spec_prob);

    let brdf_total = (brdf_diff + brdf_spec * (1.0 - coat_f)) + brdf_coat;
    let pdf_total = w_coat * pdf_coat + w_spec * pdf_spec + w_diff * pdf_diff;
    return vec4<f32>(brdf_total, max(pdf_total, 1e-5));
}

fn light_kind(l: GpuLight) -> u32 { return bitcast<u32>(l.pos_kind.w) & 7u; }
fn light_cast_shadow(l: GpuLight) -> bool { return (bitcast<u32>(l.pos_kind.w) & 8u) != 0u; }
fn light_only(l: GpuLight) -> bool { return (bitcast<u32>(l.pos_kind.w) & 16u) != 0u; }
fn light_ies_idx(l: GpuLight) -> i32 { return bitcast<i32>(l.misc.w); }

struct AnalyticLightHit {
    valid: bool,
    t: f32,
    radiance: vec3<f32>,
    pdf_nee: f32,
}

fn intersect_analytic_lights(origin: vec3<f32>, dir: vec3<f32>, max_t: f32) -> AnalyticLightHit {
    var best_t = max_t;
    var best: AnalyticLightHit;
    best.valid = false;
    let lc = params.counts0.w;
    for (var i = 0u; i < lc; i = i + 1u) {
        let light = lights[i];
        if (light_only(light) || light.dir_power.w <= 0.0) {
            continue;
        }
        let kind = light_kind(light);
        let lpos = light.pos_kind.xyz;
        let ldir = light.dir_power.xyz;
        let power = light.dir_power.w;
        let range = light.right_range.w;
        let rad = light.misc.x;
        if (kind == 2u || kind == 3u) {
            let denom = dot(dir, ldir);
            if (denom >= -1e-4) { continue; }
            let t = dot(lpos - origin, ldir) / denom;
            if (t <= 1e-3 || t >= best_t || t > range * 2.0) { continue; }
            let p = origin + dir * t;
            let rel = p - lpos;
            let dx = dot(rel, light.right_range.xyz);
            let dy = dot(rel, light.up_width.xyz);
            if (abs(dx) <= light.up_width.w * 0.5 && abs(dy) <= light.col_height.w * 0.5) {
                let area = max(light.up_width.w * light.col_height.w, 0.01);
                let cos_emit = max(-denom, 1e-4);
                best_t = t;
                best.valid = true;
                best.t = t;
                best.radiance = light.col_height.xyz * min(power / area, 35.0);
                best.pdf_nee = (t * t) / (area * cos_emit);
            }
        } else if (kind == 4u || kind == 1u) {
            let denom = dot(dir, ldir);
            if (denom >= -1e-4) { continue; }
            let t = dot(lpos - origin, ldir) / denom;
            if (t <= 1e-3 || t >= best_t || t > range * 2.0) { continue; }
            let cos_emit = -denom;
            if (kind == 1u && cos_emit < light.misc.z) { continue; }
            let p = origin + dir * t;
            let r = max(rad, 0.03);
            let dp = p - lpos;
            if (dot(dp, dp) <= r * r) {
                let area = max(PI * r * r, 0.005);
                best_t = t;
                best.valid = true;
                best.t = t;
                best.radiance = light.col_height.xyz * min(power / area, 35.0);
                best.pdf_nee = (t * t) / (area * max(cos_emit, 1e-4));
            }
        } else {
            let r = clamp(rad, 0.03, 0.25);
            let oc = origin - lpos;
            let b = dot(oc, dir);
            let c = dot(oc, oc) - r * r;
            let disc = b * b - c;
            if (disc <= 0.0) { continue; }
            let t = -b - sqrt(disc);
            if (t <= 1e-3 || t >= best_t || t > range * 2.0) { continue; }
            let area = max(PI * r * r, 0.005);
            best_t = t;
            best.valid = true;
            best.t = t;
            best.radiance = light.col_height.xyz * min(power / (4.0 * area), 35.0);
            best.pdf_nee = (t * t) / area;
        }
    }
    return best;
}

fn shadow_transmittance(origin_in: vec3<f32>, dir: vec3<f32>, max_dist: f32) -> f32 {
    var t_remain = max_dist;
    var o = origin_in;
    var trans = 1.0;
    for (var s = 0u; s < 8u; s = s + 1u) {
        let hit = bvh_intersect(o, dir, t_remain);
        if (!hit.valid) {
            return trans;
        }
        let mat = materials[hit.material];
        if (mat_is_emissive(mat) && !mat_emissive_fixture_visible(mat)) {
            let step = hit.t + 1e-3;
            if (step >= t_remain) { return trans; }
            t_remain = t_remain - step;
            o = hit.point + dir * 1e-3;
            continue;
        }
        let tr_val = mat.pbr_scalars.w;
        let opac = mat.pbr_scalars.z;
        var pass_t = 0.0;
        if (tr_val > 0.01) {
            pass_t = max(tr_val * 0.85, 1.0 - opac);
        } else if (opac < 0.99) {
            pass_t = 1.0 - opac;
        }
        if (pass_t <= 0.02) {
            return 0.0;
        }
        trans = trans * pass_t;
        if (trans < 0.02) {
            return 0.0;
        }
        let step = hit.t + 1e-3;
        if (step >= t_remain) {
            return trans;
        }
        t_remain = t_remain - step;
        o = hit.point + dir * 1e-3;
    }
    return trans;
}

fn eval_ies_lut(ies_idx: i32, emit_dir: vec3<f32>, light_dir: vec3<f32>) -> f32 {
    let d = normalize_or_zero(light_dir);
    if (dot(d, d) < 0.5) {
        return 1.0;
    }
    let cos_t = clamp(dot(emit_dir, d), -1.0, 1.0);
    let theta_deg = clamp(acos(cos_t) * (180.0 / PI), 0.0, 180.0);
    let f = clamp(theta_deg * 0.5, 0.0, 90.0);
    let i0 = min(u32(floor(f)), 90u);
    let i1 = min(i0 + 1u, 90u);
    let t = f - f32(i0);
    let base = params.aux_offs.w + u32(ies_idx) * 91u;
    return clamp(f32_aux[base + i0] * (1.0 - t) + f32_aux[base + i1] * t, 0.0, 4.0);
}

fn partition_f32(off: u32, count: u32, key: f32) -> u32 {
    var lo = 0u;
    var hi = count;
    while (lo < hi) {
        let mid = (lo + hi) >> 1u;
        if (f32_aux[off + mid] < key) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return min(lo, count - 1u);
}

struct LightEvalSample {
    valid: bool,
    unshadowed: vec3<f32>,
    ldir: vec3<f32>,
    dist: f32,
    cast_shadow: bool,
}

fn eval_artificial_light_sample(
    light: GpuLight,
    origin: vec3<f32>,
    n_shad: vec3<f32>,
    wo: vec3<f32>,
    albedo: vec3<f32>,
    rough: f32,
    metallic: f32,
    mat: GpuMaterial,
    rng: ptr<function, u32>,
) -> LightEvalSample {
    var res: LightEvalSample;
    res.valid = false;
    let power = light.dir_power.w;
    if (power <= 0.0) { return res; }
    let kind = light_kind(light);
    var sample_pos = light.pos_kind.xyz;
    var area = 0.01;
    if (kind == 2u || kind == 3u) {
        let rx = (rng_f32(rng) - 0.5) * light.up_width.w;
        let ry = (rng_f32(rng) - 0.5) * light.col_height.w;
        sample_pos = sample_pos + light.right_range.xyz * rx + light.up_width.xyz * ry;
        area = max(light.up_width.w * light.col_height.w, 0.01);
    } else if (kind == 4u) {
        let a = rng_f32(rng) * TAU;
        let rad = max(light.misc.x, 0.03);
        let r = sqrt(rng_f32(rng)) * rad;
        sample_pos = sample_pos + light.right_range.xyz * (cos(a) * r) + light.up_width.xyz * (sin(a) * r);
        area = max(PI * rad * rad, 0.005);
    } else {
        let rad = clamp(light.misc.x, 0.03, 0.65);
        sample_pos = sample_pos + random_in_unit_sphere(rng) * rad;
        area = max(PI * rad * rad, 0.005);
    }
    let to_light = sample_pos - origin;
    let dist2 = dot(to_light, to_light);
    if (dist2 < 1e-5) { return res; }
    let dist = sqrt(dist2);
    let range = light.right_range.w;
    if (dist > range) { return res; }
    let ldir = to_light / dist;
    let ndotl = dot(n_shad, ldir);
    if (ndotl <= 0.0) { return res; }

    var atten = 1.0 / (dist2 + 0.08);
    let rf = dist / max(range, 0.1);
    let r_frac = rf * rf * rf * rf;
    let r_edge = max(1.0 - r_frac, 0.0);
    atten = atten * (r_edge * r_edge);

    let cos_emit = dot(-ldir, light.dir_power.xyz);
    let ies_idx = light_ies_idx(light);
    if (kind == 1u) {
        if (ies_idx < 0 && cos_emit <= light.misc.z) { return res; }
        if (ies_idx < 0) {
            let t = clamp((cos_emit - light.misc.z) / max(light.misc.y - light.misc.z, 1e-4), 0.0, 1.0);
            atten = atten * (t * t * (3.0 - 2.0 * t));
        }
    } else if (kind == 2u || kind == 3u || kind == 4u) {
        if (cos_emit <= 0.0) { return res; }
        atten = atten * cos_emit;
    }
    if (ies_idx >= 0) {
        let ies = eval_ies_lut(ies_idx, -ldir, light.dir_power.xyz);
        if (ies <= 1e-5) { return res; }
        atten = atten * ies;
    }

    let bp = eval_surface_brdf_and_pdf(
        n_shad, wo, ldir, albedo, rough, metallic,
        mat.pbr_scalars.x, mat.spec_tint_metal.xyz, mat.pbr_scalars.y,
    );
    var mis_w = 1.0;
    if (!light_only(light)) {
        let pdf_nee = select(dist2 / area, dist2 / (area * max(cos_emit, 1e-4)), kind != 0u);
        mis_w = power_heuristic(pdf_nee, bp.w);
    }
    res.valid = true;
    res.unshadowed = bp.xyz * light.col_height.xyz * (power * ndotl * atten * mis_w);
    res.ldir = ldir;
    res.dist = dist;
    res.cast_shadow = light_cast_shadow(light);
    return res;
}

fn clamp_bounce_contrib(v: vec3<f32>, depth: u32) -> vec3<f32> {
    let limit = select(8.0, 30.0, depth == 0u);
    let m = max_comp(v);
    if (m > limit) {
        return v * (limit / m);
    }
    return v;
}

fn eval_portal_pdf(origin: vec3<f32>, dir: vec3<f32>) -> f32 {
    let pc = params.portal_info.x;
    let total_area = params.portal_misc.x;
    if (pc == 0u || total_area <= 0.0) {
        return 0.0;
    }
    var pdf_sum = 0.0;
    for (var i = 0u; i < pc; i = i + 1u) {
        let ti = u32_aux[params.portal_info.y + i];
        let tri = tris[ti];
        let e1 = tri.e1_mat.xyz;
        let e2 = tri.e2_pad.xyz;
        let h = cross(dir, e2);
        let a = dot(e1, h);
        if (abs(a) < 1e-8) {
            continue;
        }
        let f = 1.0 / a;
        let s = origin - tri.v0_area.xyz;
        let u = f * dot(s, h);
        if (u < 0.0 || u > 1.0) {
            continue;
        }
        let q = cross(s, e1);
        let v = f * dot(dir, q);
        if (v < 0.0 || u + v > 1.0) {
            continue;
        }
        let t = f * dot(e2, q);
        if (t > 1e-3) {
            let cos_p = max(abs(dot(dir, tri.geo_n_uv1y.xyz)), 1e-4);
            pdf_sum = pdf_sum + (t * t) / (total_area * cos_p);
        }
    }
    return pdf_sum;
}

fn eval_env_pdf(dir: vec3<f32>) -> f32 {
    let ew = params.counts1.w;
    let eh = params.counts2.x;
    let lon = atan2(dir.x, dir.z);
    let lat = asin(clamp(dir.y, -1.0, 1.0));
    let u_raw = lon / TAU + 0.5;
    let uu = u_raw - floor(u_raw);
    let vv = clamp(0.5 - lat / PI, 0.0, 0.999999);
    let hx = min(u32(uu * f32(ew)), ew - 1u);
    let hy = min(u32(vv * f32(eh)), eh - 1u);
    let hrgb = eval_env_pixel(hy * ew + hx);
    let lum = max(0.2126 * hrgb.x + 0.7152 * hrgb.y + 0.0722 * hrgb.z, 1e-5);
    return max((lum / params.weights0.z) * f32(ew * eh) / (2.0 * PI * PI), 1e-6);
}

fn sample_direct_lighting(
    hit: HitInfo,
    n_shad: vec3<f32>,
    wo: vec3<f32>,
    albedo: vec3<f32>,
    rough: f32,
    metallic: f32,
    mat: GpuMaterial,
    rng: ptr<function, u32>,
) -> vec3<f32> {
    var direct = vec3<f32>(0.0);
    let origin = hit.point + hit.geo_normal * 1e-3;

    // 1. Directional Sun
    if (params.sun_dir_has.w > 0.5 && params.sun_col_str.w > 0.0) {
        let ang_r = clamp(params.env_misc.x, 0.002, 0.25);
        let jittered = normalize(params.sun_dir_has.xyz + random_in_unit_sphere(rng) * ang_r);
        let ndotl = dot(n_shad, jittered);
        if (ndotl > 0.0) {
            let vis = shadow_transmittance(origin, jittered, 1e4);
            if (vis > 0.0) {
                let bp = eval_surface_brdf_and_pdf(
                    n_shad, wo, jittered, albedo, rough, metallic,
                    mat.pbr_scalars.x, mat.spec_tint_metal.xyz, mat.pbr_scalars.y,
                );
                direct = direct + bp.xyz * params.sun_col_str.xyz * (params.sun_col_str.w * ndotl * vis);
            }
        }
    }

    // 1b. Importance-sampled Environment (GeoSky & HDRI) + Window Portal NEE + MIS
    if ((params.counts1.z == 1u || params.counts1.z == 2u) && params.weights0.z > 0.0) {
        let ew = params.counts1.w;
        let eh = params.counts2.x;
        let has_portals = params.portal_info.x > 0u && params.portal_misc.x > 0.0;
        let use_portal = has_portals && (rng_f32(rng) < 0.5);
        var has_dir = false;
        var wi = vec3<f32>(0.0);
        var pdf_env_comb = 0.0;

        if (use_portal) {
            let pick = rng_f32(rng);
            let pi = partition_f32(params.portal_info.z, params.portal_info.x, pick);
            let p_ti = u32_aux[params.portal_info.y + pi];
            let ptri = tris[p_ti];
            let su = sqrt(rng_f32(rng));
            let b0 = 1.0 - su;
            let b1 = rng_f32(rng) * su;
            let b2 = max(1.0 - b0 - b1, 0.0);
            let ppos = ptri.v0_area.xyz + ptri.e1_mat.xyz * b1 + ptri.e2_pad.xyz * b2;
            let to_p = ppos - origin;
            let dist2 = dot(to_p, to_p);
            if (dist2 > 1e-4) {
                wi = to_p / sqrt(dist2);
                let cos_p = max(abs(dot(wi, ptri.geo_n_uv1y.xyz)), 1e-4);
                let pdf_portal = max(eval_portal_pdf(origin, wi), dist2 / (params.portal_misc.x * cos_p));
                let pdf_e = eval_env_pdf(wi);
                pdf_env_comb = 0.5 * pdf_e + 0.5 * pdf_portal;
                has_dir = true;
            }
        } else {
            let u1 = rng_f32(rng);
            let u2 = rng_f32(rng);
            let jx = clamp(rng_f32(rng), 0.0, 0.9999);
            let jy = clamp(rng_f32(rng), 0.0, 0.9999);
            let y = partition_f32(params.aux_offs.y, eh, u1);
            let x = partition_f32(params.aux_offs.z + y * ew, ew, u2);
            let u = (f32(x) + jx) / f32(ew);
            let v = (f32(y) + jy) / f32(eh);
            let lon = (u - 0.5) * TAU;
            let lat = (0.5 - v) * PI;
            let cos_lat = cos(lat);
            wi = normalize(vec3<f32>(cos_lat * sin(lon), sin(lat), cos_lat * cos(lon)));
            let px_rgb = eval_env_pixel(y * ew + x);
            let lum = max(0.2126 * px_rgb.x + 0.7152 * px_rgb.y + 0.0722 * px_rgb.z, 1e-5);
            let pdf_e = max((lum / params.weights0.z) * f32(ew * eh) / (2.0 * PI * PI), 1e-6);
            pdf_env_comb = select(pdf_e, 0.5 * pdf_e + 0.5 * eval_portal_pdf(origin, wi), has_portals);
            has_dir = true;
        }

        if (has_dir) {
            let ndotl = dot(n_shad, wi);
            if (ndotl > 1e-4 && pdf_env_comb > 1e-6) {
                let vis = shadow_transmittance(origin, wi, 1e4);
                if (vis > 0.0) {
                    let sky = eval_sky(wi);
                    let bp = eval_surface_brdf_and_pdf(
                        n_shad, wo, wi, albedo, rough, metallic,
                        mat.pbr_scalars.x, mat.spec_tint_metal.xyz, mat.pbr_scalars.y,
                    );
                    let mis_w = power_heuristic(pdf_env_comb, bp.w);
                    let contrib = bp.xyz * sky * (ndotl * vis * mis_w / pdf_env_comb);
                    direct = direct + min(contrib, vec3<f32>(25.0));
                }
            }
        }
    }

    // 2. Artificial lights: exact loop when <=4, M=4 RIS when >4
    let lc = params.counts0.w;
    if (lc <= 4u) {
        for (var i = 0u; i < lc; i = i + 1u) {
            let s = eval_artificial_light_sample(lights[i], origin, n_shad, wo, albedo, rough, metallic, mat, rng);
            if (!s.valid) { continue; }
            var vis = 1.0;
            if (s.cast_shadow) {
                vis = shadow_transmittance(origin, s.ldir, max(s.dist - 2e-3, 1e-3));
            }
            if (vis > 0.0) {
                direct = direct + s.unshadowed * vis;
            }
        }
    } else if (params.weights0.y > 0.0) {
        var w_sum = 0.0;
        var has_sel = false;
        var sel: LightEvalSample;
        var sel_p_hat = 0.0;
        for (var k = 0u; k < 4u; k = k + 1u) {
            let pick = rng_f32(rng);
            let li = partition_f32(params.cdf_offs.x, lc, pick);
            let p_src = max(f32_aux[params.cdf_offs.y + li] / params.weights0.y, 1e-6);
            let cand = eval_artificial_light_sample(lights[li], origin, n_shad, wo, albedo, rough, metallic, mat, rng);
            if (cand.valid) {
                let p_hat = max(0.2126 * cand.unshadowed.x + 0.7152 * cand.unshadowed.y + 0.0722 * cand.unshadowed.z, 0.0);
                if (p_hat > 1e-6) {
                    let w_k = p_hat / p_src;
                    w_sum = w_sum + w_k;
                    if (rng_f32(rng) * w_sum <= w_k) {
                        has_sel = true;
                        sel = cand;
                        sel_p_hat = p_hat;
                    }
                }
            }
        }
        if (has_sel) {
            let ris_scale = (w_sum / 4.0) / max(sel_p_hat, 1e-6);
            var vis = 1.0;
            if (sel.cast_shadow) {
                vis = shadow_transmittance(origin, sel.ldir, max(sel.dist - 2e-3, 1e-3));
            }
            if (vis > 0.0) {
                direct = direct + min(sel.unshadowed * (ris_scale * vis), vec3<f32>(35.0));
            }
        }
    }

    // 3. Emissive triangles
    let ec = params.counts1.x;
    if (ec > 0u && params.weights0.x > 0.0) {
        let pick = rng_f32(rng);
        let ei = partition_f32(params.cdf_offs.z, ec, pick);
        let e_wt = f32_aux[params.cdf_offs.w + ei];
        let e_tri_idx = u32_aux[params.u32_offs.x + ei];
        let etri = tris[e_tri_idx];
        let su = sqrt(rng_f32(rng));
        let b0 = 1.0 - su;
        let b1 = rng_f32(rng) * su;
        let b2 = 1.0 - b0 - b1;
        let epos = etri.v0_area.xyz + etri.e1_mat.xyz * b1 + etri.e2_pad.xyz * b2;
        let to_e = epos - origin;
        let dist2 = dot(to_e, to_e);
        if (dist2 > 1e-4) {
            let dist = sqrt(dist2);
            let ldir = to_e / dist;
            let ndotl = dot(n_shad, ldir);
            let cos_emit = abs(dot(etri.geo_n_uv1y.xyz, -ldir));
            if (ndotl > 0.0 && cos_emit > 1e-3) {
                let vis = shadow_transmittance(origin, ldir, max(dist - 3e-3, 1e-3));
                if (vis > 0.0) {
                    let emat = materials[bitcast<u32>(etri.e1_mat.w)];
                    let uv0 = vec2<f32>(etri.n0_uv0x.w, etri.n1_uv0y.w);
                    let uv1 = vec2<f32>(etri.n2_uv1x.w, etri.geo_n_uv1y.w);
                    let uv2 = vec2<f32>(etri.tan_uv2x.w, etri.bitan_uv2y.w);
                    let euv = apply_uv_transform(emat, uv0 * b0 + uv1 * b1 + uv2 * b2);
                    var emit_rgb = emat.emissive_ao.xyz;
                    if (bitcast<i32>(emat.tex_ids.x) >= 0) {
                        emit_rgb = sample_base_rgba(emat, euv).xyz;
                    }
                    let emission = emit_rgb * (emat.emissive_ao.w * 0.65);
                    let pdf_area = (e_wt / params.weights0.x) / max(etri.v0_area.w, 1e-6);
                    let pdf_omega = max(pdf_area * dist2 / max(cos_emit, 1e-4), 1e-5);
                    let bp = eval_surface_brdf_and_pdf(
                        n_shad, wo, ldir, albedo, rough, metallic,
                        mat.pbr_scalars.x, mat.spec_tint_metal.xyz, mat.pbr_scalars.y,
                    );
                    let mis_w = select(1.0, power_heuristic(pdf_omega, bp.w), mat_emissive_fixture_visible(emat));
                    let geom = (ndotl * cos_emit) / (dist2 + 0.04);
                    let contrib = bp.xyz * emission * (geom * vis * mis_w / max(pdf_area, 1e-5));
                    direct = direct + min(contrib, vec3<f32>(8.0));
                }
            }
        }
    }
    return direct;
}

fn ground_shadow_opacity(hit: HitInfo, n_shad: vec3<f32>, rng: ptr<function, u32>) -> f32 {
    let origin = hit.point + hit.geo_normal * 1e-3;
    var unshadowed = 0.0;
    var lit = 0.0;
    if (params.sun_dir_has.w > 0.5 && params.sun_col_str.w > 0.0) {
        let ang_r = clamp(params.env_misc.x, 0.002, 0.25);
        let jittered = normalize(params.sun_dir_has.xyz + random_in_unit_sphere(rng) * ang_r);
        let ndotl = max(dot(n_shad, jittered), 0.0);
        if (ndotl > 0.0) {
            let w = params.sun_col_str.w * ndotl;
            let vis = shadow_transmittance(origin, jittered, 1e4);
            unshadowed = unshadowed + w;
            lit = lit + w * vis;
        }
    }
    let lc = params.counts0.w;
    for (var i = 0u; i < lc; i = i + 1u) {
        let light = lights[i];
        let power = light.dir_power.w;
        if (power <= 0.0) { continue; }
        let kind = light_kind(light);
        var sample_pos = light.pos_kind.xyz;
        if (kind == 2u || kind == 3u) {
            sample_pos = sample_pos + light.right_range.xyz * ((rng_f32(rng) - 0.5) * light.up_width.w)
                                    + light.up_width.xyz * ((rng_f32(rng) - 0.5) * light.col_height.w);
        } else if (kind == 4u) {
            let a = rng_f32(rng) * TAU;
            let r = sqrt(rng_f32(rng)) * max(light.misc.x, 0.03);
            sample_pos = sample_pos + light.right_range.xyz * (cos(a) * r) + light.up_width.xyz * (sin(a) * r);
        } else {
            sample_pos = sample_pos + random_in_unit_sphere(rng) * clamp(light.misc.x, 0.03, 0.65);
        }
        let to_l = sample_pos - origin;
        let dist2 = dot(to_l, to_l);
        if (dist2 < 1e-5) { continue; }
        let dist = sqrt(dist2);
        let range = light.right_range.w;
        if (dist > range) { continue; }
        let ldir = to_l / dist;
        let ndotl = max(dot(n_shad, ldir), 0.0);
        if (ndotl <= 0.0) { continue; }
        var atten = 1.0 / (dist2 + 0.08);
        let rf = dist / max(range, 0.1);
        let r_edge = max(1.0 - rf * rf * rf * rf, 0.0);
        atten = atten * (r_edge * r_edge);
        if (kind == 1u) {
            let c = dot(-ldir, light.dir_power.xyz);
            if (c <= light.misc.z) { continue; }
            let t = clamp((c - light.misc.z) / max(light.misc.y - light.misc.z, 1e-4), 0.0, 1.0);
            atten = atten * (t * t * (3.0 - 2.0 * t));
        } else if (kind == 2u || kind == 3u || kind == 4u) {
            let c = dot(-ldir, light.dir_power.xyz);
            if (c <= 0.0) { continue; }
            atten = atten * c;
        }
        let w = power * ndotl * atten;
        var vis = 1.0;
        if (light_cast_shadow(light)) {
            vis = shadow_transmittance(origin, ldir, max(dist - 2e-3, 1e-3));
        }
        unshadowed = unshadowed + w;
        lit = lit + w * vis;
    }
    if (unshadowed <= 1e-5) {
        return 0.0;
    }
    return clamp(1.0 - (lit / unshadowed), 0.0, 0.85);
}

struct SampleOut {
    rgba: vec4<f32>,
    alb: vec3<f32>,
    nrm: vec3<f32>,
}

fn trace_single_sample(px: u32, py: u32, w: u32, h: u32, idx: u32, sample_idx: u32) -> SampleOut {
    var rng: u32 = ((idx + 1u) * 747796405u) ^ ((sample_idx + 1u) * 2891336453u) ^ 0x9E3779B9u;
    _ = pcg_u32(&rng);

    let u = (f32(px) + rng_f32(&rng)) / f32(w);
    let v = 1.0 - (f32(py) + rng_f32(&rng)) / f32(h);
    let lens_u = rng_f32(&rng);
    let lens_v = rng_f32(&rng);

    let u_eff = params.sub_rect.x + u * params.sub_rect.z;
    let v_eff = params.sub_rect.y + v * params.sub_rect.w;
    let sx = 2.0 * u_eff - 1.0;
    let sy = 2.0 * v_eff - 1.0 + 2.0 * params.cam_lens.y;

    var origin = params.cam_origin.xyz;
    var dir = params.cam_forward.xyz;
    let aspect = params.cam_forward.w;
    if (params.u32_offs.w != 0u) {
        let hh = params.cam_right.w * 0.5;
        let hw = hh * aspect;
        origin = origin + params.cam_right.xyz * (sx * hw) + params.cam_up.xyz * (sy * hh);
    } else {
        let hh = tan(params.cam_origin.w * 0.5);
        let hw = hh * aspect;
        let pinhole_dir = normalize(params.cam_forward.xyz + params.cam_right.xyz * (sx * hw) + params.cam_up.xyz * (sy * hh));
        let ap_r = params.cam_up.w;
        let foc_d = params.cam_lens.x;
        if (ap_r > 1e-6 && foc_d > 1e-3) {
            let a = 2.0 * lens_u - 1.0;
            let b = 2.0 * lens_v - 1.0;
            var r = 0.0;
            var phi = 0.0;
            if (a != 0.0 || b != 0.0) {
                if (abs(a) > abs(b)) {
                    r = a;
                    phi = FRAC_PI_4 * (b / a);
                } else {
                    r = b;
                    phi = FRAC_PI_2 - FRAC_PI_4 * (a / b);
                }
            }
            let dx = ap_r * r * cos(phi);
            let dy = ap_r * r * sin(phi);
            let cos_z = max(dot(pinhole_dir, params.cam_forward.xyz), 1e-3);
            let focus_pt = origin + pinhole_dir * (foc_d / cos_z);
            origin = origin + params.cam_right.xyz * dx + params.cam_up.xyz * dy;
            dir = normalize(focus_pt - origin);
        } else {
            dir = pinhole_dir;
        }
    }

    let cam_origin = origin;
    let cam_dir = dir;
    let max_depth = params.tile_info.w;

    var throughput = vec3<f32>(1.0);
    var radiance = vec3<f32>(0.0);
    var alpha = 1.0;
    var first_albedo = vec3<f32>(0.0);
    var first_normal = vec3<f32>(0.0);
    var recorded_aov = false;
    var prev_specular = true;
    var prev_bsdf_pdf = 1e6;
    var depth = 0u;
    var transparent_steps = 0u;
    var has_primary_t = false;
    var primary_hit_t = 0.0;

    while (depth < max_depth) {
        let geom_hit = bvh_intersect(origin, dir, 1e5);
        let max_light_t = select(1e5, geom_hit.t, geom_hit.valid);
        let lh = intersect_analytic_lights(origin, dir, max_light_t);
        if (lh.valid) {
            if (!recorded_aov) {
                first_albedo = vec3<f32>(1.0);
                first_normal = -dir;
                if (depth == 0u) {
                    has_primary_t = true;
                    primary_hit_t = lh.t;
                }
            }
            let mis_w = select(power_heuristic(prev_bsdf_pdf, lh.pdf_nee), 1.0, depth == 0u || prev_specular);
            radiance = radiance + clamp_bounce_contrib(throughput * lh.radiance * mis_w, depth);
            break;
        }
        if (!geom_hit.valid) {
            if (depth == 0u && params.solid_sky.w > 0.5) {
                alpha = 0.0;
            } else {
                var sky_mis = 1.0;
                if (depth > 0u && !prev_specular && (params.counts1.z == 1u || params.counts1.z == 2u) && params.weights0.z > 0.0) {
                    let pdf_e = eval_env_pdf(dir);
                    let has_portals = params.portal_info.x > 0u && params.portal_misc.x > 0.0;
                    let pdf_nee = select(pdf_e, 0.5 * pdf_e + 0.5 * eval_portal_pdf(origin, dir), has_portals);
                    sky_mis = power_heuristic(prev_bsdf_pdf, pdf_nee);
                }
                radiance = radiance + clamp_bounce_contrib(throughput * eval_sky(dir) * sky_mis, depth);
            }
            break;
        }

        let mat = materials[geom_hit.material];
        let base_rgba = sample_base_rgba(mat, geom_hit.uv);
        let base_rgb = clamp(base_rgba.xyz * geom_hit.vcol, vec3<f32>(0.0), vec3<f32>(1.0));
        let n_shad = sample_shading_normal(mat, geom_hit);
        let mra = sample_metal_rough_ao(mat, geom_hit.uv);
        let rough = mra.x;
        let metallic = mra.y;
        let ao = mra.z;

        if (depth == 0u && mat_is_ground(mat) && params.solid_sky.w > 0.5) {
            alpha = ground_shadow_opacity(geom_hit, n_shad, &rng);
            radiance = vec3<f32>(0.0);
            first_albedo = vec3<f32>(0.0);
            first_normal = n_shad;
            break;
        }

        if (mat_is_unlit(mat)) {
            if (!recorded_aov) {
                first_albedo = base_rgb;
                first_normal = n_shad;
                has_primary_t = true;
                primary_hit_t = geom_hit.t;
            }
            radiance = radiance + throughput * base_rgb;
            break;
        }

        if (mat_is_emissive(mat) && mat.emissive_ao.w > 0.0) {
            if (depth == 0u && !mat_emissive_fixture_visible(mat) && transparent_steps < 8u) {
                origin = geom_hit.point + dir * 1e-3;
                transparent_steps = transparent_steps + 1u;
                continue;
            }
            if (!recorded_aov) {
                first_albedo = base_rgb;
                first_normal = n_shad;
                has_primary_t = true;
                primary_hit_t = geom_hit.t;
            }
            var mis_w = 1.0;
            if (depth > 0u && !prev_specular && params.counts1.x > 0u && params.weights0.x > 0.0) {
                let ec = mat.emissive_ao.xyz;
                let lum = max(0.2126 * ec.x + 0.7152 * ec.y + 0.0722 * ec.z, 0.05);
                let pdf_area = (mat.emissive_ao.w * lum) / max(params.weights0.x, 1e-6);
                let cos_emit = max(abs(dot(geom_hit.geo_normal, -dir)), 1e-4);
                let pdf_omega = max(pdf_area * geom_hit.t * geom_hit.t / cos_emit, 1e-5);
                mis_w = power_heuristic(prev_bsdf_pdf, pdf_omega);
            }
            let emit_rgb = select(mat.emissive_ao.xyz, base_rgb, bitcast<i32>(mat.tex_ids.x) >= 0);
            radiance = radiance + clamp_bounce_contrib(throughput * emit_rgb * (mat.emissive_ao.w * 0.65 * mis_w), depth);
            break;
        }

        if (mat.pbr_scalars.w <= 0.01 && mat.pbr_scalars.z < 0.99 && transparent_steps < 8u) {
            if (rng_f32(&rng) > mat.pbr_scalars.z) {
                origin = geom_hit.point + dir * 1e-3;
                transparent_steps = transparent_steps + 1u;
                continue;
            }
        }

        if (!has_primary_t) {
            has_primary_t = true;
            primary_hit_t = geom_hit.t;
        }

        let wo = normalize(-dir);
        let cos_v = clamp(dot(wo, n_shad), 1e-4, 1.0);

        if (mat.pbr_scalars.w > 0.05) {
            let ior = max(mat.opt_alpha.x, 1.01);
            let r0 = (1.0 - ior) / (1.0 + ior);
            let f0 = r0 * r0;
            let alpha_g = max(rough * rough, 0.002);
            var h_vec = n_shad;
            if (alpha_g > 0.01) {
                h_vec = sample_ggx_vndf(n_shad, wo, alpha_g, rng_f32(&rng), rng_f32(&rng));
            }
            let cos_vh = clamp(dot(wo, h_vec), 0.0, 1.0);
            let fresnel = schlick_f32(cos_vh, f0);
            if (mat_thin_walled(mat)) {
                let r_thin = clamp(
                    fresnel + (1.0 - fresnel) * (1.0 - fresnel) * fresnel / max(1.0 - fresnel * fresnel, 1e-4),
                    0.02,
                    0.98,
                );
                if (rng_f32(&rng) < r_thin) {
                    let next_d = normalize(reflect(dir, h_vec));
                    if (dot(next_d, geom_hit.geo_normal) <= 0.0) { break; }
                    origin = geom_hit.point + geom_hit.geo_normal * 1e-3;
                    dir = next_d;
                } else {
                    throughput = throughput * mix(vec3<f32>(1.0), base_rgb, 0.15);
                    var next_d = dir;
                    if (rough > 0.05) {
                        next_d = normalize_or_zero(dir + (h_vec - n_shad) * (rough * 0.35));
                    }
                    origin = geom_hit.point + next_d * 2e-3;
                    dir = next_d;
                }
                prev_specular = rough < 0.08;
                prev_bsdf_pdf = 1e6;
                depth = depth + 1u;
                continue;
            }
            if (!geom_hit.front_face) {
                let sigma_a = (vec3<f32>(1.0) - clamp(base_rgb, vec3<f32>(0.02), vec3<f32>(1.0))) * (1.25 * mat.pbr_scalars.w);
                throughput = throughput * exp(clamp(-sigma_a * geom_hit.t, vec3<f32>(-30.0), vec3<f32>(8.0)));
            }
            let eta = select(ior, 1.0 / ior, geom_hit.front_face);
            if (rng_f32(&rng) < fresnel) {
                let next_d = normalize(reflect(dir, h_vec));
                if (dot(next_d, geom_hit.geo_normal) <= 0.0) { break; }
                origin = geom_hit.point + geom_hit.geo_normal * 1e-3;
                dir = next_d;
            } else {
                let refr = refract_ray(dir, h_vec, eta);
                if (refr.w > 0.0) {
                    if (geom_hit.front_face) {
                        throughput = throughput * mix(vec3<f32>(1.0), base_rgb, 0.15);
                    }
                    origin = geom_hit.point - geom_hit.geo_normal * 1e-3;
                    dir = refr.xyz;
                } else {
                    origin = geom_hit.point + geom_hit.geo_normal * 1e-3;
                    dir = normalize(reflect(dir, h_vec));
                }
            }
            prev_specular = true;
            prev_bsdf_pdf = 1e6;
            depth = depth + 1u;
            continue;
        }

        let is_pure_mirror = rough < 0.08 && (metallic > 0.65 || mat.pbr_scalars.y > 0.6);
        if (!recorded_aov && !is_pure_mirror) {
            first_albedo = base_rgb;
            first_normal = n_shad;
            recorded_aov = true;
        }

        let direct = sample_direct_lighting(geom_hit, n_shad, wo, base_rgb, rough, metallic, mat, &rng);
        radiance = radiance + clamp_bounce_contrib(throughput * direct, depth);
        let bounce_ao = select(1.0, ao, depth > 0u);

        let dielectric_f0 = clamp(0.08 * mat.pbr_scalars.x, 0.01, 0.16);
        let coat_prob = select(0.0, clamp(schlick_f32(cos_v, 0.04) * mat.pbr_scalars.y, 0.0, 0.9), mat.pbr_scalars.y > 0.05);
        let spec_prob = clamp(metallic + (1.0 - metallic) * schlick_f32(cos_v, dielectric_f0), 0.05, 0.98);
        let u_bsdf = rng_f32(&rng);

        if (u_bsdf < coat_prob) {
            let h_vec = sample_ggx_vndf(n_shad, wo, 0.025, rng_f32(&rng), rng_f32(&rng));
            let next_d = normalize(reflect(dir, h_vec));
            let ndotl = dot(n_shad, next_d);
            if (ndotl <= 0.0 || dot(next_d, geom_hit.geo_normal) <= 0.0) { break; }
            let vdoth = clamp(dot(wo, h_vec), 0.0, 1.0);
            let f_coat = schlick_f32(vdoth, 0.04) * mat.pbr_scalars.y;
            let g2 = smith_g2_ggx(ndotl, cos_v, 0.025);
            let g1v = max(smith_g1_ggx(cos_v, 0.025), 1e-4);
            let weight = clamp(f_coat * g2 / (g1v * coat_prob), 0.0, 2.0);
            throughput = throughput * (weight * bounce_ao);
            origin = geom_hit.point + geom_hit.geo_normal * 1e-3;
            dir = next_d;
            let d = ggx_d(max(dot(n_shad, h_vec), 0.0), 0.025);
            prev_bsdf_pdf = max(d * g1v / (4.0 * cos_v), 1e-5) * coat_prob;
            prev_specular = true;
        } else if (u_bsdf < coat_prob + (1.0 - coat_prob) * spec_prob) {
            let lobe_prob = max((1.0 - coat_prob) * spec_prob, 1e-4);
            let alpha_g = max(rough * rough, 0.004);
            let h_vec = sample_ggx_vndf(n_shad, wo, alpha_g, rng_f32(&rng), rng_f32(&rng));
            let next_d = normalize(reflect(dir, h_vec));
            let ndotl = dot(n_shad, next_d);
            if (ndotl <= 0.0 || dot(next_d, geom_hit.geo_normal) <= 0.0) { break; }
            let vdoth = clamp(dot(wo, h_vec), 0.0, 1.0);
            let f0 = vec3<f32>(dielectric_f0) * mat.spec_tint_metal.xyz;
            let f0_mix = mix(f0, base_rgb, metallic);
            let f_spec = schlick_vec3(vdoth, f0_mix);
            let g2 = smith_g2_ggx(ndotl, cos_v, alpha_g);
            let g1v = max(smith_g1_ggx(cos_v, alpha_g), 1e-4);
            let coat_att = select(1.0, 1.0 - schlick_f32(cos_v, 0.04) * mat.pbr_scalars.y, mat.pbr_scalars.y > 0.05);
            let spec_weight = clamp(f_spec * (g2 / g1v) * coat_att / lobe_prob, vec3<f32>(0.0), vec3<f32>(4.0));
            throughput = throughput * (spec_weight * bounce_ao);
            origin = geom_hit.point + geom_hit.geo_normal * 1e-3;
            dir = next_d;
            let d = ggx_d(max(dot(n_shad, h_vec), 0.0), alpha_g);
            prev_bsdf_pdf = max(d * g1v / (4.0 * cos_v), 1e-5) * lobe_prob;
            prev_specular = rough < 0.08;
        } else {
            let lobe_prob = max((1.0 - coat_prob) * (1.0 - spec_prob), 1e-4);
            let next_d = cosine_hemisphere(n_shad, &rng);
            if (dot(next_d, geom_hit.geo_normal) <= 0.0) { break; }
            let f0 = vec3<f32>(dielectric_f0) * mat.spec_tint_metal.xyz;
            let f_spec = schlick_vec3(cos_v, mix(f0, base_rgb, metallic));
            let coat_att = select(1.0, 1.0 - schlick_f32(cos_v, 0.04) * mat.pbr_scalars.y, mat.pbr_scalars.y > 0.05);
            let diff_weight = clamp((vec3<f32>(1.0) - f_spec) * (1.0 - metallic) * coat_att * base_rgb / lobe_prob, vec3<f32>(0.0), vec3<f32>(4.0));
            throughput = throughput * (diff_weight * bounce_ao);
            origin = geom_hit.point + geom_hit.geo_normal * 1e-3;
            dir = next_d;
            prev_bsdf_pdf = max(max(dot(n_shad, next_d), 0.0) * FRAC_1_PI * lobe_prob, 1e-5);
            prev_specular = false;
        }

        if (!recorded_aov && depth + 1u >= max_depth) {
            first_albedo = base_rgb;
            first_normal = n_shad;
            recorded_aov = true;
        }

        depth = depth + 1u;
        if (depth >= 3u) {
            let p = clamp(max_comp(throughput), 0.05, 0.95);
            if (rng_f32(&rng) > p) {
                break;
            }
            throughput = throughput / p;
        }
    }

    if (params.fog0.x > 0.5 && params.fog0.y > 0.0 && alpha > 0.0 && has_primary_t) {
        let d = primary_hit_t;
        let falloff = max(params.fog0.z, 0.0);
        var tau = params.fog0.y * d;
        if (falloff > 1e-4) {
            let h0 = max(cam_origin.y - params.fog0.w, -50.0);
            let base_d = params.fog0.y * exp(clamp(-falloff * h0, -30.0, 8.0));
            let dy = cam_dir.y;
            if (abs(falloff * dy * d) > 1e-3) {
                let k = falloff * dy;
                tau = base_d * max((1.0 - exp(clamp(-k * d, -30.0, 8.0))) / k, 0.0);
            } else {
                tau = base_d * d;
            }
        }
        let tr = clamp(exp(clamp(-tau, -30.0, 8.0)), 0.0, 1.0);
        var fog_inscatter = params.fog1.xyz * (params.env_misc.z * params.env_misc.y);
        if (params.sun_dir_has.w > 0.5) {
            let g = clamp(params.fog1.w, -0.9, 0.9);
            let cos_t = dot(cam_dir, params.sun_dir_has.xyz);
            let denom = max(1.0 + g * g - 2.0 * g * cos_t, 1e-3);
            let hg = (1.0 - g * g) / (4.0 * PI * denom * sqrt(denom));
            fog_inscatter = fog_inscatter + params.sun_col_str.xyz * (params.sun_col_str.w * hg * 0.12);
        }
        radiance = radiance * tr + fog_inscatter * (1.0 - tr);
    }

    let gain = max(params.env_misc.w, 0.0);
    let r = clamp(radiance.x, 0.0, 30.0) * gain;
    let g = clamp(radiance.y, 0.0, 30.0) * gain;
    let b = clamp(radiance.z, 0.0, 30.0) * gain;
    let aov_alb = clamp(first_albedo, vec3<f32>(0.0), vec3<f32>(1.0));
    let aov_nrm = clamp(normalize_or_zero(first_normal), vec3<f32>(-1.0), vec3<f32>(1.0));
    return SampleOut(vec4<f32>(r, g, b, alpha), aov_alb, aov_nrm);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lx = gid.x;
    let ly = gid.y;
    if (lx >= params.tile_info.x || ly >= params.tile_info.y) {
        return;
    }
    let px = params.dims.z + lx;
    let py = params.dims.w + ly;
    let w = params.dims.x;
    let h = params.dims.y;
    if (px >= w || py >= h) {
        return;
    }
    let idx = py * w + px;
    let state_idx = idx * 3u;
    var stats = accum_state[state_idx + 2u];
    if (params.counts2.y != 0u && stats.w > 0.5) {
        return;
    }

    var acc_rgba = accum_rgba[idx];
    var acc_alb = accum_state[state_idx + 0u];
    var acc_nrm = accum_state[state_idx + 1u];
    let batch_spp = max(params.portal_info.w, 1u);
    let sample_start = params.tile_info.z;

    for (var k = 0u; k < batch_spp; k = k + 1u) {
        if (params.counts2.y != 0u && stats.w > 0.5) {
            break;
        }
        let s = trace_single_sample(px, py, w, h, idx, sample_start + k);
        acc_rgba = acc_rgba + s.rgba;
        acc_alb = acc_alb + vec4<f32>(s.alb, 0.0);
        acc_nrm = acc_nrm + vec4<f32>(s.nrm, 0.0);

        let lum = max(0.2126 * s.rgba.x + 0.7152 * s.rgba.y + 0.0722 * s.rgba.z, 0.0);
        let n = stats.z + 1.0;
        let delta = lum - stats.x;
        let mean = stats.x + delta / n;
        let m2 = stats.y + delta * (lum - mean);
        var conv = stats.w;
        if (params.counts2.y != 0u && u32(n) >= params.counts2.z && n > 1.5) {
            let var_v = max(m2 / (n - 1.0), 0.0);
            let se = sqrt(var_v / n);
            let rel_se = se / max(mean, 0.05);
            if (rel_se < params.cam_lens.z) {
                conv = 1.0;
            }
        }
        stats = vec4<f32>(mean, m2, n, conv);
    }

    accum_rgba[idx] = acc_rgba;
    accum_state[state_idx + 0u] = acc_alb;
    accum_state[state_idx + 1u] = acc_nrm;
    accum_state[state_idx + 2u] = stats;
}
