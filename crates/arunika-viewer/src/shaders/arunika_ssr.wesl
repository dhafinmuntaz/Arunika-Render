//! A postprocessing pass that performs screen-space reflections with
//! cone-traced Vogel-disc filtering to eliminate salt-and-pepper specular dots
//! on satin and brushed metallic surfaces.

import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;
import package::{
    render::{
        clustered_forward,
        pbr_lighting as lighting,
        pbr_lighting::{LAYER_BASE, LAYER_CLEARCOAT},
        mesh_view_bindings::{
            view,
            globals,
            depth_prepass_texture,
            deferred_prepass_texture,
            ssr_settings
        },
        pbr_functions,
        utils,
        view_transformations::{
            depth_ndc_to_view_z,
            frag_coord_to_ndc,
            ndc_to_frag_coord,
            ndc_to_uv,
            position_view_to_ndc,
            position_world_to_ndc,
            position_world_to_view,
        },
    },
    deferred::{
        functions::pbr_input_from_deferred_gbuffer,
        types as pbr_deferred_types,
    },
    prepass::utils as prepass_utils,
    ssr::raymarch::{
        depth_ray_march_from_cs,
        depth_ray_march_march,
        depth_ray_march_new_from_depth,
        depth_ray_march_to_ws_dir,
    },
};
import bevy_render::{
    view::View,
    maths::orthonormalize,
};

@if(ENVIRONMENT_MAP) import package::light_probe::environment_map;

/// The texture representing the color framebuffer.
@group(2) @binding(0) var color_texture: texture_2d<f32>;

/// The sampler that lets us sample from the color framebuffer.
@group(2) @binding(1) var color_sampler: sampler;

// Group 1, bindings 2 and 3 are in `raymarch.wesl`.

@group(2) @binding(4) var stbn_texture: texture_2d_array<f32>;

struct BrdfSample {
    wi: vec3<f32>,
    value_over_pdf: vec3<f32>,
}

fn sample_specular_brdf(wo: vec3<f32>, roughness: f32, F0: vec3<f32>, urand: vec2<f32>, N: vec3<f32>) -> BrdfSample {
    var brdf_sample: BrdfSample;

    // Use VNDF sampling for the half-vector.
    let wi = lighting::sample_visible_ggx(urand, roughness, N, wo);
    let H = normalize(wo + wi);
    let NdotL = max(dot(N, wi), 0.0001);
    let NdotV = max(dot(N, wo), 0.0001);
    let VdotH = max(dot(wo, H), 0.0001);

    let F = lighting::F_Schlick_vec(F0, 1.0, VdotH);

    // Height-correlated Smith G2 / G1(V)
    let a2 = roughness * roughness;
    let lambdaV = NdotL * sqrt((NdotV - a2 * NdotV) * NdotV + a2);
    let lambdaL = NdotV * sqrt((NdotL - a2 * NdotL) * NdotL + a2);

    brdf_sample.wi = wi;
    brdf_sample.value_over_pdf = F * (NdotV * NdotL + lambdaV) / (lambdaV + lambdaL);

    return brdf_sample;
}

/// Returns the reflected color in the RGB channel and the specular occlusion in
/// the alpha channel (`0.0` = fully hit, `1.0` = missed / envmap fallback).
fn evaluate_ssr(
    R_world: vec3<f32>,
    P_world: vec3<f32>,
    jitter: f32,
    perceptual_roughness: f32,
    origin_uv: vec2<f32>,
    rot_seed: f32,
) -> vec4<f32> {
    let depth_size = vec2<f32>(textureDimensions(depth_prepass_texture));

    var raymarch = depth_ray_march_new_from_depth(depth_size);
    depth_ray_march_from_cs(&raymarch, position_world_to_ndc(P_world));
    depth_ray_march_to_ws_dir(&raymarch, normalize(R_world));
    raymarch.linear_steps = ssr_settings.linear_steps;
    raymarch.bisection_steps = select(
        ssr_settings.bisection_steps,
        max(ssr_settings.bisection_steps / 2u, 2u),
        perceptual_roughness > 0.22
    );
    raymarch.use_secant = ssr_settings.use_secant != 0u;
    raymarch.depth_thickness_linear_z = ssr_settings.thickness;
    raymarch.jitter = jitter;
    raymarch.march_behind_surfaces = false;

    let raymarch_result = depth_ray_march_march(&raymarch);
    if (raymarch_result.hit) {
        let hit_uv = raymarch_result.hit_uv;
        let hit_edge = min(hit_uv, vec2<f32>(1.0) - hit_uv);
        let hit_fade = smoothstep(0.0, 0.04, min(hit_edge.x, hit_edge.y));
        let center = textureSampleLevel(color_texture, color_sampler, hit_uv, 0.0).rgb;
        let smooth_r = max(perceptual_roughness - 0.03, 0.0);
        let ray_screen_dist = length(hit_uv - origin_uv);
        let cone_px = clamp(smooth_r * smooth_r * (ray_screen_dist * 420.0 + 90.0), 0.0, 16.0);
        if (cone_px < 0.65) {
            return vec4<f32>(center * hit_fade, 1.0 - hit_fade);
        }
        let color_size = vec2<f32>(textureDimensions(color_texture));
        let texel = vec2<f32>(1.0) / max(color_size, vec2<f32>(1.0));
        let c_luma = dot(center, vec3<f32>(0.2126, 0.7152, 0.0722));
        let c_w = 1.0 / (1.0 + c_luma * 0.06);
        var accum = center * c_w;
        var w_sum = c_w;
        let base_angle = rot_seed * 6.2831853;
        let tap_count: i32 = select(8i, 12i, cone_px >= 4.0);
        for (var i: i32 = 0; i < tap_count; i = i + 1) {
            let fi = f32(i) + 0.5;
            let r = sqrt(fi / f32(tap_count));
            let theta = fi * 2.39996323 + base_angle;
            let offset = vec2<f32>(cos(theta), sin(theta)) * (r * cone_px) * texel;
            let sample_uv = clamp(hit_uv + offset, vec2<f32>(0.002), vec2<f32>(0.998));
            let tap = textureSampleLevel(color_texture, color_sampler, sample_uv, 0.0).rgb;
            let spatial_w = exp(-2.2 * r * r);
            let tap_luma = dot(tap, vec3<f32>(0.2126, 0.7152, 0.0722));
            let w = spatial_w / (1.0 + tap_luma * 0.06);
            accum += tap * w;
            w_sum += w;
        }
        let filtered = accum / max(w_sum, 0.0001);
        return vec4<f32>(filtered * hit_fade, 1.0 - hit_fade);
    }

    return vec4(0.0, 0.0, 0.0, 1.0);
}

@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    // Sample the depth.
    var frag_coord = in.position;
    frag_coord.z = prepass_utils::prepass_depth(in.position, 0u);

    // Load the G-buffer data.
    let fragment = textureLoad(color_texture, vec2<i32>(frag_coord.xy), 0);
    let gbuffer = textureLoad(deferred_prepass_texture, vec2<i32>(frag_coord.xy), 0);
    if (frag_coord.z <= 0.0 || all(gbuffer == vec4<u32>(0u))) {
        return fragment;
    }
    let pbr_input = pbr_input_from_deferred_gbuffer(frag_coord, gbuffer);

    // Don't do anything if the surface is too rough or too smooth
    let perceptual_roughness = pbr_input.material.perceptual_roughness;

    var min_fade: f32;
    if (ssr_settings.min_perceptual_roughness >= ssr_settings.min_perceptual_roughness_fully_active) {
        min_fade = step(ssr_settings.min_perceptual_roughness, perceptual_roughness);
    } else {
        min_fade = smoothstep(
            ssr_settings.min_perceptual_roughness,
            ssr_settings.min_perceptual_roughness_fully_active,
            perceptual_roughness
        );
    }

    var max_fade: f32;
    if (ssr_settings.max_perceptual_roughness_starts_to_fade >= ssr_settings.max_perceptual_roughness) {
        max_fade = step(perceptual_roughness, ssr_settings.max_perceptual_roughness);
    } else {
        max_fade = 1.0 - smoothstep(
            ssr_settings.max_perceptual_roughness_starts_to_fade,
            ssr_settings.max_perceptual_roughness,
            perceptual_roughness
        );
    }

    var fade = saturate(min_fade) * saturate(max_fade);

    let ndc_position = frag_coord_to_ndc(vec4(in.position.xy, frag_coord.z, 1.0));
    let uv = ndc_to_uv(ndc_position.xy);
    let dist = min(uv, vec2(1.0) - uv);
    var fade_xy: vec2<f32>;
    if (ssr_settings.edge_fadeout_no_longer_active >= ssr_settings.edge_fadeout_fully_active) {
        fade_xy = step(vec2(ssr_settings.edge_fadeout_no_longer_active), dist);
    } else {
        fade_xy = smoothstep(
            vec2(ssr_settings.edge_fadeout_no_longer_active),
            vec2(ssr_settings.edge_fadeout_fully_active),
            dist
        );
    }
    fade *= fade_xy.x * fade_xy.y;

    // Unpack the PBR input.
    var specular_occlusion = pbr_input.specular_occlusion;
    let world_position = pbr_input.world_position.xyz;
    let N = pbr_input.N;
    let V = pbr_input.V;

    var ssr_specular = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    var indirect_light = vec3<f32>(0.0);

    // Skip expensive screen-space raymarching completely on matte or faded pixels.
    if (fade > 0.001) {
        // Build a basis for sampling the BRDF.
        let tangent_to_world = orthonormalize(N);

        let roughness = lighting::perceptualRoughnessToRoughness(perceptual_roughness);
        let F0 = pbr_functions::calculate_F0(pbr_input.material.base_color.rgb, pbr_input.material.metallic, pbr_input.material.reflectance);

        // Get some random numbers. If the spatio-temporal blue noise (STBN) texture
        // is available (i.e. not the 1x1 placeholder), we use it. Otherwise, we
        // fall back to procedural noise.
        let stbn_dims = textureDimensions(stbn_texture);
        var urand: vec2<f32>;
        var raymarch_jitter: f32;
        if (all(stbn_dims > vec2(1u))) {
            let stbn_layers = textureNumLayers(stbn_texture);
            let stbn_noise = textureLoad(
                stbn_texture,
                vec2<u32>(in.position.xy) % stbn_dims,
                i32(globals.frame_count % u32(stbn_layers)),
                0
            );
            urand = stbn_noise.xy;
            // Use the third channel for jitter to avoid correlation with BRDF sampling.
            raymarch_jitter = stbn_noise.z;
        } else {
            // Fallback to PCG-based procedural noise.
            // We use a XOR-sum of products with large primes to decorrelate the
            // seed from the screen-space coordinates and frame count, avoiding
            // visible "crawling" artifacts.
            var state = (u32(in.position.x) * 2131358057u) ^
                        (u32(in.position.y) * 3416869721u) ^
                        (globals.frame_count * 1199786941u);
            urand = utils::rand_vec2f(&state);
            raymarch_jitter = utils::rand_f(&state);
        }

        // Compress the stochastic GGX lobe so neighboring pixels march coherently;
        // roughness blur is reconstructed cleanly by the cone-traced Vogel filter.
        let N_tangent = vec3(0.0, 0.0, 1.0);
        let V_tangent = V * tangent_to_world;
        let ray_rough = roughness * 0.20;
        let urand_coherent = vec2<f32>(urand.x * 0.50, urand.y);

        let brdf_sample = sample_specular_brdf(V_tangent, ray_rough, F0, urand_coherent, N_tangent);
        let R_stochastic = tangent_to_world * brdf_sample.wi;
        let brdf_sample_value_over_pdf = brdf_sample.value_over_pdf;

        let rot_seed = fract(urand.x * 0.75487766 + urand.y * 0.56984029 + raymarch_jitter);
        // Do the raymarching + cone-traced Vogel-disc gather.
        ssr_specular = evaluate_ssr(
            R_stochastic,
            world_position,
            raymarch_jitter,
            perceptual_roughness,
            uv,
            rot_seed
        );
        indirect_light = (ssr_specular.rgb * brdf_sample_value_over_pdf) * fade;
    }

    // Sample the environment map if necessary.
    //
    // This will take the specular part of the environment map into account.
    //
    // TODO: Merge this with the duplicated code in `apply_pbr_lighting`.
@if(ENVIRONMENT_MAP) {
    // Unpack values required for environment mapping.
    let base_color = pbr_input.material.base_color.rgb;
    let metallic = pbr_input.material.metallic;
    let reflectance = pbr_input.material.reflectance;
    let specular_transmission = pbr_input.material.specular_transmission;
    let diffuse_transmission = pbr_input.material.diffuse_transmission;

    // Do the above calculations again for the clearcoat layer. Remember that
    // the clearcoat can have its own roughness and its own normal.
    @if(STANDARD_MATERIAL_CLEARCOAT)
    let clearcoat = pbr_input.material.clearcoat;
    @if(STANDARD_MATERIAL_CLEARCOAT)
    let clearcoat_perceptual_roughness = pbr_input.material.clearcoat_perceptual_roughness;
    @if(STANDARD_MATERIAL_CLEARCOAT)
    let clearcoat_roughness = lighting::perceptualRoughnessToRoughness(clearcoat_perceptual_roughness);
    @if(STANDARD_MATERIAL_CLEARCOAT)
    let clearcoat_N = pbr_input.clearcoat_N;
    @if(STANDARD_MATERIAL_CLEARCOAT)
    let clearcoat_NdotV = max(dot(clearcoat_N, pbr_input.V), 0.0001);
    @if(STANDARD_MATERIAL_CLEARCOAT)
    let clearcoat_R = reflect(-pbr_input.V, clearcoat_N);

    // Calculate various other values needed for environment mapping.
    let env_roughness = lighting::perceptualRoughnessToRoughness(perceptual_roughness);
    let diffuse_color = pbr_functions::calculate_diffuse_color(
        base_color,
        metallic,
        specular_transmission,
        diffuse_transmission
    );
    let NdotV = max(dot(N, V), 0.0001);
    let F_ab = lighting::F_AB(perceptual_roughness, NdotV);
    let F0_dielectric = pbr_functions::calculate_F0_dielectric(reflectance);

    // Don't add stochastic noise to hits that sample the prefiltered env map.
    // The prefiltered env map already accounts for roughness.
    let R = reflect(-V, N);

    // Pack all the values into a structure.
    var lighting_input: lighting::LightingInput;
    lighting_input.layers[LAYER_BASE].NdotV = NdotV;
    lighting_input.layers[LAYER_BASE].N = N;
    lighting_input.layers[LAYER_BASE].R = R;
    lighting_input.layers[LAYER_BASE].perceptual_roughness = perceptual_roughness;
    lighting_input.layers[LAYER_BASE].roughness = env_roughness;
    lighting_input.P = world_position.xyz;
    lighting_input.V = V;
    lighting_input.diffuse_color = diffuse_color;
    lighting_input.metallic = metallic;
    lighting_input.F0_dielectric = F0_dielectric;
    lighting_input.F0_metallic = base_color;
    lighting_input.F_ab = F_ab;
    @if(STANDARD_MATERIAL_CLEARCOAT) {
    lighting_input.layers[LAYER_CLEARCOAT].NdotV = clearcoat_NdotV;
    lighting_input.layers[LAYER_CLEARCOAT].N = clearcoat_N;
    lighting_input.layers[LAYER_CLEARCOAT].R = clearcoat_R;
    lighting_input.layers[LAYER_CLEARCOAT].perceptual_roughness = clearcoat_perceptual_roughness;
    lighting_input.layers[LAYER_CLEARCOAT].roughness = clearcoat_roughness;
    lighting_input.clearcoat_strength = clearcoat;
    }

    // Determine which cluster we're in. We'll need this to find the right
    // reflection probe.
    let cluster_index = clustered_forward::view_fragment_cluster_index(
        frag_coord.xy, frag_coord.z, false);
    var clusterable_object_index_ranges =
        clustered_forward::unpack_clusterable_object_index_ranges(cluster_index);

    // Sample the environment map.
    //
    // We pass `true` for `found_diffuse_indirect` here because we only want
    // the specular part; the diffuse part was already accumulated in the
    // main PBR pass.
    let environment_light = environment_map::environment_map_light(
        &lighting_input, &clusterable_object_index_ranges, true);

    // Accumulate the environment map light.
    // Note that we multiply by (1.0 - ssr_specular.a * fade) to occlude the
    // environment map if SSR hits.
    indirect_light += (view.exposure * environment_light.specular * specular_occlusion) * (1.0 - (1.0 - ssr_specular.a) * fade);
}

    // Write the results.
    return vec4(fragment.rgb + indirect_light, fragment.a);
}
