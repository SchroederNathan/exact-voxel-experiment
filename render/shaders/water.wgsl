// Depth-aware refractive & reflective water surface for natural rivers, creeks, and lakes.
// Uses Exact's SCENE_COPY (resolved opaque HDR color + linear view depth) for Beer-Lambert
// underwater absorption, sunlit riverbed caustics, flowing wave normals, Fresnel sky/sun/moon
// reflections, and shoreline foam.

@group(1) @binding(1) var shadow_maps: texture_depth_2d_array;
@group(1) @binding(2) var shadow_sampler: sampler_comparison;
@group(1) @binding(3) var scene_color: texture_2d<f32>;
@group(1) @binding(4) var scene_depth: texture_2d<f32>;

struct WaterVarying {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) flow: vec2<f32>,
}

@vertex
fn water_vs(
    @location(0) position: vec3<f32>,
    @location(1) flow: vec2<f32>,
    @location(2) _flags: u32,
) -> WaterVarying {
    return WaterVarying(frame.view_proj * vec4(position, 1.0), position, flow);
}

/// Layered flowing wave normal perturbation.
fn water_normal(world_xz: vec2<f32>, flow: vec2<f32>, time: f32, dist: f32) -> vec3<f32> {
    let speed = time * 0.95;
    let f = select(flow, vec2(0.35, 0.20), length(flow) < 0.05);
    let p1 = world_xz * 0.72 - f * speed * 1.15;
    let p2 = world_xz * 1.65 + vec2(f.y, -f.x) * speed * 0.85 + vec2(11.3, 4.7);
    let p3 = world_xz * 3.40 - f * speed * 1.75 + vec2(-6.2, 19.1);

    let eps = 0.08;
    let h0 = vnoise2(p1) * 0.55 + vnoise2(p2) * 0.30 + vnoise2(p3) * 0.15;
    let hx = vnoise2(p1 + vec2(eps, 0.0)) * 0.55 + vnoise2(p2 + vec2(eps * 2.2, 0.0)) * 0.30 + vnoise2(p3 + vec2(eps * 4.5, 0.0)) * 0.15;
    let hz = vnoise2(p1 + vec2(0.0, eps)) * 0.55 + vnoise2(p2 + vec2(0.0, eps * 2.2)) * 0.30 + vnoise2(p3 + vec2(0.0, eps * 4.5)) * 0.15;

    // Attenuate high-frequency wave slope at distance to stay shimmer-free.
    let strength = mix(0.24, 0.06, clamp(dist / 140.0, 0.0, 1.0));
    let dx = (hx - h0) / eps * strength;
    let dz = (hz - h0) / eps * strength;
    return normalize(vec3(-dx, 1.0, -dz));
}

/// Crisp dual-layer animated underwater caustics net.
fn water_caustic_pattern(xz: vec2<f32>, time: f32) -> f32 {
    let a = vnoise2(xz * 1.25 + vec2(time * 0.38, time * 0.24));
    let b = vnoise2(xz * 1.65 - vec2(time * 0.28, -time * 0.35) + vec2(7.1, 3.3));
    let ridge = 1.0 - abs(a - b) * 2.6;
    return pow(clamp(ridge, 0.0, 1.0), 3.0);
}

fn water_shadow_vis(world: vec3<f32>, view_dist: f32) -> f32 {
    let strength = atmos.shadow_dir_blend.w;
    if strength <= 0.01 || view_dist >= atmos.shadow_splits.y {
        return 1.0;
    }
    let layer = select(1, 0, view_dist < atmos.shadow_splits.x);
    let clip = atmos.shadow_mats[layer] * vec4(world + vec3(0.0, 0.12, 0.0), 1.0);
    let ndc = clip.xyz / clip.w;
    let uv = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if uv.x <= 0.002 || uv.x >= 0.998 || uv.y <= 0.002 || uv.y >= 0.998 || ndc.z <= 0.0 || ndc.z >= 1.0 {
        return 1.0;
    }
    let s = textureSampleCompareLevel(shadow_maps, shadow_sampler, uv, layer, ndc.z - 0.0005);
    return mix(1.0, s, strength);
}

@fragment
fn water_fs(input: WaterVarying) -> @location(0) vec4<f32> {
    let time = atmos.water_params.y;
    let view_vec = frame.camera_alpha.xyz - input.world;
    let dist = length(view_vec);
    let v = view_vec / max(dist, 0.001);
    let from_below = frame.camera_alpha.y < input.world.y;

    let n_top = water_normal(input.world.xz, input.flow, time, dist);
    let n = select(n_top, -n_top, from_below);

    // Read resolved scene color & linear depth underneath this pixel (clamped to active viewport!).
    let max_px = vec2<i32>(
        max(i32(atmos.viewport_info.x) - 1, 0),
        max(i32(atmos.viewport_info.y) - 1, 0),
    );
    let px = clamp(vec2<i32>(input.clip.xy), vec2(0), max_px);
    let refract_off = vec2<i32>(n_top.xz * select(16.0, 6.0, dist > 40.0));
    let px_refract = clamp(px + refract_off, vec2(0), max_px);

    let surface_view_z = dot(frame.view_depth, vec4(input.world, 1.0));
    let bed_depth_raw = textureLoad(scene_depth, px_refract, 0).r;
    let bed_depth_center = textureLoad(scene_depth, px, 0).r;
    let use_refract = bed_depth_raw > surface_view_z + 0.02;
    let sample_px = select(px, px_refract, use_refract);
    let bed_depth = select(bed_depth_center, bed_depth_raw, use_refract);
    let bed_color = textureLoad(scene_color, sample_px, 0).rgb;

    let water_thickness = select(max(bed_depth - surface_view_z, 0.0), 12.0, bed_depth <= 0.0);

    let sun_dir = normalize(atmos.sun_dir_int.xyz);
    let sun_int = atmos.sun_dir_int.w;
    let moon_dir = normalize(atmos.moon_dir_int.xyz);
    let moon_int = atmos.moon_dir_int.w;
    let shadow_vis = water_shadow_vis(input.world, dist);
    let cloud_vis = cloud_shadow_at(input.world);

    // Schlick Fresnel reflection (F0 = 0.02 for water, rising sharply at grazing angles!).
    let ndv = max(dot(n, v), 0.001);
    let fresnel = select(
        0.025 + 0.975 * pow(1.0 - ndv, 4.5),
        smoothstep(0.60, 0.72, 1.0 - ndv), // Snell's window total internal reflection from below!
        from_below,
    );

    // Physical sky reflection + real procedural cloud reflections on the rippling river surface!
    let refl_dir = reflect(-v, n);
    let refl_sky = eval_physical_sky(vec3(refl_dir.x, max(refl_dir.y, 0.01), refl_dir.z), false);
    let cloud_refl = sample_cloud_reflection(input.world, refl_dir);
    let cloud_refl_lit = atmos.sun_color_time.xyz * (sun_int * 0.48 + 0.05)
        + atmos.moon_color_phase.xyz * (moon_int * 0.22)
        + atmos.sky_ambient.xyz * 0.32;
    var reflection = mix(refl_sky, cloud_refl_lit, cloud_refl * 0.72);

    // Blazing golden sun specular path, animated diamond river sparkles & shimmering moon path!
    if !from_below {
        if sun_int > 0.01 && sun_dir.y > 0.0 {
            let h = normalize(sun_dir + v);
            let ndh = max(dot(n, h), 0.0);
            let glitter = pow(ndh, 280.0) * 14.0 + pow(ndh, 28.0) * 0.72;
            // Dancing diamond-bright sun sparkles rippling along the sunlit turquoise river surface!
            let sp_a = vnoise2(input.world.xz * 3.8 - input.flow * time * 1.4 + vec2(time * 0.55, -time * 0.42));
            let sp_b = vnoise2(input.world.xz * 7.6 + input.flow * time * 1.1 + vec2(-time * 0.80, time * 0.65));
            let sparkle_mask = smoothstep(0.54, 0.86, sp_a * sp_b) * smoothstep(95.0, 8.0, dist);
            let diamond_glint = sparkle_mask * (0.55 + 2.8 * pow(ndh, 8.0)) * smoothstep(0.08, 0.32, sun_dir.y);
            reflection += atmos.sun_color_time.xyz * (sun_int * (glitter + diamond_glint * 2.4) * shadow_vis * cloud_vis);
        }
        if moon_int > 0.01 && moon_dir.y > 0.0 {
            let h = normalize(moon_dir + v);
            let ndh = max(dot(n, h), 0.0);
            let moon_glint = pow(ndh, 260.0) * 5.8 + pow(ndh, 38.0) * 0.36;
            reflection += atmos.moon_color_phase.xyz * (moon_int * moon_glint * shadow_vis);
        }
    }

    // Luminous glacial-turquoise shallow scattering -> vivid alpine cerulean-sapphire deeper channel!
    let absorb = exp(-water_thickness * vec3(0.62, 0.16, 0.09));
    let shallow_t = exp(-water_thickness * 0.45);
    let water_body = mix(vec3(0.016, 0.175, 0.340), vec3(0.036, 0.405, 0.485), shallow_t);
    let wave_sss = pow(max(dot(v, normalize(-sun_dir + n * 0.5)), 0.0), 3.2)
        * smoothstep(0.0, 0.45, sun_dir.y) * shadow_vis * cloud_vis;
    let deep_scatter_col = water_body
        * (atmos.sun_color_time.xyz * sun_int * 0.74 * cloud_vis + atmos.sky_ambient.xyz * 0.46 + vec3(0.035))
        + vec3(0.03, 0.36, 0.40) * (sun_int * wave_sss * 0.44);

    // Bright sunlit caustics projected onto shallow natural riverbeds!
    var lit_bed = bed_color;
    if dist < 150.0 {
        let caustic_fade = exp(-water_thickness * 0.22) * smoothstep(0.04, 0.30, water_thickness);
        let caustic = water_caustic_pattern(input.world.xz, time) * caustic_fade * shadow_vis * cloud_vis;
        lit_bed += atmos.sun_color_time.xyz * (sun_int * caustic * 0.56);
    }

    let refracted = mix(deep_scatter_col, lit_bed, absorb);
    // Keep vibrant turquoise body shining through cleanly while grazing angles reflect azure sky & clouds!
    var color = mix(refracted, reflection, clamp(fresnel * 0.82, 0.0, 0.92));

    // Crisp bright white-aqua shoreline foam hugging every curving terraced emerald bank!
    if !from_below && dist < 125.0 && water_thickness < 0.65 {
        let foam_noise = vnoise2(input.world.xz * 3.8 + vec2(time * 0.45, -time * 0.32));
        let foam = smoothstep(0.60, 0.04, water_thickness) * smoothstep(0.24, 0.74, foam_noise);
        let foam_light = atmos.sun_color_time.xyz * sun_int * 0.58 * shadow_vis * cloud_vis
            + atmos.sky_ambient.xyz * 0.46
            + atmos.moon_color_phase.xyz * moon_int * 0.36;
        color = mix(color, foam_light * 1.05, foam * 0.76);
    }

    // Subtle Purkinje mesopic shift at night so river water harmonizes with moonlit banks!
    let night_blend = atmos.sky_ambient.w;
    if night_blend > 0.01 {
        let luma = dot(color, vec3(0.2126, 0.7152, 0.0722));
        color = mix(color, vec3(luma) * vec3(0.74, 0.88, 1.18), night_blend * 0.35);
    }

    color = apply_aerial_perspective(color, input.world, dist);
    return vec4(finite_hdr(color), 1.0);
}
