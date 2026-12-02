// GPU-instanced ambient wilderness life (zero vertex buffers, seamless toroidal world-space wrap):
// 1. Tiny articulated flapping butterflies (rounded curved forewing + hindwing, weaving flight, 5 natural palettes)
// 2. Delicate sunlit drifting dust motes / meadow pollen (day & golden hour) + glowing pulsing fireflies (dusk & night)

struct ButterflyVarying {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) @interpolate(flat) primary_col: vec3<f32>,
    @location(2) @interpolate(flat) accent_col: vec3<f32>,
    @location(3) wing_uv: vec2<f32>, // x: 0 at body -> 1 at outer tip; y: local lobe coord for smooth curved contour
}

fn butterfly_palette(idx: u32) -> array<vec3<f32>, 2> {
    let p = idx % 5u;
    if p == 0u {
        // Monarch amber-orange + velvety dark wing edge
        return array<vec3<f32>, 2>(vec3(0.96, 0.44, 0.06), vec3(0.10, 0.07, 0.05));
    } else if p == 1u {
        // Clouded sulphur bright lemon-yellow + warm cream edge
        return array<vec3<f32>, 2>(vec3(0.97, 0.86, 0.16), vec3(0.98, 0.95, 0.64));
    } else if p == 2u {
        // Sky morpho azure blue + deep cobalt rim
        return array<vec3<f32>, 2>(vec3(0.24, 0.66, 0.98), vec3(0.08, 0.18, 0.44));
    } else if p == 3u {
        // Meadow cream-white + soft slate tip
        return array<vec3<f32>, 2>(vec3(0.97, 0.95, 0.88), vec3(0.24, 0.23, 0.20));
    }
    // Painted lady warm coral-peach + soft cream accent
    return array<vec3<f32>, 2>(vec3(0.95, 0.50, 0.34), vec3(0.98, 0.85, 0.66));
}

@vertex
fn butterfly_vs(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> ButterflyVarying {
    let sun_y = atmos.sun_dir_int.y;
    let day_vis = smoothstep(-0.02, 0.10, sun_y);
    let cam = frame.camera_alpha.xyz;
    let water_y = atmos.water_params.x;
    // Keep butterflies down in the living valleys, meadows & forests (not high in the sky when flying!).
    let alt_fade = smoothstep(water_y + 34.0, water_y + 18.0, cam.y);
    let vis_weight = day_vis * alt_fade * (1.0 - atmos.water_params.z);

    if vis_weight <= 0.005 {
        return ButterflyVarying(vec4(0.0, 0.0, 2.0, 1.0), cam, vec3(0.0), vec3(0.0), vec2(0.0));
    }

    let idf = f32(iid);
    let rnd = hash33(vec3(idf * 1.17 + 3.1, idf * 2.53 + 7.4, idf * 0.79 + 11.2));
    let rnd2 = hash33(vec3(idf * 3.41 + 19.7, idf * 1.63 + 5.9, idf * 2.11 + 23.1));

    let t = atmos.water_params.y;
    // Tighter, low-hovering meadow box centered slightly below eye level so butterflies dance right above flowers & grass!
    let box_sz = vec3(26.0, 4.8, 26.0);
    let anchor = vec3(cam.x, cam.y - 0.55, cam.z);
    let base_p = rnd * box_sz;

    // Gentle weaving meadow flight trajectory + analytic velocity so nose points along flight heading.
    let w1 = 0.60 + rnd2.x * 0.45;
    let w2 = 0.90 + rnd2.y * 0.55;
    let ph = rnd.z * 6.2831853;
    let drift = vec3(
        t * (0.38 + rnd2.x * 0.30) + sin(t * w1 + ph) * 1.9,
        sin(t * (1.2 + rnd2.z * 0.8) + ph * 1.7) * 0.48,
        t * (0.20 - rnd2.y * 0.36) + cos(t * w2 + ph * 1.3) * 1.9,
    );
    let vel = vec3(
        (0.38 + rnd2.x * 0.30) + cos(t * w1 + ph) * 1.9 * w1,
        cos(t * (1.2 + rnd2.z * 0.8) + ph * 1.7) * 0.48 * (1.2 + rnd2.z * 0.8),
        (0.20 - rnd2.y * 0.36) - sin(t * w2 + ph * 1.3) * 1.9 * w2,
    );

    let rel = (fract((base_p + drift - anchor) / box_sz + 0.5) - 0.5) * box_sz;
    var center = anchor + rel;
    center.y = max(center.y, water_y + 0.65 + rnd2.z * 1.1);

    let dist_cam = length(center - cam);
    let edge = 1.0 - max(max(abs(rel.x) / (box_sz.x * 0.5), abs(rel.z) / (box_sz.z * 0.5)), abs(rel.y) / (box_sz.y * 0.5));
    let edge_fade = smoothstep(0.0, 0.22, edge) * smoothstep(1.2, 2.6, dist_cam);
    // Truly tiny, delicate butterfly size (~9-14cm wingspan in voxel world)!
    let scale = (0.048 + rnd2.y * 0.026) * vis_weight * edge_fade;

    if scale <= 0.0015 {
        return ButterflyVarying(vec4(0.0, 0.0, 2.0, 1.0), center, vec3(0.0), vec3(0.0), vec2(0.0));
    }

    // Lively rhythmic wing beat + tiny downstroke lift bob.
    let flap_freq = 12.5 + rnd.x * 6.5;
    let flap_phase = t * flap_freq + rnd.y * 6.2831853;
    let flap = sin(flap_phase) * 1.05 + 0.14;
    center.y -= sin(flap_phase) * 0.026 * (scale / 0.06);

    // 4 sculpted wing quads (2 triangles per wing = 12 vertices total: broad rounded left & right wing panels
    // whose smooth butterfly silhouette is carved cleanly in the fragment shader!).
    var local = vec3(0.0);
    var uv = vec2(0.0);
    switch vid {
        // Left wing quad (2 triangles): uv.x in [0..1] (body -> tip), uv.y in [-1..1] (tail -> head)
        case 0u: { local = vec3(0.0, 0.0, -0.78); uv = vec2(0.0, -1.0); }
        case 1u: { local = vec3(-1.05, 0.0, -0.78); uv = vec2(1.0, -1.0); }
        case 2u: { local = vec3(-1.05, 0.0,  0.72); uv = vec2(1.0,  1.0); }
        case 3u: { local = vec3(0.0, 0.0, -0.78); uv = vec2(0.0, -1.0); }
        case 4u: { local = vec3(-1.05, 0.0,  0.72); uv = vec2(1.0,  1.0); }
        case 5u: { local = vec3(0.0, 0.0,  0.72); uv = vec2(0.0,  1.0); }
        // Right wing quad (mirrored)
        case 6u: { local = vec3(0.0, 0.0, -0.78); uv = vec2(0.0, -1.0); }
        case 7u: { local = vec3(1.05, 0.0,  0.72); uv = vec2(1.0,  1.0); }
        case 8u: { local = vec3(1.05, 0.0, -0.78); uv = vec2(1.0, -1.0); }
        case 9u: { local = vec3(0.0, 0.0, -0.78); uv = vec2(0.0, -1.0); }
        case 10u: { local = vec3(0.0, 0.0,  0.72); uv = vec2(0.0,  1.0); }
        default: { local = vec3(1.05, 0.0,  0.72); uv = vec2(1.0,  1.0); }
    }

    // Flap both wings symmetrically around the body centerline (Z axis).
    let flapped = vec3(
        local.x * cos(flap),
        abs(local.x) * sin(flap),
        local.z,
    ) * scale;

    let horiz = vec3(vel.x, vel.y * 0.30, vel.z);
    let fwd = normalize(select(vec3(1.0, 0.0, 0.0), horiz, length(horiz) > 0.01));
    let right = normalize(cross(vec3(0.0, 1.0, 0.0), fwd));
    let up = cross(fwd, right);

    let world_pos = center + right * flapped.x + up * flapped.y + fwd * flapped.z;
    let pal = butterfly_palette(iid);

    return ButterflyVarying(
        frame.view_proj * vec4(world_pos, 1.0),
        world_pos,
        pal[0],
        pal[1],
        uv,
    );
}

@fragment
fn butterfly_fs(input: ButterflyVarying) -> @location(0) vec4<f32> {
    // Organic curved double-lobed butterfly wing silhouette (rounded forewing + plump hindwing!).
    let u = input.wing_uv.x;
    let v_coord = input.wing_uv.y;
    let fore_d = length((vec2(u, v_coord) - vec2(0.46, 0.34)) / vec2(0.54, 0.56));
    let hind_d = length((vec2(u, v_coord) - vec2(0.36, -0.38)) / vec2(0.42, 0.48));
    let body_d = select(2.0, abs(v_coord) * 1.25, u < 0.09);
    let wing_sdf = min(min(fore_d, hind_d), body_d);
    if wing_sdf > 1.0 {
        discard;
    }

    let view_vec = frame.camera_alpha.xyz - input.world;
    let dist = length(view_vec);
    let v = view_vec / max(dist, 0.001);

    // Subtle dark body & crisp outer wing rim accent!
    let rim = smoothstep(0.68, 0.98, wing_sdf);
    let body = 1.0 - smoothstep(0.0, 0.13, u);
    var albedo = mix(input.primary_col, input.accent_col, rim * 0.80);
    albedo = mix(albedo, vec3(0.06, 0.05, 0.04), body * 0.82);

    let sun_dir = normalize(atmos.sun_dir_int.xyz);
    let sun_int = atmos.sun_dir_int.w;
    let sky_fill = atmos.sky_ambient.xyz * 0.72 + atmos.sky_horizon.xyz * 0.38;

    // Translucent gossamer wings catch sunlit backlit glow!
    let sun_glow = 0.55 + 0.55 * pow(max(dot(-v, sun_dir), 0.0), 2.5);
    let direct = atmos.sun_color_time.xyz * (sun_int * 1.45 * sun_glow);
    var color = albedo * (sky_fill + direct);
    color = apply_aerial_perspective(color, input.world, dist);

    return vec4(finite_hdr(color), 1.0);
}

// === Sunlit Floating Dust Motes / Drifting Pollen (Day) + Bioluminescent Fireflies (Dusk & Night) ===

struct MoteVarying {
    @builtin(position) clip: vec4<f32>,
    @location(0) quad_uv: vec2<f32>,
    @location(1) @interpolate(flat) color_hdr: vec3<f32>,
    @location(2) @interpolate(flat) alpha_kind: vec2<f32>, // x = opacity, y = firefly_blend (0 = dust, 1 = firefly)
}

@vertex
fn mote_vs(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> MoteVarying {
    let cam = frame.camera_alpha.xyz;
    if atmos.water_params.z > 0.5 {
        return MoteVarying(vec4(0.0, 0.0, 2.0, 1.0), vec2(0.0), vec3(0.0), vec2(0.0));
    }

    let idf = f32(iid);
    let rnd = hash33(vec3(idf * 1.31 + 13.7, idf * 2.19 + 4.3, idf * 0.93 + 29.1));
    let rnd2 = hash33(vec3(idf * 2.77 + 31.3, idf * 1.49 + 17.9, idf * 3.13 + 8.7));

    let t = atmos.water_params.y;
    let sun_dir = normalize(atmos.sun_dir_int.xyz);
    let sun_y = sun_dir.y;
    let day_vis = smoothstep(-0.02, 0.10, sun_y);
    let firefly_time = smoothstep(0.16, -0.02, sun_y);
    let is_firefly = (iid < 140u) && (firefly_time > 0.01);

    let box_sz = vec3(28.0, 9.5, 28.0);
    let base_p = rnd * box_sz;

    // Lazy swirling 3D thermal drift (fireflies hover gently with organic wander; dust drifts softly in breeze).
    let ph = rnd.z * 6.2831853;
    let drift_spd = select(0.16 + rnd2.x * 0.14, 0.09 + rnd2.x * 0.11, is_firefly);
    let drift = vec3(
        t * drift_spd + sin(t * (0.36 + rnd2.y * 0.35) + ph) * 0.90,
        sin(t * (0.46 + rnd2.z * 0.42) + ph * 1.4) * 0.50 + t * select(0.022, 0.0, is_firefly),
        t * (drift_spd * 0.55) + cos(t * (0.32 + rnd2.x * 0.30) + ph * 1.7) * 0.90,
    );

    let rel = (fract((base_p + drift - cam) / box_sz + 0.5) - 0.5) * box_sz;
    var center = cam + rel;

    let water_y = atmos.water_params.x;
    center.y = max(center.y, water_y + 0.55 + rnd2.z * 1.2);

    let to_cam = cam - center;
    let dist = length(to_cam);
    let edge = 1.0 - max(max(abs(rel.x) / (box_sz.x * 0.5), abs(rel.z) / (box_sz.z * 0.5)), abs(rel.y) / (box_sz.y * 0.5));
    let edge_fade = smoothstep(0.0, 0.24, edge) * smoothstep(1.15, 2.7, dist) * smoothstep(112.0, 82.0, cam.y);

    var radius = 0.0;
    var col_hdr = vec3(0.0);
    var opacity = 0.0;
    var ff_blend = 0.0;

    if is_firefly {
        // Delicate warm golden-chartreuse pulsing fireflies hovering over twilight & moonlit meadows!
        let blink_wave = 0.5 + 0.5 * sin(t * (1.15 + rnd2.y * 1.45) + rnd.y * 6.2831853);
        let blink = 0.15 + 0.85 * pow(blink_wave, 3.2);
        let strength = firefly_time * edge_fade * blink;
        radius = (0.058 + rnd2.x * 0.036) * smoothstep(0.0, 0.12, strength);
        let ff_tint = mix(vec3(1.18, 1.78, 0.30), vec3(1.68, 1.40, 0.34), rnd2.z);
        col_hdr = ff_tint * (3.8 * strength);
        opacity = strength;
        ff_blend = 1.0;
    } else if day_vis > 0.01 {
        // Ultra-delicate sunlit dust motes & meadow pollen catching warm breeze sunbeams!
        let ray_dir = -to_cam / max(dist, 0.001);
        let mie = 0.72 + 1.65 * pow(max(dot(ray_dir, sun_dir), 0.0), 3.0);
        let shimmer = 0.62 + 0.38 * sin(t * (1.4 + rnd2.y * 2.2) + rnd.x * 6.2831853);
        let vis = day_vis * edge_fade;
        radius = (0.018 + rnd2.x * 0.020) * smoothstep(0.0, 0.10, vis);
        let pollen_tint = mix(vec3(1.0, 0.97, 0.88), vec3(1.0, 0.89, 0.64), rnd2.z);
        let sun_light = atmos.sun_color_time.xyz * max(atmos.sun_dir_int.w, 0.35);
        col_hdr = pollen_tint * (sun_light * 1.40 + atmos.sky_ambient.xyz * 0.55) * mie * shimmer;
        opacity = vis * (0.44 + 0.32 * clamp(mie * 0.45, 0.0, 1.0)) * shimmer;
        ff_blend = 0.0;
    }

    if radius <= 0.0005 || opacity <= 0.004 {
        return MoteVarying(vec4(0.0, 0.0, 2.0, 1.0), vec2(0.0), vec3(0.0), vec2(0.0));
    }

    var uv = vec2(0.0);
    switch vid {
        case 0u: { uv = vec2(-1.0, -1.0); }
        case 1u: { uv = vec2( 1.0, -1.0); }
        case 2u: { uv = vec2( 1.0,  1.0); }
        case 3u: { uv = vec2(-1.0, -1.0); }
        case 4u: { uv = vec2( 1.0,  1.0); }
        default: { uv = vec2(-1.0,  1.0); }
    }

    // True spherical billboard facing the eye directly (no edge-of-FOV stretching!).
    let view_dir = to_cam / max(dist, 0.001);
    let ref_up = select(vec3(0.0, 1.0, 0.0), vec3(1.0, 0.0, 0.0), abs(view_dir.y) > 0.96);
    let cam_right = normalize(cross(ref_up, view_dir));
    let cam_up = cross(view_dir, cam_right);

    let world_pos = center + (cam_right * uv.x + cam_up * uv.y) * radius;

    return MoteVarying(
        frame.view_proj * vec4(world_pos, 1.0),
        uv,
        col_hdr,
        vec2(opacity, ff_blend),
    );
}

@fragment
fn mote_fs(input: MoteVarying) -> @location(0) vec4<f32> {
    let r2 = dot(input.quad_uv, input.quad_uv);
    if r2 >= 1.0 {
        discard;
    }

    let opacity = input.alpha_kind.x;
    let is_ff = input.alpha_kind.y;

    let soft_dot = exp(-r2 * 5.0) * (1.0 - r2);
    let ff_core = exp(-r2 * 18.0);
    let ff_halo = exp(-r2 * 3.4) * (1.0 - r2) * 0.45;

    let dust_a = clamp(soft_dot * opacity, 0.0, 0.85);
    let dust_rgb = input.color_hdr * dust_a;

    let ff_rgb = input.color_hdr * (ff_core + ff_halo);
    let ff_a = clamp(ff_core * opacity * 0.78, 0.0, 0.85);

    let out_rgb = mix(dust_rgb, ff_rgb, is_ff);
    let out_a = mix(dust_a, ff_a, is_ff);
    return vec4(finite_hdr(out_rgb), out_a);
}
