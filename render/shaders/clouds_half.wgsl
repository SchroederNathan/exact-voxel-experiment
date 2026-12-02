// Half-resolution volumetric 3D cumulus cloud pass (4x fewer pixels than full-res!).
// Samples the max depth across each 2x2 full-res depth quad so clouds march right up behind
// foreground tree/mountain edges with zero dark halos, then composites bilinearly at full-res.

@group(1) @binding(1) var depth_input: texture_2d<f32>;

struct CloudVarying {
    @builtin(position) clip: vec4<f32>,
    @location(0) ndc: vec2<f32>,
}

@vertex
fn clouds_vs(@builtin(vertex_index) i: u32) -> CloudVarying {
    let p = vec2(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    return CloudVarying(vec4(p, 0.0, 1.0), p);
}

fn cloud_view_ray(ndc: vec2<f32>) -> vec3<f32> {
    let a = frame.inverse_view_proj * vec4(ndc, 0.0, 1.0);
    let b = frame.inverse_view_proj * vec4(ndc, 0.5, 1.0);
    return normalize(b.xyz / b.w - a.xyz / a.w);
}

@fragment
fn clouds_fs(input: CloudVarying) -> @location(0) vec4<f32> {
    let coverage = atmos.cloud_params.y;
    if coverage <= 0.01 {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }

    let max_px = vec2<i32>(
        max(i32(atmos.viewport_info.x) - 1, 0),
        max(i32(atmos.viewport_info.y) - 1, 0),
    );
    let base_px = vec2<i32>(input.clip.xy) * 2;
    let d00 = textureLoad(depth_input, clamp(base_px, vec2(0), max_px), 0).r;
    let d10 = textureLoad(depth_input, clamp(base_px + vec2(1, 0), vec2(0), max_px), 0).r;
    let d01 = textureLoad(depth_input, clamp(base_px + vec2(0, 1), vec2(0), max_px), 0).r;
    let d11 = textureLoad(depth_input, clamp(base_px + vec2(1, 1), vec2(0), max_px), 0).r;

    // Any sky pixel (depth <= 0) in the 2x2 quad lets clouds march freely; full-res post_fs masks foreground edges!
    let any_sky = d00 <= 0.0 || d10 <= 0.0 || d01 <= 0.0 || d11 <= 0.0;
    let linear_depth = max(max(d00, d10), max(d01, d11));

    let ray_dir = cloud_view_ray(input.ndc);
    let cam_pos = frame.camera_alpha.xyz;
    let forward = normalize(frame.view_depth.xyz);
    let cos_ray = max(dot(ray_dir, forward), 0.05);
    let max_dist = select(linear_depth / cos_ray, 5000.0, any_sky);

    let base_y = atmos.cloud_params.z;
    let top_y = atmos.cloud_params.w;

    var t_start = 0.0;
    var t_end = 0.0;
    if abs(ray_dir.y) < 0.002 {
        if cam_pos.y < base_y || cam_pos.y > top_y {
            return vec4(0.0, 0.0, 0.0, 1.0);
        }
        t_start = 2.0;
        t_end = 900.0;
    } else {
        let t0 = (base_y - cam_pos.y) / ray_dir.y;
        let t1 = (top_y - cam_pos.y) / ray_dir.y;
        t_start = max(min(t0, t1), 0.5);
        t_end = max(t0, t1);
    }

    let max_cloud_dist = 1750.0;
    t_end = min(min(t_end, max_dist), min(max_cloud_dist, t_start + 720.0));
    if t_end <= t_start {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }

    let sun_dir = normalize(atmos.sun_dir_int.xyz);
    let moon_dir = normalize(atmos.moon_dir_int.xyz);
    let use_sun = atmos.sun_dir_int.y > -0.08;
    let light_dir = select(moon_dir, sun_dir, use_sun);
    let light_col = select(
        atmos.moon_color_phase.xyz * (atmos.moon_dir_int.w * 0.52 + 0.035),
        atmos.sun_color_time.xyz * (atmos.sun_dir_int.w * 0.98 + 0.14),
        use_sun,
    );

    let sky_top = atmos.sky_ambient.xyz;
    let sky_hor = eval_physical_sky(normalize(vec3(ray_dir.x, 0.08, ray_dir.z)), false);

    let cos_l = dot(ray_dir, light_dir);
    // Dual-lobe Henyey-Greenstein phase: crisp forward silver-lining + bright broad cumulus glow!
    let phase_fwd = hg_phase(cos_l, 0.72);
    let phase_back = hg_phase(cos_l, -0.18);
    let phase = mix(phase_back, phase_fwd, 0.60) * 2.4 + 0.64;

    let steps = i32(clamp(atmos.water_params.w, 32.0, 60.0));
    let span = t_end - t_start;
    let ign = fract(52.9829189 * fract(dot(input.clip.xy, vec2(0.06711056, 0.00583715))));

    var accum = vec3(0.0);
    var trans = 1.0;
    let sigma_t = 0.095;
    let inv_steps = 1.0 / f32(steps);
    let light_steps = array<f32, 3>(12.0, 32.0, 68.0);
    let light_weights = array<f32, 3>(1.0, 1.5, 2.2);
    // Warm sunlight bounced up from sunlit terrain gently warms cloud undersides!
    let ground_up_bounce = light_col * vec3(0.24, 0.27, 0.19) * select(0.12, 0.32, use_sun);

    for (var i = 0; i < 60; i++) {
        if i >= steps || trans < 0.015 {
            break;
        }
        let u0 = f32(i) * inv_steps;
        let u1 = f32(i + 1) * inv_steps;
        let um = (f32(i) + ign) * inv_steps;
        // Quadratic-weighted step distribution: ~2.2x finer steps on near/overhead billowing undersides!
        let f0 = u0 * (0.45 + 0.55 * u0);
        let f1 = u1 * (0.45 + 0.55 * u1);
        let fm = um * (0.45 + 0.55 * um);
        let t = t_start + span * fm;
        let step_dt = span * (f1 - f0);

        let raw_pos = cam_pos + ray_dir * t;
        let h_dist2 = dot(raw_pos.xz - cam_pos.xz, raw_pos.xz - cam_pos.xz);
        let pos = vec3(raw_pos.x, raw_pos.y + h_dist2 * 0.000010, raw_pos.z);

        let coarse = sample_cloud_density(pos, false);
        if coarse > 0.003 {
            let d = sample_cloud_density(pos, true);
            if d > 0.003 {
                // 3 exponentially spaced light steps capture both crisp puff self-shadowing & deep cores!
                var light_od = 0.0;
                for (var j = 0; j < 3; j++) {
                    let lpos = pos + light_dir * light_steps[j];
                    light_od += sample_cloud_density(lpos, false) * light_weights[j] * 1.05;
                }

                // Sculptural multi-scattering + Beer-Powder edge silver-lining (rich 3D bellies, bright sunlit crowns!)
                let ms0 = exp(-light_od * 1.18);
                let ms1 = exp(-light_od * 0.34) * 0.28;
                let ms2 = exp(-light_od * 0.11) * 0.09;
                let powder = 1.0 - exp(-light_od * 2.2) * 0.45 * (1.0 - max(cos_l, 0.0));
                let direct_atten = (ms0 * powder + ms1 + ms2) * 0.88;

                let h_frac = clamp((pos.y - base_y) / max(top_y - base_y, 1.0), 0.0, 1.0);
                let crown_lift = 0.72 + 0.52 * smoothstep(0.18, 0.80, h_frac);

                // Sculptural cool-blue/sunset-plum shaded bellies + bright luminous crowns!
                let belly_col = mix(sky_top * 0.40, sky_hor * 0.30, 0.36) + ground_up_bounce * (1.0 - h_frac) * 0.65;
                let crown_col = mix(sky_hor * 0.46, sky_top * 0.88, 0.68);
                let ambient_cloud = mix(belly_col, crown_col, smoothstep(0.12, 0.82, h_frac));
                let scatter = light_col * (direct_atten * phase * crown_lift) + ambient_cloud;

                let far_fade = smoothstep(max_cloud_dist, max_cloud_dist * 0.54, t);
                let span_fade = smoothstep(t_end, t_start + span * 0.76, t);
                let step_d = d * min(far_fade, span_fade);
                let step_trans = exp(-step_d * step_dt * sigma_t);
                let step_contrib = scatter * (1.0 - step_trans);

                accum += trans * step_contrib;
                trans *= step_trans;
            }
        }
    }

    return vec4(finite_hdr(accum), clamp(trans, 0.0, 1.0));
}
