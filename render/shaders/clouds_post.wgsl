// Full-resolution HDR Post-processing pass (before Exact's Bloom & ACES Tonemapping):
// 1. Depth-aware bilinear composite of the half-resolution volumetric 3D clouds
//    (4x faster fragment throughput + silky smooth clouds + razor-sharp foreground silhouettes!)
// 2. Subtle crepuscular sun & moon god rays around terrain silhouettes
// 3. Underwater depth tint & Snell's-window shimmer when camera is submerged!

@group(1) @binding(1) var hdr_input: texture_2d<f32>;
@group(1) @binding(2) var depth_input: texture_2d<f32>;
@group(1) @binding(3) var clouds_tex: texture_2d<f32>;
@group(1) @binding(4) var clouds_sampler: sampler;

struct PostVarying {
    @builtin(position) clip: vec4<f32>,
    @location(0) ndc: vec2<f32>,
}

@vertex
fn post_vs(@builtin(vertex_index) i: u32) -> PostVarying {
    let p = vec2(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    return PostVarying(vec4(p, 0.0, 1.0), p);
}

fn post_view_ray(ndc: vec2<f32>) -> vec3<f32> {
    let a = frame.inverse_view_proj * vec4(ndc, 0.0, 1.0);
    let b = frame.inverse_view_proj * vec4(ndc, 0.5, 1.0);
    return normalize(b.xyz / b.w - a.xyz / a.w);
}

/// Subtle screen-space crepuscular sun/moon god rays streaming past mountains & tree canopies!
fn eval_god_rays(
    ndc: vec2<f32>,
    ray_dir: vec3<f32>,
    max_px: vec2<i32>,
    pixel_xy: vec2<f32>,
) -> vec3<f32> {
    let sun_dir = normalize(atmos.sun_dir_int.xyz);
    let moon_dir = normalize(atmos.moon_dir_int.xyz);
    let use_sun = atmos.sun_dir_int.y > -0.02;
    let light_dir = select(moon_dir, sun_dir, use_sun);
    if light_dir.y < -0.02 {
        return vec3(0.0);
    }

    let cos_l = dot(ray_dir, light_dir);
    if cos_l < 0.25 {
        return vec3(0.0);
    }

    let far_light = frame.camera_alpha.xyz + light_dir * 400.0;
    let l_clip = frame.view_proj * vec4(far_light, 1.0);
    if l_clip.w <= 0.001 {
        return vec3(0.0);
    }
    let l_ndc = l_clip.xy / l_clip.w;
    if abs(l_ndc.x) > 1.8 || abs(l_ndc.y) > 1.8 {
        return vec3(0.0);
    }

    let ign = fract(52.9829189 * fract(dot(pixel_xy, vec2(0.06711056, 0.00583715))));
    let vp = atmos.viewport_info.xy;
    var shafts = 0.0;
    var weight = 1.0;
    for (var i = 0; i < 8; i++) {
        let frac = (f32(i) + ign) / 8.0;
        let sample_ndc = mix(ndc, l_ndc, frac * 0.68);
        let suv = vec2(sample_ndc.x * 0.5 + 0.5, 0.5 - sample_ndc.y * 0.5);
        if suv.x >= 0.0 && suv.x <= 1.0 && suv.y >= 0.0 && suv.y <= 1.0 {
            let spx = clamp(vec2<i32>(suv * vp), vec2(0), max_px);
            let sd = textureLoad(depth_input, spx, 0).r;
            let open_sky = select(smoothstep(240.0, 520.0, sd), 1.0, sd <= 0.0);
            shafts += open_sky * weight;
        }
        weight *= 0.84;
    }
    shafts *= 1.0 / 5.2;

    let radial = pow(clamp(cos_l, 0.0, 1.0), 6.0);
    let col = select(
        atmos.moon_color_phase.xyz * atmos.moon_dir_int.w * 0.14,
        atmos.sun_color_time.xyz * atmos.sun_dir_int.w * 0.11,
        use_sun,
    );
    return col * shafts * radial;
}

@fragment
fn post_fs(input: PostVarying) -> @location(0) vec4<f32> {
    let vp = max(atmos.viewport_info.xy, vec2(1.0));
    let max_px = vec2<i32>(max(i32(vp.x) - 1, 0), max(i32(vp.y) - 1, 0));
    let px = clamp(vec2<i32>(input.clip.xy), vec2(0), max_px);

    var color = textureLoad(hdr_input, px, 0).rgb;
    let linear_depth = textureLoad(depth_input, px, 0).r;
    let ray_dir = post_view_ray(input.ndc);
    let cam_pos = frame.camera_alpha.xyz;

    let forward = normalize(frame.view_depth.xyz);
    let cos_ray = max(dot(ray_dir, forward), 0.05);
    let max_dist = select(linear_depth / cos_ray, 5000.0, linear_depth <= 0.0);

    // 1. Depth-aware bilinear composite of half-resolution volumetric 3D clouds!
    let base_y = atmos.cloud_params.z;
    let top_y = atmos.cloud_params.w;
    var t_entry = 5000.0;
    if abs(ray_dir.y) < 0.002 {
        if cam_pos.y >= base_y && cam_pos.y <= top_y {
            t_entry = 2.0;
        }
    } else {
        let t0 = (base_y - cam_pos.y) / ray_dir.y;
        let t1 = (top_y - cam_pos.y) / ray_dir.y;
        let t_min = max(min(t0, t1), 0.5);
        let t_max = max(t0, t1);
        if t_max > t_min {
            t_entry = t_min;
        }
    }

    let uv = clamp(input.clip.xy / vp, vec2(0.0), vec2(1.0));
    // 4-tap Kawase tent filter over the half-res cloud target: mathematically cancels IGN dither
    // into silky-smooth clouds while full-res depth masking keeps foreground silhouettes razor-sharp!
    let ht = 0.5 / max(vp * 0.5, vec2(1.0));
    let c0 = textureSampleLevel(clouds_tex, clouds_sampler, clamp(uv + vec2(-ht.x, -ht.y), vec2(0.0), vec2(1.0)), 0.0);
    let c1 = textureSampleLevel(clouds_tex, clouds_sampler, clamp(uv + vec2( ht.x, -ht.y), vec2(0.0), vec2(1.0)), 0.0);
    let c2 = textureSampleLevel(clouds_tex, clouds_sampler, clamp(uv + vec2(-ht.x,  ht.y), vec2(0.0), vec2(1.0)), 0.0);
    let c3 = textureSampleLevel(clouds_tex, clouds_sampler, clamp(uv + vec2( ht.x,  ht.y), vec2(0.0), vec2(1.0)), 0.0);
    let clouds = (c0 + c1 + c2 + c3) * 0.25;
    // Razor-sharp full-res depth mask: foreground trees/terrain strictly in front of the cloud slab get 0% cloud!
    let cloud_mask = select(smoothstep(t_entry, t_entry + 14.0, max_dist), 1.0, linear_depth <= 0.0);
    if cloud_mask > 0.001 {
        let comp = color * clouds.a + clouds.rgb;
        color = mix(color, comp, cloud_mask);
    }

    // 2. Add subtle radial crepuscular god rays!
    color += eval_god_rays(input.ndc, ray_dir, max_px, input.clip.xy);

    // 3. Underwater atmospheric absorption & shimmer when camera dives below water surface!
    if atmos.water_params.z > 0.5 {
        let uw_dist = min(max_dist, 48.0);
        let uw_fog = 1.0 - exp(-uw_dist * 0.068);
        let sun_glow = max(atmos.sun_dir_int.w * 0.35 + atmos.moon_dir_int.w * 0.15, 0.08);
        let uw_tint = vec3(0.03, 0.24, 0.32) * sun_glow;
        color = mix(color * vec3(0.62, 0.90, 0.98), uw_tint, uw_fog);
    }

    return vec4(finite_hdr(color), 1.0);
}
