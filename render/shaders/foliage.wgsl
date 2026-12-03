// Dedicated double-sided botanical foliage shader:
// - Quadratic travelling meadow wind waves + per-blade flutter + lazy hanging canopy vine sway
// - Rich root-to-tip painterly botanical gradients (grounded sod roots -> lush mid-blades -> sunlit warm tips)
// - Seamless distance horizon melt at the LOD 0 boundary (zero grass pop-in!)
// - Full 12-tap Vogel-disk PCF tree/cliff shadows, cloud shadows, sky GI, and golden backlit SSS translucency

@group(1) @binding(1) var shadow_maps: texture_depth_2d_array;
@group(1) @binding(2) var shadow_sampler: sampler_comparison;

struct FoliageVarying {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) @interpolate(flat) kind: u32,
    @location(2) h_frac: f32,
    @location(3) @interpolate(flat) tint: f32,
    @location(4) @interpolate(flat) blade_var: f32,
}

@vertex
fn foliage_vs(@location(0) position: vec3<f32>, @location(1) packed: u32) -> FoliageVarying {
    let kind = packed & 31u;
    let h_frac = f32((packed >> 5u) & 15u) / 15.0;
    let tint = f32((packed >> 9u) & 255u) / 255.0;
    let blade_var = f32((packed >> 17u) & 255u) / 255.0;
    let wind_flex = f32((packed >> 25u) & 63u) / 63.0;
    let is_hanging = ((packed >> 31u) & 1u) != 0u;

    var wp = position;
    let cam = frame.camera_alpha.xyz;
    let dist = length(wp - cam);

    // Smoothly tuck ground-cover grass into the turf just before the LOD 0 edge (~78m) so there is ZERO pop!
    let is_tree_foliage = kind == 7u || kind == 8u || kind == 9u;
    if !is_tree_foliage && h_frac > 0.01 {
        let fade = smoothstep(82.0, 58.0, dist);
        // Sink tip smoothly toward root height at the far edge of LOD 0.
        wp.y -= (1.0 - fade) * h_frac * 0.42;
    }

    // Coherent travelling meadow breeze + subtle gust swells + organic per-blade flutter!
    if wind_flex > 0.005 {
        let t = atmos.water_params.y;
        let gust_field = 0.58 + 0.42 * sin(t * 0.62 + wp.x * 0.065 + wp.z * 0.048);
        let wave = sin(t * 1.95 + wp.x * 0.22 + wp.z * 0.16) * 0.70
            + sin(t * 3.45 + wp.x * 0.52 - wp.z * 0.41 + blade_var * 6.2831853) * 0.30;
        let gust_bias = 0.25 * gust_field; // subtle prevailing meadow wind lean!
        let amp = select(0.115, 0.085, is_hanging) * wind_flex * gust_field;
        let disp = (wave + gust_bias) * amp;
        wp.x += disp;
        wp.z += disp * 0.58;
        if !is_hanging {
            // Keep arc length natural as blades bow into a gust!
            wp.y -= abs(disp) * 0.22;
        }
    }

    return FoliageVarying(
        frame.view_proj * vec4(wp, 1.0),
        wp,
        kind,
        h_frac,
        tint,
        blade_var,
    );
}

fn foliage_albedo(kind: u32, world: vec3<f32>, h: f32, tint: f32, bvar: f32) -> vec3<f32> {
    let patch_v = vnoise2(world.xz * 0.036 + vec2(3.1, -5.7));
    // Natural individual blade/leaf tonal variation (cooler emerald <-> warm sun-ripened lime!).
    let blade_shift = mix(vec3(0.88, 0.96, 1.04), vec3(1.12, 1.04, 0.86), bvar);
    let h_mid = smoothstep(0.0, 0.62, h);
    let h_tip = smoothstep(0.45, 1.0, h);

    switch kind {
        // 0: Meadow Grass — calibrated linear PBR reflectance matching voxel.wgsl Grass (zero neon blowout!)
        case 0u: {
            let root_c = mix(vec3(0.036, 0.125, 0.018), vec3(0.068, 0.165, 0.024), tint);
            let mid_c = mix(vec3(0.082, 0.225, 0.026), vec3(0.148, 0.285, 0.034), tint);
            let tip_c = mix(vec3(0.168, 0.315, 0.034), vec3(0.255, 0.365, 0.042), tint);
            let col = mix(mix(root_c, mid_c, h_mid), tip_c, h_tip);
            let macro_c = mix(col * vec3(0.90, 0.99, 1.04), col * vec3(1.12, 1.04, 0.86), patch_v);
            return macro_c * blade_shift;
        }
        // 1: Lush / Riverbank & Shade Grass — deep plush woodland emerald -> fresh sunlit jade tips!
        case 1u: {
            let root_c = mix(vec3(0.028, 0.118, 0.024), vec3(0.056, 0.160, 0.030), tint);
            let mid_c = mix(vec3(0.058, 0.215, 0.036), vec3(0.118, 0.278, 0.044), tint);
            let tip_c = mix(vec3(0.132, 0.298, 0.048), vec3(0.210, 0.348, 0.052), tint);
            let col = mix(mix(root_c, mid_c, h_mid), tip_c, h_tip);
            return mix(col * 0.92, col * 1.10, patch_v) * blade_shift;
        }
        // 2: Woodland Fern — rich botanical jade-emerald with subtle leaflet pinna ribbing!
        case 2u: {
            let root_c = vec3(0.036, 0.145, 0.044);
            let mid_c = mix(vec3(0.056, 0.228, 0.066), vec3(0.102, 0.285, 0.082), tint);
            let tip_c = vec3(0.155, 0.352, 0.095);
            let pinna = 0.94 + 0.08 * sin(h * 28.0);
            let col = mix(mix(root_c, mid_c, h_mid), tip_c, h_tip) * pinna;
            return col * blade_shift;
        }
        // 3: River Sedge & Reed blades — cool sage-emerald stalks with warm pale tips
        case 3u: {
            let root_c = vec3(0.062, 0.175, 0.058);
            let mid_c = vec3(0.105, 0.268, 0.082);
            let tip_c = vec3(0.245, 0.340, 0.105);
            return mix(mix(root_c, mid_c, h_mid), tip_c, h_tip) * blade_shift;
        }
        // 4: Velvety brown Cattail spike
        case 4u: {
            let base_c = vec3(0.19, 0.098, 0.048);
            let tip_c = vec3(0.29, 0.158, 0.082);
            return mix(base_c, tip_c, h_tip) * (0.92 + 0.16 * bvar);
        }
        // 5: Feathery Wild Shrub foliage — deep cozy shadowed inner canopy -> bright lush outer leaves!
        case 5u: {
            let inner_c = mix(vec3(0.042, 0.155, 0.040), vec3(0.075, 0.200, 0.048), tint);
            let outer_c = mix(vec3(0.095, 0.275, 0.062), vec3(0.175, 0.340, 0.075), tint);
            return mix(inner_c, outer_c, h) * blade_shift;
        }
        // 6: Woody Shrub Twigs (low) & Slender Flower Stems (upper)
        case 6u: {
            let bark_c = vec3(0.15, 0.10, 0.062);
            let stem_c = vec3(0.095, 0.245, 0.058);
            return mix(bark_c, stem_c, smoothstep(0.25, 0.70, h));
        }
        // 7: Oak Canopy Leaf Fringes & Hanging Vines (harmonized with OakLeaves!)
        case 7u: {
            let inner_c = mix(vec3(0.052, 0.185, 0.042), vec3(0.118, 0.265, 0.055), tint);
            let outer_c = mix(vec3(0.105, 0.275, 0.058), vec3(0.195, 0.355, 0.072), tint);
            return mix(inner_c, outer_c, h) * blade_shift;
        }
        // 8: Birch Canopy Leaf Fringes & Hanging Tendrils (matched to calibrated BirchLeaves!)
        case 8u: {
            let inner_c = mix(vec3(0.15, 0.26, 0.036), vec3(0.23, 0.32, 0.044), tint);
            let outer_c = mix(vec3(0.24, 0.35, 0.044), vec3(0.33, 0.41, 0.052), tint);
            return mix(inner_c, outer_c, h) * blade_shift;
        }
        // 9: Pine Conifer Needle Boughs (deep iconic alpine forest-emerald -> fresh sunlit tips)
        case 9u: {
            let inner_c = mix(vec3(0.016, 0.112, 0.044), vec3(0.042, 0.178, 0.065), tint);
            let outer_c = mix(vec3(0.040, 0.182, 0.068), vec3(0.085, 0.260, 0.095), tint);
            return mix(inner_c, outer_c, h) * blade_shift;
        }
        // 10..15: Linear-calibrated Jewel Wildflower Colonies (pure saturated hues that NEVER wash out to white under ACES!)
        case 10u: { return mix(vec3(0.42, 0.025, 0.025), vec3(0.76, 0.065, 0.055), h); } // Ruby Poppy
        case 11u: { return mix(vec3(0.56, 0.30, 0.015), vec3(0.84, 0.58, 0.035), h); }  // Sunlit Gold Buttercup
        case 12u: { return mix(vec3(0.16, 0.035, 0.46), vec3(0.32, 0.085, 0.72), h); }  // Rich Royal Alpine Lupine
        case 13u: { return mix(vec3(0.60, 0.60, 0.56), vec3(0.80, 0.80, 0.76), h); }    // Crisp Snow Daisy
        case 14u: { return mix(vec3(0.04, 0.18, 0.58), vec3(0.12, 0.38, 0.86), h); }    // Cerulean Cornflower
        case 15u: { return mix(vec3(0.46, 0.045, 0.24), vec3(0.74, 0.11, 0.42), h); }   // Alpine Magenta Rose
        // 16: Warm golden flower pollen center
        case 16u: { return vec3(0.96, 0.74, 0.10); }
        // 17: Ruby wild berry
        case 17u: { return vec3(0.84, 0.09, 0.12); }
        // 18: Deep wild blueberry
        default: { return vec3(0.14, 0.19, 0.52); }
    }
}

/// Sample one shadow cascade with smooth 8-tap rotated Vogel PCF so dappled tree shadows drape across grass!
fn sample_foliage_cascade(layer: i32, world: vec3<f32>, texel: f32, rot: f32, penumbra: f32) -> f32 {
    let light_dir = normalize(atmos.shadow_dir_blend.xyz);
    let biased = world + vec3(0.0, texel * 1.15, 0.0) + light_dir * (texel * 0.45);
    let clip = atmos.shadow_mats[layer] * vec4(biased, 1.0);
    let ndc = clip.xyz / clip.w;
    let uv = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if uv.x <= 0.002 || uv.x >= 0.998 || uv.y <= 0.002 || uv.y >= 0.998 || ndc.z <= 0.0 || ndc.z >= 1.0 {
        return 1.0;
    }

    let dim = vec2<f32>(textureDimensions(shadow_maps));
    let inv_dim = 1.0 / dim;
    let c = cos(rot);
    let s = sin(rot);
    let radius = penumbra * inv_dim;

    var sum = 0.0;
    let offsets = array<vec2<f32>, 8>(
        vec2(0.00, 0.00),
        vec2(0.36, 0.18),
        vec2(-0.28, 0.42),
        vec2(-0.52, -0.22),
        vec2(0.24, -0.60),
        vec2(0.68, -0.26),
        vec2(-0.70, 0.34),
        vec2(0.38, 0.74),
    );
    for (var i = 0; i < 8; i++) {
        let o = offsets[i];
        let ro = vec2(o.x * c - o.y * s, o.x * s + o.y * c) * radius;
        sum += textureSampleCompareLevel(shadow_maps, shadow_sampler, uv + ro, layer, ndc.z - 0.00045);
    }
    return sum * 0.125;
}

fn eval_foliage_shadow(world: vec3<f32>, view_dist: f32, pixel_xy: vec2<f32>) -> f32 {
    let strength = atmos.shadow_dir_blend.w;
    if strength <= 0.01 {
        return 1.0;
    }
    let c0_far = atmos.shadow_splits.x;
    let c1_far = atmos.shadow_splits.y;
    if view_dist >= c1_far {
        return 1.0;
    }
    let ign = fract(52.9829189 * fract(dot(pixel_xy, vec2(0.06711056, 0.00583715))));
    let rot = ign * 6.2831853;
    let low_sun_soft = mix(1.0, 1.35, smoothstep(0.45, 0.08, max(atmos.shadow_dir_blend.y, 0.0)));

    var vis = 1.0;
    if view_dist < c0_far {
        vis = sample_foliage_cascade(0, world, atmos.shadow_splits.z, rot, 1.85 * low_sun_soft);
    } else {
        vis = sample_foliage_cascade(1, world, atmos.shadow_splits.w, rot, 2.20 * low_sun_soft);
        vis = mix(vis, 1.0, smoothstep(c1_far * 0.80, c1_far, view_dist));
    }
    return mix(1.0, vis, strength);
}

@fragment
fn foliage_fs(input: FoliageVarying) -> @location(0) vec4<f32> {
    let view_vec = frame.camera_alpha.xyz - input.world;
    let dist = length(view_vec);
    let v = view_vec / max(dist, 0.001);

    let albedo = foliage_albedo(input.kind, input.world, input.h_frac, input.tint, input.blade_var);

    // Soft botanical sky-facing normal with per-blade organic tilt so blades show rich sunlit
    // layered separation even at high noon while staying velvety smooth at night!
    let ang = input.blade_var * 6.2831853;
    let n = normalize(vec3(cos(ang) * 0.40, 0.91, sin(ang) * 0.40));

    // Deep plush root ambient occlusion so dense beds of fine grass feel rich & three-dimensional!
    let ao = mix(0.34, 1.0, smoothstep(0.0, 0.78, input.h_frac));

    let sun_dir = normalize(atmos.sun_dir_int.xyz);
    let sun_int = atmos.sun_dir_int.w;
    let moon_dir = normalize(atmos.moon_dir_int.xyz);
    let moon_int = atmos.moon_dir_int.w;

    let shadow_vis = eval_foliage_shadow(input.world, dist, input.clip.xy);
    let cloud_vis = cloud_shadow_at(input.world);

    // === 1. Hemispheric Sky GI + Warm Meadow Bounce (1-to-1 matched with voxel.wgsl!) ===
    let sky_up = atmos.sky_ambient.xyz;
    let sky_hor = atmos.sky_horizon.xyz;
    let night_blend = atmos.sky_ambient.w;
    let day_blend = atmos.sky_horizon.w;

    let sky_irrad = mix(sky_hor * 0.72, sky_up * 0.96, smoothstep(-0.20, 0.80, n.y));
    let sun_side = dot(n, sun_dir) * 0.5 + 0.5;
    let bounce_albedo = vec3(0.44, 0.52, 0.32);
    let sun_bounce = atmos.sun_color_time.xyz * (sun_int * (0.14 + 0.12 * sun_side) * mix(0.65, 1.0, cloud_vis));
    let moon_bounce = atmos.moon_color_phase.xyz * (moon_int * 0.10);
    let sky_floor = mix(vec3(0.010, 0.016, 0.034), vec3(0.024, 0.042, 0.072), day_blend);

    var color = albedo * (sky_irrad + (sun_bounce + moon_bounce) * bounce_albedo * 0.50 + sky_floor) * ao;

    // === 2. Direct Sunlight (Matched 1-to-1 with voxel.wgsl; directional backlit translucency only!) ===
    if sun_int > 0.001 {
        let use_shadow = select(1.0, shadow_vis, atmos.sun_dir_int.y > 0.0);
        let direct_vis = use_shadow * cloud_vis;
        let wrap = 0.18;
        let ndl = clamp((dot(n, sun_dir) + wrap) / (1.0 + wrap), 0.0, 1.0);
        let direct_ao = mix(0.68, 1.0, ao);
        color += albedo * (ndl / ATMOS_PI) * atmos.sun_color_time.xyz * (sun_int * 2.85 * direct_vis * direct_ao);

        // True directional backlit subsurface glow only when looking through blades toward the sun!
        let tip_glow = 0.25 + 0.75 * (input.h_frac * input.h_frac);
        let back_scatter = pow(max(dot(-v, sun_dir), 0.0), 4.0) * 0.55;
        color += albedo * atmos.sun_color_time.xyz * (sun_int * 0.32 * back_scatter * tip_glow * direct_vis * ao);

        // Subtle waxy specular sheen on berries & sunlit blade arches!
        let is_glossy = input.kind == 17u || input.kind == 18u;
        let h_vec = normalize(sun_dir + v);
        let spec_pow = select(28.0, 48.0, is_glossy);
        let spec_amp = select(0.025 * input.h_frac, 0.20, is_glossy);
        let spec = pow(max(dot(n, h_vec), 0.0), spec_pow) * spec_amp * direct_vis;
        color += atmos.sun_color_time.xyz * (sun_int * spec);
    }

    // === 3. Direct Moonlight ===
    if moon_int > 0.001 {
        let use_shadow = select(1.0, shadow_vis, atmos.sun_dir_int.y <= 0.0);
        let direct_vis = use_shadow * mix(1.0, cloud_vis, 0.55);
        let ndl = clamp((dot(n, moon_dir) + 0.35) / 1.35, 0.0, 1.0);
        color += albedo * (ndl / ATMOS_PI) * atmos.moon_color_phase.xyz * (moon_int * 2.40 * direct_vis * ao);
    }

    // === 4. Purkinje Mesopic Night Shift ===
    if night_blend > 0.01 {
        let luma = dot(color, vec3(0.2126, 0.7152, 0.0722));
        let moonlit_tint = vec3(luma) * vec3(0.74, 0.88, 1.18);
        color = mix(color, moonlit_tint, night_blend * 0.56);
    }

    // === 5. Rayleigh + Mie Aerial Perspective ===
    color = apply_aerial_perspective(color, input.world, dist);
    return vec4(finite_hdr(color), 1.0);
}
