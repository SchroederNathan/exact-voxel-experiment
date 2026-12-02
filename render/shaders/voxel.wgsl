// Clean stylized voxel wilderness shading:
// - Smooth, noise-free stylized terrain & lush wind-swaying 3D foliage
// - Shoreline wetness darkening & glossy grazing reflections along rivers and lakes
// - Cook-Torrance GGX specular + Schlick Fresnel + smoothness-gated grazing sky reflections
// - 12-tap distance-softened Vogel-disk PCF sun/moon shadows + moving cloud shadows
// - Colored multi-bounce AO, 3-band hemispheric sky GI, warm terrain bounce, and foliage translucency
// - Natural Purkinje mesopic night grading + Rayleigh/Mie sun-aligned aerial perspective

@group(1) @binding(1) var shadow_maps: texture_depth_2d_array;
@group(1) @binding(2) var shadow_sampler: sampler_comparison;

struct VoxelVarying {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) @interpolate(flat) normal: vec3<f32>,
    @location(2) @interpolate(flat) block_id: u32,
    @location(3) ao: f32,
    @location(4) @interpolate(flat) tint: f32,
    @location(5) @interpolate(flat) flags: u32, // bits 1..5: variant
}

fn unpack_normal(idx: u32) -> vec3<f32> {
    switch idx {
        case 0u: { return vec3(1.0, 0.0, 0.0); }
        case 1u: { return vec3(-1.0, 0.0, 0.0); }
        case 2u: { return vec3(0.0, 1.0, 0.0); }
        case 3u: { return vec3(0.0, -1.0, 0.0); }
        case 4u: { return vec3(0.0, 0.0, 1.0); }
        default: { return vec3(0.0, 0.0, -1.0); }
    }
}

@vertex
fn voxel_vs(@location(0) position: vec3<f32>, @location(1) packed: u32) -> VoxelVarying {
    let normal_idx = packed & 7u;
    let block_id = (packed >> 3u) & 63u;
    let ao_raw = f32((packed >> 9u) & 3u) / 3.0;
    let tint = f32((packed >> 11u) & 255u) / 255.0;
    let flags = (packed >> 19u) & 31u;

    var world_pos = position;
    // Gentle rolling breeze on wind-flagged upper foliage vertices (roots stay locked to ground!).
    if (flags & 1u) != 0u {
        let t = atmos.water_params.y;
        let phase = position.x * 0.25 + position.z * 0.20;
        let gust = 0.65 + 0.35 * sin(t * 0.55 + position.x * 0.055 - position.z * 0.048);
        let wave = sin(t * 2.15 + phase) * 0.72 + sin(t * 3.65 + phase * 1.85 + 1.3) * 0.28;
        var amp = 0.052;
        if block_id == 20u {
            amp = 0.092; // tall river reeds sway gracefully
        } else if block_id == 23u {
            amp = 0.018; // leafy shrubs rustle softly
        } else if block_id == 22u {
            amp = 0.040; // woodland ferns nod gently
        }
        let sway = wave * gust * amp;
        world_pos.x += sway;
        world_pos.z += sway * 0.52;
        world_pos.y -= abs(sway) * 0.14;
    }

    return VoxelVarying(
        frame.view_proj * vec4(world_pos, 1.0),
        world_pos,
        unpack_normal(normal_idx),
        block_id,
        ao_raw,
        tint,
        flags,
    );
}

fn block_material(
    block_id: u32,
    world: vec3<f32>,
    normal: vec3<f32>,
    tint: f32,
    variant: u32,
) -> vec4<f32> {
    // Returns clean, noise-free stylized linear albedo.rgb and roughness.w.
    // Smooth landscape-scale color drift keeps sweeping meadows & woods organic without pixel static!
    let patch_v = vnoise2(world.xz * 0.032 + vec2(3.1, -5.7));
    let top_face = normal.y > 0.5;
    let frac_p = fract(world - normal * 0.002);

    switch block_id {
        // Grass (2) — clean sunlit meadow turf with soft landscape hue flow & crisp turf overhang
        case 2u: {
            let grass_base = mix(vec3(0.118, 0.258, 0.062), vec3(0.205, 0.322, 0.074), tint);
            let grass_top = mix(grass_base * vec3(0.93, 0.99, 1.04), grass_base * vec3(1.08, 1.02, 0.90), patch_v);
            let dirt = mix(vec3(0.148, 0.100, 0.064), vec3(0.168, 0.114, 0.074), patch_v);
            if top_face || (normal.y > -0.5 && frac_p.y > 0.78) {
                return vec4(grass_top, 0.95);
            }
            return vec4(dirt, 0.96);
        }
        // LushGrass (3) — clean deep emerald riverside & woodland turf
        case 3u: {
            let lush_base = mix(vec3(0.072, 0.238, 0.066), vec3(0.144, 0.312, 0.076), tint);
            let lush = mix(lush_base * 0.94, lush_base * 1.07, patch_v);
            if top_face || (normal.y > -0.5 && frac_p.y > 0.74) {
                return vec4(lush, 0.94);
            }
            return vec4(vec3(0.132, 0.090, 0.058), 0.96);
        }
        // Dirt (4) — smooth warm earth
        case 4u: {
            let d = mix(vec3(0.158, 0.106, 0.068), vec3(0.180, 0.120, 0.078), patch_v);
            return vec4(d, 0.95);
        }
        // Sand (5) — smooth warm golden riverbar sand with ultra-soft wave shading
        case 5u: {
            let wave = 0.985 + 0.015 * sin(world.x * 0.65 + world.z * 0.45);
            return vec4(vec3(0.58, 0.50, 0.34) * wave, 0.86);
        }
        // Gravel (6) — calm smooth river-stone warm gray
        case 6u: {
            let g = mix(vec3(0.26, 0.25, 0.24), vec3(0.32, 0.30, 0.28), patch_v);
            return vec4(g, 0.88);
        }
        // Limestone (7) — clean warm cliff stone with gentle broad strata bands
        case 7u: {
            let strata = 0.95 + 0.05 * sin(world.y * 0.75);
            return vec4(vec3(0.46, 0.43, 0.37) * strata, 0.84);
        }
        // Granite (8) — clean cool highland stone
        case 8u: {
            let gr = mix(vec3(0.25, 0.26, 0.28), vec3(0.31, 0.31, 0.33), patch_v);
            return vec4(gr, 0.84);
        }
        // Slate (9) — deep smooth mountain slate
        case 9u: {
            let sl = mix(vec3(0.15, 0.17, 0.21), vec3(0.20, 0.22, 0.26), patch_v);
            return vec4(sl, 0.80);
        }
        // Snow (10) — clean velvety alpine snow
        case 10u: {
            return vec4(vec3(0.86, 0.90, 0.96), 0.56);
        }
        // OakLog (11) — smooth warm oak wood
        case 11u: {
            let bark = mix(vec3(0.165, 0.112, 0.068), vec3(0.195, 0.132, 0.082), patch_v);
            return vec4(bark, 0.90);
        }
        // OakLeaves (12) — clean lush sunlit oak foliage
        case 12u: {
            let leaf = mix(vec3(0.068, 0.218, 0.050), vec3(0.148, 0.304, 0.066), tint);
            return vec4(mix(leaf * 0.93, leaf * 1.07, patch_v), 0.80);
        }
        // PineLog (13) — deep smooth pine trunk
        case 13u: {
            return vec4(vec3(0.138, 0.090, 0.058), 0.91);
        }
        // PineLeaves (14) — calm deep alpine spruce green
        case 14u: {
            let pine = mix(vec3(0.040, 0.142, 0.062), vec3(0.074, 0.202, 0.092), tint);
            return vec4(mix(pine * 0.93, pine * 1.07, patch_v), 0.82);
        }
        // BirchLog (15) — crisp pale birch bark with sleek, delicate horizontal lenticel dashes
        case 15u: {
            let cell = floor(vec3(world.x * 1.6, world.y * 8.0, world.z * 1.6));
            let dash = hash13(cell);
            let bark = select(vec3(0.81, 0.79, 0.74), vec3(0.20, 0.19, 0.18), dash > 0.90 && !top_face);
            return vec4(bark, 0.78);
        }
        // BirchLeaves (16) — airy sunlit golden-green birch leaves
        case 16u: {
            let birch = mix(vec3(0.19, 0.33, 0.072), vec3(0.31, 0.41, 0.088), tint);
            return vec4(mix(birch * 0.94, birch * 1.06, patch_v), 0.78);
        }
        // MossStone (17) — smooth river boulder with clean moss cap
        case 17u: {
            if top_face || (normal.y > -0.5 && frac_p.y > 0.72) {
                return vec4(vec3(0.095, 0.245, 0.076), 0.88);
            }
            return vec4(vec3(0.27, 0.28, 0.27), 0.86);
        }
        // Clay (18) — clean smooth moist riverbank silt
        case 18u: {
            return vec4(vec3(0.30, 0.28, 0.25), 0.82);
        }
        // MeadowFlower (19) — 6 vibrant harmonious meadow blooms
        case 19u: {
            var bloom = vec3(0.92, 0.19, 0.17); // 0: poppy coral-red
            if variant == 1u { bloom = vec3(0.98, 0.77, 0.12); }      // 1: buttercup gold
            else if variant == 2u { bloom = vec3(0.58, 0.42, 0.94); } // 2: soft lavender
            else if variant == 3u { bloom = vec3(0.96, 0.95, 0.90); } // 3: cream daisy
            else if variant == 4u { bloom = vec3(0.28, 0.62, 0.96); } // 4: sky cornflower
            else if variant == 5u { bloom = vec3(0.95, 0.48, 0.68); } // 5: wild rose pink
            return vec4(bloom, 0.72);
        }
        // Reeds (20) — swaying riverside stalks + velvety brown cattails (variant == 1u)
        case 20u: {
            if variant == 1u {
                return vec4(vec3(0.24, 0.125, 0.068), 0.88);
            }
            let reed = mix(vec3(0.11, 0.27, 0.085), vec3(0.16, 0.33, 0.095), patch_v);
            return vec4(reed, 0.82);
        }
        // Fern (22) — cool lush woodland jade-emerald fern fronds
        case 22u: {
            let fern = mix(vec3(0.052, 0.225, 0.068), vec3(0.115, 0.305, 0.095), tint);
            return vec4(mix(fern * 0.94, fern * 1.08, patch_v), 0.80);
        }
        // Shrub (23) — organic leafy bush + optional wild berries (variant 1 = ruby, 2 = blueberry)
        case 23u: {
            if variant == 1u {
                return vec4(vec3(0.80, 0.10, 0.12), 0.42);
            }
            if variant == 2u {
                return vec4(vec3(0.14, 0.19, 0.50), 0.46);
            }
            let bush = mix(vec3(0.060, 0.205, 0.052), vec3(0.125, 0.275, 0.068), tint);
            return vec4(mix(bush * 0.94, bush * 1.07, patch_v), 0.84);
        }
        // TallGrass (21) — fresh luminous sunlit meadow grass blades
        default: {
            let blade = mix(vec3(0.135, 0.305, 0.072), vec3(0.235, 0.382, 0.082), tint);
            return vec4(mix(blade * 0.94, blade * 1.08, patch_v), 0.84);
        }
    }
}

/// Jimenez colored multi-bounce ambient occlusion approximation: keeps crevices rich, never muddy black!
fn multibounce_ao(ao: f32, albedo: vec3<f32>) -> vec3<f32> {
    let a = 2.0404 * albedo - 0.3324;
    let b = -4.7951 * albedo + 0.6417;
    let c = 2.7552 * albedo + 0.6903;
    return max(vec3(ao), ((ao * a + b) * ao + c) * ao);
}

/// Physically-based Cook-Torrance GGX specular + energy-conserving Lambert diffuse BRDF.
fn eval_ggx_brdf(
    albedo: vec3<f32>,
    roughness: f32,
    f0: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    wrap: f32,
) -> vec3<f32> {
    let raw_ndl = dot(n, l);
    let ndl_diff = clamp((raw_ndl + wrap) / (1.0 + wrap), 0.0, 1.0);
    if ndl_diff <= 0.0001 {
        return vec3(0.0);
    }

    let ndl = max(raw_ndl, 0.0);
    let ndv = max(dot(n, v), 0.001);
    var spec = vec3(0.0);
    if ndl > 0.001 {
        let h = normalize(l + v);
        let ndh = max(dot(n, h), 0.0);
        let vdh = max(dot(v, h), 0.0);

        let a = max(roughness * roughness, 0.025);
        let a2 = a * a;
        let denom = ndh * ndh * (a2 - 1.0) + 1.0;
        let d = a2 / (ATMOS_PI * denom * denom);

        let k = (roughness + 1.0) * (roughness + 1.0) * 0.125;
        let g1_v = ndv / (ndv * (1.0 - k) + k);
        let g1_l = ndl / (ndl * (1.0 - k) + k);
        let g = g1_v * g1_l;

        let fres = f0 + (vec3(1.0) - f0) * pow(1.0 - vdh, 5.0);
        spec = (d * g * fres) / max(4.0 * ndv * ndl, 0.001);
        let kd = vec3(1.0) - fres;
        return kd * albedo * (ndl_diff / ATMOS_PI) + spec * ndl;
    }
    return albedo * (ndl_diff / ATMOS_PI);
}

/// Sample one shadow cascade with 12-tap rotated Vogel-disk soft penumbra PCF.
fn sample_cascade(layer: i32, world: vec3<f32>, n_geom: vec3<f32>, texel: f32, rot: f32, penumbra: f32) -> f32 {
    let light_dir = normalize(atmos.shadow_dir_blend.xyz);
    let ndl = max(dot(n_geom, light_dir), 0.0);
    let normal_bias = texel * (1.05 + 1.55 * (1.0 - ndl));
    let biased = world + n_geom * normal_bias + light_dir * (texel * 0.35);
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
    let offsets = array<vec2<f32>, 12>(
        vec2(0.00, 0.00),
        vec2(0.32, 0.14),
        vec2(-0.24, 0.34),
        vec2(-0.46, -0.18),
        vec2(0.20, -0.52),
        vec2(0.62, -0.20),
        vec2(0.26, 0.68),
        vec2(-0.68, 0.28),
        vec2(-0.34, -0.74),
        vec2(0.76, 0.48),
        vec2(-0.88, -0.36),
        vec2(0.42, -0.88),
    );
    for (var i = 0; i < 12; i++) {
        let o = offsets[i];
        let ro = vec2(o.x * c - o.y * s, o.x * s + o.y * c) * radius;
        sum += textureSampleCompareLevel(shadow_maps, shadow_sampler, uv + ro, layer, ndc.z - 0.00042);
    }
    return sum * (1.0 / 12.0);
}

fn eval_voxel_shadow(world: vec3<f32>, n_geom: vec3<f32>, view_dist: f32, pixel_xy: vec2<f32>) -> f32 {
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
    // Soft photographic sunlight penumbra (slightly softer at grazing/low sun angles!).
    let low_sun_soft = mix(1.0, 1.35, smoothstep(0.45, 0.08, max(atmos.shadow_dir_blend.y, 0.0)));

    var vis = 1.0;
    if view_dist < c0_far {
        let s0 = sample_cascade(0, world, n_geom, atmos.shadow_splits.z, rot, 1.85 * low_sun_soft);
        let blend_start = c0_far * 0.82;
        if view_dist > blend_start {
            let s1 = sample_cascade(1, world, n_geom, atmos.shadow_splits.w, rot, 2.25 * low_sun_soft);
            let t = smoothstep(blend_start, c0_far, view_dist);
            vis = mix(s0, s1, t);
        } else {
            vis = s0;
        }
    } else {
        vis = sample_cascade(1, world, n_geom, atmos.shadow_splits.w, rot, 2.25 * low_sun_soft);
        let fade = smoothstep(c1_far * 0.82, c1_far, view_dist);
        vis = mix(vis, 1.0, fade);
    }

    return mix(1.0, vis, strength);
}

@fragment
fn voxel_fs(input: VoxelVarying) -> @location(0) vec4<f32> {
    let n_geom = normalize(input.normal);
    let view_vec = frame.camera_alpha.xyz - input.world;
    let dist = length(view_vec);
    let v = view_vec / max(dist, 0.001);

    let variant = (input.flags >> 1u) & 15u;
    let mat = block_material(input.block_id, input.world, n_geom, input.tint, variant);
    var albedo = mat.rgb;
    var roughness = mat.w;

    // Shoreline wetness darkening & glossy specular along rivers and lake banks!
    let water_y = atmos.water_params.x;
    let is_porous_shore = input.block_id == 4u || input.block_id == 5u || input.block_id == 6u
        || input.block_id == 7u || input.block_id == 8u || input.block_id == 9u
        || input.block_id == 17u || input.block_id == 18u;
    let wet = select(
        0.0,
        smoothstep(water_y + 0.85, water_y + 0.02, input.world.y) * smoothstep(water_y - 3.0, water_y - 0.1, input.world.y),
        is_porous_shore,
    );
    albedo *= mix(1.0, 0.56, wet);
    roughness = mix(roughness, 0.16, wet);

    // Clean crisp geometric normal, with Breath-of-the-Wild upward-blended normals on slender grass,
    // ferns, and reeds so foliage harmonizes seamlessly with the turf beneath it day AND night!
    let is_blade = input.block_id == 20u || input.block_id == 21u || input.block_id == 22u;
    let n = select(n_geom, normalize(mix(n_geom, vec3(0.0, 1.0, 0.0), 0.78)), is_blade);

    // Smooth per-vertex AO upgraded with Jimenez multi-bounce colored AO!
    let ao_scalar = mix(0.32, 1.0, pow(clamp(input.ao, 0.0, 1.0), 0.72));
    let ao_col = multibounce_ao(ao_scalar, albedo);

    let sun_dir = normalize(atmos.sun_dir_int.xyz);
    let sun_int = atmos.sun_dir_int.w;
    let moon_dir = normalize(atmos.moon_dir_int.xyz);
    let moon_int = atmos.moon_dir_int.w;

    let shadow_vis = eval_voxel_shadow(input.world, n_geom, dist, input.clip.xy);
    let cloud_vis = cloud_shadow_at(input.world);

    // === 1. Physically-Balanced ~5.5:1 Key-to-Fill Hemispheric Sky GI + Warm Terrain Bounce ===
    // Cool luminous azure sky fills shadows cleanly while direct sun creates unmistakable sculptural contrast!
    let sky_up = atmos.sky_ambient.xyz;
    let sky_hor = atmos.sky_horizon.xyz;
    let night_blend = atmos.sky_ambient.w;
    let day_blend = atmos.sky_horizon.w;

    // Emphasize cool zenith skylight on upward-facing shadowed ground so shadows read rich cool blue-emerald
    // against warm golden direct sunlight (never milky or washed out!).
    let sun_side = dot(n, sun_dir) * 0.5 + 0.5;
    let sky_irrad = mix(sky_hor * 0.52, sky_up * 0.78, smoothstep(-0.35, 0.75, n.y));

    // Subtle warm sunlit terrain bounce lifting tree undersides & shadowed vertical banks!
    let bounce_albedo = vec3(0.42, 0.48, 0.30);
    let sun_bounce_light = atmos.sun_color_time.xyz * (sun_int * (0.11 + 0.10 * sun_side) * mix(0.55, 1.0, cloud_vis));
    let moon_bounce_light = atmos.moon_color_phase.xyz * (moon_int * 0.10);
    let ground_weight = 0.28 + 0.72 * clamp(-n.y * 0.6 + 0.4, 0.0, 1.0);
    let ground_bounce = (sun_bounce_light + moon_bounce_light) * bounce_albedo * ground_weight;

    // Subtle directional face separation for readable voxel relief even in full shadow
    // (slender upward-blended grass/fern/reed blades stay soft & cohesive without dark sides!).
    let raw_face_sep = select(
        select(0.94, 0.86, abs(n_geom.x) > 0.5),
        select(0.76, 1.0, n_geom.y > 0.5),
        abs(n_geom.y) > 0.5,
    );
    let face_sep = select(raw_face_sep, 0.98, is_blade);

    // Modest cool atmospheric shadow floor so sunrise/sunset shadows stay legible indigo-blue, never crushed black!
    let sky_floor = mix(vec3(0.009, 0.014, 0.030), vec3(0.030, 0.056, 0.108), day_blend);
    let indirect_diffuse = (sky_irrad + ground_bounce + sky_floor) * face_sep;
    var color = albedo * indirect_diffuse * ao_col;

    // Smoothness-gated Fresnel Sky Specular Reflection: matte grass stays dry & velvety, while
    // wet shoreline stones, snow crystals, slate, and birch bark catch realistic grazing sky sheen!
    let ndv = max(dot(n, v), 0.001);
    let f0 = select(vec3(0.04), vec3(0.028), input.block_id == 10u);
    let refl = reflect(-v, n);
    let refl_sky = mix(sky_hor * 0.75, sky_up * 1.05, smoothstep(-0.15, 0.70, refl.y));
    let smoothness = clamp(1.0 - roughness, 0.0, 1.0);
    let fresnel_ibl = f0 + (max(vec3(smoothness), f0) - f0) * pow(1.0 - ndv, 5.0);
    let spec_ao = mix(0.45, 1.0, ao_scalar);
    color += refl_sky * fresnel_ibl * spec_ao * (smoothness * smoothness) * mix(0.45, 0.95, wet);

    // Foliage & grass properties (soft wrap diffuse + warm sunlit subsurface translucency!).
    let is_foliage = input.block_id == 12u || input.block_id == 14u || input.block_id == 16u
        || input.block_id >= 19u;
    let is_delicate_flora = input.block_id == 19u || input.block_id == 20u
        || input.block_id == 21u || input.block_id == 22u;
    let wrap = select(select(0.0, 0.28, is_foliage), 0.38, is_delicate_flora);

    // === 2. Direct Sunlight (Crisp High-Contrast Cook-Torrance GGX + Soft PCF + Cloud Shadows) ===
    if sun_int > 0.001 {
        let use_shadow = select(1.0, shadow_vis, atmos.sun_dir_int.y > 0.0);
        let direct_vis = use_shadow * cloud_vis;
        let brdf = eval_ggx_brdf(albedo, roughness, f0, n, v, sun_dir, wrap);
        let direct_ao = mix(0.62, 1.0, ao_scalar);
        color += brdf * atmos.sun_color_time.xyz * (sun_int * 3.75 * direct_vis * direct_ao);

        // Organic sunlit leaf/reed/grass subsurface glow (especially dramatic at sunrise & sunset!).
        if is_foliage {
            let back_scatter = pow(max(dot(-v, sun_dir), 0.0), 3.2) * 0.68 + 0.14 * max(dot(-n, sun_dir), 0.0);
            let sss_vis = mix(0.25, 1.0, direct_vis);
            color += albedo * atmos.sun_color_time.xyz * (sun_int * 0.52 * back_scatter * sss_vis * ao_scalar);
        }
    }

    // === 3. Direct Moonlight (Silvery Cook-Torrance GGX + Crisp Night Shadows) ===
    if moon_int > 0.001 {
        let use_shadow = select(1.0, shadow_vis, atmos.sun_dir_int.y <= 0.0);
        let direct_vis = use_shadow * mix(1.0, cloud_vis, 0.55);
        let brdf = eval_ggx_brdf(albedo, roughness, f0, n, v, moon_dir, wrap * 0.5);
        let direct_ao = mix(0.65, 1.0, ao_scalar);
        color += brdf * atmos.moon_color_phase.xyz * (moon_int * 2.45 * direct_vis * direct_ao);
    }

    // === 4. Purkinje Mesopic Night Color Shift ===
    // Real low-light night vision desaturates saturated greens toward serene silvery-indigo moonlight!
    if night_blend > 0.01 {
        let luma = dot(color, vec3(0.2126, 0.7152, 0.0722));
        let moonlit_tint = vec3(luma) * vec3(0.74, 0.88, 1.18);
        color = mix(color, moonlit_tint, night_blend * 0.56);
    }

    // === 5. Physical Rayleigh Blue + Sun-Aligned Mie Aerial Perspective ===
    color = apply_aerial_perspective(color, input.world, dist);
    return vec4(finite_hdr(color), 1.0);
}
