// Solid voxel wilderness shading: crisp procedural micro-voxel materials, 2-cascade PCF sun/moon
// shadows, moving volumetric cloud shadows, 4-corner smooth AO, hemispheric physical sky IBL,
// and exact Rayleigh/Mie aerial perspective.

@group(1) @binding(1) var shadow_maps: texture_depth_2d_array;
@group(1) @binding(2) var shadow_sampler: sampler_comparison;

struct VoxelVarying {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) @interpolate(flat) normal: vec3<f32>,
    @location(2) @interpolate(flat) block_id: u32,
    @location(3) ao: f32,
    @location(4) @interpolate(flat) tint: f32,
    @location(5) @interpolate(flat) flags: u32, // bit 0: emissive, bits 1..5: variant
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
    return VoxelVarying(
        frame.view_proj * vec4(position, 1.0),
        position,
        unpack_normal(normal_idx),
        block_id,
        ao_raw,
        tint,
        flags,
    );
}

/// Crisp voxel-scale procedural surface micro-detail (16×16 texel grid per block).
fn voxel_texel(world: vec3<f32>, normal: vec3<f32>, freq: f32) -> f32 {
    // Shift slightly inward along normal so integer boundary faces sample their own voxel cleanly.
    let p = floor((world - normal * 0.002) * freq);
    return hash13(p);
}

fn block_material(
    block_id: u32,
    world: vec3<f32>,
    normal: vec3<f32>,
    tint: f32,
    variant: u32,
) -> vec4<f32> {
    // Returns linear albedo.rgb and roughness.w.
    let micro = voxel_texel(world, normal, 8.0);
    let macro_g = voxel_texel(world, normal, 2.0);
    let top_face = normal.y > 0.5;
    let frac_p = fract(world - normal * 0.002);

    switch block_id {
        // Grass (2)
        case 2u: {
            let grass_top = mix(vec3(0.14, 0.30, 0.08), vec3(0.24, 0.38, 0.09), tint);
            let dirt = vec3(0.16, 0.11, 0.07) * (0.88 + 0.24 * micro);
            if top_face {
                return vec4(grass_top * (0.86 + 0.28 * micro), 0.90);
            }
            // Grass turf overhang on side faces!
            let turf_edge = 0.74 + 0.12 * hash12(floor(vec2(world.x + world.z, world.y) * 8.0));
            if normal.y > -0.5 && frac_p.y > turf_edge {
                return vec4(grass_top * (0.84 + 0.26 * micro), 0.90);
            }
            return vec4(dirt, 0.94);
        }
        // LushGrass (3)
        case 3u: {
            let lush = mix(vec3(0.08, 0.28, 0.08), vec3(0.16, 0.36, 0.09), tint);
            if top_face || (normal.y > -0.5 && frac_p.y > 0.70) {
                return vec4(lush * (0.84 + 0.30 * micro), 0.88);
            }
            return vec4(vec3(0.14, 0.10, 0.065) * (0.88 + 0.24 * micro), 0.94);
        }
        // Dirt (4)
        case 4u: {
            return vec4(vec3(0.17, 0.115, 0.075) * (0.85 + 0.30 * micro), 0.95);
        }
        // Sand (5)
        case 5u: {
            let ripple = 0.94 + 0.12 * sin(world.x * 2.5 + world.z * 1.8);
            return vec4(vec3(0.62, 0.54, 0.36) * ripple * (0.91 + 0.18 * micro), 0.86);
        }
        // Gravel (6)
        case 6u: {
            let peb = mix(vec3(0.24, 0.23, 0.22), vec3(0.38, 0.36, 0.33), micro);
            return vec4(peb, 0.92);
        }
        // Limestone (7)
        case 7u: {
            let strata = 0.90 + 0.16 * sin(world.y * 1.4 + macro_g * 2.0);
            return vec4(vec3(0.47, 0.44, 0.38) * strata * (0.92 + 0.16 * micro), 0.84);
        }
        // Granite (8)
        case 8u: {
            let g = mix(vec3(0.24, 0.24, 0.26), vec3(0.34, 0.33, 0.34), micro);
            return vec4(g * (0.90 + 0.18 * macro_g), 0.86);
        }
        // Slate (9)
        case 9u: {
            let sl = mix(vec3(0.15, 0.17, 0.21), vec3(0.23, 0.25, 0.29), micro);
            return vec4(sl, 0.82);
        }
        // Snow (10) — bright crisp snow with subtle sparkling ice glint
        case 10u: {
            let glint = select(0.0, 0.12, micro > 0.92);
            return vec4(vec3(0.84, 0.89, 0.95) + glint, 0.62);
        }
        // OakLog (11)
        case 11u: {
            let bark = voxel_texel(vec3(world.x * 1.6, world.y * 0.45, world.z * 1.6), normal, 8.0);
            return vec4(vec3(0.18, 0.12, 0.075) * (0.80 + 0.38 * bark), 0.92);
        }
        // OakLeaves (12)
        case 12u: {
            let leaf = mix(vec3(0.06, 0.21, 0.045), vec3(0.14, 0.30, 0.06), tint);
            return vec4(leaf * (0.76 + 0.44 * micro), 0.84);
        }
        // PineLog (13)
        case 13u: {
            return vec4(vec3(0.13, 0.085, 0.055) * (0.82 + 0.34 * micro), 0.93);
        }
        // PineLeaves (14)
        case 14u: {
            let pine = mix(vec3(0.035, 0.13, 0.055), vec3(0.065, 0.19, 0.085), tint);
            return vec4(pine * (0.78 + 0.42 * micro), 0.86);
        }
        // BirchLog (15) — crisp pale bark with dark horizontal lenticel dashes
        case 15u: {
            let dash = voxel_texel(vec3(world.x * 1.2, world.y * 2.8, world.z * 1.2), normal, 6.0);
            let bark = select(vec3(0.76, 0.74, 0.69), vec3(0.15, 0.14, 0.13), dash > 0.84 && !top_face);
            return vec4(bark * (0.92 + 0.14 * micro), 0.85);
        }
        // BirchLeaves (16) — luminous sunlit yellow-green canopy
        case 16u: {
            let birch = mix(vec3(0.19, 0.34, 0.07), vec3(0.32, 0.42, 0.09), tint);
            return vec4(birch * (0.80 + 0.38 * micro), 0.82);
        }
        // MossStone (17) — weathered river boulder with lush emerald moss patches
        case 17u: {
            let moss = select(vec3(0.27, 0.28, 0.27), vec3(0.10, 0.25, 0.08), micro > 0.52 || top_face);
            return vec4(moss * (0.86 + 0.26 * macro_g), 0.90);
        }
        // Clay (18) — cool moist riverbank silt & natural clay
        case 18u: {
            let clay = mix(vec3(0.29, 0.27, 0.24), vec3(0.37, 0.34, 0.30), micro);
            return vec4(clay * (0.90 + 0.18 * macro_g), 0.88);
        }
        // MeadowFlower (19)
        case 19u: {
            var bloom = vec3(0.92, 0.16, 0.14); // poppy red
            if variant == 1u { bloom = vec3(0.98, 0.76, 0.10); }      // buttercup gold
            else if variant == 2u { bloom = vec3(0.55, 0.38, 0.92); } // lavender
            else if variant == 3u { bloom = vec3(0.95, 0.95, 0.98); } // daisy white
            return vec4(bloom, 0.75);
        }
        // Reeds (20) — lush river-edge cattails & reeds
        case 20u: {
            return vec4(vec3(0.11, 0.27, 0.09) * (0.84 + 0.30 * micro), 0.86);
        }
        // TallGrass (21) — sunlit meadow & woodland grass blades
        default: {
            let blade = mix(vec3(0.12, 0.30, 0.075), vec3(0.22, 0.38, 0.085), tint);
            return vec4(blade * (0.82 + 0.32 * micro), 0.88);
        }
    }
}

/// Sample one shadow cascade with 9-tap rotated Vogel-disk PCF.
fn sample_cascade(layer: i32, world: vec3<f32>, normal: vec3<f32>, texel: f32, rot: f32) -> f32 {
    let light_dir = normalize(atmos.shadow_dir_blend.xyz);
    let ndl = max(dot(normal, light_dir), 0.0);
    let normal_bias = texel * (1.1 + 1.6 * (1.0 - ndl));
    let biased = world + normal * normal_bias + light_dir * (texel * 0.35);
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
    let radius = 1.45 * inv_dim;

    var sum = 0.0;
    let offsets = array<vec2<f32>, 9>(
        vec2(0.0, 0.0),
        vec2(0.48, 0.14),
        vec2(-0.34, 0.44),
        vec2(-0.56, -0.22),
        vec2(0.24, -0.60),
        vec2(0.84, -0.32),
        vec2(0.26, 0.88),
        vec2(-0.88, 0.34),
        vec2(-0.30, -0.88),
    );
    for (var i = 0; i < 9; i++) {
        let o = offsets[i];
        let ro = vec2(o.x * c - o.y * s, o.x * s + o.y * c) * radius;
        sum += textureSampleCompareLevel(shadow_maps, shadow_sampler, uv + ro, layer, ndc.z - 0.00045);
    }
    return sum * (1.0 / 9.0);
}

fn eval_voxel_shadow(world: vec3<f32>, normal: vec3<f32>, view_dist: f32, pixel_xy: vec2<f32>) -> f32 {
    let strength = atmos.shadow_dir_blend.w;
    if strength <= 0.01 {
        return 1.0;
    }
    let c0_far = atmos.shadow_splits.x;
    let c1_far = atmos.shadow_splits.y;
    if view_dist >= c1_far {
        return 1.0;
    }

    // Per-pixel Interleaved Gradient Noise rotation eliminates PCF banding.
    let ign = fract(52.9829189 * fract(dot(pixel_xy, vec2(0.06711056, 0.00583715))));
    let rot = ign * 6.2831853;

    var vis = 1.0;
    if view_dist < c0_far {
        let s0 = sample_cascade(0, world, normal, atmos.shadow_splits.z, rot);
        let blend_start = c0_far * 0.85;
        if view_dist > blend_start {
            let s1 = sample_cascade(1, world, normal, atmos.shadow_splits.w, rot);
            let t = smoothstep(blend_start, c0_far, view_dist);
            vis = mix(s0, s1, t);
        } else {
            vis = s0;
        }
    } else {
        vis = sample_cascade(1, world, normal, atmos.shadow_splits.w, rot);
        let fade = smoothstep(c1_far * 0.84, c1_far, view_dist);
        vis = mix(vis, 1.0, fade);
    }

    return mix(1.0, vis, strength);
}

@fragment
fn voxel_fs(input: VoxelVarying) -> @location(0) vec4<f32> {
    let n = normalize(input.normal);
    let view_vec = frame.camera_alpha.xyz - input.world;
    let dist = length(view_vec);
    let v = view_vec / max(dist, 0.001);

    let variant = (input.flags >> 1u) & 15u;
    let mat = block_material(input.block_id, input.world, n, input.tint, variant);
    let albedo = mat.rgb;
    let roughness = mat.w;

    // Smooth per-vertex voxel ambient occlusion curve.
    let ao = mix(0.36, 1.0, pow(clamp(input.ao, 0.0, 1.0), 0.78));

    let sun_dir = normalize(atmos.sun_dir_int.xyz);
    let sun_int = atmos.sun_dir_int.w;
    let moon_dir = normalize(atmos.moon_dir_int.xyz);
    let moon_int = atmos.moon_dir_int.w;

    let shadow_vis = eval_voxel_shadow(input.world, n, dist, input.clip.xy);
    let cloud_vis = cloud_shadow_at(input.world);

    // Hemispheric physical sky irradiance using CPU-precomputed frame sky colors (saves 2x full atmosphere evals per pixel!).
    let sky_up = atmos.sky_ambient.xyz;
    let sky_horiz = atmos.sky_horizon.xyz;
    let hemi_sky = mix(sky_horiz * 0.72, sky_up * 0.96, clamp(n.y * 0.5 + 0.5, 0.0, 1.0));
    let ground_bounce = (atmos.sun_color_time.xyz * sun_int * 0.13 + atmos.moon_color_phase.xyz * moon_int * 0.08)
        * vec3(0.58, 0.64, 0.46)
        * clamp(-n.y * 0.5 + 0.5, 0.0, 1.0);
    let face_sep = select(
        select(0.92, 0.86, abs(n.x) > 0.5),
        select(0.78, 1.0, n.y > 0.5),
        abs(n.y) > 0.5,
    );
    var color = albedo * (hemi_sky * 0.92 + ground_bounce) * ao * face_sep;

    // Direct Sunlight (diffuse + crisp subtle Blinn-Phong / GGX specular sheen on snow, stone, leaves).
    let sun_ndl = max(dot(n, sun_dir), 0.0);
    if sun_int > 0.001 && sun_ndl > 0.0 {
        let use_shadow = select(1.0, shadow_vis, atmos.sun_dir_int.y > 0.0);
        let direct_vis = use_shadow * cloud_vis;
        let h = normalize(sun_dir + v);
        let ndh = max(dot(n, h), 0.0);
        let spec_pow = mix(96.0, 10.0, roughness * roughness);
        let spec = pow(ndh, spec_pow) * (1.0 - roughness) * 0.28;
        color += (albedo * (1.0 / ATMOS_PI) + vec3(spec))
            * atmos.sun_color_time.xyz
            * (sun_int * 2.55 * sun_ndl * direct_vis);
    }

    // Direct Moonlight (silvery directional illumination + crisp night shadows!).
    let moon_ndl = max(dot(n, moon_dir), 0.0);
    if moon_int > 0.001 && moon_ndl > 0.0 {
        let use_shadow = select(1.0, shadow_vis, atmos.sun_dir_int.y <= 0.0);
        let direct_vis = use_shadow * mix(1.0, cloud_vis, 0.65);
        let h = normalize(moon_dir + v);
        let spec = pow(max(dot(n, h), 0.0), 28.0) * (1.0 - roughness) * 0.16;
        color += (albedo * (1.0 / ATMOS_PI) + vec3(spec))
            * atmos.moon_color_phase.xyz
            * (moon_int * 2.2 * moon_ndl * direct_vis);
    }

    // Subtle sunlit leaf & grass translucency (subsurface glow when looking toward sun!).
    if input.block_id == 12u || input.block_id == 14u || input.block_id == 16u || input.block_id == 20u || input.block_id == 21u {
        let back_scatter = pow(max(dot(-v, sun_dir), 0.0), 3.0);
        color += albedo * atmos.sun_color_time.xyz * (sun_int * 0.42 * back_scatter * cloud_vis * ao);
    }

    // Seamless Rayleigh/Mie aerial perspective.
    color = apply_aerial_perspective(color, input.world, dist);
    return vec4(finite_hdr(color), 1.0);
}
