// Art-directed stylized voxel wilderness shading:
// - Thoughtful, hand-crafted painterly procedural textures (ZERO random 8x8 pixel noise static!):
//   * Woven meadow sod + sculpted organic overhanging grassy turf rims over layered sedimentary loam
//   * Smooth Voronoi river cobbles & moss-blanketed boulders
//   * Flowing vertical wood-grain bark furrows & crisp papery birch lenticels
//   * Soft clustered Voronoi tree canopies (harmonizing with 3D protruding leaf sprigs & hanging vines)
//   * Carved geological limestone strata, faceted granite blocks, wind-rippled sand & sparkling snow
// - Shoreline wetness darkening & glossy grazing reflections along rivers and lakes
// - Cook-Torrance GGX specular + Schlick Fresnel + smoothness-gated grazing sky reflections
// - 12-tap Vogel-disk PCF sun/moon shadows + moving cloud shadows + multi-bounce Jimenez AO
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
    @location(5) @interpolate(flat) flags: u32,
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

/// Fast, clean 2D Voronoi cellular field for rounded river cobbles, chiseled rock, and leafy canopy clusters.
/// Returns `vec3(f1_dist, edge_dist, cell_hash)`!
fn voronoi2(p: vec2<f32>) -> vec3<f32> {
    let n = floor(p);
    let f = fract(p);
    var md1 = 8.0;
    var md2 = 8.0;
    var cid = 0.0;
    for (var j = -1; j <= 1; j++) {
        for (var i = -1; i <= 1; i++) {
            let g = vec2(f32(i), f32(j));
            let cell = n + g;
            let o = vec2(hash12(cell), hash12(cell + vec2(37.2, 17.9))) * 0.68 + 0.16;
            let r = g + o - f;
            let d = dot(r, r);
            if d < md1 {
                md2 = md1;
                md1 = d;
                cid = hash12(cell + vec2(91.7, -43.1));
            } else if d < md2 {
                md2 = d;
            }
        }
    }
    let d1 = sqrt(md1);
    let d2 = sqrt(md2);
    return vec3(d1, d2 - d1, cid);
}

/// Tangent-space planar coordinates aligned smoothly to any cardinal voxel face.
fn face_uv(p: vec3<f32>, n_geom: vec3<f32>) -> vec2<f32> {
    if abs(n_geom.y) > 0.5 {
        return p.xz;
    } else if abs(n_geom.x) > 0.5 {
        return vec2(p.z, p.y);
    }
    return vec2(p.x, p.y);
}

/// Smooth structured heightfield ONLY for sculpted tactile materials (bark grain, sand ripples,
/// river cobble domes, rock strata) — NEVER noisy static on grass turf!
fn crafted_relief_height(block_id: u32, uv: vec2<f32>, world: vec3<f32>, top_face: bool) -> f32 {
    switch block_id {
        // Sand (5): graceful wind-sculpted continuous curved ripples
        case 5u: {
            let w = vnoise2(world.xz * 0.65) * 1.8;
            return sin(world.x * 2.6 + world.z * 1.9 + w) * 0.55;
        }
        // Gravel (6), MossStone (17): soft subtle rounded river stones (skip mossy upper blanket on MossStone!)
        case 6u, 17u: {
            if block_id == 17u {
                let vox_y = floor(world.y * 2.0);
                let hang = 0.56 + 0.14 * sin(uv.x * 4.4) + 0.09 * vnoise2(vec2(uv.x * 3.0, vox_y));
                if top_face || fract(world.y * 2.0) > hang {
                    return 0.0;
                }
            }
            let c = voronoi2(uv * 2.8);
            return smoothstep(0.0, 0.30, c.y) * (1.0 - c.x * 0.45);
        }
        // Limestone (7): clean layered horizontal sedimentary strata
        case 7u: {
            let wave = vnoise2(vec2(uv.x * 0.6, floor(uv.y * 1.5))) * 0.8;
            return sin(world.y * 4.2 + wave) * 0.42 + smoothstep(0.0, 0.16, fract(world.y * 0.85)) * 0.28;
        }
        // Granite (8), Slate (9): gentle broad sculpted cliff stone
        case 8u: {
            return vnoise2(uv * 2.2) * 0.60 + vnoise2(uv * 4.8) * 0.25;
        }
        case 9u: {
            let plate = sin(world.y * 6.5 + vnoise2(uv * 1.4) * 1.2);
            return plate * 0.38;
        }
        // OakLog (11), PineLog (13): flowing vertical wood-grain bark furrows!
        case 11u, 13u: {
            if top_face {
                return 0.0;
            }
            let warp = vnoise2(vec2(uv.x * 3.2, uv.y * 1.15)) * 2.6;
            return sin(uv.x * 13.5 + warp) * 0.55 + vnoise2(vec2(uv.x * 7.0, uv.y * 2.2)) * 0.30;
        }
        // Leaves (12, 14, 16): soft painterly multi-scale billowing leaf clouds (NO sharp cellular seams!)
        case 12u, 14u, 16u: {
            return vnoise2(uv * 2.4 + vec2(floor(world.y * 2.0) * 1.3, 0.7)) * 0.65
                + vnoise2(uv * 5.2 + vec2(-2.1, floor(world.x * 2.0) * 0.9)) * 0.35;
        }
        default: {
            return 0.0;
        }
    }
}

/// Subtle, smooth, distance-faded normal beveling on sculpted stone, wood bark, sand & leaf clusters.
fn crafted_normal(block_id: u32, world: vec3<f32>, n_geom: vec3<f32>, dist: f32) -> vec3<f32> {
    let fade = smoothstep(54.0, 16.0, dist);
    let top_face = n_geom.y > 0.5;
    // Keep grass, dirt, birch bark, clay, and snow silky smooth & calm!
    if fade <= 0.005 || block_id <= 4u || block_id == 10u || block_id == 15u || block_id == 18u {
        return n_geom;
    }

    var t_u = vec3(1.0, 0.0, 0.0);
    var t_v = vec3(0.0, 0.0, 1.0);
    if abs(n_geom.y) <= 0.5 {
        if abs(n_geom.x) > 0.5 {
            t_u = vec3(0.0, 0.0, 1.0);
            t_v = vec3(0.0, 1.0, 0.0);
        } else {
            t_u = vec3(1.0, 0.0, 0.0);
            t_v = vec3(0.0, 1.0, 0.0);
        }
    }

    let p = world - n_geom * 0.002;
    let uv0 = face_uv(p, n_geom);
    let eps = 0.028;
    let h0 = crafted_relief_height(block_id, uv0, p, top_face);
    let hu = crafted_relief_height(block_id, uv0 + vec2(eps, 0.0), p + t_u * eps, top_face);
    let hv = crafted_relief_height(block_id, uv0 + vec2(0.0, eps), p + t_v * eps, top_face);

    var strength = 0.06;
    if block_id == 11u || block_id == 13u {
        strength = 0.14; // carved flowing bark ridges
    } else if block_id == 6u || block_id == 17u {
        strength = 0.055; // soft subtle river stone curvature (no harsh outlines!)
    } else if block_id == 12u || block_id == 14u || block_id == 16u {
        strength = 0.065; // soft painterly leafy volume
    } else if block_id == 7u || block_id == 8u || block_id == 9u {
        strength = 0.08; // clean sculpted cliff strata
    } else if block_id == 5u {
        strength = 0.06; // gentle sandbar ripples
    }

    let scale = (strength * fade) / eps;
    let du = (hu - h0) * scale;
    let dv = (hv - h0) * scale;
    return normalize(n_geom - t_u * du - t_v * dv);
}

/// Thoughtful, cohesive stylized painterly materials (distance-faded cleanly with ZERO random pixel noise!).
fn block_material(
    block_id: u32,
    world: vec3<f32>,
    n_geom: vec3<f32>,
    tint: f32,
    dist: f32,
) -> vec4<f32> {
    let p = world - n_geom * 0.002;
    let uv = face_uv(p, n_geom);
    let top_face = n_geom.y > 0.5;
    let frac_p = fract(p * 2.0);
    let vox_y = floor(p.y * 2.0);

    // Smooth macro landscape hue variation (sweeping warm sunlit olive <-> rich emerald meadows!).
    let patch_v = vnoise2(world.xz * 0.036 + vec2(3.1, -5.7));
    // Smooth distance fade so close-up craft never shimmers on distant hills!
    let detail_vis = smoothstep(76.0, 22.0, dist);

    switch block_id {
        // Grass (2) — physically calibrated linear meadow emerald (rich sunlit lime-green, NEVER blown-out neon!)
        case 2u: {
            let grass_base = mix(vec3(0.088, 0.235, 0.028), vec3(0.165, 0.305, 0.036), tint);
            let meadow_hue = mix(grass_base * vec3(0.90, 0.99, 1.05), grass_base * vec3(1.12, 1.03, 0.86), patch_v);
            let sod_dapple = vnoise2(world.xz * 1.15) * 0.65 + vnoise2(world.xz * 2.8 + vec2(4.2, -2.1)) * 0.35;
            let grass_col = meadow_hue * mix(1.0, 0.92 + 0.16 * sod_dapple, detail_vis);

            if top_face {
                return vec4(grass_col, 0.94);
            }

            // Lush mossy emerald risers (let directional sunlight & shadows carve depth naturally without black crush!).
            let s = uv.x;
            let hang = 0.08
                + 0.045 * sin(s * 5.2 + vox_y * 1.7)
                + 0.030 * sin(s * 11.4 + 1.3);
            if n_geom.y > -0.5 && frac_p.y > hang {
                let edge_hi = smoothstep(hang, 1.0, frac_p.y);
                let riser_col = mix(grass_col * vec3(0.68, 0.80, 0.74), grass_col * 0.96, edge_hi);
                return vec4(riser_col, 0.94);
            }

            let strata = 0.94 + 0.09 * sin(uv.y * 8.5 + vnoise2(uv * 2.0) * 2.2);
            var dirt = mix(vec3(0.140, 0.096, 0.060), vec3(0.168, 0.114, 0.070), patch_v);
            dirt = dirt * mix(1.0, strata, detail_vis) * 0.88;
            return vec4(dirt, 0.95);
        }
        // LushGrass (3) — deep vibrant emerald riverbank sod (calibrated linear PBR reflectance!)
        case 3u: {
            let lush_base = mix(vec3(0.058, 0.225, 0.038), vec3(0.125, 0.295, 0.046), tint);
            let lush_hue = mix(lush_base * 0.92, lush_base * 1.10, patch_v);
            let sod_dapple = vnoise2(world.xz * 1.25 + vec2(7.1, 3.4));
            let lush_col = lush_hue * mix(1.0, 0.92 + 0.16 * sod_dapple, detail_vis);

            if top_face {
                return vec4(lush_col, 0.93);
            }
            let hang = 0.06 + 0.035 * sin(uv.x * 5.4 + 0.8);
            if n_geom.y > -0.5 && frac_p.y > hang {
                let edge_hi = smoothstep(hang, 1.0, frac_p.y);
                let riser_col = mix(lush_col * vec3(0.66, 0.78, 0.74), lush_col * 0.95, edge_hi);
                return vec4(riser_col, 0.93);
            }
            let strata = 0.94 + 0.09 * sin(uv.y * 8.0 + vnoise2(uv * 2.1) * 2.0);
            let loam = vec3(0.125, 0.086, 0.054) * mix(1.0, strata, detail_vis) * 0.86;
            return vec4(loam, 0.95);
        }
        // Dirt (4) — warm layered earth loam with subtle embedded smooth pebbles
        case 4u: {
            let strata = 0.93 + 0.10 * sin(uv.y * 7.8 + vnoise2(uv * 1.8) * 2.4);
            let peb = voronoi2(uv * 3.6);
            let has_peb = smoothstep(0.25, 0.15, peb.x) * step(0.82, peb.z) * detail_vis;
            var d = mix(vec3(0.152, 0.102, 0.064), vec3(0.182, 0.122, 0.076), patch_v);
            d *= mix(1.0, strata, detail_vis);
            d = mix(d, vec3(0.25, 0.22, 0.19), has_peb * 0.60);
            return vec4(d, 0.94);
        }
        // Sand (5) — silky curved wind-sculpted riverbar sand ripples!
        case 5u: {
            let warp = vnoise2(world.xz * 0.65) * 1.8;
            let ripple = 0.96 + 0.055 * sin(world.x * 2.6 + world.z * 1.9 + warp);
            let warm_drift = mix(vec3(0.56, 0.48, 0.32), vec3(0.62, 0.54, 0.37), patch_v);
            return vec4(warm_drift * mix(1.0, ripple, detail_vis), 0.85);
        }
        // Gravel (6) — soft muted natural river pebbles (subtle warm crevices, ZERO black cartoon lines!)
        case 6u: {
            let c = voronoi2(uv * 2.8);
            let stone_tone = mix(vec3(0.25, 0.24, 0.23), vec3(0.36, 0.34, 0.30), c.z);
            let mortar = smoothstep(0.0, 0.26, c.y);
            let cobble = stone_tone * mix(0.86, 1.04 - c.x * 0.08, mortar);
            let far_col = vec3(0.29, 0.28, 0.26);
            return vec4(mix(far_col, cobble, detail_vis), 0.86);
        }
        // Limestone (7) — sculpted warm sedimentary cliff strata!
        case 7u: {
            let band_id = hash12(vec2(floor(world.y * 1.45), 3.7));
            let seam = smoothstep(0.0, 0.12, fract(world.y * 1.45 + vnoise2(uv * 0.6) * 0.22));
            let base_c = mix(vec3(0.42, 0.39, 0.33), vec3(0.50, 0.46, 0.40), band_id);
            let col = base_c * mix(0.89, 1.02, seam);
            return vec4(mix(vec3(0.46, 0.43, 0.37), col, detail_vis), 0.83);
        }
        // Granite (8) — crisp cool-tinted sculpted alpine peak stone!
        case 8u: {
            let dapple = vnoise2(uv * 1.8) * 0.65 + vnoise2(uv * 4.2 + vec2(5.1, -3.4)) * 0.35;
            let stone = mix(vec3(0.23, 0.26, 0.33), vec3(0.35, 0.38, 0.44), dapple);
            return vec4(mix(vec3(0.28, 0.31, 0.38), stone, detail_vis), 0.83);
        }
        // Slate (9) — dramatic dark alpine crag rock slashing starkly through white snowfields!
        case 9u: {
            let layer_h = sin(world.y * 6.5 + vnoise2(uv * 1.4) * 1.2);
            let sl = mix(vec3(0.11, 0.15, 0.22), vec3(0.20, 0.24, 0.32), 0.5 + 0.5 * layer_h);
            return vec4(mix(vec3(0.15, 0.19, 0.27), sl, detail_vis), 0.79);
        }
        // Snow (10) — pure sparkling alpine peak snow (calibrated linear albedo ~0.82 so sunlit vs blue-shadowed snow pops!)
        case 10u: {
            let drift = 0.97 + 0.04 * vnoise2(world.xz * 0.55);
            let sparkle_cell = hash13(floor(world * 12.0));
            let glint = select(0.0, 0.14 * detail_vis, sparkle_cell > 0.965);
            return vec4(vec3(0.80, 0.85, 0.92) * drift + glint, 0.52);
        }
        // OakLog (11) — warm rich sunlit wood-grain bark ridges (legible warm umber even in shade!)
        case 11u: {
            if top_face {
                let d_ring = length(frac_p.xz - vec2(0.5));
                let rings = 0.88 + 0.16 * sin(d_ring * 28.0);
                return vec4(vec3(0.36, 0.26, 0.16) * rings, 0.86);
            }
            let warp = vnoise2(vec2(uv.x * 3.2, uv.y * 1.15)) * 2.6;
            let groove = 0.5 + 0.5 * sin(uv.x * 13.5 + warp);
            let bark = mix(vec3(0.145, 0.095, 0.055), vec3(0.255, 0.175, 0.105), smoothstep(0.15, 0.85, groove));
            return vec4(mix(vec3(0.20, 0.135, 0.080), bark, detail_vis), 0.88);
        }
        // OakLeaves (12) — soft billowing painterly leaf-cloud dapple (ZERO scaly Voronoi lines!)
        case 12u: {
            let dapple = vnoise2(uv * 2.4 + vec2(vox_y * 1.3, 0.7)) * 0.65
                + vnoise2(uv * 5.2 + vec2(-2.1, floor(p.x * 2.0) * 0.9)) * 0.35;
            let leaf_base = mix(vec3(0.062, 0.205, 0.046), vec3(0.142, 0.298, 0.062), tint);
            let painted = leaf_base * mix(0.85, 1.15, dapple);
            return vec4(mix(leaf_base, painted, detail_vis) * mix(0.94, 1.07, patch_v), 0.78);
        }
        // PineLog (13) — deep rich redwood-cedar vertical bark furrows!
        case 13u: {
            if top_face {
                let d_ring = length(frac_p.xz - vec2(0.5));
                let rings = 0.88 + 0.16 * sin(d_ring * 26.0);
                return vec4(vec3(0.30, 0.21, 0.13) * rings, 0.86);
            }
            let warp = vnoise2(vec2(uv.x * 3.6, uv.y * 1.3)) * 2.4;
            let groove = 0.5 + 0.5 * sin(uv.x * 15.0 + warp);
            let bark = mix(vec3(0.095, 0.058, 0.038), vec3(0.185, 0.118, 0.076), smoothstep(0.18, 0.86, groove));
            return vec4(mix(vec3(0.138, 0.090, 0.058), bark, detail_vis), 0.89);
        }
        // PineLeaves (14) — rich deep iconic forest-emerald conifer boughs!
        case 14u: {
            let dapple = vnoise2(uv * 2.6 + vec2(0.4, floor((p.x + p.z) * 2.0) * 0.7)) * 0.65
                + vnoise2(uv * 5.8 + vec2(3.1, -1.7)) * 0.35;
            let pine_base = mix(vec3(0.018, 0.125, 0.048), vec3(0.052, 0.210, 0.072), tint);
            let painted = pine_base * mix(0.84, 1.18, dapple);
            return vec4(mix(pine_base, painted, detail_vis) * mix(0.94, 1.07, patch_v), 0.80);
        }
        // BirchLog (15) — crisp snow-ivory papery bark with bold dark horizontal lenticel dashes!
        case 15u: {
            if top_face {
                return vec4(vec3(0.54, 0.46, 0.36), 0.84);
            }
            let peel_band = 0.96 + 0.05 * sin(uv.y * 14.0 + vnoise2(uv * 2.0) * 1.5);
            let strip_y = floor(uv.y * 9.0);
            let strip_x = floor(uv.x * 1.8 + hash12(vec2(strip_y, 5.1)) * 2.0);
            let dash_h = hash12(vec2(strip_x, strip_y));
            let in_dash = dash_h > 0.84 && fract(uv.y * 9.0) > 0.32 && fract(uv.y * 9.0) < 0.72;
            let cream = vec3(0.91, 0.90, 0.86) * peel_band;
            let bark = select(cream, vec3(0.13, 0.13, 0.14), in_dash);
            return vec4(mix(vec3(0.88, 0.87, 0.83), bark, detail_vis), 0.78);
        }
        // BirchLeaves (16) — warm sunlit golden-green feathery leaf clusters (calibrated so midday never clips!)
        case 16u: {
            let dapple = vnoise2(uv * 2.4 + vec2(vox_y * 0.9, 1.4)) * 0.65
                + vnoise2(uv * 5.0 + vec2(-3.2, 2.7)) * 0.35;
            let birch_base = mix(vec3(0.175, 0.295, 0.038), vec3(0.275, 0.365, 0.046), tint);
            let painted = birch_base * mix(0.86, 1.16, dapple);
            return vec4(mix(birch_base, painted, detail_vis) * mix(0.94, 1.07, patch_v), 0.76);
        }
        // MossStone (17) — smooth natural river boulder draped in a velvety scalloped moss blanket!
        case 17u: {
            let moss_dapple = vnoise2(world.xz * 1.6) * 0.65 + vnoise2(world.xz * 3.8) * 0.35;
            let moss_col = mix(vec3(0.078, 0.215, 0.062), vec3(0.138, 0.290, 0.082), moss_dapple);
            let hang = 0.56 + 0.14 * sin(uv.x * 4.4) + 0.09 * vnoise2(vec2(uv.x * 3.0, vox_y));
            if top_face || (n_geom.y > -0.5 && frac_p.y > hang) {
                return vec4(moss_col, 0.92);
            }
            let c = voronoi2(uv * 2.6);
            let stone = mix(vec3(0.24, 0.25, 0.25), vec3(0.34, 0.34, 0.33), c.z);
            let mortar = smoothstep(0.0, 0.26, c.y);
            let rock = stone * mix(0.86, 1.04, mortar);
            return vec4(mix(vec3(0.28, 0.29, 0.28), rock, detail_vis), 0.85);
        }
        // Clay (18) — smooth silky banded riverbank clay
        default: {
            let band = 0.96 + 0.06 * sin(world.y * 5.0 + vnoise2(uv * 1.4) * 1.8);
            return vec4(vec3(0.30, 0.28, 0.25) * mix(1.0, band, detail_vis), 0.82);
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

    let mat = block_material(input.block_id, input.world, n_geom, input.tint, dist);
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

    // Subtle crafted normal relief ONLY on sculpted bark, cobbles, rock strata, sand ripples, and leaf puffs!
    let n = crafted_normal(input.block_id, input.world, n_geom, dist);

    // Smooth per-vertex AO upgraded with Jimenez multi-bounce colored AO (rich sculptural creases, never muddy black!).
    let ao_scalar = mix(0.46, 1.0, pow(clamp(input.ao, 0.0, 1.0), 0.72));
    let ao_col = multibounce_ao(ao_scalar, albedo);

    let sun_dir = normalize(atmos.sun_dir_int.xyz);
    let sun_int = atmos.sun_dir_int.w;
    let moon_dir = normalize(atmos.moon_dir_int.xyz);
    let moon_int = atmos.moon_dir_int.w;

    let shadow_vis = eval_voxel_shadow(input.world, n_geom, dist, input.clip.xy);
    let cloud_vis = cloud_shadow_at(input.world);

    // === 1. Physically-Balanced ~4.8:1 Key-to-Fill Hemispheric Sky GI + Warm Meadow Bounce ===
    let sky_up = atmos.sky_ambient.xyz;
    let sky_hor = atmos.sky_horizon.xyz;
    let night_blend = atmos.sky_ambient.w;
    let day_blend = atmos.sky_horizon.w;

    let sun_side = dot(n, sun_dir) * 0.5 + 0.5;
    let sky_irrad = mix(sky_hor * 0.72, sky_up * 0.96, smoothstep(-0.35, 0.75, n.y));

    let bounce_albedo = vec3(0.44, 0.52, 0.32);
    let sun_bounce_light = atmos.sun_color_time.xyz * (sun_int * (0.14 + 0.12 * sun_side) * mix(0.65, 1.0, cloud_vis));
    let moon_bounce_light = atmos.moon_color_phase.xyz * (moon_int * 0.10);
    let ground_weight = 0.25 + 0.75 * clamp(-n.y * 0.65 + 0.35, 0.0, 1.0);
    let ground_bounce = (sun_bounce_light + moon_bounce_light) * bounce_albedo * ground_weight;

    let is_canopy = input.block_id == 12u || input.block_id == 14u || input.block_id == 16u;
    let raw_face_sep = select(
        select(0.95, 0.89, abs(n_geom.x) > 0.5),
        select(0.80, 1.0, n_geom.y > 0.5),
        abs(n_geom.y) > 0.5,
    );
    let face_sep = select(raw_face_sep, mix(raw_face_sep, 0.97, 0.55), is_canopy);

    let sky_floor = mix(vec3(0.010, 0.016, 0.034), vec3(0.024, 0.042, 0.072), day_blend);
    let indirect_diffuse = (sky_irrad + ground_bounce + sky_floor) * face_sep;
    var color = albedo * indirect_diffuse * ao_col;

    // Smoothness-gated Fresnel Sky Specular Reflection
    let ndv = max(dot(n, v), 0.001);
    let f0 = select(vec3(0.04), vec3(0.028), input.block_id == 10u);
    let refl = reflect(-v, n);
    let refl_sky = mix(sky_hor * 0.72, sky_up * 0.92, smoothstep(-0.15, 0.70, refl.y));
    let smoothness = clamp(1.0 - roughness, 0.0, 1.0);
    let fresnel_ibl = f0 + (max(vec3(smoothness), f0) - f0) * pow(1.0 - ndv, 5.0);
    let spec_ao = mix(0.55, 1.0, ao_scalar);
    color += refl_sky * fresnel_ibl * spec_ao * (smoothness * smoothness) * mix(0.45, 0.95, wet);

    let wrap = select(0.0, 0.28, is_canopy);

    // === 2. Direct Sunlight (Matched ~4.8:1 key-to-fill with sky GI so highlights stay richly saturated!) ===
    if sun_int > 0.001 {
        let use_shadow = select(1.0, shadow_vis, atmos.sun_dir_int.y > 0.0);
        let direct_vis = use_shadow * cloud_vis;
        let brdf = eval_ggx_brdf(albedo, roughness, f0, n, v, sun_dir, wrap);
        let direct_ao = mix(0.70, 1.0, ao_scalar);
        color += brdf * atmos.sun_color_time.xyz * (sun_int * 2.85 * direct_vis * direct_ao);

        if is_canopy {
            let back_scatter = pow(max(dot(-v, sun_dir), 0.0), 3.6) * 0.52 + 0.08 * max(dot(-n, sun_dir), 0.0);
            let sss_vis = mix(0.18, 1.0, direct_vis);
            color += albedo * atmos.sun_color_time.xyz * (sun_int * 0.34 * back_scatter * sss_vis * ao_scalar);
        }
    }

    // === 3. Direct Moonlight ===
    if moon_int > 0.001 {
        let use_shadow = select(1.0, shadow_vis, atmos.sun_dir_int.y <= 0.0);
        let direct_vis = use_shadow * mix(1.0, cloud_vis, 0.55);
        let brdf = eval_ggx_brdf(albedo, roughness, f0, n, v, moon_dir, wrap * 0.5);
        let direct_ao = mix(0.65, 1.0, ao_scalar);
        color += brdf * atmos.moon_color_phase.xyz * (moon_int * 2.45 * direct_vis * direct_ao);
    }

    // === 4. Purkinje Mesopic Night Color Shift ===
    if night_blend > 0.01 {
        let luma = dot(color, vec3(0.2126, 0.7152, 0.0722));
        let moonlit_tint = vec3(luma) * vec3(0.74, 0.88, 1.18);
        color = mix(color, moonlit_tint, night_blend * 0.56);
    }

    // === 5. Physical Rayleigh Blue + Sun-Aligned Mie Aerial Perspective ===
    color = apply_aerial_perspective(color, input.world, dist);
    return vec4(finite_hdr(color), 1.0);
}
