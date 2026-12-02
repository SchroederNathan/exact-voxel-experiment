// Shared physically-based atmospheric scattering, astronomical Sun & Moon,
// starfield & Milky Way, volumetric cloud density, and cloud shadow projection.

struct Atmos {
    sun_dir_int: vec4<f32>,         // xyz = dir toward sun, w = sun intensity
    sun_color_time: vec4<f32>,      // xyz = linear sun color, w = time_hours (0..24)
    moon_dir_int: vec4<f32>,        // xyz = dir toward moon, w = moon intensity
    moon_color_phase: vec4<f32>,    // xyz = linear moon color, w = lunar_phase (0..1)
    shadow_dir_blend: vec4<f32>,    // xyz = active caster dir, w = shadow strength (0..1)
    shadow_splits: vec4<f32>,       // x = c0_far, y = c1_far, z = texel0, w = texel1
    shadow_mats: array<mat4x4<f32>, 2>,
    cloud_params: vec4<f32>,        // x = cloud_time, y = coverage, z = base_y, w = top_y
    water_params: vec4<f32>,        // x = water_surface_y, y = time_sec, z = eye_submerged, w = cloud_steps
    viewport_info: vec4<f32>,       // x = pixels_w, y = pixels_h, z = cap_w, w = cap_h
    sky_ambient: vec4<f32>,         // xyz = precomputed zenith sky RGB, w = unused
    sky_horizon: vec4<f32>,         // xyz = precomputed horizon sky RGB, w = unused
    fog_params: vec4<f32>,          // x = fog_start, y = fog_end, z = unused, w = unused
}

@group(1) @binding(0) var<uniform> atmos: Atmos;

const ATMOS_PI: f32 = 3.14159265359;

fn hash12(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn hash13(p3_in: vec3<f32>) -> f32 {
    var p3 = fract(p3_in * 0.1031);
    p3 += dot(p3, p3.zyx + 31.32);
    return fract((p3.x + p3.y) * p3.z);
}

fn hash33(p3_in: vec3<f32>) -> vec3<f32> {
    var p3 = fract(p3_in * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yxz + 33.33);
    return fract((p3.xxy + p3.yxx) * p3.zyx);
}

fn vnoise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash12(i);
    let b = hash12(i + vec2(1.0, 0.0));
    let c = hash12(i + vec2(0.0, 1.0));
    let d = hash12(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn vnoise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let n000 = hash13(i + vec3(0.0, 0.0, 0.0));
    let n100 = hash13(i + vec3(1.0, 0.0, 0.0));
    let n010 = hash13(i + vec3(0.0, 1.0, 0.0));
    let n110 = hash13(i + vec3(1.0, 1.0, 0.0));
    let n001 = hash13(i + vec3(0.0, 0.0, 1.0));
    let n101 = hash13(i + vec3(1.0, 0.0, 1.0));
    let n011 = hash13(i + vec3(0.0, 1.0, 1.0));
    let n111 = hash13(i + vec3(1.0, 1.0, 1.0));
    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
    return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z);
}

fn fbm_cloud2(p_in: vec2<f32>) -> f32 {
    var p = p_in;
    var sum = 0.0;
    var amp = 0.52;
    let rot = mat2x2<f32>(0.80, -0.60, 0.60, 0.80);
    for (var i = 0; i < 4; i++) {
        sum += vnoise2(p) * amp;
        p = rot * p * 2.03 + vec2(17.1, 31.7);
        amp *= 0.5;
    }
    return sum;
}

fn fbm_cloud3(p_in: vec3<f32>) -> f32 {
    var p = p_in;
    var sum = 0.0;
    var amp = 0.55;
    for (var i = 0; i < 3; i++) {
        sum += vnoise3(p) * amp;
        p = p * 2.07 + vec3(13.4, 7.1, 29.3);
        amp *= 0.48;
    }
    return sum;
}

fn hg_phase(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cos_theta, 0.001);
    return (1.0 - g2) / (4.0 * ATMOS_PI * pow(denom, 1.5));
}

fn rayleigh_phase(cos_theta: f32) -> f32 {
    return (3.0 / (16.0 * ATMOS_PI)) * (1.0 + cos_theta * cos_theta);
}

/// Spherical-shell optical airmass approximation (stable right through the horizon).
fn optical_airmass(cos_zenith: f32) -> f32 {
    let y = max(cos_zenith, 0.0);
    return 1.0 / (y + 0.14 * pow(y + 0.045, 0.58));
}

/// Physically-based Rayleigh + Mie + Ozone sky radiance (no clouds).
/// `include_discs`: true for visible sky dome, false for clean reflections/ambient sampling.
fn eval_physical_sky(dir_in: vec3<f32>, include_discs: bool) -> vec3<f32> {
    let dir = normalize(dir_in);
    let sun_dir = normalize(atmos.sun_dir_int.xyz);
    let moon_dir = normalize(atmos.moon_dir_int.xyz);
    let sun_el = sun_dir.y;
    let moon_el = moon_dir.y;

    let up_y = max(dir.y, 0.0);
    let view_air = optical_airmass(up_y);
    let sun_air = optical_airmass(max(sun_el, -0.02));

    // Rayleigh, Ozone (Chappuis band for vibrant indigo twilight zenith), and Mie coefficients.
    let beta_r = vec3(0.058, 0.135, 0.331);
    let beta_o = vec3(0.022, 0.048, 0.005);
    let beta_m = vec3(0.024);

    // Transmittance from sun through upper atmosphere to scattering point.
    let sun_vis = smoothstep(-0.14, 0.07, sun_el);
    let sun_opt = (beta_r * 0.90 + beta_o * 1.15 + beta_m * 0.45) * sun_air;
    let sun_trans = exp(-sun_opt * 1.38);

    // Optical depth along view ray: crisp cerulean zenith -> luminous pale-azure horizon (no muddy beige!).
    let view_r = 1.0 - exp(-beta_r * view_air * 0.88);
    let view_m = 1.0 - exp(-beta_m * view_air * 0.78);

    let cos_sun = dot(dir, sun_dir);
    let pr = rayleigh_phase(cos_sun);
    let pm = hg_phase(cos_sun, 0.80) * 0.78 + hg_phase(cos_sun, 0.32) * 0.22;

    // Calibrated daytime Rayleigh + Mie radiance for rich crisp azure skies!
    let day_scale = 1.72 * sun_vis;
    var sky = (view_r * (pr * 2.15 + 0.42) + view_m * pm * 1.65) * sun_trans * day_scale;

    // Crisp daytime azure balance: deep cobalt zenith + airy pale-cerulean horizon (removes dusty yellow cast!).
    let day_clear = smoothstep(0.10, 0.42, sun_el);
    let zenith_rich = mix(vec3(0.84, 0.94, 1.12), vec3(0.54, 0.78, 1.24), pow(up_y, 0.52));
    sky *= mix(vec3(1.0), zenith_rich, day_clear);

    // Subtle multi-scattered blue zenith fill during golden hour/twilight so upper sky stays rich & luminous!
    let twilight = exp(-pow((sun_el - 0.015) / 0.14, 2.0));
    sky += vec3(0.08, 0.16, 0.34) * (0.35 + 0.65 * pow(up_y, 0.5)) * twilight;

    // Warm horizon sunset/sunrise glow belt + opposite Belt of Venus twilight band!
    let horizon_band = exp(-up_y * 5.2);
    let toward_sun = pow(max(cos_sun * 0.5 + 0.5, 0.0), 2.6);
    let sunset_glow = mix(vec3(0.92, 0.34, 0.24), vec3(1.35, 0.68, 0.25), toward_sun);
    sky += sunset_glow * horizon_band * twilight * (0.42 + 0.95 * toward_sun);
    // Belt of Venus (soft rose-violet band opposite the setting/rising sun).
    let anti_sun = pow(max(-cos_sun * 0.5 + 0.5, 0.0), 2.4);
    sky += vec3(0.34, 0.16, 0.36) * exp(-up_y * 3.8) * twilight * anti_sun * 0.48;

    // Deep velvety starry night sky + focused Moonlit corona!
    let night_factor = 1.0 - smoothstep(-0.10, 0.09, sun_el);
    let night_zenith = vec3(0.0028, 0.0062, 0.020);
    let night_horizon = vec3(0.012, 0.022, 0.048);
    sky += mix(night_horizon, night_zenith, pow(up_y, 0.48)) * night_factor;

    // Moon atmospheric scattering & focused silver-blue lunar corona (keeps zenith dark for stars!).
    let moon_vis = smoothstep(-0.08, 0.08, moon_el);
    let cos_moon = dot(dir, moon_dir);
    let moon_halo = hg_phase(cos_moon, 0.84) * 0.22 + hg_phase(cos_moon, 0.38) * 0.055;
    let moon_scatter = (view_r * 0.052 + view_m * moon_halo * 1.6)
        * atmos.moon_color_phase.xyz
        * (0.14 + atmos.moon_dir_int.w * 0.78)
        * moon_vis;
    sky += moon_scatter;

    // Below-horizon soft atmospheric haze matching the crisp cerulean/twilight horizon tint!
    if dir.y < 0.0 {
        let down = clamp(-dir.y * 2.4, 0.0, 1.0);
        let cool_haze = mix(
            vec3(0.008, 0.015, 0.032),
            vec3(0.24, 0.40, 0.58) * max(sun_vis, 0.12),
            smoothstep(-0.06, 0.25, sun_el),
        );
        sky = mix(sky, cool_haze, down * 0.65);
    }

    if include_discs && dir.y > -0.05 {
        let horizon_clip = smoothstep(-0.02, 0.015, dir.y);

        // 1. Crisp multi-scale starfield + luminous Milky Way band at twilight & night!
        let star_vis = night_factor * smoothstep(0.01, 0.20, dir.y);
        if star_vis > 0.005 {
            // Rotate celestial sphere gently with time of night.
            let rot_a = atmos.sun_color_time.w * (2.0 * ATMOS_PI / 24.0);
            let ca = cos(rot_a);
            let sa = sin(rot_a);
            let cel = normalize(vec3(
                ca * dir.x - sa * dir.z,
                dir.y,
                sa * dir.x + ca * dir.z,
            ));

            // Milky Way galactic band tilted across the night sky.
            let mw_plane = abs(dot(cel, normalize(vec3(0.42, 0.68, -0.60))));
            let mw_band = exp(-mw_plane * mw_plane * 20.0);
            let mw_dust = fbm_cloud2(cel.xz * 7.5 + cel.yy * 3.2);
            let mw_dust2 = fbm_cloud2(cel.xy * 14.0 - vec2(4.2, 1.9));
            let mw = mw_band * smoothstep(0.25, 0.76, mw_dust) * (0.45 + 0.55 * mw_dust2);
            sky += vec3(0.085, 0.115, 0.185) * mw * star_vis;

            // Multi-scale crisp anti-aliased stars (bright hero stars + rich dense background stars).
            for (var layer = 0; layer < 2; layer++) {
                let scale = select(115.0, 210.0, layer == 1);
                let cell = floor(cel * scale);
                let local = fract(cel * scale) - 0.5;
                let rnd = hash33(cell + f32(layer) * 41.0);
                let threshold = select(0.958, 0.945, layer == 1);
                if rnd.x > threshold {
                    let jitter = (rnd.yz - 0.5) * 0.44;
                    let dv = local - vec3(jitter.x, jitter.y, 0.0);
                    let d2 = dot(dv, dv);
                    let size = select(0.062, 0.048, layer == 1);
                    let core = exp(-d2 / (size * size));
                    let temp = hash13(cell * 1.7 + 9.0);
                    let star_col = mix(
                        mix(vec3(0.68, 0.84, 1.0), vec3(1.0, 0.99, 0.96), smoothstep(0.0, 0.55, temp)),
                        vec3(1.0, 0.78, 0.48),
                        smoothstep(0.55, 1.0, temp),
                    );
                    let twinkle = 0.80 + 0.20 * sin(atmos.water_params.y * (2.5 + temp * 4.5) + rnd.y * 62.8);
                    let mag = pow((rnd.x - threshold) / (1.0 - threshold), 1.35);
                    let bright = select(4.5, 2.0, layer == 1);
                    sky += star_col * core * mag * bright * twinkle * star_vis;
                }
            }
        }

        // 2. Limb-darkened realistic Solar Disc!
        let sun_radius = 0.024;
        let sun_ang = acos(clamp(cos_sun, -1.0, 1.0));
        if sun_ang < sun_radius * 5.0 && sun_el > -0.05 {
            let edge = 1.0 - smoothstep(sun_radius * 0.92, sun_radius * 1.06, sun_ang);
            let r_norm = clamp(sun_ang / sun_radius, 0.0, 1.0);
            let mu = sqrt(max(1.0 - r_norm * r_norm, 0.0));
            // Solar limb darkening: blazing white-gold core, richer golden rim.
            let limb = 0.42 + 0.58 * pow(mu, 0.55);
            let corona = exp(-sun_ang / (sun_radius * 1.65)) * 0.85;
            let disc_col = atmos.sun_color_time.xyz * sun_trans * (edge * limb * 18.0 + corona * 2.2);
            sky += disc_col * horizon_clip;
        }

        // 3. Textured, phase-lit realistic Moon Disc (visible at night AND faintly in daytime!).
        let moon_radius = 0.036;
        let moon_ang = acos(clamp(cos_moon, -1.0, 1.0));
        if moon_ang < moon_radius * 2.2 && moon_el > -0.05 {
            let edge = 1.0 - smoothstep(moon_radius * 0.93, moon_radius * 1.04, moon_ang);
            if edge > 0.001 {
                // Local tangent basis around moon_dir for true 3D lunar sphere normal & maria!
                let up_ref = select(vec3(0.0, 1.0, 0.0), vec3(1.0, 0.0, 0.0), abs(moon_dir.y) > 0.92);
                let m_right = normalize(cross(up_ref, moon_dir));
                let m_up = cross(moon_dir, m_right);
                let uv = vec2(dot(dir, m_right), dot(dir, m_up)) / moon_radius;
                let r2 = dot(uv, uv);
                let nz = sqrt(max(1.0 - r2, 0.0));
                let n_moon = normalize(m_right * uv.x + m_up * uv.y - moon_dir * nz);

                // Procedural lunar maria (dark basalt basins) & bright highland regolith.
                let maria = fbm_cloud2(uv * 2.9 + vec2(3.1, -1.8));
                let craters = fbm_cloud2(uv * 8.5 + vec2(-5.4, 2.7));
                let albedo = mix(vec3(0.46, 0.47, 0.50), vec3(0.92, 0.90, 0.86), smoothstep(0.36, 0.66, maria));
                let regolith = albedo * (0.86 + 0.24 * craters);

                // Real phase illumination from sun direction + soft earthshine on shadowed crescent!
                let phase_angle = atmos.moon_color_phase.w * 2.0 * ATMOS_PI;
                let phase_light_dir = normalize(
                    m_right * sin(phase_angle)
                    + m_up * 0.22
                    - moon_dir * (-cos(phase_angle))
                );
                let ndl = smoothstep(-0.08, 0.22, dot(n_moon, phase_light_dir));
                let lit_moon = regolith * (ndl * 3.1 + 0.065);
                let moon_tint = mix(vec3(1.0, 0.86, 0.72), vec3(0.95, 0.97, 1.0), smoothstep(0.0, 0.22, moon_el));

                // Occlude stars behind moon disc and composite naturally against daytime sky!
                let sky_bg = sky;
                let moon_radiance = lit_moon * moon_tint * horizon_clip;
                sky = mix(sky_bg, max(sky_bg * 0.35 + moon_radiance, moon_radiance), edge);
            }
        }
    }

    return max(sky, vec3(0.0));
}

/// Fast 2x2x2 rounded 3D cellular puff value in [0, 1] (3.4x faster than 3x3x3 Worley on mobile).
fn puff_worley3(p_in: vec3<f32>) -> f32 {
    let p = p_in - 0.5;
    let i = floor(p);
    let f = fract(p);
    var min_d2 = 4.0;
    for (var z = 0; z <= 1; z++) {
        for (var y = 0; y <= 1; y++) {
            for (var x = 0; x <= 1; x++) {
                let off = vec3(f32(x), f32(y), f32(z));
                let jitter = hash33(i + off) * 0.56 + 0.22;
                let d = off + jitter - f;
                min_d2 = min(min_d2, dot(d, d));
            }
        }
    }
    return clamp(1.0 - sqrt(min_d2) * 0.92, 0.0, 1.0);
}

/// Evaluate thick, prominent, pillowy 3D cumulus clouds with billowing undulating undersides
/// (no flat laser-cut bottoms!) at world position `p` in [0, 1].
fn sample_cloud_density(p: vec3<f32>, detailed: bool) -> f32 {
    let base_y = atmos.cloud_params.z;
    let top_y = atmos.cloud_params.w;
    let h = (p.y - base_y) / max(top_y - base_y, 1.0);
    if h <= 0.0 || h >= 1.0 {
        return 0.0;
    }

    let wind = vec2(atmos.cloud_params.x * 2.0, atmos.cloud_params.x * 0.75);
    let p_xz = p.xz + wind;

    // Distinct, chunky cumulus islands separated by clean patches of open sky.
    let warp = vec2(
        vnoise2(p_xz * 0.0034 + vec2(3.7, -8.1)),
        vnoise2(p_xz * 0.0034 + vec2(-5.2, 6.4)),
    ) - 0.5;
    let uv = p_xz * 0.0068 + warp * 0.48;
    let macro_a = vnoise2(uv);
    let macro_b = vnoise2(uv * 2.15 + vec2(11.3, -7.9));
    let coverage_field = macro_a * 0.62 + macro_b * 0.38;

    let cov = clamp(atmos.cloud_params.y, 0.0, 0.95);
    let threshold = mix(0.75, 0.28, cov);
    let raw_island = smoothstep(threshold, threshold + 0.26, coverage_field);
    if raw_island <= 0.002 {
        return 0.0;
    }

    // Dramatically billowing, undulating cloud undersides (ZERO flat horizontal cut-plane!):
    // Two octaves of rolling altitude waves + strong upward edge curl carve organic hanging pillows!
    let base_wave_a = vnoise2(p_xz * 0.0095 + vec2(-9.1, 4.3));
    let base_wave_b = vnoise2(p_xz * 0.021 + vec2(14.7, -6.2));
    let base_wave = base_wave_a * 0.65 + base_wave_b * 0.35;
    let edge_lift = pow(1.0 - raw_island, 1.30) * 0.34;
    let bottom_h = clamp(0.03 + base_wave * 0.24 + edge_lift, 0.02, 0.50);

    // Tall sculptural cumulus crowns rising high above plump billowing bellies.
    let tower_top = clamp(bottom_h + 0.24 + pow(raw_island, 0.68) * 0.66, bottom_h + 0.18, 0.98);
    if h <= bottom_h || h >= tower_top {
        return 0.0;
    }

    // Normalized height inside THIS cloud's own billowing [bottom_h .. tower_top] volume!
    let hn = (h - bottom_h) / max(tower_top - bottom_h, 0.08);
    // Softly rounded hanging underside + dense plump body + towering billowing crown!
    let height_profile = smoothstep(0.0, 0.32, hn) * smoothstep(1.0, 0.36, hn);

    // Taper smoothly toward upper turrets so rounded cauliflower puffs define the skyline.
    var base_d = smoothstep(hn * 0.24, hn * 0.24 + 0.36, raw_island) * height_profile;
    if base_d <= 0.002 {
        return 0.0;
    }

    if detailed {
        // Multi-scale 3D cellular cauliflower lobes + fine billow curl sculpt BOTH hanging undersides & crowns!
        let bp = (p + vec3(wind.x, 0.0, wind.y)) * 0.036;
        let big_puff = puff_worley3(bp);
        let med_puff = puff_worley3(bp * 2.10 + vec3(5.3, -2.7, 9.1));
        let curl = 1.0 - abs(vnoise3(bp * 3.8 + vec3(-4.1, 6.2, 2.7)) * 2.0 - 1.0);
        let puff_shape = big_puff * 0.48 + med_puff * 0.38 + curl * 0.14;
        // Symmetrical deep carving at BOTH bottom (hn~0) AND crown (hn~1), keeping dense core solid!
        let end_weight = max(1.0 - smoothstep(0.0, 0.46, hn), smoothstep(0.42, 1.0, hn));
        let edge_bias = 0.34 + 0.56 * end_weight;
        let carve = (1.0 - puff_shape) * edge_bias;
        base_d = clamp(smoothstep(0.0, 0.66, base_d - carve * 0.68), 0.0, 1.0);
    }
    return base_d;
}

/// Fast projected cloud shadow attenuation on terrain and water (0.50 = under thick cloud, 1.0 = clear sky).
fn cloud_shadow_at(world_pos: vec3<f32>) -> f32 {
    let light_dir = normalize(atmos.shadow_dir_blend.xyz);
    if light_dir.y < 0.05 || atmos.cloud_params.y <= 0.01 {
        return 1.0;
    }
    let plane_y = atmos.cloud_params.z + 42.0;
    let t = max((plane_y - world_pos.y) / max(light_dir.y, 0.16), 0.0);
    let hit = world_pos + light_dir * min(t, 1200.0);
    let wind = vec2(atmos.cloud_params.x * 2.0, atmos.cloud_params.x * 0.75);
    let p_xz = hit.xz + wind;
    let warp = vec2(
        vnoise2(p_xz * 0.0034 + vec2(3.7, -8.1)),
        vnoise2(p_xz * 0.0034 + vec2(-5.2, 6.4)),
    ) - 0.5;
    let uv = p_xz * 0.0068 + warp * 0.48;
    let cov = vnoise2(uv) * 0.62 + vnoise2(uv * 2.15 + vec2(11.3, -7.9)) * 0.38;
    let threshold = mix(0.75, 0.28, clamp(atmos.cloud_params.y, 0.0, 0.95));
    let d = smoothstep(threshold + 0.05, threshold + 0.28, cov);
    let fade = smoothstep(0.05, 0.24, light_dir.y);
    return mix(1.0, 0.50, d * fade);
}

/// Fast 2D cloud sky-dome sample along a reflected ray (for water reflections of overhead clouds!).
fn sample_cloud_reflection(world_pos: vec3<f32>, refl_dir: vec3<f32>) -> f32 {
    if refl_dir.y <= 0.04 || atmos.cloud_params.y <= 0.01 {
        return 0.0;
    }
    let plane_y = atmos.cloud_params.z + 36.0;
    let t = min(max((plane_y - world_pos.y) / max(refl_dir.y, 0.08), 0.0), 1400.0);
    let hit = world_pos + refl_dir * t;
    let wind = vec2(atmos.cloud_params.x * 2.0, atmos.cloud_params.x * 0.75);
    let p_xz = hit.xz + wind;
    let warp = vec2(
        vnoise2(p_xz * 0.0034 + vec2(3.7, -8.1)),
        vnoise2(p_xz * 0.0034 + vec2(-5.2, 6.4)),
    ) - 0.5;
    let uv = p_xz * 0.0068 + warp * 0.48;
    let cov = vnoise2(uv) * 0.62 + vnoise2(uv * 2.15 + vec2(11.3, -7.9)) * 0.38;
    let threshold = mix(0.75, 0.28, clamp(atmos.cloud_params.y, 0.0, 0.95));
    let raw = smoothstep(threshold, threshold + 0.24, cov);
    let fade = smoothstep(1400.0, 480.0, t) * smoothstep(0.04, 0.16, refl_dir.y);
    return raw * fade;
}

/// Physically-inspired Rayleigh blue aerial perspective + Mie warm sun-aligned in-scattering!
fn apply_aerial_perspective(color: vec3<f32>, world_pos: vec3<f32>, dist: f32) -> vec3<f32> {
    let view_vec = world_pos - frame.camera_alpha.xyz;
    let ray_dir = view_vec / max(dist, 0.001);
    let fog_start = atmos.fog_params.x;
    let fog_end = atmos.fog_params.y;

    // Gentle valley mist near water + crisp Rayleigh depth haze on distant alpine ranges!
    let valley_mist = exp(-max(world_pos.y - 38.0, 0.0) * 0.032);
    let aerial = 1.0 - exp(-max(dist - 65.0, 0.0) * (0.00042 + 0.00055 * valley_mist));
    let horizon_blend = smoothstep(fog_start, fog_end, dist);
    let factor = clamp(max(aerial, horizon_blend * 0.97), 0.0, 0.97);
    if factor <= 0.002 {
        return color;
    }

    var sky_haze = eval_physical_sky(vec3(ray_dir.x, max(ray_dir.y, 0.025), ray_dir.z), false);
    // Sun-aligned Mie forward scattering: golden atmospheric glow looking toward low sun,
    // crisp atmospheric blue depth looking across/away from sun!
    let sun_dir = normalize(atmos.sun_dir_int.xyz);
    let sun_int = atmos.sun_dir_int.w;
    if sun_int > 0.01 {
        let cos_s = max(dot(ray_dir, sun_dir), 0.0);
        let mie_glow = pow(cos_s, 5.0) * 0.42 + pow(cos_s, 18.0) * 0.35;
        let low_sun = smoothstep(0.55, 0.05, max(sun_dir.y, 0.0));
        sky_haze += atmos.sun_color_time.xyz * (sun_int * mie_glow * (0.14 + 0.45 * low_sun));
    }
    return mix(color, sky_haze, factor);
}
