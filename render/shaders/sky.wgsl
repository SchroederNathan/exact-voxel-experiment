// Background physical atmospheric sky pass: Rayleigh + Mie + Ozone scattering,
// limb-darkened Sun, cratered phase-lit Moon, twinkling starfield, and Milky Way.

struct SkyVarying {
    @builtin(position) clip: vec4<f32>,
    @location(0) ndc: vec2<f32>,
}

@vertex
fn sky_vs(@builtin(vertex_index) i: u32) -> SkyVarying {
    let p = vec2(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    return SkyVarying(vec4(p, 1.0, 1.0), p);
}

fn sky_view_ray(ndc: vec2<f32>) -> vec3<f32> {
    let a = frame.inverse_view_proj * vec4(ndc, 0.0, 1.0);
    let b = frame.inverse_view_proj * vec4(ndc, 0.5, 1.0);
    return normalize(b.xyz / b.w - a.xyz / a.w);
}

@fragment
fn sky_fs(input: SkyVarying) -> @location(0) vec4<f32> {
    let ray = sky_view_ray(input.ndc);
    let sky = eval_physical_sky(ray, true);
    return vec4(finite_hdr(sky), 1.0);
}
