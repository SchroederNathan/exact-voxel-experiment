// Depth-only shadow cascade caster for Sun (day) and Moon (night) voxel shadows.

struct CascadeUniform {
    light_view_proj: mat4x4<f32>,
}

@group(0) @binding(0) var<uniform> cascade: CascadeUniform;

@vertex
fn shadow_vs(@location(0) position: vec3<f32>, @location(1) _packed: u32) -> @builtin(position) vec4<f32> {
    return cascade.light_view_proj * vec4(position, 1.0);
}
