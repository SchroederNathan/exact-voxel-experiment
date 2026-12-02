// Depth-only shadow cascade caster for Sun (day) and Moon (night) voxel shadows.

struct CascadeUniform {
    light_view_proj: mat4x4<f32>,
}

@group(0) @binding(0) var<uniform> cascade: CascadeUniform;

@vertex
fn shadow_vs(@location(0) position: vec3<f32>, @location(1) packed: u32) -> @builtin(position) vec4<f32> {
    let block_id = (packed >> 3u) & 63u;
    // Skip tiny sub-texel meadow blades, wildflowers, and ferns in shadow maps to keep turf silky clean!
    if block_id == 19u || block_id == 21u || block_id == 22u {
        return vec4(0.0, 0.0, 2.0, 1.0);
    }
    return cascade.light_view_proj * vec4(position, 1.0);
}
