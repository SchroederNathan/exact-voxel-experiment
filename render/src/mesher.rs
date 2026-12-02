//! High-throughput full-column greedy voxel mesher with 3-tier LOD:
//! - LOD 0 (near): full 1m voxel greedy mesh + smooth 4-corner AO + micro-flora (wildflowers, reeds, tall grass)
//! - LOD 1 (mid): full 1m voxel greedy mesh (skips sub-pixel flora)
//! - LOD 2 (distant horizon): fast 2×2m coarse voxel heightmap + distant forest crowns + water
//!
//! Generates one solid draw and one water draw per `(cx, cz)` chunk column (~7× fewer draw calls!).

use voxel_world_logic::terrain::{
    fill_coarse_column, fill_padded_column, pad_col_index, Block, CoarseColumn, PaddedColumn, SIDE,
    WATER_LEVEL,
};

pub const VOXEL_STRIDE: u64 = 16;
pub const WATER_STRIDE: u64 = 24;

/// Water surface elevation offset inside a water voxel (slightly below full 1.0 block top
/// so natural grassy & gravelly riverbanks rise crisply above the waterline).
pub const WATER_SURFACE_Y_OFFSET: f32 = 0.86;

/// Compact 16-byte solid voxel vertex.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VoxelVertex {
    pub pos: [f32; 3],
    pub packed: u32,
}

impl VoxelVertex {
    #[inline]
    pub fn pack(
        pos: [f32; 3],
        normal_idx: u32,
        block_id: u8,
        ao: u8,
        tint: u8,
        emissive: bool,
        variant: u8,
    ) -> Self {
        let packed = (normal_idx & 7)
            | ((u32::from(block_id) & 63) << 3)
            | ((u32::from(ao) & 3) << 9)
            | ((u32::from(tint) & 255) << 11)
            | (u32::from(emissive) << 19)
            | ((u32::from(variant) & 15) << 20);
        Self { pos, packed }
    }

    pub fn as_bytes(slice: &[Self]) -> Vec<u8> {
        let mut out = Vec::with_capacity(slice.len() * 16);
        for v in slice {
            out.extend_from_slice(&v.pos[0].to_le_bytes());
            out.extend_from_slice(&v.pos[1].to_le_bytes());
            out.extend_from_slice(&v.pos[2].to_le_bytes());
            out.extend_from_slice(&v.packed.to_le_bytes());
        }
        out
    }
}

/// 24-byte water surface vertex with encoded flow velocity vector.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct WaterVertex {
    pub pos: [f32; 3],
    pub flow: [f32; 2],
    pub flags: u32,
}

impl WaterVertex {
    pub fn as_bytes(slice: &[Self]) -> Vec<u8> {
        let mut out = Vec::with_capacity(slice.len() * 24);
        for v in slice {
            out.extend_from_slice(&v.pos[0].to_le_bytes());
            out.extend_from_slice(&v.pos[1].to_le_bytes());
            out.extend_from_slice(&v.pos[2].to_le_bytes());
            out.extend_from_slice(&v.flow[0].to_le_bytes());
            out.extend_from_slice(&v.flow[1].to_le_bytes());
            out.extend_from_slice(&v.flags.to_le_bytes());
        }
        out
    }
}

/// Complete meshed output for one full `(cx, cz)` chunk column with tight vertical AABB bounds.
#[derive(Default, Debug)]
pub struct ColumnMesh {
    pub min_y: i32,
    pub max_y: i32,
    pub solid_vertices: Vec<u8>,
    pub solid_indices: Vec<u8>,
    pub solid_index_count: u32,
    pub water_vertices: Vec<u8>,
    pub water_indices: Vec<u8>,
    pub water_index_count: u32,
}

impl ColumnMesh {
    pub fn byte_size(&self) -> usize {
        self.solid_vertices.len()
            + self.solid_indices.len()
            + self.water_vertices.len()
            + self.water_indices.len()
    }
}

#[inline]
fn indices_to_bytes(indices: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(indices.len() * 4);
    for &i in indices {
        out.extend_from_slice(&i.to_le_bytes());
    }
    out
}

#[inline]
fn is_opaque_col(col: &PaddedColumn, x: usize, y: usize, z: usize) -> bool {
    Block::from_id(col.blocks[col.index(x, y, z)]).is_opaque_cube()
}

/// Smooth voxel corner AO (0 = darkest crease, 3 = fully open).
#[inline]
fn corner_ao(side1: bool, side2: bool, corner: bool) -> u8 {
    if side1 && side2 {
        0
    } else {
        3 - (u8::from(side1) + u8::from(side2) + u8::from(corner))
    }
}

/// Build one full `(cx, cz)` chunk column mesh at the requested LOD (`0` = near full, `1` = mid full, `2` = far 2×2).
pub fn build_column_mesh(seed: u64, cx: i32, cz: i32, lod: u8) -> ColumnMesh {
    if lod >= 2 {
        let coarse = fill_coarse_column(seed, cx, cz);
        return build_coarse_mesh(&coarse, cx, cz);
    }

    let col = fill_padded_column(seed, cx, cz, lod == 0);
    if !col.has_solid && !col.has_water {
        return ColumnMesh::default();
    }

    let ox = cx * SIDE;
    let oz = cz * SIDE;
    let inner_y = col.span_y.saturating_sub(2);

    let mut solid_v: Vec<VoxelVertex> = Vec::with_capacity(1536);
    let mut solid_i: Vec<u32> = Vec::with_capacity(2304);
    let mut water_v: Vec<WaterVertex> = Vec::with_capacity(256);
    let mut water_i: Vec<u32> = Vec::with_capacity(384);

    if col.has_solid && inner_y > 0 {
        for face in 0..6u32 {
            greedy_face_column(&col, ox, oz, inner_y, face, &mut solid_v, &mut solid_i);
        }
        if col.has_props {
            emit_flora_column(&col, ox, oz, inner_y, &mut solid_v, &mut solid_i);
        }
    }

    if col.has_water && inner_y > 0 {
        greedy_water_column(&col, ox, oz, inner_y, &mut water_v, &mut water_i);
    }

    ColumnMesh {
        min_y: col.min_y,
        max_y: col.min_y + col.span_y as i32,
        solid_index_count: solid_i.len() as u32,
        solid_vertices: VoxelVertex::as_bytes(&solid_v),
        solid_indices: indices_to_bytes(&solid_i),
        water_index_count: water_i.len() as u32,
        water_vertices: WaterVertex::as_bytes(&water_v),
        water_indices: indices_to_bytes(&water_i),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct MaskCell {
    block_id: u8,
    ao: [u8; 4],
    tint: u8,
}

/// Greedy-mesh one cardinal direction across the entire tight vertical band `[1 .. inner_y + 1]`
/// of a chunk column in one sweep. Face indices: 0=+X, 1=-X, 2=+Y, 3=-Y, 4=+Z, 5=-Z.
fn greedy_face_column(
    col: &PaddedColumn,
    ox: i32,
    oz: i32,
    inner_y: usize,
    face: u32,
    verts: &mut Vec<VoxelVertex>,
    indices: &mut Vec<u32>,
) {
    let (normal, u_axis, v_axis, plane_offset): ([i32; 3], [i32; 3], [i32; 3], i32) = match face {
        0 => ([1, 0, 0], [0, 0, -1], [0, 1, 0], 1),
        1 => ([-1, 0, 0], [0, 0, 1], [0, 1, 0], 0),
        2 => ([0, 1, 0], [1, 0, 0], [0, 0, -1], 1),
        3 => ([0, -1, 0], [1, 0, 0], [0, 0, 1], 0),
        4 => ([0, 0, 1], [1, 0, 0], [0, 1, 0], 1),
        _ => ([0, 0, -1], [-1, 0, 0], [0, 1, 0], 0),
    };

    let (d_len, u_len, v_len): (i32, i32, i32) = match face {
        2 | 3 => (inner_y as i32, SIDE, SIDE),
        _ => (SIDE, SIDE, inner_y as i32),
    };

    let to_padded = |d: i32, u: i32, v: i32| -> [usize; 3] {
        let px = match face {
            0 | 1 => d,
            2..=4 => u,
            _ => 15 - u,
        };
        let py = match face {
            2 | 3 => d,
            _ => v,
        };
        let pz = match face {
            0 => 15 - u,
            1 => u,
            2 => 15 - v,
            3 => v,
            _ => d,
        };
        [(px + 1) as usize, (py + 1) as usize, (pz + 1) as usize]
    };

    let mut mask: Vec<Option<MaskCell>> = vec![None; (u_len * v_len) as usize];
    let min_y = col.min_y;

    for d in 0..d_len {
        let mut any = false;
        for v in 0..v_len {
            let row_off = (v * u_len) as usize;
            for u in 0..u_len {
                let [lx, ly, lz] = to_padded(d, u, v);
                let block = Block::from_id(col.blocks[col.index(lx, ly, lz)]);
                if !block.is_opaque_cube() {
                    mask[row_off + u as usize] = None;
                    continue;
                }
                let nx = (lx as i32 + normal[0]) as usize;
                let ny = (ly as i32 + normal[1]) as usize;
                let nz = (lz as i32 + normal[2]) as usize;
                let neighbor = Block::from_id(col.blocks[col.index(nx, ny, nz)]);
                if neighbor.is_opaque_cube() {
                    mask[row_off + u as usize] = None;
                    continue;
                }

                let sample_n = |du: i32, dv: i32| -> bool {
                    let sx = (nx as i32 + u_axis[0] * du + v_axis[0] * dv) as usize;
                    let sy = (ny as i32 + u_axis[1] * du + v_axis[1] * dv) as usize;
                    let sz = (nz as i32 + u_axis[2] * du + v_axis[2] * dv) as usize;
                    is_opaque_col(col, sx, sy, sz)
                };
                let n_u0 = sample_n(-1, 0);
                let n_u1 = sample_n(1, 0);
                let n_v0 = sample_n(0, -1);
                let n_v1 = sample_n(0, 1);
                let c00 = sample_n(-1, -1);
                let c10 = sample_n(1, -1);
                let c11 = sample_n(1, 1);
                let c01 = sample_n(-1, 1);

                let ao = [
                    corner_ao(n_u0, n_v0, c00),
                    corner_ao(n_u1, n_v0, c10),
                    corner_ao(n_u1, n_v1, c11),
                    corner_ao(n_u0, n_v1, c01),
                ];

                let raw_tint = col.tints[pad_col_index(lx, lz)] & 0xf0;
                mask[row_off + u as usize] = Some(MaskCell {
                    block_id: block.id(),
                    ao,
                    tint: raw_tint,
                });
                any = true;
            }
        }
        if !any {
            continue;
        }

        for v in 0..v_len {
            let mut u = 0;
            while u < u_len {
                let Some(cell) = mask[(v * u_len + u) as usize] else {
                    u += 1;
                    continue;
                };
                let mut w = 1;
                while u + w < u_len && mask[(v * u_len + u + w) as usize] == Some(cell) {
                    w += 1;
                }
                let mut h = 1;
                'grow_h: while v + h < v_len {
                    let next_row = ((v + h) * u_len) as usize;
                    for k in 0..w {
                        if mask[next_row + (u + k) as usize] != Some(cell) {
                            break 'grow_h;
                        }
                    }
                    h += 1;
                }

                for dv in 0..h {
                    let row = ((v + dv) * u_len) as usize;
                    for du in 0..w {
                        mask[row + (u + du) as usize] = None;
                    }
                }

                let base_padded = to_padded(d, u, v);
                let bx = (ox + base_padded[0] as i32 - 1) as f32;
                let by = (min_y + base_padded[1] as i32) as f32;
                let bz = (oz + base_padded[2] as i32 - 1) as f32;

                let corner0 = [
                    bx + match face {
                        0 => plane_offset as f32,
                        5 => 1.0,
                        _ => 0.0,
                    },
                    by + if face == 2 { plane_offset as f32 } else { 0.0 },
                    bz + match face {
                        0 | 2 => 1.0,
                        4 => plane_offset as f32,
                        _ => 0.0,
                    },
                ];
                let du_vec = [
                    (u_axis[0] * w) as f32,
                    (u_axis[1] * w) as f32,
                    (u_axis[2] * w) as f32,
                ];
                let dv_vec = [
                    (v_axis[0] * h) as f32,
                    (v_axis[1] * h) as f32,
                    (v_axis[2] * h) as f32,
                ];

                let p0 = corner0;
                let p1 = [p0[0] + du_vec[0], p0[1] + du_vec[1], p0[2] + du_vec[2]];
                let p2 = [p1[0] + dv_vec[0], p1[1] + dv_vec[1], p1[2] + dv_vec[2]];
                let p3 = [p0[0] + dv_vec[0], p0[1] + dv_vec[1], p0[2] + dv_vec[2]];

                let base_idx = verts.len() as u32;
                verts.push(VoxelVertex::pack(p0, face, cell.block_id, cell.ao[0], cell.tint, false, 0));
                verts.push(VoxelVertex::pack(p1, face, cell.block_id, cell.ao[1], cell.tint, false, 0));
                verts.push(VoxelVertex::pack(p2, face, cell.block_id, cell.ao[2], cell.tint, false, 0));
                verts.push(VoxelVertex::pack(p3, face, cell.block_id, cell.ao[3], cell.tint, false, 0));

                if cell.ao[0] + cell.ao[2] > cell.ao[1] + cell.ao[3] {
                    indices.extend_from_slice(&[
                        base_idx,
                        base_idx + 1,
                        base_idx + 2,
                        base_idx,
                        base_idx + 2,
                        base_idx + 3,
                    ]);
                } else {
                    indices.extend_from_slice(&[
                        base_idx + 1,
                        base_idx + 2,
                        base_idx + 3,
                        base_idx + 1,
                        base_idx + 3,
                        base_idx,
                    ]);
                }

                u += w;
            }
        }
    }
}

/// Emit sculpted micro-voxel flora for wildflowers, riverside reeds, and meadow tall grass.
fn emit_flora_column(
    col: &PaddedColumn,
    ox: i32,
    oz: i32,
    inner_y: usize,
    verts: &mut Vec<VoxelVertex>,
    indices: &mut Vec<u32>,
) {
    let min_y = col.min_y;
    for ly in 1..=inner_y {
        let wy = min_y + ly as i32;
        for lz in 1..17usize {
            let wz = oz + lz as i32 - 1;
            for lx in 1..17usize {
                let wx = ox + lx as i32 - 1;
                let block = Block::from_id(col.blocks[col.index(lx, ly, lz)]);
                if !block.is_detail_prop() {
                    continue;
                }
                let tint = col.tints[pad_col_index(lx, lz)];
                let fx = wx as f32;
                let fy = wy as f32;
                let fz = wz as f32;
                let hash = ((wx as u32).wrapping_mul(374_761_393)
                    ^ (wz as u32).wrapping_mul(668_265_263)
                    ^ (wy as u32).wrapping_mul(2_246_822_519))
                    >> 16;

                match block {
                    Block::MeadowFlower => {
                        let variant = (hash & 3) as u8;
                        let ox_f = 0.28 + ((hash >> 2) & 7) as f32 * 0.055;
                        let oz_f = 0.28 + ((hash >> 5) & 7) as f32 * 0.055;
                        let stem_h = 0.24 + ((hash >> 8) & 3) as f32 * 0.05;
                        push_box(
                            verts,
                            indices,
                            [fx + ox_f - 0.04, fy, fz + oz_f - 0.04],
                            [fx + ox_f + 0.04, fy + stem_h, fz + oz_f + 0.04],
                            Block::LushGrass.id(),
                            2,
                            tint,
                            false,
                            0,
                        );
                        push_box(
                            verts,
                            indices,
                            [fx + ox_f - 0.11, fy + stem_h, fz + oz_f - 0.11],
                            [fx + ox_f + 0.11, fy + stem_h + 0.14, fz + oz_f + 0.11],
                            Block::MeadowFlower.id(),
                            3,
                            tint,
                            false,
                            variant,
                        );
                    }
                    Block::Reeds => {
                        for (k, (rx, rz, rh)) in [
                            (0.22_f32, 0.26_f32, 1.05_f32),
                            (0.68, 0.30, 1.32),
                            (0.44, 0.72, 0.88),
                            (0.74, 0.68, 1.12),
                        ]
                        .into_iter()
                        .enumerate()
                        {
                            let jitter = (((hash >> (k * 2)) & 3) as f32 - 1.5) * 0.04;
                            push_box(
                                verts,
                                indices,
                                [fx + rx - 0.055 + jitter, fy, fz + rz - 0.055],
                                [fx + rx + 0.055 + jitter, fy + rh, fz + rz + 0.055],
                                Block::Reeds.id(),
                                2,
                                tint,
                                false,
                                0,
                            );
                        }
                    }
                    Block::TallGrass => {
                        for (k, (gx, gz, gh)) in [
                            (0.28_f32, 0.32_f32, 0.28_f32),
                            (0.66, 0.38, 0.36),
                            (0.46, 0.70, 0.24),
                        ]
                        .into_iter()
                        .enumerate()
                        {
                            let jitter = (((hash >> (k * 2)) & 3) as f32 - 1.5) * 0.05;
                            push_box(
                                verts,
                                indices,
                                [fx + gx - 0.032 + jitter, fy, fz + gz - 0.032],
                                [fx + gx + 0.032 + jitter, fy + gh, fz + gz + 0.032],
                                Block::TallGrass.id(),
                                2,
                                tint,
                                false,
                                0,
                            );
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn push_box(
    verts: &mut Vec<VoxelVertex>,
    indices: &mut Vec<u32>,
    min: [f32; 3],
    max: [f32; 3],
    block_id: u8,
    ao: u8,
    tint: u8,
    emissive: bool,
    variant: u8,
) {
    let [x0, y0, z0] = min;
    let [x1, y1, z1] = max;
    let faces: [(u32, [[f32; 3]; 4]); 6] = [
        (0, [[x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]]),
        (1, [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]]),
        (2, [[x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0]]),
        (3, [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]]),
        (4, [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]]),
        (5, [[x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]]),
    ];
    for (face, corners) in faces {
        let base = verts.len() as u32;
        for p in corners {
            verts.push(VoxelVertex::pack(
                p, face, block_id, ao, tint, emissive, variant,
            ));
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

#[inline]
fn push_quad(
    verts: &mut Vec<VoxelVertex>,
    indices: &mut Vec<u32>,
    corners: [[f32; 3]; 4],
    face: u32,
    block_id: u8,
    ao: u8,
    tint: u8,
) {
    let base = verts.len() as u32;
    for p in corners {
        verts.push(VoxelVertex::pack(p, face, block_id, ao, tint, false, 0));
    }
    indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

/// Greedy-mesh exposed water top surfaces across the column.
fn greedy_water_column(
    col: &PaddedColumn,
    ox: i32,
    oz: i32,
    inner_y: usize,
    verts: &mut Vec<WaterVertex>,
    indices: &mut Vec<u32>,
) {
    let min_y = col.min_y;
    let mut mask: [Option<[i8; 2]>; 256] = [None; 256];
    for ly in 1..=inner_y {
        let mut any = false;
        for lz in 1..17usize {
            for lx in 1..17usize {
                let b = Block::from_id(col.blocks[col.index(lx, ly, lz)]);
                if !b.is_water() {
                    mask[(lz - 1) * 16 + (lx - 1)] = None;
                    continue;
                }
                let above = Block::from_id(col.blocks[col.index(lx, ly + 1, lz)]);
                if above.is_water() {
                    mask[(lz - 1) * 16 + (lx - 1)] = None;
                    continue;
                }
                let f = col.flows[pad_col_index(lx, lz)];
                let qf = [(f[0] / 16) * 16, (f[1] / 16) * 16];
                mask[(lz - 1) * 16 + (lx - 1)] = Some(qf);
                any = true;
            }
        }
        if !any {
            continue;
        }
        let wy = (min_y + ly as i32) as f32 + WATER_SURFACE_Y_OFFSET;
        for z in 0..16usize {
            let mut x = 0usize;
            while x < 16 {
                let Some(flow_q) = mask[z * 16 + x] else {
                    x += 1;
                    continue;
                };
                let mut w = 1usize;
                while x + w < 16 && mask[z * 16 + x + w] == Some(flow_q) {
                    w += 1;
                }
                let mut h = 1usize;
                'grow: while z + h < 16 {
                    for k in 0..w {
                        if mask[(z + h) * 16 + x + k] != Some(flow_q) {
                            break 'grow;
                        }
                    }
                    h += 1;
                }
                for dz in 0..h {
                    for dx in 0..w {
                        mask[(z + dz) * 16 + x + dx] = None;
                    }
                }
                let x0 = (ox + x as i32) as f32;
                let z0 = (oz + z as i32) as f32;
                let x1 = x0 + w as f32;
                let z1 = z0 + h as f32;
                let flow = [f32::from(flow_q[0]) / 64.0, f32::from(flow_q[1]) / 64.0];

                let base = verts.len() as u32;
                verts.push(WaterVertex { pos: [x0, wy, z1], flow, flags: 0 });
                verts.push(WaterVertex { pos: [x1, wy, z1], flow, flags: 0 });
                verts.push(WaterVertex { pos: [x1, wy, z0], flow, flags: 0 });
                verts.push(WaterVertex { pos: [x0, wy, z0], flow, flags: 0 });
                indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);

                x += w;
            }
        }
    }
}

/// Fast 2×2-block distant LOD mesher for outer horizon rings: emits crisp stepped terrain tops,
/// cliff walls (only where height drops relative to neighbors), bold 2×2 tree crowns, and water.
fn build_coarse_mesh(coarse: &CoarseColumn, cx: i32, cz: i32) -> ColumnMesh {
    let ox = (cx * SIDE) as f32;
    let oz = (cz * SIDE) as f32;
    let mut solid_v: Vec<VoxelVertex> = Vec::with_capacity(512);
    let mut solid_i: Vec<u32> = Vec::with_capacity(768);
    let mut water_v: Vec<WaterVertex> = Vec::with_capacity(64);
    let mut water_i: Vec<u32> = Vec::with_capacity(96);

    for gz in 0..8usize {
        for gx in 0..8usize {
            let ci = (gz + 1) * 10 + (gx + 1);
            let h = i32::from(coarse.heights[ci]);
            let top_y = (h + 1) as f32;
            let top_b = coarse.top_blocks[ci];
            let side_b = coarse.side_blocks[ci];
            let tint = coarse.tints[ci] & 0xf0;

            let x0 = ox + (gx * 2) as f32;
            let x1 = x0 + 2.0;
            let z0 = oz + (gz * 2) as f32;
            let z1 = z0 + 2.0;

            // Top face (+Y)
            push_quad(
                &mut solid_v,
                &mut solid_i,
                [[x0, top_y, z1], [x1, top_y, z1], [x1, top_y, z0], [x0, top_y, z0]],
                2,
                top_b,
                3,
                tint,
            );

            // Side cliff walls only where neighbor is lower (zero buried underground faces!)
            let neighbors: [(usize, u32, [f32; 3], [f32; 3]); 4] = [
                (ci + 1, 0, [x1, 0.0, z1], [x1, 0.0, z0]),  // +X
                (ci - 1, 1, [x0, 0.0, z0], [x0, 0.0, z1]),  // -X
                (ci + 10, 4, [x0, 0.0, z1], [x1, 0.0, z1]), // +Z
                (ci - 10, 5, [x1, 0.0, z0], [x0, 0.0, z0]), // -Z
            ];
            for (ni, face, a, b) in neighbors {
                let nh = i32::from(coarse.heights[ni]);
                // Add a 2-block skirt along chunk edges so LOD 1 ↔ LOD 2 boundaries are watertight on steep slopes!
                let is_border = (face == 0 && gx == 7)
                    || (face == 1 && gx == 0)
                    || (face == 4 && gz == 7)
                    || (face == 5 && gz == 0);
                let nh_eff = if is_border { (nh - 2).min(h - 2) } else { nh };
                if h > nh_eff {
                    let y0 = (nh_eff + 1).max(0) as f32;
                    let y1 = top_y;
                    let wall_b = if h - nh_eff <= 1 { top_b } else { side_b };
                    push_quad(
                        &mut solid_v,
                        &mut solid_i,
                        [
                            [a[0], y0, a[2]],
                            [b[0], y0, b[2]],
                            [b[0], y1, b[2]],
                            [a[0], y1, a[2]],
                        ],
                        face,
                        wall_b,
                        2,
                        tint,
                    );
                }
            }

            // Distant 2×2 forest canopy crown (resting neatly above the surface).
            let ti = gz * 8 + gx;
            let t_block = coarse.tree_blocks[ti];
            if t_block != 0 {
                let t_top = (i32::from(coarse.tree_tops[ti]) + 1) as f32;
                let t_base = (t_top - 4.0).max(top_y);
                if t_top > t_base + 0.5 {
                    push_box(
                        &mut solid_v,
                        &mut solid_i,
                        [x0, t_base, z0],
                        [x1, t_top, z1],
                        t_block,
                        3,
                        tint,
                        false,
                        0,
                    );
                }
            }
        }
    }

    if coarse.has_water {
        let wy = WATER_LEVEL as f32 + WATER_SURFACE_Y_OFFSET;
        let mut mask = [false; 64];
        for gz in 0..8usize {
            for gx in 0..8usize {
                let ci = (gz + 1) * 10 + (gx + 1);
                if i32::from(coarse.heights[ci]) <= WATER_LEVEL {
                    mask[gz * 8 + gx] = true;
                }
            }
        }
        for gz in 0..8usize {
            let mut gx = 0usize;
            while gx < 8 {
                if !mask[gz * 8 + gx] {
                    gx += 1;
                    continue;
                }
                let mut w = 1usize;
                while gx + w < 8 && mask[gz * 8 + gx + w] {
                    w += 1;
                }
                let mut h = 1usize;
                'grow_w: while gz + h < 8 {
                    for k in 0..w {
                        if !mask[(gz + h) * 8 + gx + k] {
                            break 'grow_w;
                        }
                    }
                    h += 1;
                }
                for dz in 0..h {
                    for dx in 0..w {
                        mask[(gz + dz) * 8 + gx + dx] = false;
                    }
                }
                let x0 = ox + (gx * 2) as f32;
                let z0 = oz + (gz * 2) as f32;
                let x1 = x0 + (w * 2) as f32;
                let z1 = z0 + (h * 2) as f32;
                let ci = (gz + 1) * 10 + (gx + 1);
                let f = coarse.flows[ci];
                let flow = [f32::from(f[0]) / 64.0, f32::from(f[1]) / 64.0];
                let base = water_v.len() as u32;
                water_v.push(WaterVertex { pos: [x0, wy, z1], flow, flags: 0 });
                water_v.push(WaterVertex { pos: [x1, wy, z1], flow, flags: 0 });
                water_v.push(WaterVertex { pos: [x1, wy, z0], flow, flags: 0 });
                water_v.push(WaterVertex { pos: [x0, wy, z0], flow, flags: 0 });
                water_i.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
                gx += w;
            }
        }
    }

    ColumnMesh {
        min_y: coarse.min_y,
        max_y: coarse.max_y,
        solid_index_count: solid_i.len() as u32,
        solid_vertices: VoxelVertex::as_bytes(&solid_v),
        solid_indices: indices_to_bytes(&solid_i),
        water_index_count: water_i.len() as u32,
        water_vertices: WaterVertex::as_bytes(&water_v),
        water_indices: indices_to_bytes(&water_i),
    }
}
