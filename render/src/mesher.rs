//! High-throughput full-column greedy voxel mesher with 4-tier LOD at 0.5m high block density:
//! - LOD 0 (near): full 0.5m voxel greedy mesh + smooth 4-corner AO + ultra-dense thin silk grass (112 blades/m²) & flora
//! - LOD 1 (mid-near): full 0.5m voxel greedy mesh + fine foliage & canopy fringes
//! - LOD 2 (mid): full 0.5m voxel greedy terrain & sculpted trees (skips sub-pixel flora)
//! - LOD 3 (distant horizon): fast 1.0m coarse voxel heightmap (16×16 per 16m column) + distant forest crowns + water
//!
//! Generates one solid draw, one foliage draw, and one water draw per `(cx, cz)` 16m×16m chunk column.

use voxel_world_logic::terrain::{
    fill_coarse_column, fill_padded_column, pad_col_index, Block, CoarseColumn, PaddedColumn,
    CHUNK_METERS, SIDE, VOXEL_SIZE, WATER_LEVEL,
};

pub const VOXEL_STRIDE: u64 = 16;
pub const WATER_STRIDE: u64 = 24;
pub const FOLIAGE_STRIDE: u64 = 16;

/// Foliage botanical material kind IDs packed into `FoliageVertex` bits 0..4.
pub mod foliage_kind {
    pub const MEADOW_GRASS: u8 = 0;
    pub const LUSH_GRASS: u8 = 1;
    pub const FERN: u8 = 2;
    pub const SEDGE_REED: u8 = 3;
    pub const CATTAIL: u8 = 4;
    pub const SHRUB_LEAF: u8 = 5;
    pub const STEM_TWIG: u8 = 6;
    pub const OAK_FRINGE: u8 = 7;
    pub const BIRCH_FRINGE: u8 = 8;
    pub const PINE_BOUGH: u8 = 9;
    pub const FLOWER_POPPY: u8 = 10;
    pub const FLOWER_BUTTERCUP: u8 = 11;
    pub const FLOWER_LAVENDER: u8 = 12;
    pub const FLOWER_DAISY: u8 = 13;
    pub const FLOWER_CORNFLOWER: u8 = 14;
    pub const FLOWER_ROSE: u8 = 15;
    pub const FLOWER_CENTER: u8 = 16;
    pub const BERRY_RUBY: u8 = 17;
    pub const BERRY_BLUE: u8 = 18;
}

/// Compact 16-byte double-sided botanical foliage vertex (curved blades, fern fronds,
/// multi-petal flowers, feathery shrubs, cattails, tree canopy sprigs & hanging vines).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FoliageVertex {
    pub pos: [f32; 3],
    pub packed: u32,
}

impl FoliageVertex {
    #[inline]
    pub fn pack(
        pos: [f32; 3],
        kind: u8,
        h_frac: u8,
        tint: u8,
        blade_var: u8,
        wind_flex: u8,
        is_hanging: bool,
    ) -> Self {
        let packed = (u32::from(kind) & 31)
            | ((u32::from(h_frac) & 15) << 5)
            | ((u32::from(tint) & 255) << 9)
            | ((u32::from(blade_var) & 255) << 17)
            | ((u32::from(wind_flex) & 63) << 25)
            | (u32::from(is_hanging) << 31);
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

/// Water surface elevation offset inside a 0.5m water voxel (`(76 + 0.72) * 0.5 = 38.36m`,
/// 14cm below the water-voxel top so grassy & gravelly riverbanks rise crisply above the waterline).
pub const WATER_SURFACE_Y_OFFSET: f32 = 0.72;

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
        wind_sway: bool,
        variant: u8,
    ) -> Self {
        let packed = (normal_idx & 7)
            | ((u32::from(block_id) & 63) << 3)
            | ((u32::from(ao) & 3) << 9)
            | ((u32::from(tint) & 255) << 11)
            | (u32::from(wind_sway) << 19)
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
    pub foliage_vertices: Vec<u8>,
    pub foliage_indices: Vec<u8>,
    pub foliage_index_count: u32,
    pub water_vertices: Vec<u8>,
    pub water_indices: Vec<u8>,
    pub water_index_count: u32,
}

impl ColumnMesh {
    pub fn byte_size(&self) -> usize {
        self.solid_vertices.len()
            + self.solid_indices.len()
            + self.foliage_vertices.len()
            + self.foliage_indices.len()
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

/// Build one full `(cx, cz)` 16m×16m chunk column mesh (32×32 half-meter voxels) at the requested LOD:
/// - `0`: near ultra-dense thin silk grass (112 blades/m²) + detailed flora + canopy fringes
/// - `1`: mid lush foliage (32 fine blades/m²) + detailed flora + canopy fringes
/// - `2`: full 0.5m greedy terrain & sculpted trees (no sub-pixel flora)
/// - `3`: distant 1.0m coarse horizon heightmap & forest crowns
pub fn build_column_mesh(seed: u64, cx: i32, cz: i32, lod: u8) -> ColumnMesh {
    if lod >= 3 {
        let coarse = fill_coarse_column(seed, cx, cz);
        return build_coarse_mesh(&coarse, cx, cz);
    }

    let has_foliage = lod <= 1;
    let col = fill_padded_column(seed, cx, cz, has_foliage);
    if !col.has_solid && !col.has_water {
        return ColumnMesh::default();
    }

    let ox = cx * SIDE;
    let oz = cz * SIDE;
    let inner_y = col.span_y.saturating_sub(2);

    let mut solid_v: Vec<VoxelVertex> = Vec::with_capacity(4096);
    let mut solid_i: Vec<u32> = Vec::with_capacity(6144);
    let (fv_cap, fi_cap) = match lod {
        0 => (49152, 73728),
        1 => (14336, 21504),
        _ => (0, 0),
    };
    let mut foliage_v: Vec<FoliageVertex> = Vec::with_capacity(fv_cap);
    let mut foliage_i: Vec<u32> = Vec::with_capacity(fi_cap);
    let mut water_v: Vec<WaterVertex> = Vec::with_capacity(512);
    let mut water_i: Vec<u32> = Vec::with_capacity(768);

    if col.has_solid && inner_y > 0 {
        for face in 0..6u32 {
            greedy_face_column(&col, ox, oz, inner_y, face, &mut solid_v, &mut solid_i);
        }
        if has_foliage {
            if col.has_props {
                emit_flora_column(&col, ox, oz, inner_y, lod, &mut foliage_v, &mut foliage_i);
            }
            emit_tree_canopy_foliage(&col, ox, oz, inner_y, &mut foliage_v, &mut foliage_i);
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
        foliage_index_count: foliage_i.len() as u32,
        foliage_vertices: FoliageVertex::as_bytes(&foliage_v),
        foliage_indices: indices_to_bytes(&foliage_i),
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

    let max_s = SIDE - 1;
    let to_padded = |d: i32, u: i32, v: i32| -> [usize; 3] {
        let px = match face {
            0 | 1 => d,
            2..=4 => u,
            _ => max_s - u,
        };
        let py = match face {
            2 | 3 => d,
            _ => v,
        };
        let pz = match face {
            0 => max_s - u,
            1 => u,
            2 => max_s - v,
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
                let bx = (ox + base_padded[0] as i32 - 1) as f32 * VOXEL_SIZE;
                let by = (min_y + base_padded[1] as i32) as f32 * VOXEL_SIZE;
                let bz = (oz + base_padded[2] as i32 - 1) as f32 * VOXEL_SIZE;

                let corner0 = [
                    bx + match face {
                        0 => plane_offset as f32 * VOXEL_SIZE,
                        5 => VOXEL_SIZE,
                        _ => 0.0,
                    },
                    by + if face == 2 {
                        plane_offset as f32 * VOXEL_SIZE
                    } else {
                        0.0
                    },
                    bz + match face {
                        0 | 2 => VOXEL_SIZE,
                        4 => plane_offset as f32 * VOXEL_SIZE,
                        _ => 0.0,
                    },
                ];
                let du_vec = [
                    (u_axis[0] * w) as f32 * VOXEL_SIZE,
                    (u_axis[1] * w) as f32 * VOXEL_SIZE,
                    (u_axis[2] * w) as f32 * VOXEL_SIZE,
                ];
                let dv_vec = [
                    (v_axis[0] * h) as f32 * VOXEL_SIZE,
                    (v_axis[1] * h) as f32 * VOXEL_SIZE,
                    (v_axis[2] * h) as f32 * VOXEL_SIZE,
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

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

#[inline]
fn rand_f32(h: u32) -> f32 {
    (h & 0xffff) as f32 * (1.0 / 65535.0)
}

/// Emit dense, lush, gracefully curved botanical ground cover into the double-sided foliage buffer:
/// - Flowing 15-blade arched meadow grass seas seamlessly crossing voxel boundaries
/// - Sweeping multi-tiered woodland fern rosettes
/// - Feathery organic wild bushes (woody twigs + overlapping leaf clusters + wild berries)
/// - Natural botanical wildflower colonies (5-petal poppies/daisies/cornflowers, buttercup sprays, lavender spikes)
/// - Arching riverside sedges and tall velvety cattails
fn emit_flora_column(
    col: &PaddedColumn,
    ox: i32,
    oz: i32,
    inner_y: usize,
    lod: u8,
    verts: &mut Vec<FoliageVertex>,
    indices: &mut Vec<u32>,
) {
    let min_y = col.min_y;
    let near = lod == 0;
    let side_u = SIDE as usize;
    for ly in 1..=inner_y {
        let wy = min_y + ly as i32;
        for lz in 1..=side_u {
            let wz = oz + lz as i32 - 1;
            for lx in 1..=side_u {
                let wx = ox + lx as i32 - 1;
                let block = Block::from_id(col.blocks[col.index(lx, ly, lz)]);
                if !block.is_detail_prop() {
                    continue;
                }
                let below = Block::from_id(col.blocks[col.index(lx, ly - 1, lz)]);
                let is_lush = matches!(below, Block::LushGrass | Block::MossStone);
                let grass_kind = if is_lush {
                    foliage_kind::LUSH_GRASS
                } else {
                    foliage_kind::MEADOW_GRASS
                };
                let tint = col.tints[pad_col_index(lx, lz)];
                let fx = wx as f32 * VOXEL_SIZE;
                let fy = wy as f32 * VOXEL_SIZE;
                let fz = wz as f32 * VOXEL_SIZE;
                let cell_h = hash_u32(
                    (wx as u32)
                        .wrapping_mul(374_761_393)
                        .wrapping_add((wz as u32).wrapping_mul(668_265_263))
                        ^ (wy as u32).wrapping_mul(2_246_822_519),
                );
                // Smooth landscape-scale meadow height undulation (organic rolling tall/short waves!).
                let wave = 0.5
                    + 0.30 * (fx * 0.17 + fz * 0.13).sin()
                    + 0.20 * (fx * 0.08 - fz * 0.21 + 1.4).cos();

                match block {
                    Block::TallGrass => {
                        // Each cell is 0.5m × 0.5m (0.25 m²):
                        // LOD 0: 7 micro-tufts × 4 = 28 blades/cell = 112 whisper-thin silky blades/m²!
                        // Tailored sleeker height (0.16..0.36m) weaves plushly across 0.5m green terraces
                        // without blocking the crisp sculpted hillside contours & sparkling turquoise river!
                        emit_grass_carpet(
                            verts,
                            indices,
                            fx,
                            fy,
                            fz,
                            if near { 7 } else { 2 },
                            4,
                            0.16 + wave * 0.20,
                            if near { 1.0 } else { 1.85 },
                            grass_kind,
                            tint,
                            cell_h,
                        );
                    }
                    Block::Fern => {
                        // Graceful slender 2-tier woodland fern rosette (9 outer + 4 inner fine arching fronds)
                        // nestled in ultra-dense fine shade grass!
                        let cx = fx + 0.25 + (rand_f32(cell_h) - 0.5) * 0.16;
                        let cz = fz + 0.25 + (rand_f32(cell_h >> 8) - 0.5) * 0.16;
                        let base_ang = rand_f32(cell_h >> 16) * std::f32::consts::TAU;

                        for k in 0..9u32 {
                            let kh = hash_u32(cell_h ^ k.wrapping_mul(0x9e37_79b9));
                            let ang = base_ang
                                + (k as f32) * (std::f32::consts::TAU / 9.0)
                                + (rand_f32(kh) - 0.5) * 0.30;
                            let dir = [ang.cos(), ang.sin()];
                            let reach = 0.46 + rand_f32(kh >> 6) * 0.24;
                            let height = 0.35 + rand_f32(kh >> 12) * 0.16;
                            let bvar = (kh >> 20) as u8;
                            push_fern_frond(
                                verts,
                                indices,
                                [cx + dir[0] * 0.03, fy, cz + dir[1] * 0.03],
                                dir,
                                0.048 + rand_f32(kh >> 14) * 0.016,
                                height,
                                reach,
                                tint,
                                bvar,
                                42,
                            );
                        }
                        for k in 0..4u32 {
                            let kh = hash_u32(cell_h ^ (k + 17).wrapping_mul(0x85eb_ca6b));
                            let ang = base_ang
                                + 0.42
                                + (k as f32) * (std::f32::consts::TAU / 4.0)
                                + (rand_f32(kh) - 0.5) * 0.40;
                            let dir = [ang.cos(), ang.sin()];
                            push_fern_frond(
                                verts,
                                indices,
                                [cx, fy, cz],
                                dir,
                                0.040,
                                0.26 + rand_f32(kh >> 6) * 0.12,
                                0.26 + rand_f32(kh >> 12) * 0.12,
                                tint,
                                (kh >> 20) as u8,
                                36,
                            );
                        }
                        emit_grass_carpet(
                            verts,
                            indices,
                            fx,
                            fy,
                            fz,
                            if near { 4 } else { 1 },
                            4,
                            0.22 + wave * 0.22,
                            if near { 1.0 } else { 1.85 },
                            foliage_kind::LUSH_GRASS,
                            tint,
                            cell_h ^ 0x5555_aa11,
                        );
                    }
                    Block::Shrub => {
                        // Feathery wild leafy bush (ZERO solid green blocks!):
                        // gnarled inner woody twigs + 28 overlapping tilted leaf clusters + occasional berries
                        // + lush curved grass blades hugging its roots!
                        let cx = fx + 0.25 + (rand_f32(cell_h) - 0.5) * 0.12;
                        let cz = fz + 0.25 + (rand_f32(cell_h >> 8) - 0.5) * 0.12;
                        let bush_r = 0.44 + rand_f32(cell_h >> 14) * 0.16;
                        let bush_h = 0.62 + rand_f32(cell_h >> 18) * 0.26;

                        // 5 angled woody inner stems radiating from center
                        for k in 0..5u32 {
                            let kh = hash_u32(cell_h ^ k.wrapping_mul(0x517c_c1b7));
                            let ang = (k as f32) * (std::f32::consts::TAU / 5.0)
                                + (rand_f32(kh) - 0.5) * 0.5;
                            let dir = [ang.cos(), ang.sin()];
                            push_curved_blade(
                                verts,
                                indices,
                                [cx, fy, cz],
                                dir,
                                0.026,
                                0.014,
                                bush_h * (0.58 + rand_f32(kh >> 8) * 0.24),
                                bush_r * 0.34,
                                bush_r * 0.68,
                                0.04,
                                foliage_kind::STEM_TWIG,
                                tint,
                                (kh >> 16) as u8,
                                10,
                            );
                        }

                        // 36 delicate layered overlapping botanical leaf sprigs forming a fine feathery bush!
                        for k in 0..36u32 {
                            let kh = hash_u32(cell_h ^ (k + 31).wrapping_mul(0x9e37_79b9));
                            let frac = (k as f32 + 0.5) / 36.0;
                            let ang = (k as f32) * 2.399_963 + rand_f32(kh) * 0.45;
                            let elev = 0.12 + frac * 0.84;
                            let ring_r = bush_r * (1.0 - (elev - 0.45).abs() * 0.88).max(0.22)
                                * (0.68 + rand_f32(kh >> 6) * 0.50);
                            let dir = [ang.cos(), ang.sin()];
                            let leaf_center = [
                                cx + dir[0] * ring_r,
                                fy + bush_h * elev,
                                cz + dir[1] * ring_r,
                            ];
                            let leaf_len = 0.18 + rand_f32(kh >> 12) * 0.10;
                            let leaf_w = 0.085 + rand_f32(kh >> 16) * 0.045;
                            let pitch = 0.15 + elev * 0.55 + (rand_f32(kh >> 20) - 0.5) * 0.45;
                            let h_frac = ((elev * 12.0 + 3.0).clamp(2.0, 15.0)) as u8;
                            push_leaf_sprig(
                                verts,
                                indices,
                                leaf_center,
                                [dir[0], pitch, dir[1]],
                                leaf_len,
                                leaf_w,
                                foliage_kind::SHRUB_LEAF,
                                h_frac.saturating_sub(3),
                                h_frac,
                                tint,
                                (kh >> 24) as u8,
                                20,
                                false,
                            );
                        }

                        // Wild berries (~60% of bushes carry dainty ruby red or wild indigo berries tucked in the foliage!)
                        if ((cell_h >> 22) & 7) < 5 {
                            let berry_kind = if ((cell_h >> 25) & 1) == 0 {
                                foliage_kind::BERRY_RUBY
                            } else {
                                foliage_kind::BERRY_BLUE
                            };
                            for k in 0..5u32 {
                                let kh = hash_u32(cell_h ^ (k + 91).wrapping_mul(0x27d4_eb2d));
                                let ang = (k as f32) * 1.28 + rand_f32(kh) * 0.6;
                                let elev = 0.42 + rand_f32(kh >> 8) * 0.46;
                                let r = bush_r * (0.78 + rand_f32(kh >> 14) * 0.28);
                                let pos = [
                                    cx + ang.cos() * r,
                                    fy + bush_h * elev,
                                    cz + ang.sin() * r,
                                ];
                                push_berry_dot(verts, indices, pos, 0.022, berry_kind, tint, (kh >> 20) as u8, 18);
                            }
                        }

                        // Dense fine grass hugging the shrub roots
                        emit_grass_carpet(
                            verts,
                            indices,
                            fx,
                            fy,
                            fz,
                            if near { 5 } else { 1 },
                            4,
                            0.26 + wave * 0.24,
                            if near { 1.0 } else { 1.85 },
                            grass_kind,
                            tint,
                            cell_h ^ 0x44aa_1234,
                        );
                    }
                    Block::MeadowFlower => {
                        // Natural colony species determined by smooth 4m×4m patch (8×8 half-meter voxels)!
                        let colony_h = hash_u32(
                            ((wx >> 3) as u32)
                                .wrapping_mul(2_654_435_761)
                                .wrapping_add(((wz >> 3) as u32).wrapping_mul(2_246_822_519)),
                        );
                        let species = (colony_h % 6) as u8;
                        let petal_kind = match species {
                            0 => foliage_kind::FLOWER_POPPY,
                            1 => foliage_kind::FLOWER_BUTTERCUP,
                            2 => foliage_kind::FLOWER_LAVENDER,
                            3 => foliage_kind::FLOWER_DAISY,
                            4 => foliage_kind::FLOWER_CORNFLOWER,
                            _ => foliage_kind::FLOWER_ROSE,
                        };
                        let is_spike = matches!(species, 2 | 4); // Lavender & Cornflower grow as lush wildflower spikes!

                        // Dense fine silky grass carpeting the ground beneath the blossoms!
                        emit_grass_carpet(
                            verts,
                            indices,
                            fx,
                            fy,
                            fz,
                            if near { 6 } else { 2 },
                            4,
                            0.24 + wave * 0.26,
                            if near { 1.0 } else { 1.85 },
                            grass_kind,
                            tint,
                            cell_h ^ 0x7711_3399,
                        );

                        let count = 3u32;
                        for k in 0..count {
                            let kh = hash_u32(cell_h ^ (k + 5).wrapping_mul(0x9e37_79b9));
                            let ox_f = 0.06 + rand_f32(kh) * 0.38;
                            let oz_f = 0.06 + rand_f32(kh >> 6) * 0.38;
                            let ang = rand_f32(kh >> 12) * std::f32::consts::TAU;
                            let dir = [ang.cos(), ang.sin()];
                            let stem_h = if is_spike {
                                0.34 + rand_f32(kh >> 16) * 0.18
                            } else {
                                0.24 + rand_f32(kh >> 16) * 0.14
                            };
                            let curve_tip = 0.08 + rand_f32(kh >> 20) * 0.10;
                            let bvar = (kh >> 22) as u8;

                            // Gracefully curving flower stem
                            push_curved_blade(
                                verts,
                                indices,
                                [fx + ox_f, fy, fz + oz_f],
                                dir,
                                0.018,
                                0.012,
                                stem_h,
                                curve_tip * 0.45,
                                curve_tip,
                                0.02,
                                foliage_kind::STEM_TWIG,
                                tint,
                                bvar,
                                46,
                            );

                            if is_spike {
                                // Tiered spike of delicate florets climbing the upper half of the stem!
                                for tier in 0..4u32 {
                                    let tf = 0.56 + (tier as f32) * 0.135;
                                    let tx = fx + ox_f + dir[0] * curve_tip * tf * tf;
                                    let ty = fy + stem_h * tf;
                                    let tz = fz + oz_f + dir[1] * curve_tip * tf * tf;
                                    let floret_sz = 0.082 - (tier as f32) * 0.010;
                                    for p in 0..3u32 {
                                        let pa = (p as f32) * (std::f32::consts::TAU / 3.0)
                                            + (tier as f32) * 0.9
                                            + ang;
                                        push_leaf_sprig(
                                            verts,
                                            indices,
                                            [tx, ty, tz],
                                            [pa.cos(), 0.45, pa.sin()],
                                            floret_sz,
                                            floret_sz * 0.62,
                                            petal_kind,
                                            11,
                                            15,
                                            tint,
                                            bvar.wrapping_add((tier * 19 + p * 7) as u8),
                                            46,
                                            false,
                                        );
                                    }
                                }
                            } else {
                                // Open 5-petal wildflower blossom head + contrasting center!
                                let tip = [
                                    fx + ox_f + dir[0] * curve_tip,
                                    fy + stem_h - 0.015,
                                    fz + oz_f + dir[1] * curve_tip,
                                ];
                                let petal_len = if species == 1 { 0.072 } else { 0.095 };
                                let petal_w = if species == 3 { 0.038 } else { 0.056 };
                                let petals = if species == 3 { 6u32 } else { 5u32 };
                                for p in 0..petals {
                                    let pa = ang + (p as f32) * (std::f32::consts::TAU / petals as f32);
                                    push_leaf_sprig(
                                        verts,
                                        indices,
                                        tip,
                                        [pa.cos(), 0.36, pa.sin()],
                                        petal_len,
                                        petal_w,
                                        petal_kind,
                                        12,
                                        15,
                                        tint,
                                        bvar.wrapping_add((p * 11) as u8),
                                        46,
                                        false,
                                    );
                                }
                                push_berry_dot(
                                    verts,
                                    indices,
                                    [tip[0], tip[1] + 0.018, tip[2]],
                                    0.028,
                                    foliage_kind::FLOWER_CENTER,
                                    tint,
                                    bvar,
                                    46,
                                );
                            }
                        }
                    }
                    Block::Reeds => {
                        // Dense slender riverside sedge blades + tall slim stalks with velvety cattails!
                        let sedge_n = if near { 5u32 } else { 3u32 };
                        for k in 0..sedge_n {
                            let kh = hash_u32(cell_h ^ k.wrapping_mul(0x9e37_79b9));
                            let ox_r = 0.03 + rand_f32(kh) * 0.44;
                            let oz_r = 0.03 + rand_f32(kh >> 6) * 0.44;
                            let ang = rand_f32(kh >> 12) * std::f32::consts::TAU;
                            let dir = [ang.cos(), ang.sin()];
                            let h = 0.62 + rand_f32(kh >> 16) * 0.58;
                            push_curved_blade(
                                verts,
                                indices,
                                [fx + ox_r, fy, fz + oz_r],
                                dir,
                                0.022,
                                0.014,
                                h,
                                0.16 + rand_f32(kh >> 20) * 0.14,
                                0.40 + rand_f32(kh >> 22) * 0.28,
                                0.16 + rand_f32(kh >> 24) * 0.16,
                                foliage_kind::SEDGE_REED,
                                tint,
                                (kh >> 18) as u8,
                                56,
                            );
                        }
                        for k in 0..2u32 {
                            let kh = hash_u32(cell_h ^ (k + 41).wrapping_mul(0x85eb_ca6b));
                            let ox_r = 0.08 + rand_f32(kh) * 0.34;
                            let oz_r = 0.08 + rand_f32(kh >> 6) * 0.34;
                            let ang = rand_f32(kh >> 12) * std::f32::consts::TAU;
                            let dir = [ang.cos(), ang.sin()];
                            let h = 1.15 + rand_f32(kh >> 16) * 0.50;
                            let lean = 0.12 + rand_f32(kh >> 20) * 0.12;
                            let bvar = (kh >> 22) as u8;

                            push_curved_blade(
                                verts,
                                indices,
                                [fx + ox_r, fy, fz + oz_r],
                                dir,
                                0.019,
                                0.012,
                                h,
                                lean * 0.42,
                                lean,
                                0.02,
                                foliage_kind::SEDGE_REED,
                                tint,
                                bvar,
                                58,
                            );

                            // Sculpted velvety brown cattail spindle on ~65% of tall stalks!
                            if (kh & 3) != 0 {
                                let cx_t = fx + ox_r + dir[0] * lean * 0.82;
                                let cz_t = fz + oz_r + dir[1] * lean * 0.82;
                                let cy_base = fy + h - 0.36;
                                push_cattail_spike(
                                    verts,
                                    indices,
                                    [cx_t, cy_base, cz_t],
                                    0.038,
                                    0.25,
                                    tint,
                                    bvar,
                                    58,
                                );
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}

/// Emit soft protruding leaf sprigs & hanging canopy tendrils on exposed LOD 0 tree leaf blocks
/// so oak, birch, and pine trees feel feathery, lush, and alive rather than bare rigid cubes!
fn emit_tree_canopy_foliage(
    col: &PaddedColumn,
    ox: i32,
    oz: i32,
    inner_y: usize,
    verts: &mut Vec<FoliageVertex>,
    indices: &mut Vec<u32>,
) {
    let min_y = col.min_y;
    let side_u = SIDE as usize;
    let half = VOXEL_SIZE * 0.5;
    for ly in 1..=inner_y {
        let wy = min_y + ly as i32;
        for lz in 1..=side_u {
            let wz = oz + lz as i32 - 1;
            for lx in 1..=side_u {
                let wx = ox + lx as i32 - 1;
                let block = Block::from_id(col.blocks[col.index(lx, ly, lz)]);
                let tint = col.tints[pad_col_index(lx, lz)];
                let fx = wx as f32 * VOXEL_SIZE;
                let fy = wy as f32 * VOXEL_SIZE;
                let fz = wz as f32 * VOXEL_SIZE;
                let h0 = hash_u32(
                    (wx as u32)
                        .wrapping_mul(374_761_393)
                        .wrapping_add((wy as u32).wrapping_mul(668_265_263))
                        .wrapping_add((wz as u32).wrapping_mul(2_246_822_519)),
                );

                // Clinging mossy root tufts, ferns & climbing ivy wrapping the lower trunk of EVERY tree!
                if matches!(block, Block::OakLog | Block::BirchLog | Block::PineLog) {
                    let below = Block::from_id(col.blocks[col.index(lx, ly - 1, lz)]);
                    let below2 = if ly >= 2 {
                        Block::from_id(col.blocks[col.index(lx, ly - 2, lz)])
                    } else {
                        Block::Air
                    };
                    let below3 = if ly >= 3 {
                        Block::from_id(col.blocks[col.index(lx, ly - 3, lz)])
                    } else {
                        Block::Air
                    };
                    let is_ground = |b: Block| {
                        matches!(b, Block::Grass | Block::LushGrass | Block::Dirt | Block::MossStone)
                    };
                    let is_base_log = is_ground(below);
                    let is_lower_log = is_ground(below2) || is_ground(below3);
                    if is_base_log || is_lower_log {
                        let sides: [(isize, isize, [f32; 3], [f32; 3]); 4] = [
                            (1, 0, [VOXEL_SIZE + 0.015, 0.0, half], [1.0, 0.0, 0.0]),
                            (-1, 0, [-0.015, 0.0, half], [-1.0, 0.0, 0.0]),
                            (0, 1, [half, 0.0, VOXEL_SIZE + 0.015], [0.0, 0.0, 1.0]),
                            (0, -1, [half, 0.0, -0.015], [0.0, 0.0, -1.0]),
                        ];
                        for (si, &(dx, dz, fc, out_n)) in sides.iter().enumerate() {
                            let nb = Block::from_id(
                                col.blocks[col.index((lx as isize + dx) as usize, ly, (lz as isize + dz) as usize)],
                            );
                            if nb.is_opaque_cube() {
                                continue;
                            }
                            let sh = hash_u32(h0 ^ ((si as u32) + 19).wrapping_mul(0x9e37_79b9));
                            if is_base_log {
                                // Lush arching ferns & grass blades hugging the 0.5m flared trunk base!
                                for k in 0..2u32 {
                                    let kh = hash_u32(sh ^ (k + 3).wrapping_mul(0x85eb_ca6b));
                                    let slide = (rand_f32(kh) - 0.5) * 0.36;
                                    let ox_t = fx + fc[0] + if out_n[0] == 0.0 { slide } else { 0.0 };
                                    let oz_t = fz + fc[2] + if out_n[2] == 0.0 { slide } else { 0.0 };
                                    let dir = [
                                        out_n[0] + if out_n[0] == 0.0 { (rand_f32(kh >> 6) - 0.5) * 0.9 } else { 0.0 },
                                        out_n[2] + if out_n[2] == 0.0 { (rand_f32(kh >> 6) - 0.5) * 0.9 } else { 0.0 },
                                    ];
                                    let dl = (dir[0] * dir[0] + dir[1] * dir[1]).sqrt().max(0.01);
                                    let nd = [dir[0] / dl, dir[1] / dl];
                                    if k == 0 {
                                        push_fern_frond(
                                            verts,
                                            indices,
                                            [ox_t, fy, oz_t],
                                            nd,
                                            0.058,
                                            0.36 + rand_f32(kh >> 12) * 0.16,
                                            0.46 + rand_f32(kh >> 16) * 0.20,
                                            tint,
                                            (kh >> 20) as u8,
                                            38,
                                        );
                                    } else {
                                        push_curved_blade(
                                            verts,
                                            indices,
                                            [ox_t, fy, oz_t],
                                            nd,
                                            0.016,
                                            0.010,
                                            0.34 + rand_f32(kh >> 12) * 0.22,
                                            0.13,
                                            0.30,
                                            0.08,
                                            foliage_kind::LUSH_GRASS,
                                            tint,
                                            (kh >> 20) as u8,
                                            42,
                                        );
                                    }
                                }
                            }
                            // Clinging climbing ivy / mossy bark sprouts up the lower trunk!
                            if (sh & 3) == 0 {
                                let kh = hash_u32(sh ^ 41u32.wrapping_mul(0x517c_c1b7));
                                let slide = (rand_f32(kh) - 0.5) * 0.34;
                                let up_y = 0.08 + rand_f32(kh >> 6) * 0.34;
                                let origin = [
                                    fx + fc[0] + if out_n[0] == 0.0 { slide } else { 0.0 },
                                    fy + up_y,
                                    fz + fc[2] + if out_n[2] == 0.0 { slide } else { 0.0 },
                                ];
                                push_leaf_sprig(
                                    verts,
                                    indices,
                                    origin,
                                    [out_n[0] * 0.85, 0.35 + (rand_f32(kh >> 12) - 0.5) * 0.5, out_n[2] * 0.85],
                                    0.22 + rand_f32(kh >> 16) * 0.10,
                                    0.12,
                                    foliage_kind::SHRUB_LEAF,
                                    6,
                                    13,
                                    tint,
                                    (kh >> 22) as u8,
                                    18,
                                    false,
                                );
                            }
                        }
                    }
                    continue;
                }

                let kind = match block {
                    Block::OakLeaves => foliage_kind::OAK_FRINGE,
                    Block::BirchLeaves => foliage_kind::BIRCH_FRINGE,
                    Block::PineLeaves => foliage_kind::PINE_BOUGH,
                    _ => continue,
                };

                // Exposed horizontal sides -> feathery protruding leaf sprigs softening sculpted 0.5m crowns!
                let sides: [(isize, isize, [f32; 3], [f32; 3]); 4] = [
                    (1, 0, [VOXEL_SIZE, half, half], [1.0, 0.0, 0.0]),
                    (-1, 0, [0.0, half, half], [-1.0, 0.0, 0.0]),
                    (0, 1, [half, half, VOXEL_SIZE], [0.0, 0.0, 1.0]),
                    (0, -1, [half, half, 0.0], [0.0, 0.0, -1.0]),
                ];
                for (si, &(dx, dz, face_c, out_n)) in sides.iter().enumerate() {
                    let nb = Block::from_id(
                        col.blocks[col.index((lx as isize + dx) as usize, ly, (lz as isize + dz) as usize)],
                    );
                    if nb.is_opaque_cube() {
                        continue;
                    }
                    let sh = hash_u32(h0 ^ ((si as u32) + 1).wrapping_mul(0x9e37_79b9));
                    // 1 feathery protruding sprig per exposed 0.5m leaf face (4× more faces per tree than 1m!).
                    let kh = hash_u32(sh ^ 7u32.wrapping_mul(0x85eb_ca6b));
                    let u_off = (rand_f32(kh) - 0.5) * 0.36;
                    let v_off = (rand_f32(kh >> 8) - 0.5) * 0.36;
                    let origin = [
                        fx + face_c[0] + if out_n[0] == 0.0 { u_off } else { -out_n[0] * 0.06 },
                        fy + face_c[1] + v_off,
                        fz + face_c[2] + if out_n[2] == 0.0 { u_off } else { -out_n[2] * 0.06 },
                    ];
                    let droop = if kind == foliage_kind::PINE_BOUGH {
                        -0.46 + (rand_f32(kh >> 14) - 0.5) * 0.25
                    } else {
                        0.06 + (rand_f32(kh >> 14) - 0.5) * 0.58
                    };
                    let side_j = (rand_f32(kh >> 18) - 0.5) * 0.65;
                    let dir = [
                        out_n[0] + if out_n[0] == 0.0 { side_j } else { 0.0 },
                        droop,
                        out_n[2] + if out_n[2] == 0.0 { side_j } else { 0.0 },
                    ];
                    let len = if kind == foliage_kind::PINE_BOUGH {
                        0.36 + rand_f32(kh >> 22) * 0.18
                    } else {
                        0.30 + rand_f32(kh >> 22) * 0.16
                    };
                    let wid = if kind == foliage_kind::PINE_BOUGH { 0.17 } else { 0.21 };
                    push_leaf_sprig(
                        verts,
                        indices,
                        origin,
                        dir,
                        len,
                        wid,
                        kind,
                        8,
                        15,
                        tint,
                        (kh >> 20) as u8,
                        24,
                        false,
                    );
                }

                // Exposed canopy top -> soft sunlit crown leaf tufts (~50% of 0.5m crown top faces)!
                let above = Block::from_id(col.blocks[col.index(lx, ly + 1, lz)]);
                if !above.is_opaque_cube() && (h0 & 1) == 0 {
                    let th = hash_u32(h0 ^ 13u32.wrapping_mul(0x51a7_3311));
                    let ang = rand_f32(th) * std::f32::consts::TAU;
                    let origin = [
                        fx + 0.08 + rand_f32(th >> 6) * 0.34,
                        fy + VOXEL_SIZE - 0.04,
                        fz + 0.08 + rand_f32(th >> 12) * 0.34,
                    ];
                    push_leaf_sprig(
                        verts,
                        indices,
                        origin,
                        [ang.cos() * 0.78, 0.68, ang.sin() * 0.78],
                        0.28 + rand_f32(th >> 18) * 0.12,
                        0.17,
                        kind,
                        10,
                        15,
                        tint,
                        (th >> 22) as u8,
                        26,
                        false,
                    );
                }

                // Exposed canopy underside (Oak & Birch) -> graceful swaying hanging leaf tendrils & vines!
                let below = Block::from_id(col.blocks[col.index(lx, ly - 1, lz)]);
                if !below.is_opaque_cube() && kind != foliage_kind::PINE_BOUGH && ((h0 >> 4) & 7) == 0 {
                    let vh = hash_u32(h0 ^ 0x710e_f00d);
                    let vx = fx + 0.08 + rand_f32(vh) * 0.34;
                    let vz = fz + 0.08 + rand_f32(vh >> 8) * 0.34;
                    let vine_len = 0.55 + rand_f32(vh >> 14) * 0.85;
                    let ang = rand_f32(vh >> 20) * std::f32::consts::TAU;
                    let dir = [ang.cos(), ang.sin()];
                    push_hanging_vine(
                        verts,
                        indices,
                        [vx, fy + 0.03, vz],
                        dir,
                        vine_len,
                        kind,
                        tint,
                        (vh >> 22) as u8,
                    );
                }
            }
        }
    }
}

/// Emit dense, whisper-thin tufted grass crowns (`crowns × blades_per_crown`) spanning across voxel
/// borders with organic radiating tufts and a silky coherent meadow-breeze flow direction!
#[allow(clippy::too_many_arguments)]
fn emit_grass_carpet(
    verts: &mut Vec<FoliageVertex>,
    indices: &mut Vec<u32>,
    fx: f32,
    fy: f32,
    fz: f32,
    crowns: u32,
    blades_per_crown: u32,
    base_h: f32,
    width_scale: f32,
    kind: u8,
    tint: u8,
    seed_h: u32,
) {
    // Coherent landscape breeze flow vector so thin grass blades sweep in graceful silky waves!
    let flow_ang = 0.55
        + 0.65 * (fx * 0.085 + fz * 0.062).sin()
        + 0.45 * (fx * 0.045 - fz * 0.095 + 1.7).cos();
    let flow_x = flow_ang.cos();
    let flow_z = flow_ang.sin();

    let span = VOXEL_SIZE + 0.16;
    for c in 0..crowns {
        let ch = hash_u32(seed_h ^ c.wrapping_mul(0x9e37_79b9));
        let u = (c as f32 + 0.5) / crowns as f32;
        // Stratified golden-ratio crown placement extending past [0..VOXEL_SIZE] to erase half-meter seams!
        let cx = fx + ((u + rand_f32(ch) * 0.28).fract()) * span - 0.08;
        let cz = fz + (((c as f32 * 0.618_033_9) + rand_f32(ch >> 6)).fract()) * span - 0.08;
        let tuft_scale = 0.78 + rand_f32(ch >> 12) * 0.44;
        let crown_ang = rand_f32(ch >> 16) * std::f32::consts::TAU;

        for b in 0..blades_per_crown {
            let bh = hash_u32(ch ^ (b + 1).wrapping_mul(0x85eb_ca6b));
            // Radiate blades naturally outward from each crown, gently combed along the meadow breeze!
            let rad_ang = crown_ang
                + (b as f32) * (std::f32::consts::TAU / blades_per_crown as f32)
                + (rand_f32(bh) - 0.5) * 0.65;
            let dx_raw = rad_ang.cos() * 0.68 + flow_x * 0.48;
            let dz_raw = rad_ang.sin() * 0.68 + flow_z * 0.48;
            let dl = (dx_raw * dx_raw + dz_raw * dz_raw).sqrt().max(0.01);
            let dir = [dx_raw / dl, dz_raw / dl];

            // Generous root spread inside each micro-tuft (~14cm diameter) so blades weave evenly with ZERO bare gaps!
            let jx = (rand_f32(bh >> 6) - 0.5) * 0.14;
            let jz = (rand_f32(bh >> 10) - 0.5) * 0.14;

            // Layered blade heights (fine soft lower blades + taller wispy arching blades!)
            let layer = if b == 0 {
                0.60 + rand_f32(bh >> 14) * 0.26
            } else {
                0.86 + rand_f32(bh >> 14) * 0.44
            };
            let height = (base_h * tuft_scale * layer).clamp(0.12, 0.42);

            // Ultra-fine real grass proportions: ~1.8-2.8 cm wide at soil, ~1.0-1.6 cm mid-blade, razor curving tip!
            let w_base = (0.0088 + rand_f32(bh >> 18) * 0.0048) * width_scale;
            let w_mid = w_base * 0.56;
            let curve_tip = height * (0.48 + rand_f32(bh >> 20) * 0.38);
            let curve_mid = curve_tip * 0.36;
            let droop_tip = height * (0.13 + rand_f32(bh >> 22) * 0.16);
            let bvar = (bh >> 24) as u8;
            let wind_flex = (34.0 + (height / 0.66) * 26.0).clamp(24.0, 62.0) as u8;

            push_curved_blade(
                verts,
                indices,
                [cx + jx, fy, cz + jz],
                dir,
                w_base,
                w_mid,
                height,
                curve_mid,
                curve_tip,
                droop_tip,
                kind,
                tint,
                bvar,
                wind_flex,
            );
        }
    }
}

/// Emit a true curved 2-segment arching botanical ribbon blade (5 vertices, 3 triangles, double-sided).
#[allow(clippy::too_many_arguments)]
fn push_curved_blade(
    verts: &mut Vec<FoliageVertex>,
    indices: &mut Vec<u32>,
    base: [f32; 3],
    dir: [f32; 2],
    w_base: f32,
    w_mid: f32,
    height: f32,
    curve_mid: f32,
    curve_tip: f32,
    droop_tip: f32,
    kind: u8,
    tint: u8,
    blade_var: u8,
    wind_flex: u8,
) {
    let [bx, by, bz] = base;
    let px = -dir[1];
    let pz = dir[0];
    let y0 = by - 0.04; // Root tucked subtly below surface so blades never hover on slopes!
    let y1 = by + height * 0.55;
    let y2 = by + height - droop_tip;

    let mx = bx + dir[0] * curve_mid;
    let mz = bz + dir[1] * curve_mid;
    let tx = bx + dir[0] * curve_tip;
    let tz = bz + dir[1] * curve_tip;

    let base_idx = verts.len() as u32;
    verts.push(FoliageVertex::pack([bx - px * w_base, y0, bz - pz * w_base], kind, 0, tint, blade_var, 0, false));
    verts.push(FoliageVertex::pack([bx + px * w_base, y0, bz + pz * w_base], kind, 0, tint, blade_var, 0, false));
    verts.push(FoliageVertex::pack([mx - px * w_mid, y1, mz - pz * w_mid], kind, 8, tint, blade_var, wind_flex / 3, false));
    verts.push(FoliageVertex::pack([mx + px * w_mid, y1, mz + pz * w_mid], kind, 8, tint, blade_var, wind_flex / 3, false));
    verts.push(FoliageVertex::pack([tx, y2, tz], kind, 15, tint, blade_var, wind_flex, false));

    indices.extend_from_slice(&[
        base_idx,
        base_idx + 1,
        base_idx + 3,
        base_idx,
        base_idx + 3,
        base_idx + 2,
        base_idx + 2,
        base_idx + 3,
        base_idx + 4,
    ]);
}

/// Emit a sweeping 3-segment shaped woodland fern frond (7 vertices, 5 triangles, graceful drooping arch).
#[allow(clippy::too_many_arguments)]
fn push_fern_frond(
    verts: &mut Vec<FoliageVertex>,
    indices: &mut Vec<u32>,
    base: [f32; 3],
    dir: [f32; 2],
    max_width: f32,
    height: f32,
    reach: f32,
    tint: u8,
    blade_var: u8,
    wind_flex: u8,
) {
    let [bx, by, bz] = base;
    let px = -dir[1];
    let pz = dir[0];

    let y0 = by - 0.03;
    let w0 = max_width * 0.22;

    let r1 = reach * 0.34;
    let y1 = by + height * 0.62;
    let w1 = max_width;

    let r2 = reach * 0.72;
    let y2 = by + height * 0.96;
    let w2 = max_width * 0.62;

    let r3 = reach;
    let y3 = by + height * 0.76; // Natural graceful outward fern tip droop!

    let base_idx = verts.len() as u32;
    verts.push(FoliageVertex::pack([bx - px * w0, y0, bz - pz * w0], foliage_kind::FERN, 0, tint, blade_var, 0, false));
    verts.push(FoliageVertex::pack([bx + px * w0, y0, bz + pz * w0], foliage_kind::FERN, 0, tint, blade_var, 0, false));
    verts.push(FoliageVertex::pack(
        [bx + dir[0] * r1 - px * w1, y1, bz + dir[1] * r1 - pz * w1],
        foliage_kind::FERN,
        6,
        tint,
        blade_var,
        wind_flex / 4,
        false,
    ));
    verts.push(FoliageVertex::pack(
        [bx + dir[0] * r1 + px * w1, y1, bz + dir[1] * r1 + pz * w1],
        foliage_kind::FERN,
        6,
        tint,
        blade_var,
        wind_flex / 4,
        false,
    ));
    verts.push(FoliageVertex::pack(
        [bx + dir[0] * r2 - px * w2, y2, bz + dir[1] * r2 - pz * w2],
        foliage_kind::FERN,
        11,
        tint,
        blade_var,
        (wind_flex * 2) / 3,
        false,
    ));
    verts.push(FoliageVertex::pack(
        [bx + dir[0] * r2 + px * w2, y2, bz + dir[1] * r2 + pz * w2],
        foliage_kind::FERN,
        11,
        tint,
        blade_var,
        (wind_flex * 2) / 3,
        false,
    ));
    verts.push(FoliageVertex::pack(
        [bx + dir[0] * r3, y3, bz + dir[1] * r3],
        foliage_kind::FERN,
        15,
        tint,
        blade_var,
        wind_flex,
        false,
    ));

    indices.extend_from_slice(&[
        base_idx,
        base_idx + 1,
        base_idx + 3,
        base_idx,
        base_idx + 3,
        base_idx + 2,
        base_idx + 2,
        base_idx + 3,
        base_idx + 5,
        base_idx + 2,
        base_idx + 5,
        base_idx + 4,
        base_idx + 4,
        base_idx + 5,
        base_idx + 6,
    ]);
}

/// Emit a tilted almond/diamond leaf cluster or petal sprig (4 vertices, 2 triangles, subtle fold).
#[allow(clippy::too_many_arguments)]
fn push_leaf_sprig(
    verts: &mut Vec<FoliageVertex>,
    indices: &mut Vec<u32>,
    origin: [f32; 3],
    dir_raw: [f32; 3],
    length: f32,
    half_width: f32,
    kind: u8,
    h_base: u8,
    h_tip: u8,
    tint: u8,
    blade_var: u8,
    wind_flex: u8,
    is_hanging: bool,
) {
    let dl = (dir_raw[0] * dir_raw[0] + dir_raw[1] * dir_raw[1] + dir_raw[2] * dir_raw[2]).sqrt().max(0.001);
    let d = [dir_raw[0] / dl, dir_raw[1] / dl, dir_raw[2] / dl];
    // Horizontal side vector orthogonal to `d`
    let ref_up = if d[1].abs() > 0.92 { [1.0_f32, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let sx = ref_up[1] * d[2] - ref_up[2] * d[1];
    let sy = ref_up[2] * d[0] - ref_up[0] * d[2];
    let sz = ref_up[0] * d[1] - ref_up[1] * d[0];
    let sl = (sx * sx + sy * sy + sz * sz).sqrt().max(0.001);
    let side = [sx / sl, sy / sl, sz / sl];
    // Subtle perpendicular arch lift for 3D organic curl
    let ux = d[1] * side[2] - d[2] * side[1];
    let uy = d[2] * side[0] - d[0] * side[2];
    let uz = d[0] * side[1] - d[1] * side[0];

    let mid = [
        origin[0] + d[0] * (length * 0.48) + ux * (length * 0.08),
        origin[1] + d[1] * (length * 0.48) + uy * (length * 0.08),
        origin[2] + d[2] * (length * 0.48) + uz * (length * 0.08),
    ];
    let tip = [
        origin[0] + d[0] * length - ux * (length * 0.06),
        origin[1] + d[1] * length - uy * (length * 0.06),
        origin[2] + d[2] * length - uz * (length * 0.06),
    ];
    let left = [
        mid[0] - side[0] * half_width,
        mid[1] - side[1] * half_width,
        mid[2] - side[2] * half_width,
    ];
    let right = [
        mid[0] + side[0] * half_width,
        mid[1] + side[1] * half_width,
        mid[2] + side[2] * half_width,
    ];
    let h_mid = (u16::from(h_base) + u16::from(h_tip)) as u8 / 2;

    let base_idx = verts.len() as u32;
    verts.push(FoliageVertex::pack(origin, kind, h_base, tint, blade_var, wind_flex / 2, is_hanging));
    verts.push(FoliageVertex::pack(left, kind, h_mid, tint, blade_var, (wind_flex * 3) / 4, is_hanging));
    verts.push(FoliageVertex::pack(right, kind, h_mid, tint, blade_var, (wind_flex * 3) / 4, is_hanging));
    verts.push(FoliageVertex::pack(tip, kind, h_tip, tint, blade_var, wind_flex, is_hanging));

    indices.extend_from_slice(&[
        base_idx,
        base_idx + 1,
        base_idx + 3,
        base_idx,
        base_idx + 3,
        base_idx + 2,
    ]);
}

/// Emit a tiny crossed 2-card wild berry or flower pollen center (8 vertices, 4 triangles).
#[allow(clippy::too_many_arguments)]
fn push_berry_dot(
    verts: &mut Vec<FoliageVertex>,
    indices: &mut Vec<u32>,
    c: [f32; 3],
    r: f32,
    kind: u8,
    tint: u8,
    blade_var: u8,
    wind_flex: u8,
) {
    let planes: [[[f32; 3]; 4]; 2] = [
        [
            [c[0] - r, c[1] - r, c[2]],
            [c[0] + r, c[1] - r, c[2]],
            [c[0] + r, c[1] + r, c[2]],
            [c[0] - r, c[1] + r, c[2]],
        ],
        [
            [c[0], c[1] - r, c[2] - r],
            [c[0], c[1] - r, c[2] + r],
            [c[0], c[1] + r, c[2] + r],
            [c[0], c[1] + r, c[2] - r],
        ],
    ];
    for quad in planes {
        let base_idx = verts.len() as u32;
        for (i, p) in quad.into_iter().enumerate() {
            let hf = if i >= 2 { 15 } else { 10 };
            verts.push(FoliageVertex::pack(p, kind, hf, tint, blade_var, wind_flex, false));
        }
        indices.extend_from_slice(&[
            base_idx,
            base_idx + 1,
            base_idx + 2,
            base_idx,
            base_idx + 2,
            base_idx + 3,
        ]);
    }
}

/// Emit a sculpted crossed-spindle velvety brown cattail spike atop a riverside reed.
#[allow(clippy::too_many_arguments)]
fn push_cattail_spike(
    verts: &mut Vec<FoliageVertex>,
    indices: &mut Vec<u32>,
    base: [f32; 3],
    r: f32,
    h: f32,
    tint: u8,
    blade_var: u8,
    wind_flex: u8,
) {
    let [cx, y0, cz] = base;
    let ym = y0 + h * 0.5;
    let y1 = y0 + h;
    for axis in 0..2 {
        let (dx, dz) = if axis == 0 { (r, 0.0) } else { (0.0, r) };
        let base_idx = verts.len() as u32;
        verts.push(FoliageVertex::pack([cx, y0, cz], foliage_kind::CATTAIL, 9, tint, blade_var, wind_flex, false));
        verts.push(FoliageVertex::pack([cx - dx, ym, cz - dz], foliage_kind::CATTAIL, 13, tint, blade_var, wind_flex, false));
        verts.push(FoliageVertex::pack([cx + dx, ym, cz + dz], foliage_kind::CATTAIL, 13, tint, blade_var, wind_flex, false));
        verts.push(FoliageVertex::pack([cx, y1, cz], foliage_kind::CATTAIL, 15, tint, blade_var, wind_flex, false));
        indices.extend_from_slice(&[
            base_idx,
            base_idx + 1,
            base_idx + 3,
            base_idx,
            base_idx + 3,
            base_idx + 2,
        ]);
    }
}

/// Emit a graceful swaying hanging canopy vine / leafy tendril anchored under oak & birch crowns.
#[allow(clippy::too_many_arguments)]
fn push_hanging_vine(
    verts: &mut Vec<FoliageVertex>,
    indices: &mut Vec<u32>,
    top: [f32; 3],
    dir: [f32; 2],
    len: f32,
    kind: u8,
    tint: u8,
    blade_var: u8,
) {
    let [tx, ty, tz] = top;
    let px = -dir[1];
    let pz = dir[0];

    // Slender dangling stem ribbon anchored at top (`wind_flex = 0`), swaying gently toward dangling tip (`wind_flex = 48`)!
    let base_idx = verts.len() as u32;
    let y1 = ty - len * 0.52;
    let y2 = ty - len;
    verts.push(FoliageVertex::pack([tx - px * 0.022, ty, tz - pz * 0.022], kind, 4, tint, blade_var, 0, true));
    verts.push(FoliageVertex::pack([tx + px * 0.022, ty, tz + pz * 0.022], kind, 4, tint, blade_var, 0, true));
    verts.push(FoliageVertex::pack([tx + dir[0] * 0.04 - px * 0.018, y1, tz + dir[1] * 0.04 - pz * 0.018], kind, 9, tint, blade_var, 20, true));
    verts.push(FoliageVertex::pack([tx + dir[0] * 0.04 + px * 0.018, y1, tz + dir[1] * 0.04 + pz * 0.018], kind, 9, tint, blade_var, 20, true));
    verts.push(FoliageVertex::pack([tx + dir[0] * 0.09, y2, tz + dir[1] * 0.09], kind, 14, tint, blade_var, 46, true));
    indices.extend_from_slice(&[
        base_idx,
        base_idx + 1,
        base_idx + 3,
        base_idx,
        base_idx + 3,
        base_idx + 2,
        base_idx + 2,
        base_idx + 3,
        base_idx + 4,
    ]);

    // 3 alternating delicate vine leaves hanging along the tendril
    for k in 0..3u32 {
        let f = 0.25 + (k as f32) * 0.28;
        let side = if (k & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
        let origin = [tx + dir[0] * (0.08 * f), ty - len * f, tz + dir[1] * (0.08 * f)];
        let ldir = [px * side * 0.85 + dir[0] * 0.35, -0.55, pz * side * 0.85 + dir[1] * 0.35];
        let wf = (f * 42.0) as u8;
        push_leaf_sprig(
            verts,
            indices,
            origin,
            ldir,
            0.20,
            0.10,
            kind,
            8,
            14,
            tint,
            blade_var.wrapping_add((k * 29) as u8),
            wf,
            true,
        );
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
    wind_sway: bool,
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
                p, face, block_id, ao, tint, wind_sway, variant,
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

/// Greedy-mesh exposed water top surfaces across the 32×32 half-meter column.
fn greedy_water_column(
    col: &PaddedColumn,
    ox: i32,
    oz: i32,
    inner_y: usize,
    verts: &mut Vec<WaterVertex>,
    indices: &mut Vec<u32>,
) {
    let min_y = col.min_y;
    let side = SIDE as usize;
    let mut mask: [Option<[i8; 2]>; (SIDE * SIDE) as usize] = [None; (SIDE * SIDE) as usize];
    for ly in 1..=inner_y {
        let mut any = false;
        for lz in 1..=side {
            for lx in 1..=side {
                let b = Block::from_id(col.blocks[col.index(lx, ly, lz)]);
                if !b.is_water() {
                    mask[(lz - 1) * side + (lx - 1)] = None;
                    continue;
                }
                let above = Block::from_id(col.blocks[col.index(lx, ly + 1, lz)]);
                if above.is_water() {
                    mask[(lz - 1) * side + (lx - 1)] = None;
                    continue;
                }
                let f = col.flows[pad_col_index(lx, lz)];
                let qf = [(f[0] / 16) * 16, (f[1] / 16) * 16];
                mask[(lz - 1) * side + (lx - 1)] = Some(qf);
                any = true;
            }
        }
        if !any {
            continue;
        }
        let wy = ((min_y + ly as i32) as f32 + WATER_SURFACE_Y_OFFSET) * VOXEL_SIZE;
        for z in 0..side {
            let mut x = 0usize;
            while x < side {
                let Some(flow_q) = mask[z * side + x] else {
                    x += 1;
                    continue;
                };
                let mut w = 1usize;
                while x + w < side && mask[z * side + x + w] == Some(flow_q) {
                    w += 1;
                }
                let mut h = 1usize;
                'grow: while z + h < side {
                    for k in 0..w {
                        if mask[(z + h) * side + x + k] != Some(flow_q) {
                            break 'grow;
                        }
                    }
                    h += 1;
                }
                for dz in 0..h {
                    for dx in 0..w {
                        mask[(z + dz) * side + x + dx] = None;
                    }
                }
                let x0 = (ox + x as i32) as f32 * VOXEL_SIZE;
                let z0 = (oz + z as i32) as f32 * VOXEL_SIZE;
                let x1 = x0 + w as f32 * VOXEL_SIZE;
                let z1 = z0 + h as f32 * VOXEL_SIZE;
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

/// Fast 1.0m distant LOD mesher (16×16 cells per 16m column) for outer horizon rings: emits crisp
/// 0.5m-elevation stepped terrain tops, cliff walls, sculpted distant tree crowns, and water.
fn build_coarse_mesh(coarse: &CoarseColumn, cx: i32, cz: i32) -> ColumnMesh {
    let ox = cx as f32 * CHUNK_METERS;
    let oz = cz as f32 * CHUNK_METERS;
    let mut solid_v: Vec<VoxelVertex> = Vec::with_capacity(1024);
    let mut solid_i: Vec<u32> = Vec::with_capacity(1536);
    let mut water_v: Vec<WaterVertex> = Vec::with_capacity(128);
    let mut water_i: Vec<u32> = Vec::with_capacity(192);

    for gz in 0..16usize {
        for gx in 0..16usize {
            let ci = (gz + 1) * 18 + (gx + 1);
            let h = i32::from(coarse.heights[ci]);
            let top_y = (h + 1) as f32 * VOXEL_SIZE;
            let top_b = coarse.top_blocks[ci];
            let side_b = coarse.side_blocks[ci];
            let tint = coarse.tints[ci] & 0xf0;

            let x0 = ox + gx as f32;
            let x1 = x0 + 1.0;
            let z0 = oz + gz as f32;
            let z1 = z0 + 1.0;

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
                (ci + 18, 4, [x0, 0.0, z1], [x1, 0.0, z1]), // +Z
                (ci - 18, 5, [x1, 0.0, z0], [x0, 0.0, z0]), // -Z
            ];
            for (ni, face, a, b) in neighbors {
                let nh = i32::from(coarse.heights[ni]);
                // Add a 2.0m skirt (4 half-meter voxels) along chunk edges so LOD boundaries stay watertight!
                let is_border = (face == 0 && gx == 15)
                    || (face == 1 && gx == 0)
                    || (face == 4 && gz == 15)
                    || (face == 5 && gz == 0);
                let nh_eff = if is_border { (nh - 4).min(h - 4) } else { nh };
                if h > nh_eff {
                    let y0 = (nh_eff + 1).max(0) as f32 * VOXEL_SIZE;
                    let y1 = top_y;
                    let wall_b = if h - nh_eff <= 2 { top_b } else { side_b };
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

            // Distant 1.0m sculpted forest canopy crown (resting neatly above the surface).
            let ti = gz * 16 + gx;
            let t_block = coarse.tree_blocks[ti];
            if t_block != 0 {
                let t_top = (i32::from(coarse.tree_tops[ti]) + 1) as f32 * VOXEL_SIZE;
                let t_base = (t_top - 4.0).max(top_y);
                if t_top > t_base + 0.4 {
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
        let wy = (WATER_LEVEL as f32 + WATER_SURFACE_Y_OFFSET) * VOXEL_SIZE;
        let mut mask = [false; 16 * 16];
        for gz in 0..16usize {
            for gx in 0..16usize {
                let ci = (gz + 1) * 18 + (gx + 1);
                if i32::from(coarse.heights[ci]) <= WATER_LEVEL {
                    mask[gz * 16 + gx] = true;
                }
            }
        }
        for gz in 0..16usize {
            let mut gx = 0usize;
            while gx < 16 {
                if !mask[gz * 16 + gx] {
                    gx += 1;
                    continue;
                }
                let mut w = 1usize;
                while gx + w < 16 && mask[gz * 16 + gx + w] {
                    w += 1;
                }
                let mut h = 1usize;
                'grow_w: while gz + h < 16 {
                    for k in 0..w {
                        if !mask[(gz + h) * 16 + gx + k] {
                            break 'grow_w;
                        }
                    }
                    h += 1;
                }
                for dz in 0..h {
                    for dx in 0..w {
                        mask[(gz + dz) * 16 + gx + dx] = false;
                    }
                }
                let x0 = ox + gx as f32;
                let z0 = oz + gz as f32;
                let x1 = x0 + w as f32;
                let z1 = z0 + h as f32;
                let ci = (gz + 1) * 18 + (gx + 1);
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
        foliage_index_count: 0,
        foliage_vertices: Vec::new(),
        foliage_indices: Vec::new(),
        water_index_count: water_i.len() as u32,
        water_vertices: WaterVertex::as_bytes(&water_v),
        water_indices: indices_to_bytes(&water_i),
    }
}
