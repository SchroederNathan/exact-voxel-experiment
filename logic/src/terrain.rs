//! Deterministic procedural voxel wilderness generator shared by simulation and chunk mesher.
//! Produces sunlit wildflower meadows, oak/birch/pine forests, snow-capped alpine mountains,
//! meandering natural rivers, woodland tributary creeks, mossy river boulders, and crystal lakes.

use exact_game::Vec3;

/// Voxels per section edge (16×16×16 sections).
pub const SIDE: i32 = 16;
/// Total world height in blocks (8 vertical sections: Y = 0..128).
pub const WORLD_HEIGHT: i32 = 128;
/// Vertical section count per column.
pub const VERTICAL_SECTIONS: i32 = WORLD_HEIGHT / SIDE;
/// Water surface Y level (water fills y <= WATER_LEVEL where terrain is lower).
pub const WATER_LEVEL: i32 = 38;

/// Curated scenic wilderness seeds available from the Seed Explorer screen.
pub const PRESET_SEEDS: &[(&str, &str)] = &[
    ("sunlit-river", "Sunlit River"),
    ("emerald-valley", "Emerald Valley"),
    ("alpine-fjords", "Alpine Fjords"),
    ("highland-forest", "Highland Forest"),
];

/// Every natural block type in the voxel world. Fits in 6 bits (0..63) for packed GPU vertices.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Block {
    #[default]
    Air = 0,
    Water = 1,
    Grass = 2,
    LushGrass = 3,
    Dirt = 4,
    Sand = 5,
    Gravel = 6,
    Limestone = 7,
    Granite = 8,
    Slate = 9,
    Snow = 10,
    OakLog = 11,
    OakLeaves = 12,
    PineLog = 13,
    PineLeaves = 14,
    BirchLog = 15,
    BirchLeaves = 16,
    MossStone = 17,
    Clay = 18,
    MeadowFlower = 19,
    Reeds = 20,
    TallGrass = 21,
    Fern = 22,
    Shrub = 23,
}

impl Block {
    #[inline]
    pub const fn id(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn from_id(id: u8) -> Self {
        match id {
            1 => Self::Water,
            2 => Self::Grass,
            3 => Self::LushGrass,
            4 => Self::Dirt,
            5 => Self::Sand,
            6 => Self::Gravel,
            7 => Self::Limestone,
            8 => Self::Granite,
            9 => Self::Slate,
            10 => Self::Snow,
            11 => Self::OakLog,
            12 => Self::OakLeaves,
            13 => Self::PineLog,
            14 => Self::PineLeaves,
            15 => Self::BirchLog,
            16 => Self::BirchLeaves,
            17 => Self::MossStone,
            18 => Self::Clay,
            19 => Self::MeadowFlower,
            20 => Self::Reeds,
            21 => Self::TallGrass,
            22 => Self::Fern,
            23 => Self::Shrub,
            _ => Self::Air,
        }
    }

    /// True if the block fills a full solid opaque 1×1×1 voxel cube for face culling & AO.
    #[inline]
    pub const fn is_opaque_cube(self) -> bool {
        !matches!(
            self,
            Self::Air
                | Self::Water
                | Self::MeadowFlower
                | Self::Reeds
                | Self::TallGrass
                | Self::Fern
                | Self::Shrub
        )
    }

    /// True if the player collides with this block during walking/jumping.
    #[inline]
    pub const fn is_solid(self) -> bool {
        !matches!(
            self,
            Self::Air
                | Self::Water
                | Self::MeadowFlower
                | Self::Reeds
                | Self::TallGrass
                | Self::Fern
                | Self::Shrub
        )
    }

    #[inline]
    pub const fn is_water(self) -> bool {
        matches!(self, Self::Water)
    }

    /// True if rendered as custom sculpted voxel flora instead of a 1m cube.
    #[inline]
    pub const fn is_detail_prop(self) -> bool {
        matches!(
            self,
            Self::MeadowFlower | Self::Reeds | Self::TallGrass | Self::Fern | Self::Shrub
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Biome {
    Meadow,
    OakForest,
    BirchGrove,
    AlpinePine,
    RiverValley,
    HighlandPeaks,
    SnowySummit,
    Lake,
}

impl Biome {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Meadow => "Sunlit Meadow",
            Self::OakForest => "Oak Forest",
            Self::BirchGrove => "Birch Grove",
            Self::AlpinePine => "Alpine Pine",
            Self::RiverValley => "River Valley",
            Self::HighlandPeaks => "Highland Peaks",
            Self::SnowySummit => "Snowy Summit",
            Self::Lake => "Crystal Lake",
        }
    }
}

/// Convert any human-readable seed string (word or integer) into a stable 64-bit seed.
pub fn seed_from_text(text: &str) -> u64 {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return seed_from_text("sunlit-river");
    }
    if let Ok(num) = trimmed.parse::<u64>() {
        return mix64(num ^ 0x9e37_79b9_7f4a_7c15);
    }
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in trimmed.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    mix64(hash)
}

#[inline]
pub const fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn hash2_u32(seed: u64, x: i32, z: i32) -> u32 {
    let h = seed
        ^ (x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (z as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    (mix64(h) >> 32) as u32
}

#[inline]
fn hash2_f32(seed: u64, x: i32, z: i32) -> f32 {
    (hash2_u32(seed, x, z) & 0x00ff_ffff) as f32 * (1.0 / 16_777_216.0)
}

#[inline]
fn grad2(seed: u64, ix: i32, iz: i32, dx: f32, dz: f32) -> f32 {
    const G: [(f32, f32); 8] = [
        (1.0, 0.0),
        (-1.0, 0.0),
        (0.0, 1.0),
        (0.0, -1.0),
        (0.70710677, 0.70710677),
        (-0.70710677, 0.70710677),
        (0.70710677, -0.70710677),
        (-0.70710677, -0.70710677),
    ];
    let (gx, gz) = G[(hash2_u32(seed, ix, iz) & 7) as usize];
    gx * dx + gz * dz
}

#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Deterministic 2D Perlin-style gradient noise in roughly [-1, 1].
#[inline]
pub fn noise2(seed: u64, x: f32, z: f32) -> f32 {
    let ix = x.floor() as i32;
    let iz = z.floor() as i32;
    let fx = x - ix as f32;
    let fz = z - iz as f32;
    let u = fade(fx);
    let v = fade(fz);

    let n00 = grad2(seed, ix, iz, fx, fz);
    let n10 = grad2(seed, ix + 1, iz, fx - 1.0, fz);
    let n01 = grad2(seed, ix, iz + 1, fx, fz - 1.0);
    let n11 = grad2(seed, ix + 1, iz + 1, fx - 1.0, fz - 1.0);

    let nx0 = lerp(n00, n10, u);
    let nx1 = lerp(n01, n11, u);
    lerp(nx0, nx1, v) * core::f32::consts::SQRT_2
}

#[inline]
pub fn fbm2(seed: u64, x: f32, z: f32, octaves: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut freq = 1.0;
    let mut norm = 0.0;
    let mut s = seed;
    for _ in 0..octaves {
        sum += noise2(s, x * freq, z * freq) * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.02;
        s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
    }
    sum / norm
}

#[inline]
pub fn ridged_fbm2(seed: u64, x: f32, z: f32, octaves: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.55;
    let mut freq = 1.0;
    let mut norm = 0.0;
    let mut weight = 1.0;
    let mut s = seed;
    for _ in 0..octaves {
        let mut signal = 1.0 - noise2(s, x * freq, z * freq).abs();
        signal = signal.max(0.0);
        signal = signal * signal * weight;
        weight = (signal * 1.7).clamp(0.15, 1.0);
        sum += signal * amp;
        norm += amp;
        amp *= 0.48;
        freq *= 2.05;
        s = s.wrapping_add(0x517c_c1b7_2722_0a95);
    }
    (sum / norm).clamp(0.0, 1.0)
}

/// Precomputed per-(x, z) wilderness terrain column properties.
#[derive(Clone, Copy, Debug)]
pub struct ColumnInfo {
    pub height: i32,
    pub biome: Biome,
    pub moisture: f32,
    pub temperature: f32,
    /// River channel intensity in [0, 1] (0 = upland, >0 = natural riverbed or floodplain edge).
    pub river_depth: f32,
    /// Natural floodplain / riverbank proximity in [0, 1] for reeds, river sandbars, and mossy boulders.
    pub bank_factor: f32,
    pub slope_hint: f32,
    /// Foliage warmth/lushness tint in 0..=255 for vertex color variation.
    pub foliage_tint: u8,
    pub flow_dir: [i8; 2],
}

/// Compute natural terrain surface elevation, biome, primary rivers, and tributary streams for column (x, z).
pub fn column_info(seed: u64, x: i32, z: i32) -> ColumnInfo {
    let fx = x as f32;
    let fz = z as f32;

    let continent = fbm2(seed ^ 0x1011, fx * 0.0034, fz * 0.0034, 4);
    let warp_x = 34.0 * fbm2(seed ^ 0x2022, fx * 0.0055, fz * 0.0055, 2);
    let warp_z = 34.0 * fbm2(seed ^ 0x3033, fx * 0.0055 + 17.3, fz * 0.0055 - 9.1, 2);

    let mtn_region = smoothstep(
        0.04,
        0.56,
        fbm2(seed ^ 0x4044, (fx + warp_x * 0.5) * 0.0041, (fz + warp_z * 0.5) * 0.0041, 3),
    );
    let ridges = ridged_fbm2(
        seed ^ 0x5055,
        (fx + warp_x) * 0.0054,
        (fz + warp_z) * 0.0054,
        4,
    );
    let hills = fbm2(seed ^ 0x6066, fx * 0.0135, fz * 0.0135, 3);
    let detail = fbm2(seed ^ 0x7077, fx * 0.041, fz * 0.041, 2);

    let moisture = (0.5 + 0.5 * fbm2(seed ^ 0x8088, fx * 0.0048, fz * 0.0048, 3)).clamp(0.0, 1.0);
    let temperature =
        (0.5 + 0.5 * fbm2(seed ^ 0x9099, fx * 0.0041 + 31.0, fz * 0.0041 - 19.0, 3)).clamp(0.0, 1.0);

    // Base lowland / rolling hills + majestic ridged mountain ranges.
    let lowland = 43.0 + continent * 10.5 + hills * 5.8 + detail * 1.5;
    let mountain_lift = mtn_region * (ridges * ridges * 78.0 + ridges * 20.0);
    let mut h = lowland + mountain_lift;

    // 1. Primary meandering natural rivers carved via strongly domain-warped zero-crossings.
    let rx = fx + 52.0 * fbm2(seed ^ 0xa0aa, fx * 0.0056, fz * 0.0056, 2);
    let rz = fz + 52.0 * fbm2(seed ^ 0xb0bb, fx * 0.0056 - 11.7, fz * 0.0056 + 23.4, 2);
    let r_val = fbm2(seed ^ 0xc0cc, rx * 0.0047, rz * 0.0047, 3);
    let r_abs = r_val.abs();

    // Organic width variation: tranquil wider bends in valleys, brisk rocky gorges in highlands!
    let width_mod = 0.78 + 0.44 * (0.5 + 0.5 * noise2(seed ^ 0xd0dd, fx * 0.009, fz * 0.009));
    let width_scale = lerp(1.14, 0.52, mtn_region) * width_mod;
    let valley_band = 0.215 * width_scale;
    let channel_band = 0.070 * width_scale;
    let mut river_depth = 0.0_f32;
    let mut bank_factor = 0.0_f32;
    let mut flow_dir = [16_i8, 12_i8];

    if r_abs < valley_band {
        let valley_t = 1.0 - smoothstep(channel_band, valley_band, r_abs);
        bank_factor = valley_t;
        // Soft, terraced natural floodplain sloping gently toward sandy/grassy banks.
        let bank_target = WATER_LEVEL as f32 + 1.8 + detail * 1.35 + (1.0 - valley_t) * 2.2;
        h = lerp(
            h,
            h.min(bank_target + (h - bank_target).max(0.0) * 0.28),
            valley_t * 0.88,
        );
        if r_abs < channel_band {
            let bed_t = 1.0 - smoothstep(0.0, channel_band, r_abs);
            let target_bed = WATER_LEVEL as f32 - 0.8 - bed_t * 4.8 + detail * 0.55;
            h = lerp(h, target_bed, smoothstep(0.03, 0.52, bed_t));
            river_depth = bed_t;
            // Tangent flow vector following the natural river contour.
            let r_dx = fbm2(seed ^ 0xc0cc, (rx + 2.0) * 0.0047, rz * 0.0047, 2) - r_val;
            let r_dz = fbm2(seed ^ 0xc0cc, rx * 0.0047, (rz + 2.0) * 0.0047, 2) - r_val;
            let len = (r_dx * r_dx + r_dz * r_dz).sqrt().max(1e-4);
            flow_dir = [
                ((-r_dz / len) * 64.0).clamp(-64.0, 64.0) as i8,
                ((r_dx / len) * 64.0).clamp(-64.0, 64.0) as i8,
            ];
        }
    }

    // 2. Secondary meandering woodland creeks / tributary streams weaving through lowlands & foothills!
    let creek_elig = smoothstep(0.74, 0.34, mtn_region) * smoothstep(0.30, 0.52, moisture);
    if creek_elig > 0.05 {
        let cx_w = fx + 28.0 * fbm2(seed ^ 0xe1ee, fx * 0.009, fz * 0.009, 2);
        let cz_w = fz + 28.0 * fbm2(seed ^ 0xe2ee, fx * 0.009 + 9.4, fz * 0.009 - 14.2, 2);
        let c_val = fbm2(seed ^ 0xe3ee, cx_w * 0.0076, cz_w * 0.0076, 2);
        let c_abs = c_val.abs();
        let creek_valley = 0.125 * creek_elig;
        let creek_channel = 0.038 * creek_elig;
        if c_abs < creek_valley {
            let cv_t = (1.0 - smoothstep(creek_channel, creek_valley, c_abs)) * creek_elig;
            bank_factor = bank_factor.max(cv_t * 0.9);
            let creek_bank = WATER_LEVEL as f32 + 1.5 + detail * 1.1;
            h = lerp(h, h.min(creek_bank + (h - creek_bank).max(0.0) * 0.35), cv_t * 0.78);
            if c_abs < creek_channel {
                let cb_t = (1.0 - smoothstep(0.0, creek_channel, c_abs)) * creek_elig;
                let creek_bed = WATER_LEVEL as f32 - 0.6 - cb_t * 2.8 + detail * 0.4;
                h = lerp(h, h.min(creek_bed), smoothstep(0.05, 0.55, cb_t));
                if cb_t > river_depth {
                    river_depth = cb_t * 0.85;
                    let c_dx = fbm2(seed ^ 0xe3ee, (cx_w + 2.0) * 0.0076, cz_w * 0.0076, 2) - c_val;
                    let c_dz = fbm2(seed ^ 0xe3ee, cx_w * 0.0076, (cz_w + 2.0) * 0.0076, 2) - c_val;
                    let len = (c_dx * c_dx + c_dz * c_dz).sqrt().max(1e-4);
                    flow_dir = [
                        ((-c_dz / len) * 52.0).clamp(-52.0, 52.0) as i8,
                        ((c_dx / len) * 52.0).clamp(-52.0, 52.0) as i8,
                    ];
                }
            }
        }
    }

    let height = (h.round() as i32).clamp(4, WORLD_HEIGHT - 6);
    let slope_hint = (mountain_lift * 0.035 + ridges * mtn_region).clamp(0.0, 1.5);

    let biome = if river_depth > 0.12 || (bank_factor > 0.45 && height <= WATER_LEVEL + 4) {
        Biome::RiverValley
    } else if height <= WATER_LEVEL {
        Biome::Lake
    } else if height >= 84 {
        Biome::SnowySummit
    } else if height >= 68 || (mtn_region > 0.58 && height >= 60) {
        Biome::HighlandPeaks
    } else if height >= 54 || temperature < 0.36 {
        Biome::AlpinePine
    } else if moisture > 0.56 {
        Biome::OakForest
    } else if moisture > 0.42 && temperature > 0.48 {
        Biome::BirchGrove
    } else {
        Biome::Meadow
    };

    let tint_f =
        (0.35 * moisture + 0.35 * temperature + 0.3 * (0.5 + 0.5 * hills)).clamp(0.0, 1.0);
    let foliage_tint = (tint_f * 255.0) as u8;

    ColumnInfo {
        height,
        biome,
        moisture,
        temperature,
        river_depth,
        bank_factor,
        slope_hint,
        foliage_tint,
        flow_dir,
    }
}

#[derive(Clone, Copy)]
enum TreeKind {
    Oak,
    Pine,
    Birch,
}

#[derive(Clone, Copy)]
struct TreeSpec {
    x: i32,
    base_y: i32,
    z: i32,
    trunk_h: i32,
    kind: TreeKind,
    snowy: bool,
}

const TREE_CELL: i32 = 8;

fn tree_in_cell(seed: u64, cx: i32, cz: i32) -> Option<TreeSpec> {
    let h0 = hash2_u32(seed ^ 0x77ee_1111, cx, cz);
    let jx = ((h0 & 3) as i32) + 2;
    let jz = (((h0 >> 2) & 3) as i32) + 2;
    let tx = cx * TREE_CELL + jx;
    let tz = cz * TREE_CELL + jz;

    let col = column_info(seed, tx, tz);
    // Grow trees right down to lush grassy riverbanks while staying out of open water and bare summits.
    if col.height <= WATER_LEVEL || col.height >= 77 {
        return None;
    }
    if col.river_depth > 0.14 {
        return None;
    }
    // Keep sandy bare beaches open while lush riverbanks welcome overhanging birches & oaks.
    if col.height == WATER_LEVEL + 1 && col.moisture < 0.46 {
        return None;
    }

    let (density, kind) = match col.biome {
        Biome::OakForest => (0.66, TreeKind::Oak),
        Biome::BirchGrove => (0.54, TreeKind::Birch),
        Biome::AlpinePine => (0.68, TreeKind::Pine),
        Biome::HighlandPeaks => (0.28, TreeKind::Pine),
        Biome::RiverValley => {
            // Natural riparian groves of birches and spreading oaks framing winding rivers!
            if (h0 >> 8) & 1 == 0 {
                (0.32, TreeKind::Birch)
            } else {
                (0.30, TreeKind::Oak)
            }
        }
        Biome::Meadow => {
            // Sweeping open wildflower meadows with occasional specimen oaks/birches.
            if (h0 >> 8) & 3 == 0 {
                (0.15, TreeKind::Birch)
            } else {
                (0.15, TreeKind::Oak)
            }
        }
        _ => return None,
    };

    let roll = hash2_f32(seed ^ 0x77ee_2222, cx, cz);
    if roll > density {
        return None;
    }

    // Avoid placing trees on near-vertical cliff faces.
    let h_e = column_info(seed, tx + 2, tz).height;
    let h_n = column_info(seed, tx, tz + 2).height;
    if (h_e - col.height).abs() > 3 || (h_n - col.height).abs() > 3 {
        return None;
    }

    let h1 = (h0 >> 12) as i32;
    let trunk_h = match kind {
        TreeKind::Oak => 5 + (h1 & 3),
        TreeKind::Pine => 8 + (h1 % 5),
        TreeKind::Birch => 6 + (h1 % 4),
    };
    let snowy = matches!(kind, TreeKind::Pine) && col.height >= 66;
    Some(TreeSpec {
        x: tx,
        base_y: col.height + 1,
        z: tz,
        trunk_h,
        kind,
        snowy,
    })
}

#[inline]
fn sample_tree_block(tree: &TreeSpec, x: i32, y: i32, z: i32) -> Option<Block> {
    let dx = x - tree.x;
    let dz = z - tree.z;
    let dy = y - tree.base_y;
    if dy < 0 || dx.abs() > 3 || dz.abs() > 3 {
        return None;
    }

    match tree.kind {
        TreeKind::Oak => {
            if dx == 0 && dz == 0 && dy < tree.trunk_h {
                return Some(Block::OakLog);
            }
            let top = tree.trunk_h;
            if dy >= top - 2 && dy <= top + 2 {
                let rad = if dy == top + 2 {
                    1
                } else if dy == top + 1 || dy == top - 2 {
                    2
                } else {
                    3
                };
                let dist2 = dx * dx + dz * dz;
                let max_d2 = if rad == 3 { 7 } else if rad == 2 { 5 } else { 2 };
                if dist2 <= max_d2 {
                    if rad >= 2 && dx.abs() == rad && dz.abs() == rad && ((x + z + y) & 1) == 0 {
                        return None;
                    }
                    return Some(Block::OakLeaves);
                }
            }
            None
        }
        TreeKind::Birch => {
            if dx == 0 && dz == 0 && dy < tree.trunk_h {
                return Some(Block::BirchLog);
            }
            let top = tree.trunk_h;
            if dy >= top - 3 && dy <= top + 2 {
                let max_d2 = match dy - top {
                    2 => 1,
                    1 => 2,
                    0 | -1 => 5,
                    -2 => 4,
                    _ => 2,
                };
                if dx * dx + dz * dz <= max_d2 {
                    return Some(Block::BirchLeaves);
                }
            }
            None
        }
        TreeKind::Pine => {
            if dx == 0 && dz == 0 && dy < tree.trunk_h {
                return Some(Block::PineLog);
            }
            let top = tree.trunk_h;
            if dy >= 2 && dy <= top + 2 {
                let from_top = (top + 2) - dy;
                let radius = match from_top {
                    0 => 0,
                    1 | 2 => 1,
                    3 | 4 => 2,
                    5 => 1,
                    6 | 7 => 2,
                    _ => 3,
                };
                let dist_man = dx.abs() + dz.abs();
                let dist_max = dx.abs().max(dz.abs());
                let hit = if radius == 0 {
                    dx == 0 && dz == 0
                } else if radius == 1 {
                    dist_man <= 1
                } else if radius == 2 {
                    dist_max <= 2 && dist_man <= 3
                } else {
                    dist_max <= 3 && dist_man <= 4
                };
                if hit {
                    if tree.snowy && from_top <= 2 {
                        return Some(Block::Snow);
                    }
                    return Some(Block::PineLeaves);
                }
            }
            None
        }
    }
}

/// Natural mossy river boulders and woodland outcrops placed organically along banks & foothills.
#[derive(Clone, Copy)]
struct BoulderSpec {
    x: i32,
    y: i32,
    z: i32,
    rx: i32,
    ry: i32,
    rz: i32,
    mossy: bool,
}

const BOULDER_CELL: i32 = 12;

fn boulder_in_cell(seed: u64, cx: i32, cz: i32) -> Option<BoulderSpec> {
    let h0 = hash2_u32(seed ^ 0x601d_3333, cx, cz);
    let jx = ((h0 & 7) as i32) + 2;
    let jz = (((h0 >> 3) & 7) as i32) + 2;
    let bx = cx * BOULDER_CELL + jx;
    let bz = cz * BOULDER_CELL + jz;

    let col = column_info(seed, bx, bz);
    // Natural river boulders along banks/shallows & mossy outcrops on forested hillsides.
    let near_river = col.bank_factor > 0.35 && col.height >= WATER_LEVEL - 1 && col.height <= WATER_LEVEL + 4;
    let highland_rock = matches!(col.biome, Biome::AlpinePine | Biome::HighlandPeaks | Biome::OakForest)
        && col.height > WATER_LEVEL + 3
        && col.height < 74;
    let chance = if near_river {
        0.42
    } else if highland_rock {
        0.16
    } else {
        return None;
    };

    if hash2_f32(seed ^ 0x601d_4444, cx, cz) > chance {
        return None;
    }

    let rx = 1 + ((h0 >> 8) & 1) as i32;
    let rz = 1 + ((h0 >> 9) & 1) as i32;
    let ry = if rx == 2 && rz == 2 { 2 } else { 1 };
    let mossy = near_river || col.moisture > 0.45;
    Some(BoulderSpec {
        x: bx,
        y: col.height,
        z: bz,
        rx,
        ry,
        rz,
        mossy,
    })
}

#[inline]
fn sample_boulder_block(b: &BoulderSpec, x: i32, y: i32, z: i32) -> Option<Block> {
    let dx = (x - b.x).abs();
    let dy = y - b.y;
    let dz = (z - b.z).abs();
    if dy < 0 || dy > b.ry || dx > b.rx || dz > b.rz {
        return None;
    }
    // Rounded organic rock silhouette (shave upper & outer corners).
    let corner_sum = dx + dz + dy;
    let max_sum = b.rx + b.rz + b.ry - 1;
    if corner_sum > max_sum {
        return None;
    }
    if b.mossy && (dy == b.ry || ((x ^ z) & 1) == 0) {
        Some(Block::MossStone)
    } else {
        Some(Block::Granite)
    }
}

/// Evaluate the base natural terrain, riverbed, water, and bankside flora block at (x, y, z).
#[inline]
pub fn column_block_at(seed: u64, x: i32, y: i32, z: i32, col: &ColumnInfo) -> Block {
    if !(0..WORLD_HEIGHT).contains(&y) {
        return Block::Air;
    }

    // 1. Solid natural terrain volume below column height.
    if y <= col.height {
        // Deep stratified bedrock & mountain geology.
        if y < col.height - 4 {
            let strata = (y + ((hash2_u32(seed ^ 0x57aa, x >> 2, z >> 2) & 3) as i32)) / 6;
            return match strata % 3 {
                0 => Block::Slate,
                1 => Block::Granite,
                _ => Block::Limestone,
            };
        }

        // Natural riverbeds, creek shoals, and crystal lake floors.
        if col.height < WATER_LEVEL {
            if y == col.height {
                let bed_patch = noise2(seed ^ 0x2468, x as f32 * 0.14, z as f32 * 0.14);
                if col.river_depth > 0.25 {
                    if bed_patch > 0.34 {
                        return Block::MossStone;
                    } else if bed_patch < -0.22 {
                        return Block::Sand;
                    } else if ((x ^ z) & 7) == 0 && col.height >= WATER_LEVEL - 2 {
                        return Block::Clay;
                    }
                    return Block::Gravel;
                }
                return if bed_patch > 0.18 {
                    Block::Gravel
                } else {
                    Block::Sand
                };
            }
            return if col.river_depth > 0.25 {
                Block::Gravel
            } else {
                Block::Sand
            };
        }

        // Natural riverbanks & lake shores: smooth blend of lush turf, river gravel, warm sandbars, and clay!
        if col.height <= WATER_LEVEL + 1 {
            let shore_patch = noise2(seed ^ 0x3579, x as f32 * 0.11, z as f32 * 0.11);
            if y == col.height {
                if col.slope_hint > 0.48 {
                    return if shore_patch > 0.0 {
                        Block::MossStone
                    } else {
                        Block::Limestone
                    };
                }
                if col.height == WATER_LEVEL + 1 && col.moisture + shore_patch * 0.25 > 0.44 {
                    return Block::LushGrass;
                }
                if col.bank_factor > 0.30 && shore_patch > 0.22 {
                    return Block::Gravel;
                }
                return Block::Sand;
            }
            return if col.moisture > 0.50 {
                Block::Clay
            } else {
                Block::Sand
            };
        }

        // Snow-capped alpine peaks.
        if col.height >= 76 || (col.height >= 69 && col.slope_hint < 0.78) {
            if y == col.height {
                return Block::Snow;
            }
            if y >= col.height - 2 && col.height >= 79 {
                return Block::Snow;
            }
            return Block::Granite;
        }

        // Exposed dramatic cliff rock on steep mountain ridges and river canyons.
        if col.height >= 64 && col.slope_hint > 0.62 {
            return if (y & 4) == 0 {
                Block::Slate
            } else {
                Block::Granite
            };
        }

        // Lush grassy surface & rich loam underneath.
        if y == col.height {
            return match col.biome {
                Biome::Meadow | Biome::OakForest | Biome::RiverValley => {
                    if col.moisture > 0.46 || col.bank_factor > 0.35 {
                        Block::LushGrass
                    } else {
                        Block::Grass
                    }
                }
                Biome::HighlandPeaks => {
                    if ((x + z) & 7) == 0 {
                        Block::MossStone
                    } else {
                        Block::Grass
                    }
                }
                _ => Block::Grass,
            };
        }
        return Block::Dirt;
    }

    // 2. Water filling natural rivers, creeks, and crystal lakes up to WATER_LEVEL.
    if y <= WATER_LEVEL {
        return Block::Water;
    }

    // 3. Lush clustered 3D flora on riverbanks, meadows, and forest floors
    // (tall grass patches, spreading woodland ferns, berry shrubs, wildflowers, and cattail reeds).
    if y == col.height + 1 {
        let fx = x as f32;
        let fz = z as f32;

        // Lush riverside reed & cattail beds growing in organic clustered bands along water edges!
        if (col.height == WATER_LEVEL || col.height == WATER_LEVEL + 1)
            && (col.bank_factor > 0.20 || col.moisture > 0.42)
        {
            let clump = noise2(seed ^ 0x1eed_0001, fx * 0.14, fz * 0.14);
            if clump > -0.04 {
                let h = hash2_u32(seed ^ 0x1eed, x, z);
                if (h & 3) != 3 {
                    return Block::Reeds;
                }
            }
        }

        // Only grow terrestrial flora on grassy ground below snowline.
        if col.height > WATER_LEVEL + 1 && col.height < 66 && col.slope_hint < 0.65 {
            let h = hash2_u32(seed ^ 0xf10e, x, z);
            let grass_patch = noise2(seed ^ 0x64a5_0001, fx * 0.11, fz * 0.11);
            let flower_patch = noise2(seed ^ 0xf10e_0002, fx * 0.13 + 7.3, fz * 0.13 - 4.1);

            match col.biome {
                Biome::Meadow | Biome::RiverValley | Biome::BirchGrove => {
                    // Sculptural berry shrubs dotting open meadows, groves, and riverbanks!
                    if (h & 31) == 0 && grass_patch > -0.02 {
                        return Block::Shrub;
                    }
                    // Spreading lush ferns in moist riverbank shade & birch groves!
                    if col.moisture > 0.44 && grass_patch < -0.05 && ((h >> 2) & 15) < 3 {
                        return Block::Fern;
                    }
                    // Natural clustered wildflower patches (6 meadow bloom hues)!
                    if flower_patch > 0.20 && (h & 7) == 0 {
                        return Block::MeadowFlower;
                    }
                    if (h & 31) == 3 {
                        return Block::MeadowFlower;
                    }
                    // Rich billowing carpets of 3D wind-swaying meadow grass!
                    let grass_thresh = if grass_patch > 0.10 {
                        12 // ~75% lush billowing meadow grass
                    } else if grass_patch > -0.18 {
                        8 // ~50% rolling sunlit turf
                    } else {
                        4 // ~25% airy open grassy clearings (never sterile!)
                    };
                    if ((h >> 4) & 15) < grass_thresh {
                        return Block::TallGrass;
                    }
                }
                Biome::OakForest | Biome::AlpinePine => {
                    // Shady woodland berry shrubs & rich spreading fern carpets!
                    if (h & 31) == 0 {
                        return Block::Shrub;
                    }
                    if grass_patch > -0.15 && ((h >> 4) & 7) < 4 {
                        return Block::Fern;
                    }
                    if ((h >> 8) & 15) < 6 {
                        return Block::TallGrass;
                    }
                }
                Biome::HighlandPeaks if col.height < 64 && ((h >> 4) & 15) < 4 => {
                    return Block::TallGrass;
                }
                _ => {}
            }
        }
    }

    Block::Air
}

/// Exact single-voxel lookup including trees, mossy boulders, water, and flora.
/// Used by player physics/collision and unit tests.
pub fn sample_block(seed: u64, x: i32, y: i32, z: i32) -> Block {
    if !(0..WORLD_HEIGHT).contains(&y) {
        return Block::Air;
    }
    let col = column_info(seed, x, z);
    let base = column_block_at(seed, x, y, z, &col);
    if base.is_solid() || base.is_water() {
        return base;
    }

    // Check 3×3 neighborhood of boulder cells.
    let bcx = x.div_euclid(BOULDER_CELL);
    let bcz = z.div_euclid(BOULDER_CELL);
    for oz in -1..=1 {
        for ox in -1..=1 {
            if let Some(boulder) = boulder_in_cell(seed, bcx + ox, bcz + oz) {
                if let Some(b) = sample_boulder_block(&boulder, x, y, z) {
                    return b;
                }
            }
        }
    }

    // Check 3×3 neighborhood of 8×8 tree cells so canopies cross chunk borders cleanly.
    let cx = x.div_euclid(TREE_CELL);
    let cz = z.div_euclid(TREE_CELL);
    for oz in -1..=1 {
        for ox in -1..=1 {
            if let Some(tree) = tree_in_cell(seed, cx + ox, cz + oz) {
                if let Some(b) = sample_tree_block(&tree, x, y, z) {
                    return b;
                }
            }
        }
    }
    base
}

#[inline]
pub const fn pad_col_index(lx: usize, lz: usize) -> usize {
    lz * 18 + lx
}

/// Tightly-bounded padded full chunk column (`18 × span_y × 18` covering X/Z in `[cx*16-1 .. cx*16+16]`
/// and Y in `[min_y .. min_y + span_y)`). Computes `column_info` ONCE per `(cx, cz)` column!
pub struct PaddedColumn {
    pub min_y: i32,
    pub span_y: usize,
    pub blocks: Vec<u8>,
    pub tints: [u8; 18 * 18],
    pub flows: [[i8; 2]; 18 * 18],
    pub has_solid: bool,
    pub has_water: bool,
    pub has_props: bool,
}

impl PaddedColumn {
    #[inline]
    pub fn index(&self, lx: usize, ly: usize, lz: usize) -> usize {
        (ly * 18 + lz) * 18 + lx
    }
}

/// Generate a complete padded chunk column `(cx, cz)` with tight vertical bounds.
pub fn fill_padded_column(seed: u64, cx: i32, cz: i32, include_micro_flora: bool) -> PaddedColumn {
    let ox = cx * SIDE;
    let oz = cz * SIDE;
    let mut tints = [128u8; 18 * 18];
    let mut flows = [[16i8, 12i8]; 18 * 18];

    let mut cols = [ColumnInfo {
        height: 0,
        biome: Biome::Meadow,
        moisture: 0.5,
        temperature: 0.5,
        river_depth: 0.0,
        bank_factor: 0.0,
        slope_hint: 0.0,
        foliage_tint: 128,
        flow_dir: [16, 12],
    }; 18 * 18];

    let mut min_col_h = WORLD_HEIGHT;
    let mut max_col_h = 0;
    for lz in 0..18 {
        let wz = oz - 1 + lz as i32;
        for lx in 0..18 {
            let wx = ox - 1 + lx as i32;
            let col = column_info(seed, wx, wz);
            let ci = pad_col_index(lx, lz);
            cols[ci] = col;
            tints[ci] = col.foliage_tint;
            flows[ci] = col.flow_dir;
            min_col_h = min_col_h.min(col.height);
            max_col_h = max_col_h.max(col.height);
        }
    }

    // Collect overlapping natural boulders & trees so we know exact tight Y bounds for the column!
    let mut boulders: Vec<BoulderSpec> = Vec::with_capacity(4);
    let mut max_feat_top = 0;
    let bc_x0 = (ox - 4).div_euclid(BOULDER_CELL);
    let bc_x1 = (ox + SIDE + 3).div_euclid(BOULDER_CELL);
    let bc_z0 = (oz - 4).div_euclid(BOULDER_CELL);
    let bc_z1 = (oz + SIDE + 3).div_euclid(BOULDER_CELL);
    for bcz in bc_z0..=bc_z1 {
        for bcx in bc_x0..=bc_x1 {
            if let Some(boulder) = boulder_in_cell(seed, bcx, bcz) {
                if boulder.x + boulder.rx >= ox - 1
                    && boulder.x - boulder.rx <= ox + SIDE
                    && boulder.z + boulder.rz >= oz - 1
                    && boulder.z - boulder.rz <= oz + SIDE
                {
                    max_feat_top = max_feat_top.max(boulder.y + boulder.ry + 1);
                    boulders.push(boulder);
                }
            }
        }
    }

    let mut trees: Vec<TreeSpec> = Vec::with_capacity(12);
    let tc_x0 = (ox - 5).div_euclid(TREE_CELL);
    let tc_x1 = (ox + SIDE + 4).div_euclid(TREE_CELL);
    let tc_z0 = (oz - 5).div_euclid(TREE_CELL);
    let tc_z1 = (oz + SIDE + 4).div_euclid(TREE_CELL);
    for tcz in tc_z0..=tc_z1 {
        for tcx in tc_x0..=tc_x1 {
            if let Some(tree) = tree_in_cell(seed, tcx, tcz) {
                if tree.x + 3 >= ox - 1
                    && tree.x - 3 <= ox + SIDE
                    && tree.z + 3 >= oz - 1
                    && tree.z - 3 <= oz + SIDE
                {
                    max_feat_top = max_feat_top.max(tree.base_y + tree.trunk_h + 2);
                    trees.push(tree);
                }
            }
        }
    }

    let min_y = (min_col_h - 2).clamp(1, WORLD_HEIGHT - 4);
    let max_y = max_col_h
        .max(WATER_LEVEL + 1)
        .max(max_feat_top)
        .min(WORLD_HEIGHT - 2)
        + 2;
    let span_y = ((max_y - min_y).max(3)) as usize;
    let mut blocks = vec![0u8; 18 * 18 * span_y];
    let mut has_solid = false;
    let mut has_water = false;
    let mut has_props = false;

    for lz in 0..18 {
        let wz = oz - 1 + lz as i32;
        for lx in 0..18 {
            let wx = ox - 1 + lx as i32;
            let col = &cols[pad_col_index(lx, lz)];
            let inside_xz = (1..17).contains(&lx) && (1..17).contains(&lz);
            let col_top = col.height.max(WATER_LEVEL) + 1;
            let ly_end = ((col_top - min_y + 1).clamp(0, span_y as i32)) as usize;
            for ly in 0..ly_end {
                let wy = min_y + ly as i32;
                let mut b = column_block_at(seed, wx, wy, wz, col);
                if !include_micro_flora && b.is_detail_prop() {
                    b = Block::Air;
                }
                if b != Block::Air {
                    blocks[(ly * 18 + lz) * 18 + lx] = b.id();
                    if inside_xz && ly >= 1 && ly + 1 < span_y {
                        if b.is_water() {
                            has_water = true;
                        } else {
                            has_solid = true;
                            if b.is_detail_prop() {
                                has_props = true;
                            }
                        }
                    }
                }
            }
        }
    }

    // Stamp natural mossy boulders (replaces water/air/flora on shallow banks cleanly!).
    for boulder in &boulders {
        let min_lx = ((boulder.x - boulder.rx) - (ox - 1)).clamp(0, 17) as usize;
        let max_lx = ((boulder.x + boulder.rx) - (ox - 1)).clamp(0, 17) as usize;
        let min_lz = ((boulder.z - boulder.rz) - (oz - 1)).clamp(0, 17) as usize;
        let max_lz = ((boulder.z + boulder.rz) - (oz - 1)).clamp(0, 17) as usize;
        let min_ly = (boulder.y - min_y).clamp(0, span_y as i32 - 1) as usize;
        let max_ly = (boulder.y + boulder.ry - min_y).clamp(0, span_y as i32 - 1) as usize;
        for ly in min_ly..=max_ly {
            let wy = min_y + ly as i32;
            for lz in min_lz..=max_lz {
                let wz = oz - 1 + lz as i32;
                for lx in min_lx..=max_lx {
                    let wx = ox - 1 + lx as i32;
                    let idx = (ly * 18 + lz) * 18 + lx;
                    let existing = Block::from_id(blocks[idx]);
                    if existing.is_solid() {
                        continue;
                    }
                    if let Some(bb) = sample_boulder_block(boulder, wx, wy, wz) {
                        blocks[idx] = bb.id();
                        if (1..17).contains(&lx) && (1..17).contains(&lz) {
                            has_solid = true;
                        }
                    }
                }
            }
        }
    }

    // Stamp natural trees cleanly across chunk borders.
    for tree in &trees {
        let tree_top = tree.base_y + tree.trunk_h + 2;
        let min_lx = ((tree.x - 3) - (ox - 1)).clamp(0, 17) as usize;
        let max_lx = ((tree.x + 3) - (ox - 1)).clamp(0, 17) as usize;
        let min_lz = ((tree.z - 3) - (oz - 1)).clamp(0, 17) as usize;
        let max_lz = ((tree.z + 3) - (oz - 1)).clamp(0, 17) as usize;
        let min_ly = (tree.base_y - min_y).clamp(0, span_y as i32 - 1) as usize;
        let max_ly = (tree_top - min_y).clamp(0, span_y as i32 - 1) as usize;
        for ly in min_ly..=max_ly {
            let wy = min_y + ly as i32;
            for lz in min_lz..=max_lz {
                let wz = oz - 1 + lz as i32;
                for lx in min_lx..=max_lx {
                    let wx = ox - 1 + lx as i32;
                    let idx = (ly * 18 + lz) * 18 + lx;
                    let existing = Block::from_id(blocks[idx]);
                    if existing.is_solid() || existing.is_water() {
                        continue;
                    }
                    if let Some(tb) = sample_tree_block(tree, wx, wy, wz) {
                        blocks[idx] = tb.id();
                        if (1..17).contains(&lx) && (1..17).contains(&lz) {
                            has_solid = true;
                        }
                    }
                }
            }
        }
    }

    PaddedColumn {
        min_y,
        span_y,
        blocks,
        tints,
        flows,
        has_solid,
        has_water,
        has_props,
    }
}

/// Fast 2×2-block coarse LOD heightmap for distant horizon chunks (10×10 padded cells covering 16×16 blocks).
pub struct CoarseColumn {
    pub heights: [i16; 10 * 10],
    pub top_blocks: [u8; 10 * 10],
    pub side_blocks: [u8; 10 * 10],
    pub tints: [u8; 10 * 10],
    pub flows: [[i8; 2]; 10 * 10],
    pub has_water: bool,
    pub tree_tops: [i16; 8 * 8],
    pub tree_blocks: [u8; 8 * 8],
    pub min_y: i32,
    pub max_y: i32,
}

/// Generate a 2×2-block coarse LOD representation of chunk `(cx, cz)` for distant horizon rings.
pub fn fill_coarse_column(seed: u64, cx: i32, cz: i32) -> CoarseColumn {
    let ox = cx * SIDE;
    let oz = cz * SIDE;
    let mut heights = [0i16; 10 * 10];
    let mut top_blocks = [Block::Grass.id(); 10 * 10];
    let mut side_blocks = [Block::Dirt.id(); 10 * 10];
    let mut tints = [128u8; 10 * 10];
    let mut flows = [[16i8, 12i8]; 10 * 10];
    let mut has_water = false;
    let mut min_y = WORLD_HEIGHT;
    let mut max_y = 0;

    for gz in 0..10usize {
        let wz = oz + (gz as i32 - 1) * 2 + 1;
        for gx in 0..10usize {
            let wx = ox + (gx as i32 - 1) * 2 + 1;
            let col = column_info(seed, wx, wz);
            let idx = gz * 10 + gx;
            let h = col.height;
            heights[idx] = h as i16;
            tints[idx] = col.foliage_tint;
            flows[idx] = col.flow_dir;

            let top_b = if h <= WATER_LEVEL {
                if (1..9).contains(&gx) && (1..9).contains(&gz) {
                    has_water = true;
                }
                if col.river_depth > 0.25 {
                    Block::Gravel
                } else {
                    Block::Sand
                }
            } else if h >= 76 || (h >= 69 && col.slope_hint < 0.78) {
                Block::Snow
            } else if h >= 64 && col.slope_hint > 0.62 {
                Block::Granite
            } else if h <= WATER_LEVEL + 1 && col.moisture <= 0.44 {
                Block::Sand
            } else if matches!(
                col.biome,
                Biome::Meadow | Biome::OakForest | Biome::RiverValley
            ) && (col.moisture > 0.46 || col.bank_factor > 0.35)
            {
                Block::LushGrass
            } else {
                Block::Grass
            };

            let side_b = if h >= 64 {
                Block::Granite
            } else if h <= WATER_LEVEL + 1 {
                Block::Sand
            } else {
                Block::Dirt
            };

            top_blocks[idx] = top_b.id();
            side_blocks[idx] = side_b.id();
            if (1..9).contains(&gx) && (1..9).contains(&gz) {
                min_y = min_y.min(h);
                max_y = max_y.max(h.max(WATER_LEVEL));
            }
        }
    }

    // Stamp bold 2×2 distant forest canopy silhouettes so distant hills stay richly forested!
    let mut tree_tops = [0i16; 8 * 8];
    let mut tree_blocks = [0u8; 8 * 8];
    let tc_x0 = (ox - 4).div_euclid(TREE_CELL);
    let tc_x1 = (ox + SIDE + 3).div_euclid(TREE_CELL);
    let tc_z0 = (oz - 4).div_euclid(TREE_CELL);
    let tc_z1 = (oz + SIDE + 3).div_euclid(TREE_CELL);
    for tcz in tc_z0..=tc_z1 {
        for tcx in tc_x0..=tc_x1 {
            let Some(tree) = tree_in_cell(seed, tcx, tcz) else {
                continue;
            };
            let leaf = match tree.kind {
                TreeKind::Oak => Block::OakLeaves.id(),
                TreeKind::Pine => {
                    if tree.snowy {
                        Block::Snow.id()
                    } else {
                        Block::PineLeaves.id()
                    }
                }
                TreeKind::Birch => Block::BirchLeaves.id(),
            };
            let top = (tree.base_y + tree.trunk_h + 1) as i16;
            let gx_c = (tree.x - ox).div_euclid(2);
            let gz_c = (tree.z - oz).div_euclid(2);
            for dz in -1..=1 {
                for dx in -1..=1 {
                    let gx = gx_c + dx;
                    let gz = gz_c + dz;
                    if (0..8).contains(&gx) && (0..8).contains(&gz) {
                        let i = (gz * 8 + gx) as usize;
                        let drop = if dx != 0 && dz != 0 {
                            2
                        } else if dx != 0 || dz != 0 {
                            1
                        } else {
                            0
                        };
                        let cell_top = top - drop;
                        if cell_top > tree_tops[i] {
                            tree_tops[i] = cell_top;
                            tree_blocks[i] = leaf;
                            max_y = max_y.max(i32::from(cell_top) + 1);
                        }
                    }
                }
            }
        }
    }

    CoarseColumn {
        heights,
        top_blocks,
        side_blocks,
        tints,
        flows,
        has_water,
        tree_tops,
        tree_blocks,
        min_y: (min_y - 2).clamp(0, WORLD_HEIGHT),
        max_y: (max_y + 2).clamp(1, WORLD_HEIGHT),
    }
}

/// Scenic spawn point + initial camera facing yaw overlooking natural rivers, forests, and mountains.
#[derive(Clone, Copy, Debug)]
pub struct ScenicSpawn {
    pub feet: Vec3,
    pub yaw: f32,
    pub pitch: f32,
}

/// Search deterministically near the origin for a breathtaking open-horizon wilderness overlook:
/// elevated grassy bank with an unobstructed sightline over a meandering natural river, lush forest,
/// and snow-capped alpine peaks rising across the valley under wide open skies.
pub fn find_scenic_spawn(seed: u64) -> ScenicSpawn {
    let mut best_score = f32::NEG_INFINITY;
    let mut best = ScenicSpawn {
        feet: Vec3::new(0.5, (WATER_LEVEL + 6) as f32, 0.5),
        yaw: 0.4,
        pitch: -0.05,
    };

    for gz in -18..=18 {
        for gx in -18..=18 {
            let wx = gx * 12;
            let wz = gz * 12;
            let col = column_info(seed, wx, wz);
            // Prefer open sunlit meadows or grassy riverbanks (never under dense low pine canopies!).
            if !matches!(
                col.biome,
                Biome::Meadow | Biome::RiverValley | Biome::BirchGrove
            ) {
                continue;
            }
            // Stand on dry, elevated grassy overlook above the river valley.
            if col.height < WATER_LEVEL + 3 || col.height > WATER_LEVEL + 14 {
                continue;
            }
            // Prefer comfortable, walkable ground (avoid sheer cliff ledges).
            let h_e = column_info(seed, wx + 2, wz).height;
            let h_w = column_info(seed, wx - 2, wz).height;
            let h_n = column_info(seed, wx, wz + 2).height;
            let h_s = column_info(seed, wx, wz - 2).height;
            if (h_e - col.height).abs() > 2
                || (h_w - col.height).abs() > 2
                || (h_n - col.height).abs() > 2
                || (h_s - col.height).abs() > 2
            {
                continue;
            }
            // Require completely open sky above the player's head at spawn (no tree canopy overhead!).
            let mut sky_clear = true;
            for dy in 1..=9 {
                if sample_block(seed, wx, col.height + dy, wz).is_solid() {
                    sky_clear = false;
                    break;
                }
            }
            if !sky_clear {
                continue;
            }

            let mut river_bonus = 0.0_f32;
            let mut water_bonus = 0.0_f32;
            let mut mtn_bonus = 0.0_f32;
            let mut best_dir = Vec3::new(0.0, 0.0, -1.0);
            let mut best_view_score = -1.0_f32;

            for dir_idx in 0..8 {
                let (dx, dz) = match dir_idx {
                    0 => (1.0_f32, 0.0_f32),
                    1 => (0.707, 0.707),
                    2 => (0.0, 1.0),
                    3 => (-0.707, 0.707),
                    4 => (-1.0, 0.0),
                    5 => (-0.707, -0.707),
                    6 => (0.0, -1.0),
                    _ => (0.707, -0.707),
                };
                let sx_perp = -dz;
                let sz_perp = dx;

                // Require a wide, genuinely open foreground & mid-ground sightline (zero tree walls or overhangs!).
                let mut blocked_vista = false;
                'clear: for clear_step in [3.0_f32, 6.0, 10.0, 14.0] {
                    for side in [-2.0_f32, 0.0, 2.0] {
                        let cx = wx + (dx * clear_step + sx_perp * side).round() as i32;
                        let cz = wz + (dz * clear_step + sz_perp * side).round() as i32;
                        if column_info(seed, cx, cz).height > col.height + 2 {
                            blocked_vista = true;
                            break 'clear;
                        }
                        for dy in 2..=5 {
                            if sample_block(seed, cx, col.height + dy, cz).is_solid() {
                                blocked_vista = true;
                                break 'clear;
                            }
                        }
                    }
                }
                if !blocked_vista {
                    for mid_step in [20.0_f32, 28.0, 38.0, 48.0, 58.0] {
                        let cx = wx + (dx * mid_step).round() as i32;
                        let cz = wz + (dz * mid_step).round() as i32;
                        let max_allowed_h = col.height + (mid_step * 0.14) as i32;
                        if column_info(seed, cx, cz).height > max_allowed_h {
                            blocked_vista = true;
                            break;
                        }
                    }
                }
                if blocked_vista {
                    continue;
                }

                let mut river_hits = 0.0_f32;
                let mut water_hits = 0.0_f32;
                let mut dir_peak = 0.0_f32;
                let mut dir_forest = 0.0_f32;
                for step in [
                    16.0_f32, 26.0, 38.0, 52.0, 68.0, 88.0, 114.0, 148.0, 186.0, 228.0,
                ] {
                    let sx = wx + (dx * step) as i32;
                    let sz = wz + (dz * step) as i32;
                    let sc = column_info(seed, sx, sz);
                    if sc.river_depth > 0.22 && sc.height <= WATER_LEVEL && step <= 92.0 {
                        river_hits += 1.0;
                    }
                    if sc.height <= WATER_LEVEL && step <= 115.0 {
                        water_hits += 1.0;
                    }
                    // Score majestic alpine peaks rising in the mid/far vista across the valley!
                    if sc.height >= 66 && step >= 76.0 {
                        dir_peak = dir_peak.max(((sc.height - 54) as f32 / 38.0).min(1.8));
                    }
                    if matches!(sc.biome, Biome::OakForest | Biome::BirchGrove | Biome::AlpinePine)
                        && (22.0..=150.0).contains(&step)
                    {
                        dir_forest = dir_forest.max(1.0);
                    }
                }
                let dir_river = (river_hits * 0.65).min(1.6);
                let dir_water = (water_hits * 0.45).min(1.3);
                let view_score =
                    dir_river * 5.0 + dir_water * 2.6 + dir_peak * 4.2 + dir_forest * 1.6;
                if view_score > best_view_score {
                    best_view_score = view_score;
                    best_dir = Vec3::new(dx, 0.0, dz);
                    river_bonus = dir_river;
                    water_bonus = dir_water;
                    mtn_bonus = dir_peak;
                }
            }
            if best_view_score < 0.0 {
                continue;
            }

            let elev_bonus = 1.0 - ((col.height - (WATER_LEVEL + 8)) as f32).abs() / 12.0;
            let dist_penalty = ((wx * wx + wz * wz) as f32).sqrt() * 0.0025;
            let total = best_view_score + elev_bonus * 1.6 + river_bonus * 1.4
                + water_bonus * 0.6
                + mtn_bonus * 0.9
                - dist_penalty;

            if total > best_score {
                best_score = total;
                let yaw = exact_game::math::atan2(-best_dir.x, -best_dir.z);
                best = ScenicSpawn {
                    feet: Vec3::new(wx as f32 + 0.5, (col.height + 1) as f32, wz as f32 + 0.5),
                    yaw,
                    pitch: -0.05,
                };
            }
        }
    }

    best
}
