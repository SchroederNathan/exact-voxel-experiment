//! Deterministic procedural voxel wilderness generator shared by simulation and chunk mesher.
//! Produces sunlit wildflower meadows, oak/birch/pine forests, snow-capped alpine mountains,
//! meandering natural rivers, woodland tributary creeks, mossy river boulders, and crystal lakes.

use exact_game::Vec3;

/// World size of one voxel edge in meters (0.5m = 2× resolution per axis, 8× block density per m³!).
pub const VOXEL_SIZE: f32 = 0.5;
/// Voxels per chunk column edge (32×32 half-meter voxels = 16m × 16m chunk footprint).
pub const SIDE: i32 = 32;
/// World meters covered by one chunk column edge.
pub const CHUNK_METERS: f32 = SIDE as f32 * VOXEL_SIZE;
/// Padded column dimension (`SIDE + 2`) for seamless border neighbor AO & culling.
pub const PAD_SIDE: usize = (SIDE + 2) as usize;
/// Total world height in voxels (256 × 0.5m = 128.0 meters).
pub const WORLD_HEIGHT: i32 = 256;
/// Water surface Y level in voxels (76 × 0.5m = 38.0 meters).
pub const WATER_LEVEL: i32 = 76;
/// Water surface baseline elevation in world meters.
pub const WATER_LEVEL_METERS: f32 = WATER_LEVEL as f32 * VOXEL_SIZE;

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

/// Compute natural terrain surface elevation, biome, primary rivers, and tributary streams
/// for half-meter voxel column `(x, z)` (evaluated in real-world meters so all landmarks stay true to scale
/// while gaining 8× higher block density and crisp 0.5m terrain contours!).
pub fn column_info(seed: u64, x: i32, z: i32) -> ColumnInfo {
    let fx = x as f32 * VOXEL_SIZE;
    let fz = z as f32 * VOXEL_SIZE;

    let continent = fbm2(seed ^ 0x1011, fx * 0.0034, fz * 0.0034, 4);
    let warp_x = 34.0 * fbm2(seed ^ 0x2022, fx * 0.0055, fz * 0.0055, 2);
    let warp_z = 34.0 * fbm2(seed ^ 0x3033, fx * 0.0055 + 17.3, fz * 0.0055 - 9.1, 2);

    let mtn_region = smoothstep(
        0.02,
        0.54,
        fbm2(seed ^ 0x4044, (fx + warp_x * 0.5) * 0.0041, (fz + warp_z * 0.5) * 0.0041, 3),
    );
    let ridges = ridged_fbm2(
        seed ^ 0x5055,
        (fx + warp_x) * 0.0054,
        (fz + warp_z) * 0.0054,
        4,
    );
    // Sharp asymmetric secondary Matterhorn spurs & micro-crags for dramatic faceted alpine silhouettes!
    let spurs = ridged_fbm2(
        seed ^ 0x55aa,
        (fx - warp_z * 0.55) * 0.0145,
        (fz + warp_x * 0.55) * 0.0145,
        3,
    );
    let crag = ridged_fbm2(seed ^ 0x59c3, fx * 0.036, fz * 0.036, 2);
    let hills = fbm2(seed ^ 0x6066, fx * 0.0135, fz * 0.0135, 3);
    let detail = fbm2(seed ^ 0x7077, fx * 0.041, fz * 0.041, 2);
    let micro_contour = fbm2(seed ^ 0x7997, fx * 0.11, fz * 0.11, 2);

    let moisture = (0.5 + 0.5 * fbm2(seed ^ 0x8088, fx * 0.0048, fz * 0.0048, 3)).clamp(0.0, 1.0);
    let temperature =
        (0.5 + 0.5 * fbm2(seed ^ 0x9099, fx * 0.0041 + 31.0, fz * 0.0041 - 19.0, 3)).clamp(0.0, 1.0);

    // Base lowland / rolling sculpted hills + dramatic faceted alpine massifs (quantized to 0.5m voxels!).
    let lowland = 43.0 + continent * 10.0 + hills * 5.8 + detail * 1.25 + micro_contour * 0.28;
    let mountain_lift = mtn_region
        * (ridges * ridges * 70.0 + ridges * 16.0 + spurs * ridges * 21.0 + crag * ridges * 5.5);
    let mut h_m = lowland + mountain_lift;

    // 1. Primary meandering alpine rivers with graceful gentle 0.5m emerald-terraced banks!
    let rx = fx + 54.0 * fbm2(seed ^ 0xa0aa, fx * 0.0056, fz * 0.0056, 2);
    let rz = fz + 54.0 * fbm2(seed ^ 0xb0bb, fx * 0.0056 - 11.7, fz * 0.0056 + 23.4, 2);
    let r_val = fbm2(seed ^ 0xc0cc, rx * 0.0047, rz * 0.0047, 3);
    let r_abs = r_val.abs();

    let width_mod = 0.80 + 0.44 * (0.5 + 0.5 * noise2(seed ^ 0xd0dd, fx * 0.009, fz * 0.009));
    let width_scale = lerp(1.18, 0.54, mtn_region) * width_mod;
    let valley_band = 0.280 * width_scale;
    let channel_band = 0.088 * width_scale;
    let mut river_depth = 0.0_f32;
    let mut bank_factor = 0.0_f32;
    let mut flow_dir = [16_i8, 12_i8];

    if r_abs < valley_band {
        let valley_t = 1.0 - smoothstep(channel_band, valley_band, r_abs);
        bank_factor = valley_t;
        // Gently stepped green valley terraces sloping smoothly down to the turquoise waterline!
        let bank_target = WATER_LEVEL_METERS + 0.75 + detail * 0.85 + (1.0 - valley_t) * 3.8;
        h_m = lerp(
            h_m,
            h_m.min(bank_target + (h_m - bank_target).max(0.0) * 0.24),
            valley_t * 0.92,
        );
        if r_abs < channel_band {
            let bed_t = 1.0 - smoothstep(0.0, channel_band, r_abs);
            let target_bed = WATER_LEVEL_METERS - 0.65 - bed_t * 4.4 + detail * 0.45;
            h_m = lerp(h_m, target_bed, smoothstep(0.02, 0.48, bed_t));
            river_depth = bed_t;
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
            let creek_bank = WATER_LEVEL_METERS + 1.5 + detail * 1.1;
            h_m = lerp(h_m, h_m.min(creek_bank + (h_m - creek_bank).max(0.0) * 0.35), cv_t * 0.78);
            if c_abs < creek_channel {
                let cb_t = (1.0 - smoothstep(0.0, creek_channel, c_abs)) * creek_elig;
                let creek_bed = WATER_LEVEL_METERS - 0.6 - cb_t * 2.8 + detail * 0.4;
                h_m = lerp(h_m, h_m.min(creek_bed), smoothstep(0.05, 0.55, cb_t));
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

    let height = ((h_m / VOXEL_SIZE).round() as i32).clamp(8, WORLD_HEIGHT - 12);
    let h_quant_m = height as f32 * VOXEL_SIZE;
    let slope_hint = (mountain_lift * 0.035 + ridges * mtn_region).clamp(0.0, 1.5);

    let biome = if river_depth > 0.12 || (bank_factor > 0.45 && h_quant_m <= WATER_LEVEL_METERS + 4.0) {
        Biome::RiverValley
    } else if height <= WATER_LEVEL {
        Biome::Lake
    } else if h_quant_m >= 84.0 {
        Biome::SnowySummit
    } else if h_quant_m >= 68.0 || (mtn_region > 0.58 && h_quant_m >= 60.0) {
        Biome::HighlandPeaks
    } else if h_quant_m >= 54.0 || temperature < 0.36 {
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
    variant: u32,
}

/// 11 half-meter voxels = 5.5m real-world tree cell spacing for lush dense alpine & birch forests!
const TREE_CELL: i32 = 11;
const TREE_MAX_R: i32 = 7;

fn tree_in_cell(seed: u64, cx: i32, cz: i32) -> Option<TreeSpec> {
    let h0 = hash2_u32(seed ^ 0x77ee_1111, cx, cz);
    let jx = ((h0 & 3) as i32) + 3;
    let jz = (((h0 >> 3) & 3) as i32) + 3;
    let tx = cx * TREE_CELL + jx;
    let tz = cz * TREE_CELL + jz;

    let col = column_info(seed, tx, tz);
    let hm = col.height as f32 * VOXEL_SIZE;
    if col.height <= WATER_LEVEL + 1 || hm >= 71.0 {
        return None;
    }
    // Keep immediate winding river channels & lowest shoreline terraces open for scenic vistas!
    if col.river_depth > 0.04 || (col.bank_factor > 0.82 && col.height <= WATER_LEVEL + 3) {
        return None;
    }

    let (density, kind) = match col.biome {
        Biome::OakForest => {
            if (h0 >> 9) & 3 == 0 {
                (0.84, TreeKind::Pine)
            } else {
                (0.84, TreeKind::Oak)
            }
        }
        Biome::BirchGrove => {
            if (h0 >> 9) & 3 == 0 {
                (0.80, TreeKind::Pine)
            } else {
                (0.80, TreeKind::Birch)
            }
        }
        Biome::AlpinePine => (0.86, TreeKind::Pine),
        Biome::HighlandPeaks => (0.48, TreeKind::Pine),
        Biome::RiverValley => match (h0 >> 8) & 3 {
            0 | 1 => (0.58, TreeKind::Pine),
            2 => (0.56, TreeKind::Birch),
            _ => (0.48, TreeKind::Oak),
        },
        Biome::Meadow => match (h0 >> 8) & 3 {
            0 => (0.28, TreeKind::Pine),
            1 => (0.26, TreeKind::Birch),
            _ => (0.22, TreeKind::Oak),
        },
        _ => return None,
    };

    let roll = hash2_f32(seed ^ 0x77ee_2222, cx, cz);
    if roll > density {
        return None;
    }

    // Avoid placing trees on near-vertical cliff faces.
    let h_e = column_info(seed, tx + 4, tz).height;
    let h_n = column_info(seed, tx, tz + 4).height;
    if (h_e - col.height).abs() > 7 || (h_n - col.height).abs() > 7 {
        return None;
    }

    let h1 = ((h0 >> 12) & 0xfff) as i32;
    let trunk_h = match kind {
        TreeKind::Oak => 10 + (h1 % 7),
        TreeKind::Pine => 13 + (h1 % 14),
        TreeKind::Birch => 12 + (h1 % 9),
    };
    let snowy = matches!(kind, TreeKind::Pine) && hm >= 62.0;
    Some(TreeSpec {
        x: tx,
        base_y: col.height + 1,
        z: tz,
        trunk_h,
        kind,
        snowy,
        variant: h0,
    })
}

/// Sculpted half-meter-voxel organic trees:
/// - Oaks: flared buttress roots, sturdy 2×2 crooked trunk with spreading upper branches, multi-lobe billowing crowns!
/// - Birches: graceful slender 0.5m white trunks with subtle bend & airy multi-tiered crowns!
/// - Pines: slender trunk with sculpted star-like drooping evergreen bough whorls tapering to a crisp spire!
#[inline]
fn sample_tree_block(tree: &TreeSpec, x: i32, y: i32, z: i32) -> Option<Block> {
    let dx = x - tree.x;
    let dz = z - tree.z;
    let dy = y - tree.base_y;
    if dy < 0 || dx.abs() > TREE_MAX_R || dz.abs() > TREE_MAX_R {
        return None;
    }

    let v = tree.variant;
    let lean_x = if ((v >> 16) & 1) == 0 { 1 } else { -1 };
    let lean_z = if ((v >> 17) & 1) == 0 { 1 } else { -1 };

    match tree.kind {
        TreeKind::Oak => {
            let top = tree.trunk_h;
            // Flared organic buttress roots hugging the ground!
            if dy == 0 {
                let in_core = (0..=1).contains(&dx) && (0..=1).contains(&dz);
                let in_root = (dx == -1 && dz == 0)
                    || (dx == 2 && dz == 1)
                    || (dz == -1 && dx == 1)
                    || (dz == 2 && dx == 0);
                if in_core || in_root {
                    return Some(Block::OakLog);
                }
            }
            // Sturdy organic trunk with gentle mid-height shift + continuous overlapping elbow & spreading forks!
            let shift_y = top / 2;
            let shift_x = if dy >= shift_y { lean_x } else { 0 };
            if dy < top {
                let tx = dx - shift_x;
                let in_trunk = if dy < top - 2 {
                    (0..=1).contains(&tx) && (0..=1).contains(&dz)
                } else {
                    (0..=1).contains(&tx) && dz == 0
                };
                if in_trunk {
                    return Some(Block::OakLog);
                }
                // Spreading diagonal branches with solid face-to-face elbow continuity into the crown!
                if dy >= top - 4 && dy < top {
                    let bstep = dy - (top - 4);
                    let on_branch = (dx == -bstep || dx == -(bstep - 1).max(0)) && dz == 0
                        || (dx == 1 + bstep || dx == 1 + (bstep - 1).max(0)) && dz == 1
                        || (dz == -bstep || dz == -(bstep - 1).max(0)) && dx == 1
                        || (dz == 1 + bstep || dz == 1 + (bstep - 1).max(0)) && dx == 0;
                    if on_branch {
                        return Some(Block::OakLog);
                    }
                }
            }
            // Multi-lobe organic billowing oak canopy (5 wide overlapping sculpted ellipsoids — ZERO boxy cubes!)
            if dy >= top - 5 && dy <= top + 7 {
                let lobes: [(f32, f32, f32, f32, f32); 5] = [
                    (0.5 + shift_x as f32 * 0.5, top as f32 + 2.6, 0.5, 4.6, 3.6),
                    (-2.8 * lean_x as f32, top as f32 + 0.5, 1.8 * lean_z as f32, 3.8, 2.8),
                    (3.1 * lean_x as f32, top as f32 + 0.9, -1.8 * lean_z as f32, 3.9, 2.9),
                    (0.4, top as f32 + 0.2, 3.0 * lean_z as f32, 3.5, 2.6),
                    (-0.6, top as f32 - 0.1, -2.8 * lean_z as f32, 3.4, 2.5),
                ];
                let fx = dx as f32;
                let fy = dy as f32;
                let fz = dz as f32;
                let mut inside = false;
                for (lx, ly, lz, rx, ry) in lobes {
                    let ex = (fx - lx) / rx;
                    let ey = (fy - ly) / ry;
                    let ez = (fz - lz) / rx;
                    let d2 = ex * ex + ey * ey + ez * ez;
                    if d2 <= 0.95 {
                        inside = true;
                        break;
                    }
                    if d2 <= 1.12 {
                        let edge_h = ((x as u32).wrapping_mul(374_761_393)
                            ^ (y as u32).wrapping_mul(668_265_263)
                            ^ (z as u32).wrapping_mul(2_246_822_519))
                            >> 28;
                        if edge_h >= 6 {
                            inside = true;
                            break;
                        }
                    }
                }
                if inside {
                    return Some(Block::OakLeaves);
                }
            }
            None
        }
        TreeKind::Birch => {
            let top = tree.trunk_h;
            // Graceful slender 0.5m white trunk with a solid overlapping elbow joint (zero corner gap!).
            let bend_y = (top * 2) / 3;
            let bend_x = if dy >= bend_y { lean_x } else { 0 };
            if dy == 0 && ((dx == 0 && dz == 0) || (dx == lean_x && dz == 0)) {
                return Some(Block::BirchLog);
            }
            if dy == bend_y && dz == 0 && (dx == 0 || dx == lean_x) {
                return Some(Block::BirchLog);
            }
            if dy < top && dx == bend_x && dz == 0 {
                return Some(Block::BirchLog);
            }
            // Airy, tall weeping-oval sculpted birch canopy (4 graceful layered foliage puffs!)
            if dy >= top - 6 && dy <= top + 7 {
                let lobes: [(f32, f32, f32, f32, f32); 4] = [
                    (bend_x as f32, top as f32 + 3.0, 0.0, 2.8, 3.8),
                    (bend_x as f32 + 1.8 * lean_x as f32, top as f32 - 0.6, 1.4 * lean_z as f32, 3.1, 3.0),
                    (bend_x as f32 - 1.7 * lean_x as f32, top as f32 - 1.2, -1.4 * lean_z as f32, 2.9, 2.8),
                    (bend_x as f32, top as f32 - 2.6, 1.5 * lean_z as f32, 2.6, 2.4),
                ];
                let fx = dx as f32;
                let fy = dy as f32;
                let fz = dz as f32;
                for (lx, ly, lz, rx, ry) in lobes {
                    let ex = (fx - lx) / rx;
                    let ey = (fy - ly) / ry;
                    let ez = (fz - lz) / rx;
                    let d2 = ex * ex + ey * ey + ez * ez;
                    let lace_h = ((x as u32).wrapping_mul(374_761_393)
                        ^ (y as u32).wrapping_mul(668_265_263)
                        ^ (z as u32).wrapping_mul(2_246_822_519))
                        >> 28;
                    // Airy dappled birch clusters so sunlight filters through feathery gaps!
                    if d2 <= 0.72 || (d2 <= 1.06 && lace_h >= 5) {
                        return Some(Block::BirchLeaves);
                    }
                }
            }
            None
        }
        TreeKind::Pine => {
            let top = tree.trunk_h;
            // Slender 0.5m tapering conifer trunk with flared root base.
            if dy <= 1 && dx.abs() + dz.abs() <= 1 && (dy == 0 || (dx >= 0 && dz >= 0)) {
                return Some(Block::PineLog);
            }
            if dx == 0 && dz == 0 && dy < top + 1 {
                return Some(Block::PineLog);
            }
            // Wide lush tiered alpine spruce/pine boughs tapering dramatically to a razor spire!
            let spire = top + 6;
            if dy >= 3 && dy <= spire {
                let from_top = spire - dy;
                let base_r = (from_top as f32 * 0.29).min(5.6);
                let tier_wave = match from_top % 4 {
                    0 => 0.52,
                    1 => 0.86,
                    2 => 1.12,
                    _ => 0.76,
                };
                let r_dist = ((dx * dx + dz * dz) as f32).sqrt();
                let ang = exact_game::math::atan2(dz as f32, dx as f32);
                let bough_finger =
                    0.84 + 0.22 * exact_game::math::cos(ang * 5.0 + (from_top / 4) as f32 * 1.25);
                let eff_r = if from_top <= 1 {
                    0.5
                } else {
                    (base_r * tier_wave * bough_finger).max(1.05)
                };
                if r_dist <= eff_r {
                    if tree.snowy && (from_top <= 3 || (from_top % 4 == 1 && r_dist > eff_r * 0.56)) {
                        return Some(Block::Snow);
                    }
                    return Some(Block::PineLeaves);
                }
            }
            None
        }
    }
}

/// Natural mossy river boulders and woodland outcrops sculpted as smooth 3D half-meter ellipsoids!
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

/// 24 half-meter voxels = 12.0m boulder cell spacing!
const BOULDER_CELL: i32 = 24;

fn boulder_in_cell(seed: u64, cx: i32, cz: i32) -> Option<BoulderSpec> {
    let h0 = hash2_u32(seed ^ 0x601d_3333, cx, cz);
    let jx = ((h0 & 15) as i32) + 4;
    let jz = (((h0 >> 4) & 15) as i32) + 4;
    let bx = cx * BOULDER_CELL + jx;
    let bz = cz * BOULDER_CELL + jz;

    let col = column_info(seed, bx, bz);
    let hm = col.height as f32 * VOXEL_SIZE;
    let near_river = col.bank_factor > 0.35
        && (WATER_LEVEL_METERS - 1.0..=WATER_LEVEL_METERS + 4.0).contains(&hm);
    let highland_rock = matches!(col.biome, Biome::AlpinePine | Biome::HighlandPeaks | Biome::OakForest)
        && hm > WATER_LEVEL_METERS + 3.0
        && hm < 74.0;
    let chance = if near_river {
        0.44
    } else if highland_rock {
        0.18
    } else {
        return None;
    };

    if hash2_f32(seed ^ 0x601d_4444, cx, cz) > chance {
        return None;
    }

    let rx = 2 + ((h0 >> 8) % 3) as i32; // 2..4 voxels = 1..2m radius
    let rz = 2 + ((h0 >> 10) % 3) as i32;
    let ry = if rx >= 3 && rz >= 3 { 3 } else { 2 };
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
    let dx = (x - b.x) as f32;
    let dy = (y - b.y) as f32;
    let dz = (z - b.z) as f32;
    if dy < -1.0 || dy > b.ry as f32 || dx.abs() > b.rx as f32 || dz.abs() > b.rz as f32 {
        return None;
    }
    let ex = dx / (b.rx as f32 + 0.35);
    let ey = dy.max(0.0) / (b.ry as f32 + 0.35);
    let ez = dz / (b.rz as f32 + 0.35);
    if ex * ex + ey * ey + ez * ez > 0.98 {
        return None;
    }
    if b.mossy && (dy >= (b.ry - 1) as f32 || ((x ^ z) & 3) == 0) {
        Some(Block::MossStone)
    } else {
        Some(Block::Granite)
    }
}

/// Shared alpine mountain rock & wind-carved snow-pocket classifier so both 0.5m near peaks
/// and 1.0m distant peaks exhibit dramatic faceted Matterhorn rock crags slashing through snow!
#[inline]
fn alpine_surface_block(seed: u64, fx: f32, fz: f32, hm: f32, slope_hint: f32) -> Option<Block> {
    if hm < 52.0 {
        return None;
    }
    let snow_drift = fbm2(seed ^ 0x5000_cafe, fx * 0.032, fz * 0.032, 2) * 5.5;
    let crag_rib = ridged_fbm2(seed ^ 0x51a7_c2a9, fx * 0.038 + 4.2, fz * 0.038 - 7.1, 3);
    let scree_patch = fbm2(seed ^ 0x40c4_beef, fx * 0.055, fz * 0.055, 2);

    let snow_line = 60.0 + snow_drift;
    if hm >= snow_line {
        let alt_t = ((hm - snow_line) / 30.0).clamp(0.0, 1.0);
        // Dramatic sharp dark slate & granite ribs slash boldly through gleaming alpine snowfields!
        let rock_cut = crag_rib * (0.72 + 0.55 * slope_hint) - alt_t * 0.18;
        if rock_cut > 0.54 && hm < 98.0 + snow_drift {
            return Some(if scree_patch > -0.10 {
                Block::Slate
            } else {
                Block::Granite
            });
        }
        return Some(Block::Snow);
    }

    // Exposed rocky alpine shoulders & pale stone outcrops peeking out of emerald hillsides!
    if (hm >= 56.0 + snow_drift * 0.5 && slope_hint > 0.52)
        || (hm >= 52.0 && crag_rib > 0.72 && slope_hint > 0.36)
    {
        return Some(if scree_patch > 0.16 {
            Block::Slate
        } else if scree_patch < -0.20 {
            Block::Limestone
        } else {
            Block::Granite
        });
    }
    None
}

/// Evaluate the base natural terrain, riverbed, water, and bankside flora block at half-meter voxel (x, y, z).
#[inline]
pub fn column_block_at(seed: u64, x: i32, y: i32, z: i32, col: &ColumnInfo) -> Block {
    if !(0..WORLD_HEIGHT).contains(&y) {
        return Block::Air;
    }

    let fx = x as f32 * VOXEL_SIZE;
    let fz = z as f32 * VOXEL_SIZE;
    let hm = col.height as f32 * VOXEL_SIZE;

    // 1. Solid natural terrain volume below column height.
    if y <= col.height {
        // Deep stratified bedrock & mountain geology.
        if y < col.height - 8 {
            let strata = (y / 2 + ((hash2_u32(seed ^ 0x57aa, x >> 3, z >> 3) & 3) as i32)) / 6;
            return match strata % 3 {
                0 => Block::Slate,
                1 => Block::Granite,
                _ => Block::Limestone,
            };
        }

        // Natural riverbeds, creek shoals, and crystal lake floors.
        if col.height < WATER_LEVEL {
            if y == col.height {
                let bed_patch = noise2(seed ^ 0x2468, fx * 0.14, fz * 0.14);
                if col.river_depth > 0.25 {
                    if bed_patch > 0.34 {
                        return Block::MossStone;
                    } else if bed_patch < -0.22 {
                        return Block::Sand;
                    } else if ((x ^ z) & 7) == 0 && col.height >= WATER_LEVEL - 4 {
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

        // Gentle emerald-terraced riverbanks & lake shores curving straight to the turquoise waterline!
        if col.height <= WATER_LEVEL + 2 {
            let shore_patch = noise2(seed ^ 0x3579, fx * 0.11, fz * 0.11);
            if y == col.height {
                if col.slope_hint > 0.56 {
                    return if shore_patch > 0.0 {
                        Block::MossStone
                    } else {
                        Block::Limestone
                    };
                }
                if col.height > WATER_LEVEL && col.moisture + shore_patch * 0.22 > 0.24 {
                    return Block::LushGrass;
                }
                if col.bank_factor > 0.35 && shore_patch > 0.28 {
                    return Block::Gravel;
                }
                return Block::Sand;
            }
            return if col.moisture > 0.45 {
                Block::Dirt
            } else {
                Block::Sand
            };
        }

        // Dramatic Matterhorn-style alpine peaks: gleaming snow pockets slashed by dark slate/granite crags!
        if let Some(alpine_b) = alpine_surface_block(seed, fx, fz, hm, col.slope_hint) {
            if alpine_b == Block::Snow && y < col.height - 5 {
                return Block::Granite;
            }
            return alpine_b;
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
                    if ((x + z) & 15) == 0 {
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

    // 3. Dense natural ground cover calibrated cleanly for 0.5m × 0.5m cells (4× cells per m²!).
    if y == col.height + 1 {
        // Lush riverside reed, sedge & cattail beds along water edges!
        if (col.height >= WATER_LEVEL && col.height <= WATER_LEVEL + 2)
            && (col.bank_factor > 0.16 || col.moisture > 0.40)
        {
            let clump = noise2(seed ^ 0x1eed_0001, fx * 0.14, fz * 0.14);
            let h = hash2_u32(seed ^ 0x1eed, x, z);
            if clump > -0.10 && (h & 7) < 3 {
                return Block::Reeds;
            }
            if col.height > WATER_LEVEL {
                if (h & 31) == 0 {
                    return Block::Fern;
                }
                return Block::TallGrass;
            }
        }

        // Dense terrestrial ground cover on ALL grassy ground right down to grassy riverbanks & steeper slopes!
        let on_grassy_bank = col.height > WATER_LEVEL
            && (col.height > WATER_LEVEL + 2 || (col.moisture > 0.34 && col.slope_hint <= 0.48));
        if on_grassy_bank && hm < 67.0 && col.slope_hint < 0.92 {
            let h = hash2_u32(seed ^ 0xf10e, x, z);
            let grass_patch = noise2(seed ^ 0x64a5_0001, fx * 0.09, fz * 0.09);
            let flower_patch = noise2(seed ^ 0xf10e_0002, fx * 0.12 + 7.3, fz * 0.12 - 4.1);
            let shrub_patch = noise2(seed ^ 0x54bb_0003, fx * 0.11 - 5.1, fz * 0.11 + 8.7);

            match col.biome {
                Biome::Meadow | Biome::RiverValley | Biome::BirchGrove => {
                    // Feathery wild berry shrubs clustered organically along groves & banks!
                    if shrub_patch > 0.16 && (h & 63) == 0 {
                        return Block::Shrub;
                    }
                    if (h & 127) == 7 {
                        return Block::Shrub;
                    }
                    // Lush woodland ferns in moist riverbank shade & birch groves!
                    if (col.moisture > 0.42 || matches!(col.biome, Biome::BirchGrove))
                        && grass_patch < 0.05
                        && ((h >> 2) & 31) < 2
                    {
                        return Block::Fern;
                    }
                    // Natural clustered jewel wildflower colonies (richer purple lupine, gold, crimson along banks!)
                    if flower_patch > 0.02 && (h & 7) == 0 {
                        return Block::MeadowFlower;
                    }
                    if col.bank_factor > 0.30 && (h & 15) == 3 {
                        return Block::MeadowFlower;
                    }
                    if (h & 31) == 5 {
                        return Block::MeadowFlower;
                    }
                    // Unbroken lush meadow grass carpet across every remaining grassy half-meter cell!
                    return Block::TallGrass;
                }
                Biome::OakForest | Biome::AlpinePine => {
                    if (h & 63) == 0 || (shrub_patch > 0.20 && (h & 31) == 1) {
                        return Block::Shrub;
                    }
                    if ((h >> 4) & 7) == 0 {
                        return Block::Fern;
                    }
                    if ((h >> 8) & 15) < 13 {
                        return Block::TallGrass;
                    }
                }
                Biome::HighlandPeaks if hm < 65.0 && ((h >> 4) & 15) < 8 => {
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
    lz * PAD_SIDE + lx
}

/// Tightly-bounded padded full chunk column (`34 × span_y × 34` covering 32×32 half-meter voxels = 16m × 16m).
pub struct PaddedColumn {
    pub min_y: i32,
    pub span_y: usize,
    pub blocks: Vec<u8>,
    pub tints: Vec<u8>,
    pub flows: Vec<[i8; 2]>,
    pub has_solid: bool,
    pub has_water: bool,
    pub has_props: bool,
}

impl PaddedColumn {
    #[inline]
    pub fn index(&self, lx: usize, ly: usize, lz: usize) -> usize {
        (ly * PAD_SIDE + lz) * PAD_SIDE + lx
    }
}

/// Generate a complete padded 32×32 half-meter chunk column `(cx, cz)` with tight vertical bounds.
pub fn fill_padded_column(seed: u64, cx: i32, cz: i32, include_micro_flora: bool) -> PaddedColumn {
    let ox = cx * SIDE;
    let oz = cz * SIDE;
    let mut tints = vec![128u8; PAD_SIDE * PAD_SIDE];
    let mut flows = vec![[16i8, 12i8]; PAD_SIDE * PAD_SIDE];

    let mut cols = vec![
        ColumnInfo {
            height: 0,
            biome: Biome::Meadow,
            moisture: 0.5,
            temperature: 0.5,
            river_depth: 0.0,
            bank_factor: 0.0,
            slope_hint: 0.0,
            foliage_tint: 128,
            flow_dir: [16, 12],
        };
        PAD_SIDE * PAD_SIDE
    ];

    let mut min_col_h = WORLD_HEIGHT;
    let mut max_col_h = 0;
    for lz in 0..PAD_SIDE {
        let wz = oz - 1 + lz as i32;
        for lx in 0..PAD_SIDE {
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

    // Collect overlapping sculpted boulders & half-meter trees so we know exact tight Y bounds!
    let mut boulders: Vec<BoulderSpec> = Vec::with_capacity(6);
    let mut max_feat_top = 0;
    let bc_x0 = (ox - 6).div_euclid(BOULDER_CELL);
    let bc_x1 = (ox + SIDE + 5).div_euclid(BOULDER_CELL);
    let bc_z0 = (oz - 6).div_euclid(BOULDER_CELL);
    let bc_z1 = (oz + SIDE + 5).div_euclid(BOULDER_CELL);
    for bcz in bc_z0..=bc_z1 {
        for bcx in bc_x0..=bc_x1 {
            if let Some(boulder) = boulder_in_cell(seed, bcx, bcz) {
                if boulder.x + boulder.rx + 2 >= ox - 1
                    && boulder.x - boulder.rx - 2 <= ox + SIDE
                    && boulder.z + boulder.rz + 2 >= oz - 1
                    && boulder.z - boulder.rz - 2 <= oz + SIDE
                {
                    max_feat_top = max_feat_top.max(boulder.y + boulder.ry + 2);
                    boulders.push(boulder);
                }
            }
        }
    }

    let mut trees: Vec<TreeSpec> = Vec::with_capacity(16);
    let tc_x0 = (ox - 10).div_euclid(TREE_CELL);
    let tc_x1 = (ox + SIDE + 9).div_euclid(TREE_CELL);
    let tc_z0 = (oz - 10).div_euclid(TREE_CELL);
    let tc_z1 = (oz + SIDE + 9).div_euclid(TREE_CELL);
    for tcz in tc_z0..=tc_z1 {
        for tcx in tc_x0..=tc_x1 {
            if let Some(tree) = tree_in_cell(seed, tcx, tcz) {
                if tree.x + 8 >= ox - 1
                    && tree.x - 8 <= ox + SIDE
                    && tree.z + 8 >= oz - 1
                    && tree.z - 8 <= oz + SIDE
                {
                    max_feat_top = max_feat_top.max(tree.base_y + tree.trunk_h + 8);
                    trees.push(tree);
                }
            }
        }
    }

    let min_y = (min_col_h - 4).clamp(1, WORLD_HEIGHT - 4);
    let max_y = max_col_h
        .max(WATER_LEVEL + 2)
        .max(max_feat_top)
        .min(WORLD_HEIGHT - 2)
        + 2;
    let span_y = ((max_y - min_y).max(3)) as usize;
    let mut blocks = vec![0u8; PAD_SIDE * PAD_SIDE * span_y];
    let mut has_solid = false;
    let mut has_water = false;
    let mut has_props = false;
    let inner_end = SIDE as usize + 1;

    for lz in 0..PAD_SIDE {
        let wz = oz - 1 + lz as i32;
        for lx in 0..PAD_SIDE {
            let wx = ox - 1 + lx as i32;
            let col = &cols[pad_col_index(lx, lz)];
            let inside_xz = (1..inner_end).contains(&lx) && (1..inner_end).contains(&lz);
            let col_top = col.height.max(WATER_LEVEL) + 1;
            let ly_end = ((col_top - min_y + 1).clamp(0, span_y as i32)) as usize;
            for ly in 0..ly_end {
                let wy = min_y + ly as i32;
                let mut b = column_block_at(seed, wx, wy, wz, col);
                if !include_micro_flora && b.is_detail_prop() {
                    b = Block::Air;
                }
                if b != Block::Air {
                    blocks[(ly * PAD_SIDE + lz) * PAD_SIDE + lx] = b.id();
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

    let max_pad = (PAD_SIDE - 1) as i32;

    // Stamp sculpted natural mossy boulders.
    for boulder in &boulders {
        let min_lx = ((boulder.x - boulder.rx) - (ox - 1)).clamp(0, max_pad) as usize;
        let max_lx = ((boulder.x + boulder.rx) - (ox - 1)).clamp(0, max_pad) as usize;
        let min_lz = ((boulder.z - boulder.rz) - (oz - 1)).clamp(0, max_pad) as usize;
        let max_lz = ((boulder.z + boulder.rz) - (oz - 1)).clamp(0, max_pad) as usize;
        let min_ly = (boulder.y - 1 - min_y).clamp(0, span_y as i32 - 1) as usize;
        let max_ly = (boulder.y + boulder.ry - min_y).clamp(0, span_y as i32 - 1) as usize;
        for ly in min_ly..=max_ly {
            let wy = min_y + ly as i32;
            for lz in min_lz..=max_lz {
                let wz = oz - 1 + lz as i32;
                for lx in min_lx..=max_lx {
                    let wx = ox - 1 + lx as i32;
                    let idx = (ly * PAD_SIDE + lz) * PAD_SIDE + lx;
                    let existing = Block::from_id(blocks[idx]);
                    if existing.is_solid() {
                        continue;
                    }
                    if let Some(bb) = sample_boulder_block(boulder, wx, wy, wz) {
                        blocks[idx] = bb.id();
                        if (1..inner_end).contains(&lx) && (1..inner_end).contains(&lz) {
                            has_solid = true;
                        }
                    }
                }
            }
        }
    }

    // Stamp sculpted half-meter trees & dense undergrowth collars cleanly across chunk borders!
    for tree in &trees {
        let tree_top = tree.base_y + tree.trunk_h + 7;
        let min_lx = ((tree.x - TREE_MAX_R) - (ox - 1)).clamp(0, max_pad) as usize;
        let max_lx = ((tree.x + TREE_MAX_R) - (ox - 1)).clamp(0, max_pad) as usize;
        let min_lz = ((tree.z - TREE_MAX_R) - (oz - 1)).clamp(0, max_pad) as usize;
        let max_lz = ((tree.z + TREE_MAX_R) - (oz - 1)).clamp(0, max_pad) as usize;
        let min_ly = (tree.base_y - min_y).clamp(0, span_y as i32 - 1) as usize;
        let max_ly = (tree_top - min_y).clamp(0, span_y as i32 - 1) as usize;
        for ly in min_ly..=max_ly {
            let wy = min_y + ly as i32;
            for lz in min_lz..=max_lz {
                let wz = oz - 1 + lz as i32;
                for lx in min_lx..=max_lx {
                    let wx = ox - 1 + lx as i32;
                    let idx = (ly * PAD_SIDE + lz) * PAD_SIDE + lx;
                    let existing = Block::from_id(blocks[idx]);
                    if existing.is_solid() || existing.is_water() {
                        continue;
                    }
                    if let Some(tb) = sample_tree_block(tree, wx, wy, wz) {
                        blocks[idx] = tb.id();
                        if (1..inner_end).contains(&lx) && (1..inner_end).contains(&lz) {
                            has_solid = true;
                        }
                    }
                }
            }
        }

        // Dense lush undergrowth collar hugging EVERY tree base & canopy drip line (in 0.5m voxels)!
        if include_micro_flora && !tree.snowy {
            let u_min_lx = ((tree.x - 7) - (ox - 1)).clamp(1, SIDE) as usize;
            let u_max_lx = ((tree.x + 7) - (ox - 1)).clamp(1, SIDE) as usize;
            let u_min_lz = ((tree.z - 7) - (oz - 1)).clamp(1, SIDE) as usize;
            let u_max_lz = ((tree.z + 7) - (oz - 1)).clamp(1, SIDE) as usize;
            for lz in u_min_lz..=u_max_lz {
                let wz = oz - 1 + lz as i32;
                let dz = wz - tree.z;
                for lx in u_min_lx..=u_max_lx {
                    let wx = ox - 1 + lx as i32;
                    let dx = wx - tree.x;
                    let d2 = dx * dx + dz * dz;
                    if d2 <= 1 || d2 > 50 {
                        continue;
                    }
                    let col = &cols[pad_col_index(lx, lz)];
                    let hm = col.height as f32 * VOXEL_SIZE;
                    if col.height <= WATER_LEVEL || hm >= 67.0 || col.slope_hint >= 0.74 {
                        continue;
                    }
                    let wy = col.height + 1;
                    if wy < min_y || wy >= min_y + span_y as i32 {
                        continue;
                    }
                    let ly = (wy - min_y) as usize;
                    let idx = (ly * PAD_SIDE + lz) * PAD_SIDE + lx;
                    let existing = Block::from_id(blocks[idx]);
                    if existing.is_solid() || existing.is_water() {
                        continue;
                    }
                    let below = if ly > 0 {
                        Block::from_id(blocks[((ly - 1) * PAD_SIDE + lz) * PAD_SIDE + lx])
                    } else {
                        Block::Grass
                    };
                    if !matches!(below, Block::Grass | Block::LushGrass | Block::Dirt | Block::MossStone) {
                        continue;
                    }
                    let uh = hash2_u32(seed ^ 0x7eee_9999, wx, wz);
                    let flora = if d2 <= 9 {
                        // Right against the trunk roots (0.5..1.5m): lush bushes, ferns & thick shade grass!
                        match uh & 15 {
                            0..=1 => Block::Shrub,
                            2..=6 => Block::Fern,
                            _ => Block::TallGrass,
                        }
                    } else if d2 <= 25 {
                        // Mid-canopy shade ring (1.5..2.5m): ferns, scattered bushes, flowers & deep grass!
                        match uh & 31 {
                            0 | 1 => Block::Shrub,
                            2..=6 => Block::Fern,
                            7 | 8 => Block::MeadowFlower,
                            _ => Block::TallGrass,
                        }
                    } else {
                        // Outer drip-line fringe (2.5..3.5m): ferns, wildflowers & lush grass!
                        match uh & 31 {
                            0..=2 => Block::Fern,
                            3..=5 => Block::MeadowFlower,
                            _ => Block::TallGrass,
                        }
                    };
                    blocks[idx] = flora.id();
                    has_props = true;
                }
            }
        }
    }

    // Lush ferns & tall grass hugging natural mossy boulders too!
    if include_micro_flora {
        for boulder in &boulders {
            let b_min_lx = ((boulder.x - boulder.rx - 2) - (ox - 1)).clamp(1, SIDE) as usize;
            let b_max_lx = ((boulder.x + boulder.rx + 2) - (ox - 1)).clamp(1, SIDE) as usize;
            let b_min_lz = ((boulder.z - boulder.rz - 2) - (oz - 1)).clamp(1, SIDE) as usize;
            let b_max_lz = ((boulder.z + boulder.rz + 2) - (oz - 1)).clamp(1, SIDE) as usize;
            for lz in b_min_lz..=b_max_lz {
                let wz = oz - 1 + lz as i32;
                for lx in b_min_lx..=b_max_lx {
                    let wx = ox - 1 + lx as i32;
                    let col = &cols[pad_col_index(lx, lz)];
                    let hm = col.height as f32 * VOXEL_SIZE;
                    if col.height <= WATER_LEVEL || hm >= 66.0 {
                        continue;
                    }
                    let wy = col.height + 1;
                    if wy < min_y || wy >= min_y + span_y as i32 {
                        continue;
                    }
                    let ly = (wy - min_y) as usize;
                    let idx = (ly * PAD_SIDE + lz) * PAD_SIDE + lx;
                    let existing = Block::from_id(blocks[idx]);
                    if existing.is_solid() || existing.is_water() || existing == Block::Reeds {
                        continue;
                    }
                    let bh = hash2_u32(seed ^ 0x601d_7777, wx, wz);
                    let flora = match bh & 15 {
                        0..=2 => Block::Fern,
                        3 => Block::Shrub,
                        _ => Block::TallGrass,
                    };
                    blocks[idx] = flora.id();
                    has_props = true;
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

/// Fast 1.0m coarse LOD heightmap for distant horizon chunks (18×18 padded cells covering 16×16 meters
/// = 32×32 half-meter voxels at 2× sharper horizon mountain & forest resolution!).
pub struct CoarseColumn {
    pub heights: [i16; 18 * 18],
    pub top_blocks: [u8; 18 * 18],
    pub side_blocks: [u8; 18 * 18],
    pub tints: [u8; 18 * 18],
    pub flows: [[i8; 2]; 18 * 18],
    pub has_water: bool,
    pub tree_tops: [i16; 16 * 16],
    pub tree_blocks: [u8; 16 * 16],
    pub min_y: i32,
    pub max_y: i32,
}

/// Generate a 1.0m coarse LOD representation of chunk `(cx, cz)` (16m × 16m) for distant horizon rings.
pub fn fill_coarse_column(seed: u64, cx: i32, cz: i32) -> CoarseColumn {
    let ox = cx * SIDE;
    let oz = cz * SIDE;
    let mut heights = [0i16; 18 * 18];
    let mut top_blocks = [Block::Grass.id(); 18 * 18];
    let mut side_blocks = [Block::Dirt.id(); 18 * 18];
    let mut tints = [128u8; 18 * 18];
    let mut flows = [[16i8, 12i8]; 18 * 18];
    let mut has_water = false;
    let mut min_y = WORLD_HEIGHT;
    let mut max_y = 0;

    for gz in 0..18usize {
        let wz = oz + (gz as i32 - 1) * 2 + 1;
        for gx in 0..18usize {
            let wx = ox + (gx as i32 - 1) * 2 + 1;
            let col = column_info(seed, wx, wz);
            let idx = gz * 18 + gx;
            let h = col.height;
            let hm = h as f32 * VOXEL_SIZE;
            heights[idx] = h as i16;
            tints[idx] = col.foliage_tint;
            flows[idx] = col.flow_dir;

            let fx_c = wx as f32 * VOXEL_SIZE;
            let fz_c = wz as f32 * VOXEL_SIZE;
            let alpine_b = alpine_surface_block(seed, fx_c, fz_c, hm, col.slope_hint);
            let top_b = if h <= WATER_LEVEL {
                if (1..17).contains(&gx) && (1..17).contains(&gz) {
                    has_water = true;
                }
                if col.river_depth > 0.25 {
                    Block::Gravel
                } else {
                    Block::Sand
                }
            } else if let Some(ab) = alpine_b {
                ab
            } else if h <= WATER_LEVEL + 2 && col.moisture <= 0.26 {
                Block::Sand
            } else if matches!(
                col.biome,
                Biome::Meadow | Biome::OakForest | Biome::RiverValley
            ) && (col.moisture > 0.42 || col.bank_factor > 0.30)
            {
                Block::LushGrass
            } else {
                Block::Grass
            };

            // Steep alpine snow ledges expose dark granite cliff faces underneath for crisp Matterhorn depth!
            let side_b = if top_b == Block::Snow {
                if col.slope_hint > 0.72 {
                    Block::Slate
                } else {
                    Block::Snow
                }
            } else if matches!(top_b, Block::Slate | Block::Granite | Block::Limestone) {
                top_b
            } else if h <= WATER_LEVEL + 2 && top_b == Block::Sand {
                Block::Sand
            } else {
                top_b
            };

            top_blocks[idx] = top_b.id();
            side_blocks[idx] = side_b.id();
            if (1..17).contains(&gx) && (1..17).contains(&gz) {
                min_y = min_y.min(h);
                max_y = max_y.max(h.max(WATER_LEVEL));
            }
        }
    }

    // Stamp sculpted 1.0m distant forest canopy silhouettes so distant hills stay richly forested!
    let mut tree_tops = [0i16; 16 * 16];
    let mut tree_blocks = [0u8; 16 * 16];
    let tc_x0 = (ox - 8).div_euclid(TREE_CELL);
    let tc_x1 = (ox + SIDE + 7).div_euclid(TREE_CELL);
    let tc_z0 = (oz - 8).div_euclid(TREE_CELL);
    let tc_z1 = (oz + SIDE + 7).div_euclid(TREE_CELL);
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
            let top = (tree.base_y + tree.trunk_h + 4) as i16;
            let gx_c = (tree.x - ox).div_euclid(2);
            let gz_c = (tree.z - oz).div_euclid(2);
            let rad = if matches!(tree.kind, TreeKind::Oak) { 2 } else { 1 };
            for dz in -rad..=rad {
                for dx in -rad..=rad {
                    let d2 = dx * dx + dz * dz;
                    if d2 > rad * rad + 1 {
                        continue;
                    }
                    let gx = gx_c + dx;
                    let gz = gz_c + dz;
                    if (0..16).contains(&gx) && (0..16).contains(&gz) {
                        let i = (gz * 16 + gx) as usize;
                        let drop = (d2 * 2) as i16;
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
        min_y: (min_y - 4).clamp(0, WORLD_HEIGHT),
        max_y: (max_y + 4).clamp(1, WORLD_HEIGHT),
    }
}

/// Scenic spawn point + initial camera facing yaw overlooking natural rivers, forests, and mountains.
#[derive(Clone, Copy, Debug)]
pub struct ScenicSpawn {
    pub feet: Vec3,
    pub yaw: f32,
    pub pitch: f32,
}

/// Search deterministically near the origin for a breathtaking open-horizon wilderness overlook
/// (coordinates returned in real-world meters; voxel queries scaled cleanly by `VOXEL_SIZE`).
pub fn find_scenic_spawn(seed: u64) -> ScenicSpawn {
    let mut best_score = f32::NEG_INFINITY;
    let mut best = ScenicSpawn {
        feet: Vec3::new(0.25, WATER_LEVEL_METERS + 6.0, 0.25),
        yaw: 0.4,
        pitch: -0.05,
    };

    for gz in -18..=18 {
        for gx in -18..=18 {
            // Search every 12 meters (24 half-meter voxels) so the exact same curated scenic landmarks are found!
            let wx = gx * 24;
            let wz = gz * 24;
            let col = column_info(seed, wx, wz);
            if !matches!(
                col.biome,
                Biome::Meadow | Biome::RiverValley | Biome::BirchGrove
            ) {
                continue;
            }
            let hm = col.height as f32 * VOXEL_SIZE;
            if hm < WATER_LEVEL_METERS + 3.0 || hm > WATER_LEVEL_METERS + 14.0 {
                continue;
            }
            let h_e = column_info(seed, wx + 4, wz).height;
            let h_w = column_info(seed, wx - 4, wz).height;
            let h_n = column_info(seed, wx, wz + 4).height;
            let h_s = column_info(seed, wx, wz - 4).height;
            if (h_e - col.height).abs() > 4
                || (h_w - col.height).abs() > 4
                || (h_n - col.height).abs() > 4
                || (h_s - col.height).abs() > 4
            {
                continue;
            }
            let mut sky_clear = true;
            'sky: for oz in -1..=1 {
                for ox in -1..=1 {
                    for dy in 1..=18 {
                        if sample_block(seed, wx + ox, col.height + dy, wz + oz).is_solid() {
                            sky_clear = false;
                            break 'sky;
                        }
                    }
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

                let mut blocked_vista = false;
                'clear: for clear_step_m in [3.0_f32, 6.0, 10.0, 15.0, 22.0] {
                    for side_m in [-3.5_f32, 0.0, 3.5] {
                        let cx = wx + ((dx * clear_step_m + sx_perp * side_m) / VOXEL_SIZE).round() as i32;
                        let cz = wz + ((dz * clear_step_m + sz_perp * side_m) / VOXEL_SIZE).round() as i32;
                        let c_h = column_info(seed, cx, cz).height;
                        if c_h > col.height + 4 || (clear_step_m <= 6.5 && c_h <= WATER_LEVEL) {
                            blocked_vista = true;
                            break 'clear;
                        }
                        let dy_start = if clear_step_m <= 6.5 { 1 } else { 4 };
                        for dy in dy_start..=14 {
                            if sample_block(seed, cx, col.height + dy, cz).is_solid() {
                                blocked_vista = true;
                                break 'clear;
                            }
                        }
                    }
                }
                if !blocked_vista {
                    for mid_step_m in [20.0_f32, 28.0, 38.0, 48.0, 58.0] {
                        let cx = wx + (dx * mid_step_m / VOXEL_SIZE).round() as i32;
                        let cz = wz + (dz * mid_step_m / VOXEL_SIZE).round() as i32;
                        let max_allowed_h = col.height + ((mid_step_m * 0.14) / VOXEL_SIZE) as i32;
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
                for step_m in [
                    16.0_f32, 26.0, 38.0, 52.0, 68.0, 88.0, 114.0, 148.0, 186.0, 228.0,
                ] {
                    let sx = wx + (dx * step_m / VOXEL_SIZE) as i32;
                    let sz = wz + (dz * step_m / VOXEL_SIZE) as i32;
                    let sc = column_info(seed, sx, sz);
                    let scm = sc.height as f32 * VOXEL_SIZE;
                    if sc.river_depth > 0.22 && sc.height <= WATER_LEVEL && step_m <= 92.0 {
                        river_hits += 1.0;
                    }
                    if sc.height <= WATER_LEVEL && step_m <= 115.0 {
                        water_hits += 1.0;
                    }
                    if scm >= 66.0 && step_m >= 76.0 {
                        dir_peak = dir_peak.max(((scm - 54.0) / 38.0).min(1.8));
                    }
                    if matches!(sc.biome, Biome::OakForest | Biome::BirchGrove | Biome::AlpinePine)
                        && (22.0..=150.0).contains(&step_m)
                    {
                        dir_forest = dir_forest.max(1.0);
                    }
                }
                let dir_river = (river_hits * 0.65).min(1.6);
                let dir_water = (water_hits * 0.45).min(1.3);
                // Reward classic 3/4 cross-lighting (morning sun from East-Southeast ~(+0.85, +0.42))
                // so the opening valley, pines, birches & Matterhorn peak split into sunlit gold vs blue shadow!
                let sun_dot = (dx * 0.88 + dz * 0.47).abs();
                let cross_light = 1.0 - sun_dot;
                let view_score = dir_river * 6.5
                    + dir_water * 2.8
                    + dir_peak * 5.8
                    + dir_forest * 1.8
                    + cross_light * 3.2;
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

            let elev_bonus = 1.0 - ((hm - (WATER_LEVEL_METERS + 8.0)).abs() / 12.0);
            let wx_m = wx as f32 * VOXEL_SIZE;
            let wz_m = wz as f32 * VOXEL_SIZE;
            let dist_m = (wx_m * wx_m + wz_m * wz_m).sqrt();
            let dist_penalty = dist_m * 0.0025;
            let total = best_view_score + elev_bonus * 1.6 + river_bonus * 1.4
                + water_bonus * 0.6
                + mtn_bonus * 0.9
                - dist_penalty;

            if total > best_score {
                best_score = total;
                let yaw = exact_game::math::atan2(-best_dir.x, -best_dir.z);
                best = ScenicSpawn {
                    feet: Vec3::new(
                        (wx as f32 + 0.5) * VOXEL_SIZE,
                        (col.height + 1) as f32 * VOXEL_SIZE,
                        (wz as f32 + 0.5) * VOXEL_SIZE,
                    ),
                    yaw,
                    pitch: -0.05,
                };
            }
        }
    }

    best
}
