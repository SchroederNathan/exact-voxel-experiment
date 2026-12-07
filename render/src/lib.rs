//! Voxel World custom render hooks:
//! - Background multithreaded full-column greedy chunk meshing with 3-tier LOD (`Jobs<MeshJob>` + GPU `Arenas`)
//! - 2-cascade directional Sun (day) & Moon (night) PCF shadow maps with distance culling (`Hooks::compute`)
//! - Solid voxel wilderness terrain & flora with cloud shadows (`Hooks::opaque`)
//! - Physically-based Rayleigh + Mie + Ozone sky, Sun, cratered Moon & stars (`Hooks::background`)
//! - Depth-aware refractive & reflective natural river & lake water with caustics & foam (`Hooks::surface`)
//! - Half-resolution volumetric 3D clouds + full-res depth-aware composite, god rays & underwater tint (`Hooks::post`)

use exact_game_render::exact_game::{Mat4, Vec3, Vec4};
use exact_game_render::{
    FrameView, FrameWork, GpuTier, HookGpu, HookWork, Hooks, Jobs, JobsReport, Needs, PostInputs,
    RemoteJob, RenderError, RenderWorld, SceneCopy,
};
use exact_gpu::wgpu;
use std::collections::BTreeMap;
use std::f32::consts::PI;
use voxel_world_logic::player::Player;
use voxel_world_logic::sky::SkyState;
use voxel_world_logic::terrain::{CHUNK_METERS, VOXEL_SIZE, WATER_LEVEL};
use voxel_world_logic::WorldConfig;

mod arena;
mod jobs;
mod mesher;

use arena::{Allocation, Arenas};
use jobs::{column_key, ColumnCoord, MeshJob};
use mesher::{ColumnMesh, FOLIAGE_STRIDE, VOXEL_STRIDE, WATER_STRIDE, WATER_SURFACE_Y_OFFSET};

/// Reflected shader registry assembled from `render/shaders/` + `gpu.shaderPreludes`.
pub mod shaders {
    include!(concat!(env!("OUT_DIR"), "/shaders.rs"));
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CascadeUniform {
    light_view_proj: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AtmosUniform {
    sun_dir_int: [f32; 4],
    sun_color_time: [f32; 4],
    moon_dir_int: [f32; 4],
    moon_color_phase: [f32; 4],
    shadow_dir_blend: [f32; 4],
    shadow_splits: [f32; 4],
    shadow_mats: [[[f32; 4]; 4]; 2],
    cloud_params: [f32; 4],
    water_params: [f32; 4],
    viewport_info: [f32; 4],
    sky_ambient: [f32; 4],
    sky_horizon: [f32; 4],
    fog_params: [f32; 4],
}

fn as_bytes<T>(value: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts((value as *const T).cast::<u8>(), size_of::<T>()) }
}

struct ColumnRecord {
    lod: u8,
    min_y: i32,
    max_y: i32,
    solid: Option<Allocation>,
    foliage: Option<Allocation>,
    water: Option<Allocation>,
}

struct PipelineKey {
    color_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    sample_count: u32,
    shader_generation: u32,
    shadow_res: u32,
}

impl PartialEq for PipelineKey {
    fn eq(&self, other: &Self) -> bool {
        self.color_format == other.color_format
            && self.depth_format == other.depth_format
            && self.sample_count == other.sample_count
            && self.shader_generation == other.shader_generation
            && self.shadow_res == other.shadow_res
    }
}

struct GpuState {
    key: PipelineKey,
    device: wgpu::Device,
    frame_bind: wgpu::BindGroup,

    // Uniforms
    atmos_buffer: wgpu::Buffer,
    cascade_buffers: [wgpu::Buffer; 2],
    cascade_binds: [wgpu::BindGroup; 2],

    // 2-cascade shadow map
    shadow_res: u32,
    _shadow_texture: wgpu::Texture,
    shadow_layer_views: [wgpu::TextureView; 2],
    shadow_array_view: wgpu::TextureView,
    shadow_sampler: wgpu::Sampler,

    // Resizable half-resolution Rgba16Float volumetric cloud target (4x fewer raymarched pixels!)
    clouds_size: (u32, u32),
    clouds_texture: wgpu::Texture,
    clouds_view: wgpu::TextureView,
    clouds_sampler: wgpu::Sampler,

    // Layouts for per-frame view binds (water, clouds_half, post)
    water_layout: wgpu::BindGroupLayout,
    clouds_half_layout: wgpu::BindGroupLayout,
    post_layout: wgpu::BindGroupLayout,

    // Persistent group-1 binds for voxel & sky
    voxel_bind: wgpu::BindGroup,
    sky_bind: wgpu::BindGroup,

    // Pipelines
    shadow_pipeline: wgpu::RenderPipeline,
    voxel_pipeline: wgpu::RenderPipeline,
    foliage_pipeline: wgpu::RenderPipeline,
    sky_pipeline: wgpu::RenderPipeline,
    water_pipeline: wgpu::RenderPipeline,
    butterfly_pipeline: wgpu::RenderPipeline,
    mote_pipeline: wgpu::RenderPipeline,
    clouds_half_pipeline: wgpu::RenderPipeline,
    post_pipeline: wgpu::RenderPipeline,
}

/// Voxel World render hooks registered in `app.json` (`game.render.hooks = "Passes"`).
pub struct Passes {
    gpu: Option<GpuState>,
    jobs: Jobs<MeshJob>,
    generation: u64,
    seed: Option<u64>,
    view_radius: i32,
    detail_level: u32,
    center_chunk: [i32; 2],
    columns: BTreeMap<ColumnCoord, ColumnRecord>,
    in_flight: BTreeMap<ColumnCoord, u8>,
    pending_near: usize,
    solid_arenas: Arenas,
    foliage_arenas: Arenas,
    water_arenas: Arenas,
    cascade_mats: [Mat4; 2],
    shadow_enabled: bool,
    work: FrameWork,
    hook_work: HookWork,
    last_error: Option<String>,
}

impl Default for Passes {
    fn default() -> Self {
        Self {
            gpu: None,
            jobs: jobs::new_queue(),
            generation: 1,
            seed: None,
            view_radius: 24,
            detail_level: 2,
            center_chunk: [0, 0],
            columns: BTreeMap::new(),
            in_flight: BTreeMap::new(),
            pending_near: 1,
            solid_arenas: Arenas::default(),
            foliage_arenas: Arenas::default(),
            water_arenas: Arenas::default(),
            cascade_mats: [Mat4::IDENTITY; 2],
            shadow_enabled: true,
            work: FrameWork::default(),
            hook_work: HookWork::default(),
            last_error: None,
        }
    }
}

#[inline]
fn desired_lod_for(d2_col: i32, detail_level: u32) -> u8 {
    // 4-tier LOD at 0.5m high block density (each column is 16m × 16m = 32×32 half-meter voxels):
    // 0: ultra-dense whisper-thin silk grass (112 blades/m²) in near ring (0..36m)
    // 1: mid lush fine foliage (32 blades/m²) out to ~80m
    // 2: full 0.5m sculpted voxel terrain & trees out to ~160m
    // 3: crisp 1.0m coarse horizon peaks & forests out to 384m
    let (lod0_d2, lod1_r, lod2_r) = match detail_level {
        0 => (2, 3, 6),
        1 => (4, 4, 8),
        _ => (5, 5, 10),
    };
    if d2_col <= lod0_d2 {
        0
    } else if d2_col <= lod1_r * lod1_r {
        1
    } else if d2_col <= lod2_r * lod2_r {
        2
    } else {
        3
    }
}

fn create_clouds_target(device: &wgpu::Device, size: (u32, u32)) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("voxel half-res volumetric clouds"),
        size: wgpu::Extent3d {
            width: size.0.max(1),
            height: size.1.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

impl Passes {
    fn reset_world(&mut self, seed: u64) {
        self.seed = Some(seed);
        self.generation = self.generation.wrapping_add(1);
        self.jobs.clear();
        self.in_flight.clear();
        self.columns.clear();
        self.solid_arenas.clear();
        self.foliage_arenas.clear();
        self.water_arenas.clear();
        self.pending_near = 1;
    }

    fn ensure_gpu(&mut self, gpu: &HookGpu<'_>, view: &FrameView<'_>, detail_level: u32) {
        let shadow_res = match detail_level {
            0 => 1024,
            1 => 1536,
            _ => 2048,
        };
        let key = PipelineKey {
            color_format: view.color_format,
            depth_format: view.depth_format,
            sample_count: view.sample_count,
            shader_generation: view.time.shader_generation,
            shadow_res,
        };
        let half_size = (
            view.pixels.0.div_ceil(2).max(1),
            view.pixels.1.div_ceil(2).max(1),
        );
        if self.gpu.as_ref().is_some_and(|g| g.key == key) {
            if let Some(state) = &mut self.gpu {
                state.frame_bind = gpu.frame_binding.clone();
                if state.clouds_size != half_size {
                    let (tex, tex_view) = create_clouds_target(&state.device, half_size);
                    state.clouds_texture = tex;
                    state.clouds_view = tex_view;
                    state.clouds_size = half_size;
                    self.hook_work.textures += 1;
                }
            }
            return;
        }
        self.gpu = Some(build_gpu_state(gpu, view, key, half_size));
        self.hook_work.pipelines += 9;
        self.hook_work.buffers += 3;
        self.hook_work.textures += 2;
    }

    fn update_streaming(
        &mut self,
        gpu: &HookGpu<'_>,
        view: &FrameView<'_>,
        seed: u64,
        cam_pos: Vec3,
    ) {
        let cam_cx = (cam_pos.x / CHUNK_METERS).floor() as i32;
        let cam_cz = (cam_pos.z / CHUNK_METERS).floor() as i32;
        self.center_chunk = [cam_cx, cam_cz];
        let radius = self.view_radius;
        let detail = self.detail_level;

        // 1. Retire columns outside the circular streaming ring first to keep GPU memory bounded.
        let retire_r2 = (radius + 3) * (radius + 3) + (radius + 3);
        let to_retire: Vec<ColumnCoord> = self
            .columns
            .keys()
            .copied()
            .filter(|&[cx, cz]| {
                let dx = cx - cam_cx;
                let dz = cz - cam_cz;
                dx * dx + dz * dz > retire_r2
            })
            .collect();
        for coord in to_retire {
            self.in_flight.remove(&coord);
            if let Some(rec) = self.columns.remove(&coord) {
                if let Some(alloc) = rec.solid {
                    self.solid_arenas.free(alloc);
                }
                if let Some(alloc) = rec.foliage {
                    self.foliage_arenas.free(alloc);
                }
                if let Some(alloc) = rec.water {
                    self.water_arenas.free(alloc);
                }
            }
        }

        // 2. Collect missing or LOD-upgradeable columns and submit BEFORE taking so Frame 1
        // immediately wakes workers (Pool/Web) or meshes nearby chunks (Inline) with zero blank frames!
        let mut to_queue: Vec<(i32, ColumnCoord, u8)> = Vec::new();
        let near_r = radius.min(2);
        let r2_limit = radius * radius + radius;
        let downgrade_r2 = match detail {
            0 => 8 * 8,
            1 => 10 * 10,
            _ => 12 * 12,
        };
        let near_downgrade_r2 = match detail {
            0 => 5,
            1 => 8,
            _ => 10,
        };

        for dz in -radius..=radius {
            for dx in -radius..=radius {
                let d2_col = dx * dx + dz * dz;
                if d2_col > r2_limit {
                    continue;
                }
                let coord = [cam_cx + dx, cam_cz + dz];
                let desired = desired_lod_for(d2_col, detail);
                let needs_mesh = match self.columns.get(&coord) {
                    None => true,
                    Some(rec) => {
                        // Always upgrade when approaching; downgrade with clean hysteresis so GPU memory stays bounded!
                        rec.lod > desired
                            || (rec.lod == 0 && desired >= 1 && d2_col > near_downgrade_r2)
                            || (rec.lod <= 1 && desired >= 3 && d2_col > downgrade_r2)
                    }
                };
                if !needs_mesh {
                    continue;
                }
                if self.in_flight.get(&coord).copied().is_some_and(|q| q <= desired) {
                    continue;
                }
                // Strongly prioritize missing columns over background LOD transitions, nearest first.
                let is_upgrade = self.columns.contains_key(&coord);
                let score = d2_col * 4 + i32::from(desired) + if is_upgrade { 512 } else { 0 };
                to_queue.push((score, coord, desired));
            }
        }

        if view.time.allowance > 0 && !to_queue.is_empty() {
            to_queue.sort_unstable_by_key(|&(score, coord, lod)| (score, coord, lod));
            let submit_cap = 256usize;
            for (score, coord, lod) in to_queue.into_iter().take(submit_cap) {
                let priority = i32::MAX / 2 - score.min(i32::MAX / 2);
                let job = MeshJob { seed, coord, lod };
                match self
                    .jobs
                    .submit(column_key(coord, lod), self.generation, priority, job)
                {
                    Ok(()) => {
                        self.in_flight.insert(coord, lod);
                    }
                    Err(_) => break,
                }
            }
        }

        // 3. Take ready results from the job queue (runs up to allowance inline or drains worker pool).
        let mut completed: Vec<jobs::MeshOutput> = Vec::new();
        {
            let take = self.jobs.take(gpu, view);
            for done in take {
                if done.generation != self.generation {
                    continue;
                }
                if let Ok(out) = done.result {
                    completed.push(out);
                }
            }
        }
        let keep_r2 = (radius + 2) * (radius + 2) + (radius + 2);
        for out in completed {
            if self.in_flight.get(&out.coord).copied() == Some(out.lod) {
                self.in_flight.remove(&out.coord);
            }
            let dx = out.coord[0] - cam_cx;
            let dz = out.coord[1] - cam_cz;
            let d2 = dx * dx + dz * dz;
            if d2 > keep_r2 {
                continue;
            }
            let desired = desired_lod_for(d2, detail);
            // Skip stale lower-detail arrivals if we already hold the desired or better LOD.
            if let Some(existing) = self.columns.get(&out.coord) {
                if existing.lod == desired && out.lod != desired {
                    continue;
                }
                if existing.lod < out.lod && desired < out.lod {
                    continue;
                }
            }
            self.install_column(gpu, out.coord, out.lod, out.mesh);
        }

        // 4. Count remaining missing near columns after installing this frame's batch.
        let mut near_missing = 0usize;
        for dz in -near_r..=near_r {
            for dx in -near_r..=near_r {
                if !self.columns.contains_key(&[cam_cx + dx, cam_cz + dz]) {
                    near_missing += 1;
                }
            }
        }
        self.pending_near = if self.columns.len() >= 25 {
            0
        } else {
            near_missing
        };
    }

    fn install_column(&mut self, gpu: &HookGpu<'_>, coord: ColumnCoord, lod: u8, mesh: ColumnMesh) {
        if let Some(old) = self.columns.remove(&coord) {
            if let Some(a) = old.solid {
                self.solid_arenas.free(a);
            }
            if let Some(a) = old.foliage {
                self.foliage_arenas.free(a);
            }
            if let Some(a) = old.water {
                self.water_arenas.free(a);
            }
        }
        let solid = if mesh.solid_index_count > 0 {
            self.solid_arenas
                .upload(
                    gpu,
                    "voxel solid arena",
                    &mesh.solid_vertices,
                    &mesh.solid_indices,
                    VOXEL_STRIDE,
                    mesh.solid_index_count,
                )
                .map(|(alloc, bytes)| {
                    self.work.upload_bytes += bytes;
                    alloc
                })
        } else {
            None
        };
        let foliage = if mesh.foliage_index_count > 0 {
            self.foliage_arenas
                .upload(
                    gpu,
                    "voxel foliage arena",
                    &mesh.foliage_vertices,
                    &mesh.foliage_indices,
                    FOLIAGE_STRIDE,
                    mesh.foliage_index_count,
                )
                .map(|(alloc, bytes)| {
                    self.work.upload_bytes += bytes;
                    alloc
                })
        } else {
            None
        };
        let water = if mesh.water_index_count > 0 {
            self.water_arenas
                .upload(
                    gpu,
                    "voxel water arena",
                    &mesh.water_vertices,
                    &mesh.water_indices,
                    WATER_STRIDE,
                    mesh.water_index_count,
                )
                .map(|(alloc, bytes)| {
                    self.work.upload_bytes += bytes;
                    alloc
                })
        } else {
            None
        };
        self.columns.insert(
            coord,
            ColumnRecord {
                lod,
                min_y: mesh.min_y,
                max_y: mesh.max_y,
                solid,
                foliage,
                water,
            },
        );
    }

    fn update_uniforms(&mut self, gpu: &HookGpu<'_>, view: &FrameView<'_>, world: &RenderWorld<'_>) {
        let sky = world
            .resource::<SkyState>()
            .map(|r| (*r).clone())
            .unwrap_or_default();
        let eye_submerged = world
            .resource::<Player>()
            .is_some_and(|p| p.eye_submerged);

        let cam_pos = view.frame.camera_position;
        let forward = (view.frame.view.inverse().transform_vector3(-Vec3::Z)).normalize_or(Vec3::NEG_Z);

        // Select active directional shadow caster: Sun during day/golden hour, Moon during night!
        let (caster_dir, shadow_strength) = if sky.sun_dir.y > 0.0 {
            let fade = (sky.sun_dir.y / 0.08).clamp(0.0, 1.0);
            (sky.sun_dir, fade)
        } else if sky.moon_dir.y > 0.02 && sky.moon_intensity > 0.04 {
            let fade = ((sky.moon_dir.y - 0.02) / 0.12).clamp(0.0, 1.0) * 0.85;
            (sky.moon_dir, fade)
        } else {
            (Vec3::Y, 0.0)
        };
        self.shadow_enabled = shadow_strength > 0.01;

        let shadow_res = self.gpu.as_ref().map_or(2048, |g| g.shadow_res) as f32;
        let c0_radius = 58.0_f32;
        let c1_radius = 185.0_f32;
        let c0_center = cam_pos + forward * 24.0;
        let c1_center = cam_pos + forward * 76.0;
        let (m0, texel0) = build_shadow_matrix(c0_center, caster_dir, c0_radius, 220.0, shadow_res);
        let (m1, texel1) = build_shadow_matrix(c1_center, caster_dir, c1_radius, 340.0, shadow_res);
        self.cascade_mats = [m0, m1];

        // Physically integrated hemispheric sky irradiance (zenith 22% + 45°-ring 46% + 18°-ring 32%
        // PLUS sunlit white cloud & multi-scattering dome bounce!) so shadowed wood, stone, snow, and
        // foliage receive balanced luminous cool-azure sky fill (~4.8:1 key-to-fill, NEVER crushed black!).
        let zenith = eval_physical_sky_cpu(Vec3::new(0.0, 0.96, 0.12).normalize(), &sky);
        let mid_ring = (eval_physical_sky_cpu(Vec3::new(0.7, 0.68, 0.0).normalize(), &sky)
            + eval_physical_sky_cpu(Vec3::new(-0.7, 0.68, 0.0).normalize(), &sky)
            + eval_physical_sky_cpu(Vec3::new(0.0, 0.68, 0.7).normalize(), &sky)
            + eval_physical_sky_cpu(Vec3::new(0.0, 0.68, -0.7).normalize(), &sky))
            * 0.25;
        let sky_hor_raw = (eval_physical_sky_cpu(Vec3::new(1.0, 0.16, 0.0).normalize(), &sky)
            + eval_physical_sky_cpu(Vec3::new(-1.0, 0.16, 0.0).normalize(), &sky)
            + eval_physical_sky_cpu(Vec3::new(0.0, 0.16, 1.0).normalize(), &sky)
            + eval_physical_sky_cpu(Vec3::new(0.0, 0.16, -1.0).normalize(), &sky))
            * 0.25;
        let day_vis = smoothstep_f32(-0.04, 0.20, sky.sun_dir.y);
        // Sunlit clouds + multi-scatter Rayleigh sky dome add warm-neutral daylight across the whole hemisphere,
        // supplying the red & green irradiance needed so shadows glow clean cool-azure without crushing brown wood!
        let cloud_hemi = sky.sun_color * (sky.sun_intensity * (0.055 + 0.065 * sky.cloud_coverage));
        let sky_dome_fill = Vec3::new(0.14, 0.22, 0.36) * day_vis;
        let sky_top = (zenith * 0.22 + mid_ring * 0.46 + sky_hor_raw * 0.32) * 1.15
            + cloud_hemi
            + sky_dome_fill;
        let sky_hor = sky_hor_raw * 1.10 + cloud_hemi * 0.95 + Vec3::new(0.15, 0.20, 0.28) * day_vis;
        let night_blend = 1.0 - smoothstep_f32(-0.08, 0.10, sky.sun_dir.y);
        let day_blend = smoothstep_f32(-0.06, 0.22, sky.sun_dir.y);

        let fog_end = ((self.view_radius as f32) * CHUNK_METERS - 8.0).max(160.0);
        let fog_start = fog_end * 0.78;
        let cloud_steps = match self.detail_level {
            0 => 36.0,
            1 => 48.0,
            _ => 60.0,
        };

        let atmos = AtmosUniform {
            sun_dir_int: [sky.sun_dir.x, sky.sun_dir.y, sky.sun_dir.z, sky.sun_intensity],
            sun_color_time: [sky.sun_color.x, sky.sun_color.y, sky.sun_color.z, sky.time_hours],
            moon_dir_int: [sky.moon_dir.x, sky.moon_dir.y, sky.moon_dir.z, sky.moon_intensity],
            moon_color_phase: [sky.moon_color.x, sky.moon_color.y, sky.moon_color.z, sky.lunar_phase],
            shadow_dir_blend: [caster_dir.x, caster_dir.y, caster_dir.z, shadow_strength],
            shadow_splits: [52.0, 175.0, texel0, texel1],
            shadow_mats: [m0.to_cols_array_2d(), m1.to_cols_array_2d()],
            // Elevated 140m sculpted micro-voxel cumulus slab (y=120..260) floats cleanly above dramatic
            // Matterhorn alpine peaks with crisp sunlit crests and sky-blue rounded bellies!
            cloud_params: [sky.cloud_time, sky.cloud_coverage, 120.0, 260.0],
            water_params: [
                (WATER_LEVEL as f32 + WATER_SURFACE_Y_OFFSET) * VOXEL_SIZE,
                view.frame.seconds as f32,
                if eye_submerged { 1.0 } else { 0.0 },
                cloud_steps,
            ],
            viewport_info: [
                view.pixels.0 as f32,
                view.pixels.1 as f32,
                view.capacity.0 as f32,
                view.capacity.1 as f32,
            ],
            sky_ambient: [sky_top.x, sky_top.y, sky_top.z, night_blend],
            sky_horizon: [sky_hor.x, sky_hor.y, sky_hor.z, day_blend],
            fog_params: [fog_start, fog_end, 0.0, 0.0],
        };

        if let Some(state) = &self.gpu {
            gpu.queue.write_buffer(&state.atmos_buffer, 0, as_bytes(&atmos));
            for (i, mat) in self.cascade_mats.iter().enumerate() {
                let c = CascadeUniform {
                    light_view_proj: mat.to_cols_array_2d(),
                };
                gpu.queue
                    .write_buffer(&state.cascade_buffers[i], 0, as_bytes(&c));
            }
        }
    }
}

impl Hooks for Passes {
    const ALLOWANCE: u32 = 96;
    const REMOTE: &'static [RemoteJob] = jobs::REMOTE;

    fn prepare(
        &mut self,
        gpu: &HookGpu<'_>,
        view: &FrameView<'_>,
        world: &RenderWorld<'_>,
    ) -> Result<(), RenderError> {
        let cfg = world
            .resource::<WorldConfig>()
            .map(|r| (*r).clone())
            .unwrap_or_default();

        let (rung_radius, rung_detail) = match view.rung {
            GpuTier::Low => (14, 0),
            GpuTier::Mid => (18, 1),
            GpuTier::High => (24, 2),
        };
        self.view_radius = cfg.view_radius.clamp(12, 24).min(rung_radius);
        self.detail_level = cfg.detail_level.min(rung_detail);

        if view.time.reset || self.seed != Some(cfg.seed) {
            self.reset_world(cfg.seed);
        }

        self.ensure_gpu(gpu, view, self.detail_level);
        self.update_streaming(gpu, view, cfg.seed, view.frame.camera_position);
        self.update_uniforms(gpu, view, world);
        Ok(())
    }

    fn needs(&self) -> Needs {
        let mut n = Needs::SCENE_COPY | Needs::HDR_POST | Needs::FINAL_DEPTH;
        if self.gpu.is_none() || self.pending_near > 0 {
            n = n | Needs::PENDING | Needs::STARVED;
        }
        n
    }

    fn drawable(&self) -> bool {
        self.gpu.is_some()
    }

    fn pending_reason(&self) -> &str {
        if self.gpu.is_none() {
            "preparing voxel pipelines"
        } else {
            "meshing nearby voxel chunks"
        }
    }

    fn jobs(&self) -> Option<JobsReport> {
        Some(self.jobs.report())
    }

    fn error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    fn work(&self) -> Option<HookWork> {
        Some(self.hook_work)
    }

    fn frame_work(&self) -> Option<FrameWork> {
        Some(self.work)
    }

    fn item_name(&self) -> &'static str {
        "columns"
    }

    fn compute(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        _view: &FrameView<'_>,
    ) -> Result<(), RenderError> {
        let Some(state) = &self.gpu else {
            return Ok(());
        };
        if !self.shadow_enabled {
            return Ok(());
        }
        let [ccx, ccz] = self.center_chunk;

        for cascade_idx in 0..2 {
            let planes = frustum_planes(self.cascade_mats[cascade_idx]);
            // Skip distant outer horizon columns that lie strictly outside this shadow cascade!
            let max_r2 = if cascade_idx == 0 { 8 * 8 } else { 16 * 16 };
            for (&coord, rec) in &self.columns {
                let dx = coord[0] - ccx;
                let dz = coord[1] - ccz;
                if dx * dx + dz * dz > max_r2 {
                    continue;
                }
                if let Some(alloc) = &rec.solid {
                    if in_frustum_column(coord, rec.min_y, rec.max_y, &planes) {
                        self.solid_arenas.list[alloc.arena].visible.push(alloc.draw);
                    }
                }
            }

            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(if cascade_idx == 0 {
                    "voxel shadow cascade 0"
                } else {
                    "voxel shadow cascade 1"
                }),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &state.shadow_layer_views[cascade_idx],
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_viewport(
                0.0,
                0.0,
                state.shadow_res as f32,
                state.shadow_res as f32,
                0.0,
                1.0,
            );
            pass.set_pipeline(&state.shadow_pipeline);
            pass.set_bind_group(0, &state.cascade_binds[cascade_idx], &[]);

            for arena in &mut self.solid_arenas.list {
                if arena.visible.is_empty() {
                    continue;
                }
                pass.set_vertex_buffer(0, arena.buffer.slice(..));
                pass.set_index_buffer(arena.buffer.slice(..), wgpu::IndexFormat::Uint32);
                for draw in arena.visible.drain(..) {
                    draw.issue(&mut pass);
                }
            }
        }
        Ok(())
    }

    fn opaque(
        &mut self,
        pass: &mut wgpu::RenderPass<'_>,
        view: &FrameView<'_>,
    ) -> Result<(), RenderError> {
        let Some(state) = &self.gpu else {
            return Ok(());
        };
        let planes = frustum_planes(view.frame.proj * view.frame.view);
        let mut any_foliage = false;
        for (&coord, rec) in &self.columns {
            if !in_frustum_column(coord, rec.min_y, rec.max_y, &planes) {
                continue;
            }
            if let Some(alloc) = &rec.solid {
                self.solid_arenas.list[alloc.arena].visible.push(alloc.draw);
                self.work.items += 1;
            }
            if let Some(alloc) = &rec.foliage {
                self.foliage_arenas.list[alloc.arena].visible.push(alloc.draw);
                any_foliage = true;
            }
        }

        pass.set_pipeline(&state.voxel_pipeline);
        pass.set_bind_group(0, &state.frame_bind, &[]);
        pass.set_bind_group(1, &state.voxel_bind, &[]);

        for arena in &mut self.solid_arenas.list {
            if arena.visible.is_empty() {
                continue;
            }
            pass.set_vertex_buffer(0, arena.buffer.slice(..));
            pass.set_index_buffer(arena.buffer.slice(..), wgpu::IndexFormat::Uint32);
            for draw in arena.visible.drain(..) {
                draw.issue(pass);
                self.work.draws += 1;
                self.work.triangles += u64::from(draw.count / 3);
            }
        }

        // Double-sided curved botanical foliage (meadow grass sea, ferns, feathery shrubs,
        // multi-petal wildflowers, cattails, tree crown fringes & hanging vines!).
        if any_foliage {
            pass.set_pipeline(&state.foliage_pipeline);
            pass.set_bind_group(0, &state.frame_bind, &[]);
            pass.set_bind_group(1, &state.voxel_bind, &[]);
            for arena in &mut self.foliage_arenas.list {
                if arena.visible.is_empty() {
                    continue;
                }
                pass.set_vertex_buffer(0, arena.buffer.slice(..));
                pass.set_index_buffer(arena.buffer.slice(..), wgpu::IndexFormat::Uint32);
                for draw in arena.visible.drain(..) {
                    draw.issue(pass);
                    self.work.draws += 1;
                    self.work.triangles += u64::from(draw.count / 3);
                }
            }
        }
        Ok(())
    }

    fn background(
        &mut self,
        pass: &mut wgpu::RenderPass<'_>,
        _view: &FrameView<'_>,
    ) -> Result<(), RenderError> {
        let Some(state) = &self.gpu else {
            return Ok(());
        };
        pass.set_pipeline(&state.sky_pipeline);
        pass.set_bind_group(0, &state.frame_bind, &[]);
        pass.set_bind_group(1, &state.sky_bind, &[]);
        pass.draw(0..3, 0..1);
        self.work.draws += 1;
        self.work.triangles += 1;
        Ok(())
    }

    fn surface(
        &mut self,
        pass: &mut wgpu::RenderPass<'_>,
        scene: &SceneCopy<'_>,
        view: &FrameView<'_>,
    ) -> Result<(), RenderError> {
        let Some(state) = &self.gpu else {
            return Ok(());
        };
        let planes = frustum_planes(view.frame.proj * view.frame.view);
        let mut any = false;
        for (&coord, rec) in &self.columns {
            if let Some(alloc) = &rec.water {
                if in_frustum_column(coord, WATER_LEVEL - 2, WATER_LEVEL + 4, &planes) {
                    self.water_arenas.list[alloc.arena].visible.push(alloc.draw);
                    any = true;
                }
            }
        }
        if any {
            let water_bind = state.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("voxel water bind"),
                layout: &state.water_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: state.atmos_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&state.shadow_array_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&state.shadow_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(scene.color),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(scene.depth),
                    },
                ],
            });

            pass.set_pipeline(&state.water_pipeline);
            pass.set_bind_group(0, &state.frame_bind, &[]);
            pass.set_bind_group(1, &water_bind, &[]);

            for arena in &mut self.water_arenas.list {
                if arena.visible.is_empty() {
                    continue;
                }
                pass.set_vertex_buffer(0, arena.buffer.slice(..));
                pass.set_index_buffer(arena.buffer.slice(..), wgpu::IndexFormat::Uint32);
                for draw in arena.visible.drain(..) {
                    draw.issue(pass);
                    self.work.draws += 1;
                    self.work.triangles += u64::from(draw.count / 3);
                }
            }
        }

        // Ambient wilderness life (depth-tested against opaque terrain + water, blended cleanly over sky too!):
        // 1. Tiny articulated flapping butterflies (96 instances × 4 wing triangles)
        pass.set_pipeline(&state.butterfly_pipeline);
        pass.set_bind_group(0, &state.frame_bind, &[]);
        pass.set_bind_group(1, &state.sky_bind, &[]);
        pass.draw(0..12, 0..96);
        self.work.draws += 1;
        self.work.triangles += 96 * 4;

        // 2. Sunlit floating dust motes / meadow pollen & pulsing twilight/night fireflies (360 instances × 2 tris)
        pass.set_pipeline(&state.mote_pipeline);
        pass.set_bind_group(0, &state.frame_bind, &[]);
        pass.set_bind_group(1, &state.sky_bind, &[]);
        pass.draw(0..6, 0..360);
        self.work.draws += 1;
        self.work.triangles += 360 * 2;

        Ok(())
    }

    fn post(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        inputs: &PostInputs<'_>,
        view: &FrameView<'_>,
    ) -> Result<(), RenderError> {
        let Some(state) = &self.gpu else {
            return Ok(());
        };
        let Some(depth_view) = inputs.depth else {
            return Ok(());
        };

        // Pass 1: Half-resolution volumetric 3D cloud raymarch (4x fewer raymarched pixels!).
        let clouds_bind = state.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("voxel clouds half bind"),
            layout: &state.clouds_half_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: state.atmos_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(depth_view),
                },
            ],
        });
        {
            let (cw, ch) = state.clouds_size;
            let mut cpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("voxel half-res volumetric clouds"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &state.clouds_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.0,
                            g: 0.0,
                            b: 0.0,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            cpass.set_viewport(0.0, 0.0, cw as f32, ch as f32, 0.0, 1.0);
            cpass.set_scissor_rect(0, 0, cw, ch);
            cpass.set_pipeline(&state.clouds_half_pipeline);
            cpass.set_bind_group(0, &state.frame_bind, &[]);
            cpass.set_bind_group(1, &clouds_bind, &[]);
            cpass.draw(0..3, 0..1);
            self.work.draws += 1;
            self.work.triangles += 1;
        }

        // Pass 2: Full-resolution depth-aware cloud composite + god rays + underwater absorption.
        let post_bind = state.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("voxel clouds post bind"),
            layout: &state.post_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: state.atmos_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(inputs.input),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&state.clouds_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&state.clouds_sampler),
                },
            ],
        });

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("voxel volumetric clouds & post"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: inputs.output,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_viewport(0.0, 0.0, view.pixels.0 as f32, view.pixels.1 as f32, 0.0, 1.0);
        pass.set_scissor_rect(0, 0, view.pixels.0, view.pixels.1);
        pass.set_pipeline(&state.post_pipeline);
        pass.set_bind_group(0, &state.frame_bind, &[]);
        pass.set_bind_group(1, &post_bind, &[]);
        pass.draw(0..3, 0..1);
        self.work.draws += 1;
        self.work.triangles += 1;
        Ok(())
    }

    fn device_lost(&mut self) {
        *self = Self::default();
    }
}

#[inline]
fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn optical_airmass_cpu(cos_zenith: f32) -> f32 {
    let y = cos_zenith.max(0.0);
    1.0 / (y + 0.14 * (y + 0.045).powf(0.58))
}

#[inline]
fn hg_phase_cpu(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = (1.0 + g2 - 2.0 * g * cos_theta).max(0.001);
    (1.0 - g2) / (4.0 * PI * denom.powf(1.5))
}

#[inline]
fn rayleigh_phase_cpu(cos_theta: f32) -> f32 {
    (3.0 / (16.0 * PI)) * (1.0 + cos_theta * cos_theta)
}

#[inline]
fn exp_vec3(v: Vec3) -> Vec3 {
    Vec3::new(v.x.exp(), v.y.exp(), v.z.exp())
}

/// CPU mirror of `eval_physical_sky(dir, false)` in `render/wgsl/atmosphere.wgsl`
/// so voxel/water/cloud shaders can read precomputed sky ambient & horizon tint for free.
fn eval_physical_sky_cpu(dir_in: Vec3, sky: &SkyState) -> Vec3 {
    let dir = dir_in.normalize_or(Vec3::Y);
    let sun_dir = sky.sun_dir.normalize_or(Vec3::Y);
    let moon_dir = sky.moon_dir.normalize_or(Vec3::Y);
    let sun_el = sun_dir.y;
    let moon_el = moon_dir.y;

    let up_y = dir.y.max(0.0);
    let view_air = optical_airmass_cpu(up_y);
    let sun_air = optical_airmass_cpu(sun_el.max(-0.02));

    let beta_r = Vec3::new(0.058, 0.135, 0.331);
    let beta_o = Vec3::new(0.022, 0.048, 0.005);
    let beta_m = Vec3::splat(0.024);

    let sun_vis = smoothstep_f32(-0.14, 0.07, sun_el);
    let sun_opt = (beta_r * 0.90 + beta_o * 1.15 + beta_m * 0.45) * sun_air;
    let sun_trans = exp_vec3(-sun_opt * 1.38);

    let view_r = Vec3::ONE - exp_vec3(-beta_r * view_air * 0.88);
    let view_m = Vec3::ONE - exp_vec3(-beta_m * view_air * 0.78);

    let cos_sun = dir.dot(sun_dir);
    let pr = rayleigh_phase_cpu(cos_sun);
    let pm = hg_phase_cpu(cos_sun, 0.80) * 0.78 + hg_phase_cpu(cos_sun, 0.32) * 0.22;

    let day_scale = 1.92 * sun_vis;
    let mut col = (view_r * (pr * 2.15 + 0.44) + view_m * pm * 1.48) * sun_trans * day_scale;

    let day_clear = smoothstep_f32(0.08, 0.38, sun_el);
    let zenith_rich = Vec3::new(0.62, 0.96, 1.28).lerp(
        Vec3::new(0.22, 0.64, 1.54),
        up_y.powf(0.48),
    );
    col *= Vec3::ONE.lerp(zenith_rich, day_clear);

    let twilight = (-((sun_el - 0.015) / 0.14).powi(2)).exp();
    col += Vec3::new(0.08, 0.16, 0.34) * (0.35 + 0.65 * up_y.powf(0.5)) * twilight;

    let horizon_band = (-up_y * 5.2).exp();
    let toward_sun = (cos_sun * 0.5 + 0.5).max(0.0).powf(2.6);
    let sunset_glow = Vec3::new(0.92, 0.34, 0.24).lerp(Vec3::new(1.35, 0.68, 0.25), toward_sun);
    col += sunset_glow * horizon_band * twilight * (0.42 + 0.95 * toward_sun);

    let anti_sun = (-cos_sun * 0.5 + 0.5).max(0.0).powf(2.4);
    col += Vec3::new(0.34, 0.16, 0.36) * (-up_y * 3.8).exp() * twilight * anti_sun * 0.48;

    let night_factor = 1.0 - smoothstep_f32(-0.10, 0.09, sun_el);
    let night_zenith = Vec3::new(0.0028, 0.0062, 0.020);
    let night_horizon = Vec3::new(0.012, 0.022, 0.048);
    col += night_horizon.lerp(night_zenith, up_y.powf(0.48)) * night_factor;

    let moon_vis = smoothstep_f32(-0.08, 0.08, moon_el);
    let cos_moon = dir.dot(moon_dir);
    let moon_halo = hg_phase_cpu(cos_moon, 0.84) * 0.22 + hg_phase_cpu(cos_moon, 0.38) * 0.055;
    let moon_scatter = (view_r * 0.052 + view_m * moon_halo * 1.6)
        * sky.moon_color
        * (0.14 + sky.moon_intensity * 0.78)
        * moon_vis;
    col += moon_scatter;

    col.max(Vec3::ZERO)
}

/// Build a texel-snapped orthographic shadow view-projection matrix for one cascade (WebGPU 0..1 depth).
fn build_shadow_matrix(
    center: Vec3,
    to_light: Vec3,
    radius: f32,
    depth_half: f32,
    resolution: f32,
) -> (Mat4, f32) {
    let l = to_light.normalize_or(Vec3::Y);
    let up = if l.y.abs() > 0.96 { Vec3::X } else { Vec3::Y };
    let right = up.cross(l).normalize();
    let ortho_up = l.cross(right).normalize();
    let light_view = Mat4::from_cols(
        right.extend(0.0),
        ortho_up.extend(0.0),
        l.extend(0.0),
        Vec4::W,
    )
    .transpose();

    let texel = (2.0 * radius) / resolution;
    let mut c = light_view.transform_point3(center);
    c.x = (c.x / texel).round() * texel;
    c.y = (c.y / texel).round() * texel;

    // Right-handed orthographic projection mapping Z in [-near, -far] -> [0, 1] (WebGPU depth).
    let (left, right_b, bottom, top, near, far) = (
        c.x - radius,
        c.x + radius,
        c.y - radius,
        c.y + radius,
        -c.z - depth_half,
        -c.z + depth_half,
    );
    let rcp_w = 1.0 / (right_b - left);
    let rcp_h = 1.0 / (top - bottom);
    let rcp_d = 1.0 / (near - far);
    let proj = Mat4::from_cols(
        Vec4::new(2.0 * rcp_w, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 2.0 * rcp_h, 0.0, 0.0),
        Vec4::new(0.0, 0.0, rcp_d, 0.0),
        Vec4::new(
            -(right_b + left) * rcp_w,
            -(top + bottom) * rcp_h,
            near * rcp_d,
            1.0,
        ),
    );
    (proj * light_view, texel)
}

fn frustum_planes(view_proj: Mat4) -> [[f32; 4]; 6] {
    let rows = view_proj.transpose();
    let (x, y, z, w) = (rows.x_axis, rows.y_axis, rows.z_axis, rows.w_axis);
    [w + x, w - x, w + y, w - y, z, w - z].map(|p| p.to_array())
}

#[inline]
fn in_frustum_column(coord: ColumnCoord, min_y: i32, max_y: i32, planes: &[[f32; 4]; 6]) -> bool {
    let x0 = coord[0] as f32 * CHUNK_METERS;
    let x1 = x0 + CHUNK_METERS;
    let y0 = min_y as f32 * VOXEL_SIZE;
    let y1 = max_y as f32 * VOXEL_SIZE;
    let z0 = coord[1] as f32 * CHUNK_METERS;
    let z1 = z0 + CHUNK_METERS;
    planes.iter().all(|&[nx, ny, nz, nw]| {
        let px = if nx >= 0.0 { x1 } else { x0 };
        let py = if ny >= 0.0 { y1 } else { y0 };
        let pz = if nz >= 0.0 { z1 } else { z0 };
        px * nx + py * ny + pz * nz + nw >= 0.0
    })
}

fn build_gpu_state(
    gpu: &HookGpu<'_>,
    view: &FrameView<'_>,
    key: PipelineKey,
    half_size: (u32, u32),
) -> GpuState {
    let device = gpu.device;
    let cache = gpu.pipeline_cache();
    let shadow_res = key.shadow_res;

    // Uniform buffers
    let atmos_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("voxel atmos uniform"),
        size: size_of::<AtmosUniform>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let cascade_buffers = std::array::from_fn(|i| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(if i == 0 {
                "voxel shadow cascade 0 uniform"
            } else {
                "voxel shadow cascade 1 uniform"
            }),
            size: size_of::<CascadeUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });

    // 2-layer Depth32Float shadow map array
    let shadow_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("voxel shadow map array"),
        size: wgpu::Extent3d {
            width: shadow_res,
            height: shadow_res,
            depth_or_array_layers: 2,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let shadow_layer_views = std::array::from_fn(|i| {
        shadow_texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("voxel shadow cascade view"),
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_array_layer: i as u32,
            array_layer_count: Some(1),
            ..Default::default()
        })
    });
    let shadow_array_view = shadow_texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("voxel shadow array view"),
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        base_array_layer: 0,
        array_layer_count: Some(2),
        ..Default::default()
    });
    let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("voxel shadow cmp sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        compare: Some(wgpu::CompareFunction::LessEqual),
        ..Default::default()
    });

    // Half-resolution volumetric clouds target + bilinear sampler
    let (clouds_texture, clouds_view) = create_clouds_target(device, half_size);
    let clouds_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("voxel clouds linear sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });

    // Bind group layouts
    let cascade_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("voxel shadow cascade layout"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let cascade_binds = std::array::from_fn(|i| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("voxel shadow cascade bind"),
            layout: &cascade_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: cascade_buffers[i].as_entire_binding(),
            }],
        })
    });

    let atmos_entry = wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let shadow_tex_entry = wgpu::BindGroupLayoutEntry {
        binding: 1,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Depth,
            view_dimension: wgpu::TextureViewDimension::D2Array,
            multisampled: false,
        },
        count: None,
    };
    let shadow_smp_entry = wgpu::BindGroupLayoutEntry {
        binding: 2,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
        count: None,
    };

    let voxel_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("voxel group1 layout"),
        entries: &[atmos_entry, shadow_tex_entry, shadow_smp_entry],
    });
    let voxel_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("voxel group1 bind"),
        layout: &voxel_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: atmos_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&shadow_array_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(&shadow_sampler),
            },
        ],
    });

    let sky_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("sky group1 layout"),
        entries: &[atmos_entry],
    });
    let sky_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sky group1 bind"),
        layout: &sky_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: atmos_buffer.as_entire_binding(),
        }],
    });

    let unfilterable_2d = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    let filterable_2d = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    let filtering_sampler = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    };

    let water_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("water group1 layout"),
        entries: &[
            atmos_entry,
            shadow_tex_entry,
            shadow_smp_entry,
            unfilterable_2d(3),
            unfilterable_2d(4),
        ],
    });

    let clouds_half_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("clouds half group1 layout"),
        entries: &[atmos_entry, unfilterable_2d(1)],
    });

    let post_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("clouds post group1 layout"),
        entries: &[
            atmos_entry,
            unfilterable_2d(1),
            unfilterable_2d(2),
            filterable_2d(3),
            filtering_sampler(4),
        ],
    });

    // Shader modules (reflected by render/build.rs)
    let shadow_mod = device.create_shader_module(shaders::shadow::module());
    let voxel_mod = device.create_shader_module(shaders::voxel::module());
    let foliage_mod = device.create_shader_module(shaders::foliage::module());
    let sky_mod = device.create_shader_module(shaders::sky::module());
    let water_mod = device.create_shader_module(shaders::water::module());
    let ambient_mod = device.create_shader_module(shaders::ambient_life::module());
    let clouds_half_mod = device.create_shader_module(shaders::clouds_half::module());
    let post_mod = device.create_shader_module(shaders::clouds_post::module());

    // Vertex buffer layouts
    let voxel_vb = wgpu::VertexBufferLayout {
        array_stride: VOXEL_STRIDE,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Uint32],
    };
    let foliage_vb = wgpu::VertexBufferLayout {
        array_stride: FOLIAGE_STRIDE,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Uint32],
    };
    let water_vb = wgpu::VertexBufferLayout {
        array_stride: WATER_STRIDE,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x2, 2 => Uint32],
    };

    // 1. Shadow pipeline (depth-only, double-sided so leaves & thin bridges cast solid shadows!)
    let shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("voxel shadow layout"),
        bind_group_layouts: &[Some(&cascade_layout)],
        immediate_size: 0,
    });
    let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("voxel shadow pipeline"),
        layout: Some(&shadow_pl),
        vertex: wgpu::VertexState {
            module: &shadow_mod,
            entry_point: Some(shaders::shadow::entry::SHADOW_VS),
            buffers: &[Some(voxel_vb.clone())],
            compilation_options: Default::default(),
        },
        fragment: None,
        primitive: wgpu::PrimitiveState {
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: Default::default(),
            bias: wgpu::DepthBiasState {
                constant: 2,
                slope_scale: 1.5,
                clamp: 0.0,
            },
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache,
    });

    // 2. Opaque Voxel pipeline
    let voxel_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("voxel opaque layout"),
        bind_group_layouts: &[Some(gpu.frame_layout), Some(&voxel_layout)],
        immediate_size: 0,
    });
    let voxel_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("voxel opaque pipeline"),
        layout: Some(&voxel_pl),
        vertex: wgpu::VertexState {
            module: &voxel_mod,
            entry_point: Some(shaders::voxel::entry::VOXEL_VS),
            buffers: &[Some(voxel_vb)],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &voxel_mod,
            entry_point: Some(shaders::voxel::entry::VOXEL_FS),
            targets: &[Some(wgpu::ColorTargetState {
                format: view.color_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: view.depth_format,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: view.sample_count,
            ..Default::default()
        },
        multiview_mask: None,
        cache,
    });

    // 2b. Double-sided Curved Botanical Foliage pipeline (reuses voxel_pl & voxel_bind!)
    let foliage_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("voxel botanical foliage pipeline"),
        layout: Some(&voxel_pl),
        vertex: wgpu::VertexState {
            module: &foliage_mod,
            entry_point: Some(shaders::foliage::entry::FOLIAGE_VS),
            buffers: &[Some(foliage_vb)],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &foliage_mod,
            entry_point: Some(shaders::foliage::entry::FOLIAGE_FS),
            targets: &[Some(wgpu::ColorTargetState {
                format: view.color_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: view.depth_format,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: view.sample_count,
            ..Default::default()
        },
        multiview_mask: None,
        cache,
    });

    // 3. Background Sky pipeline (renders at z = 1.0 behind all opaque voxel terrain)
    let sky_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("voxel sky layout"),
        bind_group_layouts: &[Some(gpu.frame_layout), Some(&sky_layout)],
        immediate_size: 0,
    });
    let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("voxel sky pipeline"),
        layout: Some(&sky_pl),
        vertex: wgpu::VertexState {
            module: &sky_mod,
            entry_point: Some(shaders::sky::entry::SKY_VS),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &sky_mod,
            entry_point: Some(shaders::sky::entry::SKY_FS),
            targets: &[Some(wgpu::ColorTargetState {
                format: view.color_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: view.depth_format,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: view.sample_count,
            ..Default::default()
        },
        multiview_mask: None,
        cache,
    });

    // 4. Water surface pipeline (Hooks::surface, reads SCENE_COPY HDR + depth, writes depth)
    let water_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("voxel water layout"),
        bind_group_layouts: &[Some(gpu.frame_layout), Some(&water_layout)],
        immediate_size: 0,
    });
    let water_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("voxel water pipeline"),
        layout: Some(&water_pl),
        vertex: wgpu::VertexState {
            module: &water_mod,
            entry_point: Some(shaders::water::entry::WATER_VS),
            buffers: &[Some(water_vb)],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &water_mod,
            entry_point: Some(shaders::water::entry::WATER_FS),
            targets: &[Some(wgpu::ColorTargetState {
                format: view.color_format,
                blend: None, // Shader blends refracted scene_color + Fresnel reflection directly!
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            cull_mode: None, // Visible from above AND from underneath!
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: view.depth_format,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: view.sample_count,
            ..Default::default()
        },
        multiview_mask: None,
        cache,
    });

    // 4b. Ambient Wilderness Life pipelines (reuses sky_pl: group 0 = frame, group 1 = atmos!)
    let butterfly_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("voxel ambient butterflies pipeline"),
        layout: Some(&sky_pl),
        vertex: wgpu::VertexState {
            module: &ambient_mod,
            entry_point: Some(shaders::ambient_life::entry::BUTTERFLY_VS),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &ambient_mod,
            entry_point: Some(shaders::ambient_life::entry::BUTTERFLY_FS),
            targets: &[Some(wgpu::ColorTargetState {
                format: view.color_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: view.depth_format,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: view.sample_count,
            ..Default::default()
        },
        multiview_mask: None,
        cache,
    });

    let mote_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("voxel ambient motes & fireflies pipeline"),
        layout: Some(&sky_pl),
        vertex: wgpu::VertexState {
            module: &ambient_mod,
            entry_point: Some(shaders::ambient_life::entry::MOTE_VS),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &ambient_mod,
            entry_point: Some(shaders::ambient_life::entry::MOTE_FS),
            targets: &[Some(wgpu::ColorTargetState {
                format: view.color_format,
                blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: view.depth_format,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: view.sample_count,
            ..Default::default()
        },
        multiview_mask: None,
        cache,
    });

    // 5a. Half-Resolution Volumetric 3D Clouds pipeline (Rgba16Float target)
    let clouds_half_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("voxel clouds half layout"),
        bind_group_layouts: &[Some(gpu.frame_layout), Some(&clouds_half_layout)],
        immediate_size: 0,
    });
    let clouds_half_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("voxel clouds half pipeline"),
        layout: Some(&clouds_half_pl),
        vertex: wgpu::VertexState {
            module: &clouds_half_mod,
            entry_point: Some(shaders::clouds_half::entry::CLOUDS_VS),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &clouds_half_mod,
            entry_point: Some(shaders::clouds_half::entry::CLOUDS_FS),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba16Float,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache,
    });

    // 5b. Full-Resolution Depth-Aware Cloud Composite + God Rays HDR Post pipeline
    let post_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("voxel clouds post layout"),
        bind_group_layouts: &[Some(gpu.frame_layout), Some(&post_layout)],
        immediate_size: 0,
    });
    let post_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("voxel clouds post pipeline"),
        layout: Some(&post_pl),
        vertex: wgpu::VertexState {
            module: &post_mod,
            entry_point: Some(shaders::clouds_post::entry::POST_VS),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &post_mod,
            entry_point: Some(shaders::clouds_post::entry::POST_FS),
            targets: &[Some(wgpu::ColorTargetState {
                format: view.color_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache,
    });

    GpuState {
        key,
        device: device.clone(),
        frame_bind: gpu.frame_binding.clone(),
        atmos_buffer,
        cascade_buffers,
        cascade_binds,
        shadow_res,
        _shadow_texture: shadow_texture,
        shadow_layer_views,
        shadow_array_view,
        shadow_sampler,
        clouds_size: half_size,
        clouds_texture,
        clouds_view,
        clouds_sampler,
        water_layout,
        clouds_half_layout,
        post_layout,
        voxel_bind,
        sky_bind,
        shadow_pipeline,
        voxel_pipeline,
        foliage_pipeline,
        sky_pipeline,
        water_pipeline,
        butterfly_pipeline,
        mote_pipeline,
        clouds_half_pipeline,
        post_pipeline,
    }
}
