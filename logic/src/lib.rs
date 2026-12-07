//! Voxel World — deterministic simulation, procedural terrain, astronomy, and first-person movement.

use exact_game::*;

pub mod player;
pub mod sky;
pub mod terrain;

use player::{Player, LOOK_SENSITIVITY, PITCH_LIMIT};
use sky::SkyState;
use terrain::{find_scenic_spawn, seed_from_text, WATER_LEVEL_METERS};

/// Arguments bound from `app.contract`'s `canvas surface=world(...)`.
#[derive(Clone, Debug, PartialEq, Args)]
pub struct Options {
    /// Human-readable world seed (word or number); changing it generates a new world live!
    pub seed: String,
    /// Quality tier override ("auto", "low", "mid", "high").
    pub quality: String,
    /// False on the Start / Seed Explorer screen (live aerial orbit preview); true in first-person!
    #[live]
    pub explore: bool,
    #[live]
    pub paused: bool,
    #[restart]
    pub restart: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            seed: "sunlit-river".into(),
            quality: "auto".into(),
            explore: false,
            paused: false,
            restart: false,
        }
    }
}

/// Read-only world config resource shared with `voxel-world-render` via `RenderWorld`.
#[derive(Clone, Debug, Default, PartialEq, Resource)]
pub struct WorldConfig {
    pub seed: u64,
    pub seed_label: String,
    pub explore: bool,
    /// Streaming chunk radius around camera (in 16-block columns).
    pub view_radius: i32,
    /// 0 = low, 1 = mid, 2 = high (controls shadow res & cloud raymarch steps).
    pub detail_level: u32,
}

/// Optional deterministic scripted camera tour for automated showcases (never active during normal play).
#[derive(Clone, Debug, Default, PartialEq, Resource)]
pub struct TourState {
    pub active: String,
    pub elapsed: f32,
}

#[derive(Clone, Debug, Default, PartialEq, Resource)]
pub struct SaveContract {
    pub version: u32,
}

pub const SAVE_CONTRACT: u32 = 1;

#[derive(Clone, Debug, Default, PartialEq, Data)]
struct Hud {
    mode: String,
    biome: String,
    seed_label: String,
    x: i32,
    y: i32,
    z: i32,
    time_label: String,
    phase_label: String,
    time_hours: f32,
    day_speed: f32,
    cloud_coverage: f32,
    flying: bool,
    sprinting: bool,
    submerged: bool,
    explore: bool,
}

pub struct VoxelWorld;

impl Game for VoxelWorld {
    const ID: &'static str = "voxel-world";
    const HZ: u32 = 60;
    const SAMPLES: SceneSamples = SceneSamples::Four;
    type Args = Options;

    fn actions() -> Actions {
        Actions::new()
            .stick("move", Stick::wasd().or_arrows().or_pad(Pad::Left))
            .stick(
                "look",
                Stick::keys("KeyI", "KeyK", "KeyJ", "KeyL").or_pad(Pad::Right),
            )
            .button("jump", &["Space", "GamepadSouth"])
            .button("descend", &["KeyC", "ControlLeft", "GamepadEast"])
            .button("sprint", &["ShiftLeft", "ShiftRight", "GamepadL3"])
            .button("fly", &["KeyF", "GamepadNorth"])
            .button("time_back", &["BracketLeft"])
            .button("time_forward", &["BracketRight"])
            .button("time_speed", &["KeyT"])
    }

    fn quality(args: &Options) -> Quality {
        match args.quality.as_str() {
            "low" => Quality::Low,
            "mid" | "medium" => Quality::Mid,
            "high" => Quality::High,
            _ => Quality::Auto,
        }
    }

    fn restorable(saved: &World) -> Result<(), String> {
        match saved.try_resource::<SaveContract>().map(|c| c.version) {
            Some(SAVE_CONTRACT) => Ok(()),
            found => Err(format!(
                "save contract mismatch: found {:?}, expected {SAVE_CONTRACT}",
                found
            )),
        }
    }

    fn register(w: &mut World, _: &std::collections::BTreeMap<&str, Value>) {
        w.register_resource::<WorldConfig>();
        w.register_resource::<Player>();
        w.register_resource::<SkyState>();
        w.register_resource::<TourState>();
        w.register_resource::<SaveContract>();
    }

    fn setup(w: &mut World, args: &Options) {
        let seed_label = if args.seed.trim().is_empty() {
            "sunlit-river".to_owned()
        } else {
            args.seed.trim().to_owned()
        };
        let seed = seed_from_text(&seed_label);
        w.reseed(seed);

        let (view_radius, detail_level) = match args.quality.as_str() {
            "low" => (14, 0),
            "mid" | "medium" => (18, 1),
            _ => (24, 2),
        };

        let spawn = find_scenic_spawn(seed);
        let mut player = Player::from_spawn(spawn);
        let sky = SkyState::default();

        w.insert_resource(SaveContract {
            version: SAVE_CONTRACT,
        });
        w.insert_resource(WorldConfig {
            seed,
            seed_label,
            explore: args.explore,
            view_radius,
            detail_level,
        });
        w.insert_resource(TourState::default());
        w.insert_resource(sky.environment());

        let (cam_pos, cam_rot) = if args.explore {
            (player.eye_position(), player.camera_rotation())
        } else {
            player.preview_camera(seed, 0.0)
        };

        // Main first-person / preview camera with MouseLook for zero-latency pointer response.
        w.spawn_named(
            "camera",
            (
                Transform {
                    position: cam_pos,
                    rotation: cam_rot,
                    scale: Vec3::ONE,
                },
                Camera {
                    projection: Projection::Perspective,
                    fov_y_degrees: player.fov_degrees,
                    near: 0.15,
                    far: 960.0,
                    active: true,
                    shift: Vec2::ZERO,
                    ..Camera::default()
                },
                MouseLook {
                    yaw_per_point: -LOOK_SENSITIVITY,
                    pitch_per_point: -LOOK_SENSITIVITY,
                    pitch_limit: PITCH_LIMIT,
                },
            ),
        );

        // Primary sun directional light (engine shadows disabled because our custom 2-cascade voxel shadow pass handles both sun and moon!).
        w.spawn_named(
            "sun",
            (
                Transform::at(
                    sky.sun_dir.x * 100.0,
                    sky.sun_dir.y * 100.0,
                    sky.sun_dir.z * 100.0,
                )
                .looking_at(Vec3::ZERO, Vec3::Y),
                DirectionalLight {
                    color: sky.sun_color.to_array(),
                    illuminance: sky.sun_intensity * 3333.0,
                    shadows: false,
                },
            ),
        );

        // Secondary moon directional fill light.
        w.spawn_named(
            "moon",
            (
                Transform::at(
                    sky.moon_dir.x * 100.0,
                    sky.moon_dir.y * 100.0,
                    sky.moon_dir.z * 100.0,
                )
                .looking_at(Vec3::ZERO, Vec3::Y),
                DirectionalLight {
                    color: sky.moon_color.to_array(),
                    illuminance: sky.moon_intensity * 3333.0,
                    shadows: false,
                },
            ),
        );

        w.insert_resource(player);
        w.insert_resource(sky);
        publish_hud(w);
    }

    fn paused(args: &Options) -> bool {
        args.paused
    }

    fn tick(w: &mut World, input: &Input, args: &Options) {
        let dt = w.dt();

        // Detect transition from Seed Preview -> First-Person Explore!
        let entered_explore = {
            let mut cfg = w.resource_mut::<WorldConfig>();
            let was = cfg.explore;
            cfg.explore = args.explore;
            !was && args.explore
        };
        if entered_explore {
            w.resource_mut::<Player>().reset_to_spawn();
            w.resource_mut::<TourState>().active.clear();
        }

        // Handle UI & automation commands delivered via Contract `postMessage`.
        handle_messages(w, input.messages());

        // Keyboard time-of-day quick adjustments.
        {
            let mut sky = w.resource_mut::<SkyState>();
            if input.held("time_back") {
                let h = sky.time_hours;
                sky.set_time(h - dt * 3.5);
            }
            if input.held("time_forward") {
                let h = sky.time_hours;
                sky.set_time(h + dt * 3.5);
            }
            if input.pressed("time_speed") {
                sky.day_speed = if sky.day_speed < 0.1 {
                    1.0
                } else if sky.day_speed < 4.0 {
                    8.0
                } else if sky.day_speed < 15.0 {
                    24.0
                } else {
                    0.0
                };
            }
            sky.step(dt);
        }

        // Sync Exact's Environment + DirectionalLights with our astronomical SkyState.
        let (env, sun_dir, sun_color, sun_int, moon_dir, moon_color, moon_int) = {
            let sky = w.resource::<SkyState>();
            (
                sky.environment(),
                sky.sun_dir,
                sky.sun_color,
                sky.sun_intensity,
                sky.moon_dir,
                sky.moon_color,
                sky.moon_intensity,
            )
        };
        *w.resource_mut::<Environment>() = env;
        if let Some(mut sun_t) = w.get_mut::<Transform>("sun") {
            *sun_t = Transform::at(sun_dir.x * 100.0, sun_dir.y * 100.0, sun_dir.z * 100.0)
                .looking_at(Vec3::ZERO, Vec3::Y);
        }
        if let Some(mut sun_l) = w.get_mut::<DirectionalLight>("sun") {
            sun_l.color = sun_color.to_array();
            sun_l.illuminance = sun_int * 3333.0;
        }
        if let Some(mut moon_t) = w.get_mut::<Transform>("moon") {
            *moon_t = Transform::at(moon_dir.x * 100.0, moon_dir.y * 100.0, moon_dir.z * 100.0)
                .looking_at(Vec3::ZERO, Vec3::Y);
        }
        if let Some(mut moon_l) = w.get_mut::<DirectionalLight>("moon") {
            moon_l.color = moon_color.to_array();
            moon_l.illuminance = moon_int * 3333.0;
        }

        // Step player or aerial preview camera.
        let seed = w.resource::<WorldConfig>().seed;
        let (cam_pos, cam_rot, fov) = if args.explore {
            let tour_active = !w.resource::<TourState>().active.is_empty();
            if tour_active {
                step_tour(w, dt)
            } else {
                let mut player = w.resource_mut::<Player>();
                player.step(seed, input, dt);
                (
                    player.eye_position(),
                    player.camera_rotation(),
                    player.fov_degrees,
                )
            }
        } else {
            let mut player = w.resource_mut::<Player>();
            let (p, r) = player.preview_camera(seed, dt);
            (p, r, 62.0)
        };

        if let Some(mut cam_t) = w.get_mut::<Transform>("camera") {
            cam_t.position = cam_pos;
            cam_t.rotation = cam_rot;
        }
        if let Some(mut cam) = w.get_mut::<Camera>("camera") {
            cam.fov_y_degrees = fov;
        }
        // Only apply live MouseLook offset when in first-person interactive explore mode.
        if let Some(mut ml) = w.get_mut::<MouseLook>("camera") {
            let tour_active = !w.resource::<TourState>().active.is_empty();
            let active = args.explore && !tour_active;
            ml.yaw_per_point = if active { -LOOK_SENSITIVITY } else { 0.0 };
            ml.pitch_per_point = if active { -LOOK_SENSITIVITY } else { 0.0 };
        }

        publish_hud(w);
    }
}

fn handle_messages(w: &mut World, messages: &[String]) {
    for raw in messages {
        let msg = raw.trim();
        if let Some(val) = msg.strip_prefix("time:") {
            if let Ok(h) = val.parse::<f32>() {
                if h.is_finite() {
                    w.resource_mut::<SkyState>().set_time(h);
                }
            }
        } else if let Some(val) = msg.strip_prefix("speed:") {
            if let Ok(s) = val.parse::<f32>() {
                if s.is_finite() {
                    w.resource_mut::<SkyState>().day_speed = s.clamp(0.0, 60.0);
                }
            }
        } else if let Some(val) = msg.strip_prefix("clouds:") {
            if let Ok(c) = val.parse::<f32>() {
                if c.is_finite() {
                    w.resource_mut::<SkyState>().set_cloud_coverage(c);
                }
            }
        } else if msg == "fly" || msg == "toggle_fly" {
            let mut p = w.resource_mut::<Player>();
            p.flying = !p.flying;
            if p.flying {
                p.velocity.y = p.velocity.y.max(2.5);
            }
        } else if msg == "sprint" || msg == "toggle_sprint" {
            let mut p = w.resource_mut::<Player>();
            p.sprint_toggle = !p.sprint_toggle;
        } else if msg == "spawn" {
            w.resource_mut::<Player>().reset_to_spawn();
            w.resource_mut::<TourState>().active.clear();
        } else if let Some(coords) = msg.strip_prefix("tp:") {
            let parts: Vec<f32> = coords
                .split(',')
                .filter_map(|s| s.trim().parse::<f32>().ok())
                .collect();
            if parts.len() == 3 && parts.iter().all(|v| v.is_finite()) {
                let mut p = w.resource_mut::<Player>();
                p.feet = Vec3::new(parts[0], parts[1], parts[2]);
                p.velocity = Vec3::ZERO;
            }
        } else if let Some(angles) = msg.strip_prefix("look:") {
            let parts: Vec<f32> = angles
                .split(',')
                .filter_map(|s| s.trim().parse::<f32>().ok())
                .collect();
            if parts.len() == 2 && parts.iter().all(|v| v.is_finite()) {
                let mut p = w.resource_mut::<Player>();
                p.yaw = parts[0];
                p.pitch = parts[1].clamp(-PITCH_LIMIT, PITCH_LIMIT);
            }
        } else if let Some(preset) = msg.strip_prefix("tour:") {
            let mut tour = w.resource_mut::<TourState>();
            tour.active = preset.trim().to_owned();
            tour.elapsed = 0.0;
        }
    }
}

fn step_tour(w: &mut World, dt: f32) -> (Vec3, Quat, f32) {
    let (preset, t) = {
        let mut tour = w.resource_mut::<TourState>();
        tour.elapsed += dt;
        (tour.active.clone(), tour.elapsed)
    };
    let anchor = w.resource::<Player>().spawn_anchor;
    let (eye, yaw, pitch, fov) = match preset.as_str() {
        "clouds" => {
            // Soar smoothly from valley through the volumetric cloud layer and above the peaks!
            let alt = WATER_LEVEL_METERS + 18.0 + (t * 14.5).min(170.0);
            let angle = t * 0.14;
            let eye = Vec3::new(
                anchor.x + exact_game::math::cos(angle) * 35.0,
                alt,
                anchor.z + exact_game::math::sin(angle) * 35.0,
            );
            let pitch = if alt > 155.0 { -0.22 } else { 0.14 };
            (eye, angle + 1.5, pitch, 74.0)
        }
        "timelapse" => {
            // Sweeping scenic overlook while 24h day/night sky, sun, moon, and shadows cycle!
            let angle = 0.3 + exact_game::math::sin(t * 0.16) * 0.45;
            let eye = Vec3::new(anchor.x, anchor.y + 12.0, anchor.z);
            (eye, w.resource::<Player>().spawn_yaw + angle, 0.05, 72.0)
        }
        _ => {
            let p = w.resource::<Player>();
            (p.eye_position(), p.yaw, p.pitch, p.fov_degrees)
        }
    };
    {
        let mut p = w.resource_mut::<Player>();
        p.feet = eye - Vec3::new(0.0, player::EYE_HEIGHT, 0.0);
        p.yaw = yaw;
        p.pitch = pitch;
        p.flying = true;
    }
    (
        eye,
        Quat::from_rotation_y(yaw) * Quat::from_rotation_x(pitch),
        fov,
    )
}

fn publish_hud(w: &mut World) {
    let cfg = w.resource::<WorldConfig>();
    let player = w.resource::<Player>();
    let sky = w.resource::<SkyState>();
    let hud = Hud {
        mode: player.mode_label(cfg.explore).into(),
        biome: player.biome_at_player(cfg.seed).label().into(),
        seed_label: cfg.seed_label.clone(),
        x: player.feet.x.floor() as i32,
        y: player.feet.y.floor() as i32,
        z: player.feet.z.floor() as i32,
        time_label: sky.formatted_clock(),
        phase_label: sky.phase_label().into(),
        time_hours: (sky.time_hours * 100.0).round() / 100.0,
        day_speed: sky.day_speed,
        cloud_coverage: (sky.cloud_coverage * 100.0).round() / 100.0,
        flying: player.flying,
        sprinting: player.sprinting,
        submerged: player.eye_submerged,
        explore: cfg.explore,
    };
    drop(sky);
    drop(player);
    drop(cfg);
    w.publish_record(&hud);
}
