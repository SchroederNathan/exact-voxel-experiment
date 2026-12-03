//! First-person player controller: walking, sprinting, jumping, swimming, 3D flying,
//! voxel AABB collision, and smooth aerial orbit preview for the Seed Explorer.

use crate::terrain::{
    column_info, sample_block, Biome, ScenicSpawn, VOXEL_SIZE, WATER_LEVEL_METERS,
};
use exact_game::math::{cos, sin};
use exact_game::{Input, Quat, Resource, Vec2, Vec3};

pub const EYE_HEIGHT: f32 = 1.65;
const HALF_WIDTH: f32 = 0.30;
const PLAYER_HEIGHT: f32 = 1.80;

const WALK_SPEED: f32 = 5.6;
const SPRINT_SPEED: f32 = 10.2;
const FLY_SPEED: f32 = 18.0;
const FLY_BOOST_SPEED: f32 = 38.0;
const SWIM_SPEED: f32 = 4.4;
const GRAVITY: f32 = 24.5;
const JUMP_VELOCITY: f32 = 8.6;
const COYOTE_TIME: f32 = 0.12;
const JUMP_BUFFER_TIME: f32 = 0.12;
const DOUBLE_TAP_WINDOW: f32 = 0.30;

pub const LOOK_SENSITIVITY: f32 = 0.0028;
pub const PITCH_LIMIT: f32 = 1.50;

#[derive(Clone, Debug, PartialEq, Resource)]
pub struct Player {
    pub feet: Vec3,
    pub velocity: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub grounded: bool,
    pub flying: bool,
    pub sprint_toggle: bool,
    pub sprinting: bool,
    pub in_water: bool,
    pub eye_submerged: bool,
    pub coyote_timer: f32,
    pub jump_buffer: f32,
    pub last_jump_press_age: f32,
    pub bob_phase: f32,
    pub bob_weight: f32,
    pub fov_degrees: f32,
    /// Preview camera orbit angle while on the Start / Seed Explorer screen.
    pub preview_angle: f32,
    /// Anchor around which preview camera gently orbits.
    pub spawn_anchor: Vec3,
    pub spawn_yaw: f32,
    pub spawn_pitch: f32,
}

impl Default for Player {
    fn default() -> Self {
        Self {
            feet: Vec3::new(0.25, WATER_LEVEL_METERS + 6.0, 0.25),
            velocity: Vec3::ZERO,
            yaw: 0.0,
            pitch: -0.10,
            grounded: true,
            flying: false,
            sprint_toggle: false,
            sprinting: false,
            in_water: false,
            eye_submerged: false,
            coyote_timer: 0.0,
            jump_buffer: 0.0,
            last_jump_press_age: 10.0,
            bob_phase: 0.0,
            bob_weight: 0.0,
            fov_degrees: 70.0,
            preview_angle: 0.0,
            spawn_anchor: Vec3::new(0.25, WATER_LEVEL_METERS + 6.0, 0.25),
            spawn_yaw: 0.0,
            spawn_pitch: -0.10,
        }
    }
}

impl Player {
    pub fn from_spawn(spawn: ScenicSpawn) -> Self {
        Self {
            feet: spawn.feet,
            yaw: spawn.yaw,
            pitch: spawn.pitch,
            spawn_anchor: spawn.feet,
            spawn_yaw: spawn.yaw,
            spawn_pitch: spawn.pitch,
            ..Self::default()
        }
    }

    pub fn reset_to_spawn(&mut self) {
        self.feet = self.spawn_anchor;
        self.velocity = Vec3::ZERO;
        self.yaw = self.spawn_yaw;
        self.pitch = self.spawn_pitch;
        self.flying = false;
        self.grounded = true;
    }

    pub fn eye_position(&self) -> Vec3 {
        let bob_y = sin(self.bob_phase * 2.0) * 0.048 * self.bob_weight;
        let bob_x = cos(self.bob_phase) * 0.026 * self.bob_weight;
        let right = Vec3::new(cos(self.yaw), 0.0, -sin(self.yaw));
        self.feet + Vec3::new(0.0, EYE_HEIGHT + bob_y, 0.0) + right * bob_x
    }

    pub fn camera_rotation(&self) -> Quat {
        Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(self.pitch)
    }

    /// Graceful aerial preview camera gliding high above the scenic river valley with terrain clearance.
    pub fn preview_camera(&mut self, seed: u64, dt: f32) -> (Vec3, Quat) {
        self.preview_angle += dt * 0.08;
        // Look gently along the scenic valley vista from slightly above the overlook, sweeping slowly!
        let fwd_x = -sin(self.spawn_yaw);
        let fwd_z = -cos(self.spawn_yaw);
        let side_x = cos(self.spawn_yaw);
        let side_z = -sin(self.spawn_yaw);
        let sway = sin(self.preview_angle) * 26.0;
        let drift = cos(self.preview_angle * 0.7) * 10.0;
        let cam_x = self.spawn_anchor.x - fwd_x * (12.0 + drift) + side_x * sway;
        let cam_z = self.spawn_anchor.z - fwd_z * (12.0 + drift) + side_z * sway;

        // Guarantee generous clearance above any hillside or forest canopy under the preview camera!
        let ix = (cam_x / VOXEL_SIZE).floor() as i32;
        let iz = (cam_z / VOXEL_SIZE).floor() as i32;
        let ground_vox = column_info(seed, ix, iz)
            .height
            .max(column_info(seed, ix + 10, iz).height)
            .max(column_info(seed, ix - 10, iz).height)
            .max(column_info(seed, ix, iz + 10).height)
            .max(column_info(seed, ix, iz - 10).height);
        let ground_m = ground_vox as f32 * VOXEL_SIZE;
        let cam_y = (self.spawn_anchor.y + 20.0)
            .max(WATER_LEVEL_METERS + 26.0)
            .max(ground_m + 16.0)
            + sin(self.preview_angle * 0.6) * 3.0;

        let eye = Vec3::new(cam_x, cam_y, cam_z);
        let look_target = Vec3::new(
            self.spawn_anchor.x + fwd_x * 95.0,
            WATER_LEVEL_METERS + 16.0,
            self.spawn_anchor.z + fwd_z * 95.0,
        );
        let dir = (look_target - eye).normalize();
        let yaw = exact_game::math::atan2(-dir.x, -dir.z);
        let pitch = exact_game::math::asin(dir.y.clamp(-0.98, 0.98));
        self.eye_submerged = false;
        (eye, Quat::from_rotation_y(yaw) * Quat::from_rotation_x(pitch))
    }

    pub fn mode_label(&self, explore: bool) -> &'static str {
        if !explore {
            return "preview";
        }
        if self.flying {
            if self.sprinting { "fly-boost" } else { "fly" }
        } else if self.in_water {
            "swim"
        } else if !self.grounded {
            "air"
        } else if self.sprinting && Vec2::new(self.velocity.x, self.velocity.z).length() > 1.0 {
            "sprint"
        } else {
            "walk"
        }
    }

    pub fn biome_at_player(&self, seed: u64) -> Biome {
        column_info(
            seed,
            (self.feet.x / VOXEL_SIZE).floor() as i32,
            (self.feet.z / VOXEL_SIZE).floor() as i32,
        )
        .biome
    }

    /// Advance first-person look, walk/run/jump/swim/fly physics, and voxel collision.
    pub fn step(&mut self, seed: u64, input: &Input, dt: f32) {
        // 1. First-person Look: desktop pointer delta, touch drag delta, or right-stick/keys.
        let mut look_delta = input.pointer().map_or(Vec2::ZERO, |p| p.delta);
        // Support multi-touch look (e.g. left thumb on move stick, right thumb dragging screen).
        if look_delta == Vec2::ZERO {
            for contact in input.pointers() {
                if contact.delta != Vec2::ZERO {
                    look_delta += contact.delta;
                }
            }
        }
        self.yaw -= look_delta.x * LOOK_SENSITIVITY;
        self.pitch = (self.pitch - look_delta.y * LOOK_SENSITIVITY).clamp(-PITCH_LIMIT, PITCH_LIMIT);

        // Keyboard / gamepad secondary look stick (IJKL / Gamepad Right Stick).
        let look_stick = input.stick("look");
        if look_stick != Vec2::ZERO {
            self.yaw -= look_stick.x * 2.2 * dt;
            self.pitch = (self.pitch + look_stick.y * 1.8 * dt).clamp(-PITCH_LIMIT, PITCH_LIMIT);
        }

        // 2. Flight toggle (F key / Fly button, OR double-tapping Space within DOUBLE_TAP_WINDOW).
        self.last_jump_press_age = (self.last_jump_press_age + dt).min(10.0);
        let jump_pressed = input.pressed("jump");
        if jump_pressed {
            if self.last_jump_press_age <= DOUBLE_TAP_WINDOW {
                self.flying = !self.flying;
                if self.flying {
                    self.velocity.y = self.velocity.y.max(2.0);
                }
                self.last_jump_press_age = 10.0;
            } else {
                self.last_jump_press_age = 0.0;
                self.jump_buffer = JUMP_BUFFER_TIME;
            }
        } else {
            self.jump_buffer = (self.jump_buffer - dt).max(0.0);
        }

        if input.pressed("fly") {
            self.flying = !self.flying;
            self.last_jump_press_age = 10.0;
            if self.flying {
                self.velocity.y = self.velocity.y.max(2.5);
            }
        }

        // 3. Movement wish vector in horizontal plane from camera yaw.
        let move_stick = input.stick("move");
        let forward_xz = Vec3::new(-sin(self.yaw), 0.0, -cos(self.yaw));
        let right_xz = Vec3::new(cos(self.yaw), 0.0, -sin(self.yaw));
        let mut wish = right_xz * move_stick.x + forward_xz * move_stick.y;
        let wish_len = wish.length();
        if wish_len > 1.0 {
            wish /= wish_len;
        }

        let sprint_held = input.held("sprint") || self.sprint_toggle;
        self.sprinting = sprint_held && (move_stick.y > 0.1 || self.flying);

        // Check water submersion at feet/waist and eye (converted to half-meter voxel indices).
        let fx = (self.feet.x / VOXEL_SIZE).floor() as i32;
        let fz = (self.feet.z / VOXEL_SIZE).floor() as i32;
        let waist_y = ((self.feet.y + 0.55) / VOXEL_SIZE).floor() as i32;
        let eye_y = ((self.feet.y + EYE_HEIGHT) / VOXEL_SIZE).floor() as i32;
        self.in_water = sample_block(seed, fx, waist_y, fz).is_water();
        self.eye_submerged = sample_block(seed, fx, eye_y, fz).is_water();

        if self.flying {
            // Smooth inertial 3D flight: Space ascends, C/Ctrl/Descend descends, Shift boosts!
            let max_speed = if self.sprinting {
                FLY_BOOST_SPEED
            } else {
                FLY_SPEED
            };
            let ascend = f32::from(u8::from(input.held("jump")));
            let descend = f32::from(u8::from(input.held("descend")));
            let vert_speed = if self.sprinting { 22.0 } else { 13.0 };
            let target_vel = Vec3::new(
                wish.x * max_speed,
                (ascend - descend) * vert_speed,
                wish.z * max_speed,
            );
            let accel = (dt * 9.5).min(1.0);
            self.velocity = self.velocity.lerp(target_vel, accel);
            self.move_with_collision(seed, self.velocity * dt);
            // Smoothly transition back to walking if descending directly onto solid ground.
            if descend > 0.5 && self.grounded {
                self.flying = false;
            }
            self.bob_weight = (self.bob_weight - dt * 6.0).max(0.0);
        } else if self.in_water {
            // Buoyant swimming physics.
            let target_h = wish * if self.sprinting { SWIM_SPEED * 1.35 } else { SWIM_SPEED };
            let h_blend = (dt * 6.5).min(1.0);
            self.velocity.x = lerp(self.velocity.x, target_h.x, h_blend);
            self.velocity.z = lerp(self.velocity.z, target_h.z, h_blend);

            if input.held("jump") {
                self.velocity.y = lerp(self.velocity.y, 4.8, (dt * 8.0).min(1.0));
            } else if input.held("descend") {
                self.velocity.y = lerp(self.velocity.y, -4.4, (dt * 8.0).min(1.0));
            } else {
                self.velocity.y = lerp(self.velocity.y, -0.7, (dt * 4.0).min(1.0));
            }
            self.move_with_collision(seed, self.velocity * dt);
            self.bob_weight = (self.bob_weight - dt * 5.0).max(0.0);
        } else {
            // Crisp ground & air movement with coyote time and jump buffering.
            if self.grounded {
                self.coyote_timer = COYOTE_TIME;
            } else {
                self.coyote_timer = (self.coyote_timer - dt).max(0.0);
            }

            let max_speed = if self.sprinting {
                SPRINT_SPEED
            } else {
                WALK_SPEED
            };
            let target_h = wish * max_speed;
            let accel = if self.grounded { 14.0 } else { 4.2 };
            let blend = (dt * accel).min(1.0);
            self.velocity.x = lerp(self.velocity.x, target_h.x, blend);
            self.velocity.z = lerp(self.velocity.z, target_h.z, blend);

            if self.jump_buffer > 0.0 && self.coyote_timer > 0.0 {
                self.velocity.y = JUMP_VELOCITY;
                self.grounded = false;
                self.coyote_timer = 0.0;
                self.jump_buffer = 0.0;
            }

            self.velocity.y = (self.velocity.y - GRAVITY * dt).max(-42.0);
            self.move_with_collision(seed, self.velocity * dt);

            // Subtle first-person walk/sprint bob when grounded and moving.
            let h_speed = Vec2::new(self.velocity.x, self.velocity.z).length();
            let target_bob = if self.grounded && h_speed > 0.4 {
                (h_speed / SPRINT_SPEED).clamp(0.25, 1.0)
            } else {
                0.0
            };
            self.bob_weight = lerp(self.bob_weight, target_bob, (dt * 9.0).min(1.0));
            if self.grounded && h_speed > 0.4 {
                self.bob_phase += dt * (4.2 + h_speed * 0.55);
            }
        }

        // Dynamic FOV kick when sprinting or flying fast.
        let target_fov = if self.flying && self.sprinting {
            82.0
        } else if self.flying {
            75.0
        } else if self.sprinting && Vec2::new(self.velocity.x, self.velocity.z).length() > 3.0 {
            77.0
        } else {
            70.0
        };
        self.fov_degrees = lerp(self.fov_degrees, target_fov, (dt * 7.5).min(1.0));

        // Clamp altitude so the player stays inside sane atmospheric bounds (up to high above clouds!).
        self.feet.y = self.feet.y.clamp(2.0, 260.0);
    }

    fn move_with_collision(&mut self, seed: u64, delta: Vec3) {
        // Resolve Y first so landing & head-bonks are crisp.
        let mut pos = self.feet;
        let next_y = pos.y + delta.y;
        if !collides(seed, Vec3::new(pos.x, next_y, pos.z)) {
            pos.y = next_y;
            self.grounded = false;
        } else if delta.y < 0.0 {
            // Snap cleanly onto the supporting half-meter voxel top.
            pos.y = (pos.y / VOXEL_SIZE).floor() * VOXEL_SIZE;
            while collides(seed, pos) {
                pos.y += VOXEL_SIZE;
            }
            self.velocity.y = 0.0;
            self.grounded = true;
        } else {
            self.velocity.y = 0.0;
        }

        // Resolve X (smooth automatic 0.5m single-step or 1.0m double-step up slopes & banks!).
        let next_x = pos.x + delta.x;
        if !collides(seed, Vec3::new(next_x, pos.y, pos.z)) {
            pos.x = next_x;
        } else if self.grounded && !self.flying {
            if !collides(seed, Vec3::new(next_x, pos.y + VOXEL_SIZE + 0.02, pos.z))
                && !collides(seed, Vec3::new(pos.x, pos.y + VOXEL_SIZE + 0.02, pos.z))
            {
                pos.x = next_x;
                pos.y += VOXEL_SIZE;
            } else if !collides(seed, Vec3::new(next_x, pos.y + VOXEL_SIZE * 2.0 + 0.02, pos.z))
                && !collides(seed, Vec3::new(pos.x, pos.y + VOXEL_SIZE * 2.0 + 0.02, pos.z))
            {
                pos.x = next_x;
                pos.y += VOXEL_SIZE * 2.0;
            } else {
                self.velocity.x = 0.0;
            }
        } else {
            self.velocity.x = 0.0;
        }

        // Resolve Z (with the same smooth 0.5m / 1.0m automatic step-up).
        let next_z = pos.z + delta.z;
        if !collides(seed, Vec3::new(pos.x, pos.y, next_z)) {
            pos.z = next_z;
        } else if self.grounded && !self.flying {
            if !collides(seed, Vec3::new(pos.x, pos.y + VOXEL_SIZE + 0.02, next_z))
                && !collides(seed, Vec3::new(pos.x, pos.y + VOXEL_SIZE + 0.02, pos.z))
            {
                pos.z = next_z;
                pos.y += VOXEL_SIZE;
            } else if !collides(seed, Vec3::new(pos.x, pos.y + VOXEL_SIZE * 2.0 + 0.02, next_z))
                && !collides(seed, Vec3::new(pos.x, pos.y + VOXEL_SIZE * 2.0 + 0.02, pos.z))
            {
                pos.z = next_z;
                pos.y += VOXEL_SIZE * 2.0;
            } else {
                self.velocity.z = 0.0;
            }
        } else {
            self.velocity.z = 0.0;
        }

        self.feet = pos;
    }
}

fn collides(seed: u64, feet: Vec3) -> bool {
    let min_x = ((feet.x - HALF_WIDTH) / VOXEL_SIZE).floor() as i32;
    let max_x = ((feet.x + HALF_WIDTH) / VOXEL_SIZE).floor() as i32;
    let min_y = ((feet.y + 0.01) / VOXEL_SIZE).floor() as i32;
    let max_y = ((feet.y + PLAYER_HEIGHT) / VOXEL_SIZE).floor() as i32;
    let min_z = ((feet.z - HALF_WIDTH) / VOXEL_SIZE).floor() as i32;
    let max_z = ((feet.z + HALF_WIDTH) / VOXEL_SIZE).floor() as i32;

    for y in min_y..=max_y {
        for z in min_z..=max_z {
            for x in min_x..=max_x {
                if sample_block(seed, x, y, z).is_solid() {
                    return true;
                }
            }
        }
    }
    false
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
