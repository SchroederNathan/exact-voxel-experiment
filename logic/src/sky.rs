//! Astronomical 24-hour Sun & Moon ephemeris and physical sky/lighting state.
//! Uses `exact_game::math` transcendentals so every host produces bit-identical simulation state.

use exact_game::math::{cos, powf, sin};
use exact_game::{Bloom, Environment, Fog, Resource, Vec3};

const PI: f32 = core::f32::consts::PI;
const TWO_PI: f32 = core::f32::consts::TAU;

/// Saved simulation state for time-of-day, celestial bodies, and atmospheric conditions.
#[derive(Clone, Debug, PartialEq, Resource)]
pub struct SkyState {
    /// Hours in [0.0, 24.0): 6.0 = sunrise, 12.0 = solar noon, 18.0 = sunset, 0.0 = midnight.
    pub time_hours: f32,
    /// Time multiplier: 0.0 paused, 1.0 gentle real-time exploration (~6 min/day), 6.0+ timelapse.
    pub day_speed: f32,
    /// Lunar cycle phase in [0.0, 1.0): 0.0 = new, 0.5 = full, 0.78 = bright waxing/waning gibbous.
    pub lunar_phase: f32,
    /// Volumetric cloud deck coverage in [0.0, 1.0].
    pub cloud_coverage: f32,
    /// Continuous wind-drifted cloud animation time in seconds.
    pub cloud_time: f32,
    /// Active sun direction (unit vector pointing TOWARD the sun).
    pub sun_dir: Vec3,
    /// Linear HDR sun radiance color (already tinted by atmospheric extinction).
    pub sun_color: Vec3,
    /// Sun illuminance factor in renderer units.
    pub sun_intensity: f32,
    /// Active moon direction (unit vector pointing TOWARD the moon).
    pub moon_dir: Vec3,
    /// Linear HDR moon radiance color.
    pub moon_color: Vec3,
    /// Moon illuminance factor in renderer units.
    pub moon_intensity: f32,
    /// Current dynamic exposure passed to ACES tonemapping.
    pub exposure: f32,
}

impl Default for SkyState {
    fn default() -> Self {
        let mut s = Self {
            // Start in radiant crisp alpine morning (~08:25 AM): vivid cerulean sky, warm golden sunlight
            // raking across terraced meadows, crystal-turquoise rivers, and dramatic alpine peaks!
            time_hours: 8.40,
            day_speed: 1.0,
            lunar_phase: 0.62,
            cloud_coverage: 0.48,
            cloud_time: 24.0,
            sun_dir: Vec3::new(0.7, 0.4, 0.5).normalize(),
            sun_color: Vec3::ONE,
            sun_intensity: 2.4,
            moon_dir: Vec3::new(-0.7, -0.4, -0.5).normalize(),
            moon_color: Vec3::new(0.62, 0.78, 1.0),
            moon_intensity: 0.0,
            exposure: 0.96,
        };
        s.recompute();
        s
    }
}

impl SkyState {
    /// Advance time-of-day and cloud drift by `dt` seconds.
    pub fn step(&mut self, dt: f32) {
        // At day_speed = 1.0, 24 game hours pass in 360 seconds (6 minutes).
        if self.day_speed > 0.0 {
            let delta_hours = dt * (24.0 / 360.0) * self.day_speed;
            self.time_hours = (self.time_hours + delta_hours).rem_euclid(24.0);
            self.lunar_phase = (self.lunar_phase + delta_hours / (24.0 * 29.53)).rem_euclid(1.0);
        }
        // Clouds always drift gently across the sky even when sun time is paused.
        let wind_rate = 1.0 + self.day_speed * 0.25;
        self.cloud_time += dt * wind_rate;
        self.recompute();
    }

    pub fn set_time(&mut self, hours: f32) {
        self.time_hours = hours.rem_euclid(24.0);
        self.recompute();
    }

    pub fn set_cloud_coverage(&mut self, coverage: f32) {
        self.cloud_coverage = coverage.clamp(0.0, 0.92);
    }

    /// Recompute astronomical sun & moon vectors, physical extinction tints, and exposure.
    pub fn recompute(&mut self) {
        // Hour angle: 0 at 06:00 (rising East +X), PI/2 at 12:00 (high South +Z tilt), PI at 18:00 (setting West -X).
        let sun_angle = (self.time_hours - 6.0) * (TWO_PI / 24.0);
        let lat_tilt = 0.44_f32; // ~25 deg latitude seasonal arc so sun sweeps gracefully across sky
        let sx = cos(sun_angle);
        let sy = sin(sun_angle) * cos(lat_tilt);
        let sz = sin(sun_angle) * sin(lat_tilt) + 0.18 * cos(sun_angle);
        self.sun_dir = Vec3::new(sx, sy, sz).normalize();

        // Moon orbits opposite-ish to the sun with realistic lunar phase offset + orbital inclination,
        // so it rises heroically in twilight, arcs high through the night, and can catch dawn light.
        let phase_offset = (self.lunar_phase - 0.5) * 1.15;
        let moon_angle = sun_angle + PI + phase_offset;
        let moon_tilt = -0.34_f32;
        let mx = cos(moon_angle);
        let my = sin(moon_angle) * cos(moon_tilt);
        let mz = sin(moon_angle) * sin(moon_tilt) - 0.22;
        self.moon_dir = Vec3::new(mx, my, mz).normalize();

        let sun_el = self.sun_dir.y;
        let moon_el = self.moon_dir.y;

        // Physically motivated atmospheric optical extinction of sunlight as elevation approaches horizon.
        let sun_up = ((sun_el + 0.045) / 0.12).clamp(0.0, 1.0);
        let high = (sun_el / 0.52).clamp(0.0, 1.0);
        let golden = powf(1.0 - high, 2.2);
        // Deep warm amber-gold right at horizon -> honey gold -> warm radiant sunlit white at midday.
        let sun_r = 1.0;
        let sun_g = lerp(0.95, 0.42, golden);
        let sun_b = lerp(0.84, 0.14, powf(1.0 - high, 1.80));
        self.sun_color = Vec3::new(sun_r, sun_g, sun_b);
        // Physically calibrated sunlit key light (~4.8:1 key-to-fill ratio with balanced sky hemisphere fill!).
        self.sun_intensity = sun_up * lerp(1.90, 2.72, powf(high, 0.50));

        // Moonlight: crisp cool silver-blue, balanced so nights look serene & natural (never neon green!).
        let moon_up = ((moon_el + 0.03) / 0.14).clamp(0.0, 1.0);
        let illum = 0.5 - 0.5 * cos(self.lunar_phase * TWO_PI);
        let moon_phase_gain = lerp(0.45, 1.0, illum);
        self.moon_color = Vec3::new(0.58, 0.72, 1.0);
        let night_weight = 1.0 - ((sun_el + 0.02) / 0.16).clamp(0.0, 1.0);
        self.moon_intensity =
            moon_up * moon_phase_gain * lerp(0.08, 0.50, night_weight) * lerp(0.68, 1.0, moon_el.max(0.0));

        // Clean photographic ACES exposure: rich saturated daytime & golden hour without highlight clipping!
        let day_factor = ((sun_el + 0.05) / 0.36).clamp(0.0, 1.0);
        let golden_lift = (1.0 - ((sun_el - 0.04) / 0.16).abs()).clamp(0.0, 1.0);
        self.exposure = lerp(1.02, 0.85, day_factor) + golden_lift * 0.05;
    }

    /// Build a matching Exact `Environment` resource for IBL, bloom, and ACES tonemapping.
    pub fn environment(&self) -> Environment {
        let sun_el = self.sun_dir.y;
        let day = ((sun_el + 0.05) / 0.30).clamp(0.0, 1.0);
        let twilight = (1.0 - (sun_el / 0.16).abs()).clamp(0.0, 1.0);

        let zenith = Vec3::new(
            lerp(0.010, 0.10, day) + twilight * 0.05,
            lerp(0.018, 0.28, day) + twilight * 0.04,
            lerp(0.052, 0.72, day) + twilight * 0.12,
        );
        let horizon = Vec3::new(
            lerp(0.028, 0.44, day) + twilight * 0.38,
            lerp(0.042, 0.60, day) + twilight * 0.17,
            lerp(0.085, 0.82, day) + twilight * 0.06,
        );
        let ground = Vec3::new(
            lerp(0.014, 0.12, day) + twilight * 0.05,
            lerp(0.018, 0.15, day) + twilight * 0.04,
            lerp(0.028, 0.10, day) + twilight * 0.03,
        );

        Environment {
            zenith: zenith.to_array(),
            horizon: horizon.to_array(),
            ground: ground.to_array(),
            background: None,
            ambient: lerp(0.55, 0.80, day),
            exposure: self.exposure,
            sun_disc: 0.0,
            bloom: Some(Bloom {
                threshold: 1.35,
                intensity: 0.13,
                radius: 1.4,
            }),
            fog: Some(Fog {
                density: 0.0,
                ..Fog::default()
            }),
            ..Environment::default()
        }
    }

    pub fn phase_label(&self) -> &'static str {
        let h = self.time_hours;
        if !(5.15..20.2).contains(&h) {
            "Moonlit Night"
        } else if h < 6.45 {
            "Dawn"
        } else if h < 9.15 {
            "Golden Morning"
        } else if h < 11.25 {
            "Morning"
        } else if h < 14.75 {
            "Midday"
        } else if h < 16.75 {
            "Afternoon"
        } else if h < 17.65 {
            "Golden Hour"
        } else if h < 18.65 {
            "Sunset"
        } else {
            "Twilight"
        }
    }

    pub fn formatted_clock(&self) -> String {
        let total_minutes = ((self.time_hours * 60.0).round() as i32).rem_euclid(24 * 60);
        let h24 = total_minutes / 60;
        let min = total_minutes % 60;
        let suffix = if h24 < 12 { "AM" } else { "PM" };
        let h12 = match h24 % 12 {
            0 => 12,
            n => n,
        };
        format!("{h12:02}:{min:02} {suffix}")
    }
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
