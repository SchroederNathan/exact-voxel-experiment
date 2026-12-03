use exact_game::*;
use voxel_world_logic::player::Player;
use voxel_world_logic::sky::SkyState;
use voxel_world_logic::terrain::{
    column_info, fill_padded_column, find_scenic_spawn, sample_block, seed_from_text, Biome,
    Block, PRESET_SEEDS, VOXEL_SIZE, WATER_LEVEL_METERS,
};
use voxel_world_logic::{Options, VoxelWorld};

fn explore_options(seed: &str) -> Options {
    Options {
        seed: seed.into(),
        explore: true,
        ..Options::default()
    }
}

#[test]
fn seeds_are_deterministic_and_distinct() {
    let a = seed_from_text("sunlit-river");
    let b = seed_from_text("sunlit-river");
    let c = seed_from_text("alpine-fjords");
    assert_eq!(a, b);
    assert_ne!(a, c);
    for &(slug, _) in PRESET_SEEDS {
        let s = seed_from_text(slug);
        let spawn = find_scenic_spawn(s);
        let x = (spawn.feet.x / VOXEL_SIZE).floor() as i32;
        let y = (spawn.feet.y / VOXEL_SIZE).floor() as i32;
        let z = (spawn.feet.z / VOXEL_SIZE).floor() as i32;
        assert!(
            !sample_block(s, x, y, z).is_solid(),
            "{slug} spawn feet blocked"
        );
        assert!(
            !sample_block(s, x, y + 1, z).is_solid() && !sample_block(s, x, y + 2, z).is_solid(),
            "{slug} spawn head blocked"
        );
        assert!(
            sample_block(s, x, y - 1, z).is_solid(),
            "{slug} spawn has no ground"
        );
    }
}

#[test]
fn world_generates_diverse_natural_biomes_rivers_forests_and_mountains() {
    let seed = seed_from_text("sunlit-river");
    let mut saw_meadow = false;
    let mut saw_forest = false;
    let mut saw_mountain = false;
    let mut saw_river = false;
    let mut saw_reeds = false;
    let mut saw_boulder = false;
    let mut saw_tree = false;

    for z in (-512..=512).step_by(8) {
        for x in (-512..=512).step_by(8) {
            let col = column_info(seed, x, z);
            match col.biome {
                Biome::Meadow => saw_meadow = true,
                Biome::OakForest | Biome::BirchGrove | Biome::AlpinePine => saw_forest = true,
                Biome::HighlandPeaks | Biome::SnowySummit => saw_mountain = true,
                Biome::RiverValley => saw_river = true,
                Biome::Lake => {}
            }
        }
    }
    // Verify natural reeds, mossy river boulders, and procedural trees materialize inside columns.
    for cz in -5..=5 {
        for cx in -5..=5 {
            let col = fill_padded_column(seed, cx, cz, true);
            for &id in &col.blocks {
                match Block::from_id(id) {
                    Block::Reeds => saw_reeds = true,
                    Block::MossStone => saw_boulder = true,
                    Block::OakLeaves | Block::PineLeaves | Block::BirchLeaves => saw_tree = true,
                    _ => {}
                }
            }
        }
    }
    assert!(saw_meadow, "expected sunlit meadow biome");
    assert!(saw_forest, "expected forest biomes");
    assert!(saw_mountain, "expected mountain biomes");
    assert!(saw_river, "expected natural river valley biome");
    assert!(saw_reeds, "expected natural riverbank reeds");
    assert!(saw_boulder, "expected mossy river boulders");
    assert!(saw_tree, "expected procedural voxel trees");
}

#[test]
fn walking_sprinting_jumping_and_flying_work() {
    let mut sim = Sim::<VoxelWorld>::new(explore_options("sunlit-river")).unwrap();

    // Jump lifts cleanly off dry ground at the overlook.
    let pre_jump_y = sim.world().resource::<Player>().feet.y;
    sim.tap("Space");
    sim.run(180.0);
    let peak_y = sim.world().resource::<Player>().feet.y;
    assert!(peak_y > pre_jump_y + 0.5, "expected jump lift: {pre_jump_y} -> {peak_y}");
    sim.run(600.0);

    let start = sim.world().resource::<Player>().feet;

    // Walk forward.
    sim.key_down("KeyW");
    sim.run(600.0);
    let walked = sim.world().resource::<Player>().feet;
    let walk_dist = Vec2::new(walked.x - start.x, walked.z - start.z).length();
    assert!(walk_dist > 1.5, "expected walking distance > 1.5m, got {walk_dist}");

    // Sprint forward covers more ground than walking.
    sim.key_down("ShiftLeft");
    sim.run(600.0);
    let sprinted = sim.world().resource::<Player>().feet;
    let sprint_dist = Vec2::new(sprinted.x - walked.x, sprinted.z - walked.z).length();
    assert!(
        sprint_dist > walk_dist * 1.25,
        "expected sprint ({sprint_dist}) faster than walk ({walk_dist})"
    );
    sim.key_up("ShiftLeft");
    sim.key_up("KeyW");

    // Return to open-sky overlook, toggle Fly mode with KeyF, and ascend high into the sky!
    sim.post("spawn");
    sim.run(50.0);
    sim.tap("KeyF");
    sim.run(50.0);
    assert!(sim.world().resource::<Player>().flying, "KeyF should enable flight");
    let fly_start_y = sim.world().resource::<Player>().feet.y;
    sim.hold("Space", 1000.0);
    let fly_high_y = sim.world().resource::<Player>().feet.y;
    assert!(
        fly_high_y > fly_start_y + 8.0,
        "expected ascending flight: {fly_start_y} -> {fly_high_y}"
    );
    assert!(fly_high_y > WATER_LEVEL_METERS);
}

#[test]
fn astronomical_sun_and_moon_cycle_over_24_hours() {
    let mut sim = Sim::<VoxelWorld>::new(explore_options("sunlit-river")).unwrap();

    sim.post("time:12.0");
    sim.post("speed:0");
    sim.run(50.0);
    let noon = sim.world().resource::<SkyState>().clone();
    assert!(noon.sun_dir.y > 0.7, "sun should be high at noon");
    assert!(noon.sun_intensity > 2.0);

    sim.post("time:18.0");
    sim.run(50.0);
    let sunset = sim.world().resource::<SkyState>().clone();
    assert!(sunset.sun_dir.y.abs() < 0.15, "sun should sit near horizon at 18:00");
    assert!(sunset.sun_color.x > sunset.sun_color.z * 2.0, "sunset sunlight should be warm");

    sim.post("time:0.0");
    sim.run(50.0);
    let midnight = sim.world().resource::<SkyState>().clone();
    assert!(midnight.sun_dir.y < -0.5, "sun should be below horizon at midnight");
    assert!(midnight.moon_dir.y > 0.3, "moon should be up at midnight");
    assert!(midnight.moon_intensity > 0.15, "moonlight should illuminate night");
}

#[test]
fn save_and_restore_preserves_determinism() {
    let mut a = Sim::<VoxelWorld>::new(explore_options("emerald-valley")).unwrap();
    a.hold("KeyW", 400.0);
    let save = a.save().unwrap();
    a.run(400.0);

    let mut b = Sim::<VoxelWorld>::new(explore_options("emerald-valley")).unwrap();
    b.restore(&save).unwrap();
    b.run(400.0);
    assert_eq!(a.world().hash(), b.world().hash());
}
