# Voxel World

![Voxel World running over a sunlit alpine meadow and river](docs/hero.jpg)

A procedural voxel wilderness built with [Exact](https://github.com/expo/exact). One codebase runs on macOS, Linux, web, iOS, and iPadOS using Exact's built-in Rust game engine, `wgpu` render hooks, background worker jobs, and Contract UI.

## What is inside

- **Simulation in `logic/`.** Runs the deterministic 60 Hz terrain generator, natural rivers, alpine peaks, 24-hour sun and moon ephemeris, and first-person movement.
- **Custom GPU passes in `render/`.** Meshes half-meter voxel columns across three LOD tiers on worker threads, then draws two-cascade sun and moon shadows, physical sky, volumetric clouds, refractive river water, swaying grass and wildflowers, and fireflies in WGSL.
- **UI in `app.contract`.** Binds the live Seed Explorer, World controls sheet, and adaptive desktop or touch HUD directly to the Rust canvas.

## Run it

Point `EXACT` at a local checkout of [expo/exact](https://github.com/expo/exact), then launch a target from this directory.

```sh
export EXACT=/path/to/exact

bun exact.mjs mac --run
bun exact.mjs ios --run
bun exact.mjs web
bun exact.mjs test-rust
```

## Controls

- `WASD` or arrow keys to move, mouse to look.
- `Space` to jump, double-tap `Space` or press `F` to fly, `C` or `Left Ctrl` to descend, and `Shift` to sprint or boost.
- `[` and `]` to scrub time of day, `T` to cycle day speed, or open the top-right World controls button.
