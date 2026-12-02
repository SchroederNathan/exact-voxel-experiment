# 2026-12-01 — Voxel World on Exact

## Rough

- Starting a cross-platform generative voxel exploration game targeting iOS, Android, Linux, macOS (and Web) on `expo/exact` `origin/main` (`f04b43132`).
- Built on Exact's game engine (`exact-game` + `exact-game-render::Hooks` + `Jobs<J>` + `app.contract`) using a clean detached worktree of `origin/main` (`../exact-voxel-sdk`).
- Core pillars:
  1. Seedable procedural voxel landscapes with grasslands/meadows, oak/birch/pine forests, snow-capped alpine mountains, winding natural rivers, and stone-lined canals with arched bridges and warm glowing lanterns.
  2. Responsive first-person movement: walking, sprinting, jumping, swimming, 3D flying (toggle & double-tap Space), mouse-look with pointer lock, and adaptive coarse-pointer touch controls for iOS/Android.
  3. Lighting-first rendering: 2-cascade sun/moon shadows, physically-based Rayleigh + Mie atmospheric sky with Sun, phase-lit Moon, stars & Milky Way, raymarched volumetric 3D cumulus & cirrus clouds (depth-aware so flying above clouds works + real moving cloud shadows on terrain!), depth-aware refractive/reflective water with caustics & foam, and crepuscular god rays into HDR Bloom & ACES.

## Lean in

- Live aerial world preview right behind the Start/Seed Explorer screen so entering or randomizing a seed regenerates the landscape live before dropping into first-person exploration.
- `terrain-fixture`'s arena sub-allocation + `Jobs<J>` worker pool architecture scales greedy-meshed 16³ sections effortlessly across desktop and mobile GPUs.
- Shared WGSL `atmosphere.wgsl` prelude guarantees exact visual harmony between the physical sky, distant mountain aerial perspective, water reflections, and volumetric clouds across the full 24-hour cycle.

## Needed

- Verify build and live execution across macOS (Metal), iOS Simulator (Metal), Android Emulator (Vulkan), Linux host, and Web (Chrome WebGPU).
- Capture smooth videos of every core feature: seed preview/generation, walking/running/jumping/flying, and full 24-hour sun/moon/sky/cloud/water lighting cycle.

## Checkpoints

- [x] Clean `origin/main` Exact SDK worktree (`f04b43132`) created and dependencies installed.
- [x] `voxel-world` scaffolded with `app.json` (`game.render` + `data: ["pointer-lock"]` + `shaderPreludes`).
- [x] `voxel-world-logic`: deterministic terrain generator, sky ephemeris, first-person walk/sprint/jump/swim/fly physics, and 5 unit tests passing (`bun exact.mjs test-rust`).
- [x] `voxel-world-render`: multithreaded greedy mesher, 4 MiB coalescing GPU arenas, 2-cascade sun/moon shadows, physical Rayleigh/Mie sky + cratered Moon + stars, depth-aware refractive caustic water, and volumetric 3D cumulus/cirrus clouds + god rays compiling and visually verified.
- [x] `app.contract`: live aerial Seed Explorer, collapsible Sky & World drawer, adaptive coarse-pointer touch controls, and responsive portrait layout compiling cleanly (`[]`).
- [x] Verified across **all 5 platforms** (`test macos`, `test ios`, `test android`, `test linux`, `test web` all `1 passed, 0 failed`, bit-exact tick-90 hash `0xc856c8d55446be44` across iOS, Linux, and Android).
- [x] Captured & visually reviewed 6 showcase MP4 videos under `.exact/videos/`.

## Upstream `expo/exact` Findings (Isolated Worktree Fixes Ready for PR)

1. **`fix/linux-gpu-product-freshness`** (`../exact-wt-linux-freshness`, commit `525627574`, Gemini 4 Neon: **Approve**):
   - Fresh `bun exact.mjs linux` game/GPU builds were immediately rejected as stale (`linux build is stale: .../libvoxel_world_gpu.dylib changed`) because `depInfoChanges` did not verify `build.products` by SHA-256 digest (like Apple's `receiptChanges` and Android's `apkChanges`), and `buildBake` did not bind generated `.shells/`/asset inputs for `kind === 'linux'`.
   - Fixed in `scripts/agent-launch.mjs` and `scripts/app.mjs` (filtering out Cargo `test` targets), with regression tests in `scripts/linked-plan.test.mjs` covering inside-root/outside-root paths, backdated tampering, deletion, directory replacement, unconfirmed non-products, no-receipt fallback, and stubbed Linux game `buildBake`.
2. **`fix/game-render-workgroup-zero-init`** (`../exact-wt-android-workgroup`, commit `a19484dca`, Gemini 4 Neon: **Approve**):
   - Every Exact game failed on Android Emulator `-gpu host` (macOS Apple Silicon gfxstream -> MoltenVK) with `VK_ERROR_INITIALIZATION_FAILED` (`undeclared identifier 'gl_WorkGroupSize'`) -> `DeviceError::Lost` -> `Buffer with 'game transforms a' label is invalid`, because Naga's SPIR-V `ZeroInitializeWorkgroupMemoryMode::Polyfill` emits whole-variable `OpStore %workgroup_var %OpConstantNull` which Android Emulator's MoltenVK/SPIRV-Cross fails to lower to valid MSL.
   - Fixed in `game/render/src/{cull.rs,ibl.rs,renderer/probe.rs,shaders/shadow_count.wgsl}` by explicitly initializing `found` in `shadow_count.wgsl` and passing `zero_initialize_workgroup_memory: false` on Exact's three self-initializing compute shaders (`cull.wgsl`, `environment.wgsl`, `shadow_count.wgsl`), with a Naga SPIR-V regression test in `game/render/src/cull_tests.rs`.
   - Note: Parallel Claude Fable 5.2 review hit the 5-hour Claude API rate limit (`resets 10pm America/Toronto`); both branches are cleanly committed and locally verified, held from pushing/PR creation pending user direction.
