#!/usr/bin/env bun
// Voxel World proof script: engine facts + Voxel World seed, movement, lighting & adaptive HUD checks.
import { resolve } from 'node:path';
import { readFileSync } from 'node:fs';
import { proof, completedWorldFrame, worldPixels } from './.exact/checkout/game/proof.mjs';

const play = async (session) => {
  await session.tap('play');
  return session.world('world');
};

if (import.meta.main) await proof(import.meta, async ({ open, check, out, host, pin, pinSave, look, say }) => {
  if (process.argv.includes('--screenshot-only')) {
    check('screenshot uses web', host === 'web');
    const shot = await open();
    await play(shot);
    await shot.screenshot(resolve(out, 'game.png'));
    await shot.close();
    return;
  }

  // Engine facts: deterministic world, save/restore byte identity, and GPU frame presentation.
  const first = await open();
  const world = await play(first);
  pin(0, await world.snapshot());
  await world.run(500);
  let shown;
  if (host !== 'linux') {
    const shot = await first.screenshot(resolve(out, 'game.png'));
    shown = worldPixels(readFileSync(resolve(out, 'game.png')), shot, await first.layout(), await first.tree());
    const frame = completedWorldFrame(shown, (await first.state()).world?.[0]);
    if (frame.fallback) say('NOTE the HUD covers the whole canvas: the frame fact rests on ready and the first-draw report');
    check('the GPU host presents a completed frame of the world', frame.ok, frame);
  }
  await world.save(resolve(out, 'checkpoint.world'));
  const checkpoint = await world.snapshot();
  await world.run(500);
  const continued = await world.snapshot();
  await world.save(resolve(out, 'continued.world'));
  pinSave('continuation', resolve(out, 'continued.world'));
  await first.close();

  const restored = await open({ fresh: true, world: resolve(out, 'checkpoint.world') });
  const loaded = await play(restored);
  check('a fresh process restores the save', JSON.stringify(await loaded.snapshot()) === JSON.stringify(checkpoint));
  await loaded.run(500);
  check('a fresh process continues identically', JSON.stringify(await loaded.snapshot()) === JSON.stringify(continued));
  await loaded.save(resolve(out, 'restored.world'));
  check('continuation saves are byte-identical', readFileSync(resolve(out, 'continued.world')).equals(readFileSync(resolve(out, 'restored.world'))));
  await restored.close();

  // Voxel World gameplay checks: Seed Explorer, movement/flight, 24h sky controls, adaptive touch UI.
  if (shown) check('the voxel world fills the viewport', shown.share > 0.1, shown);
  const s = await open({ fresh: true });
  await s.clock('settle');
  const node = (tree, id) => tree.nodes.find((n) => n.props?.testId === id);

  const title = await s.tree();
  check('Seed Explorer renders title, presets, and Explore World CTA',
    !!node(title, 'seed-screen') && !!node(title, 'play') && !!node(title, 'preset-river') && !!node(title, 'preset-fjords'));

  await s.tap('preset-fjords');
  await s.clock('+200');
  await s.tap('preset-river');
  await s.clock('+200');

  const game = await play(s);
  await game.run(200);
  const hudStart = await s.tree();
  check('HUD shows biome and Walk mode',
    !!node(hudStart, 'hud-biome') && node(hudStart, 'hud-mode')?.props?.text === 'Walk');

  // Adaptive touch controls follow primary pointer capability.
  const touchScreen = ['ios', 'android'].includes(host);
  check(`the ${touchScreen ? 'touch screen shows' : 'desktop hides'} on-screen controls at launch`,
    ['move', 'jump', 'touch-fly'].every((id) => !!node(hudStart, id) === touchScreen));
  await s.prefer({ pointer: 'coarse' });
  const coarse = await s.tree();
  check('coarse pointer reveals touch stick and flight/jump buttons',
    ['move', 'jump', 'touch-fly', 'touch-sprint'].every((id) => !!node(coarse, id)));
  await s.prefer({ pointer: 'fine' });
  const fine = await s.tree();
  check('fine pointer hides on-screen touch controls',
    ['move', 'jump', 'touch-fly'].every((id) => !node(fine, id)));

  // First-person walking & 3D flight toggle.
  const camBefore = await game.global_position('camera');
  await game.hold('KeyW', 600);
  const camWalked = await game.global_position('camera');
  const walkedDist = Math.hypot(camWalked[0] - camBefore[0], camWalked[2] - camBefore[2]);
  check('holding W walks forward through the voxel world', walkedDist > 1.0, { walkedDist, camBefore, camWalked });

  await s.tap('sky-drawer-btn');
  await s.clock('+400');
  await s.tap('time-sunset');
  await s.tap('btn-fly');
  await game.run(150);
  await s.tap('panel-close');
  await s.clock('+400');
  const flyingTree = await s.tree();
  check('World sheet toggles sunset and 3D Fly mode',
    node(flyingTree, 'hud-mode')?.props?.text === 'Fly');

  const plan = await look(s, { top: 45 }, 'plan').catch((error) => ({ unavailable: error.unavailable ?? error.message }));
  say(plan.picture ? `LOOK plan ${plan.picture}` : `look: ${plan.unavailable}`);
  await s.close();
});
