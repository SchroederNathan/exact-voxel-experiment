#!/usr/bin/env bun
import { mkdirSync, rmSync, existsSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { tmpdir } from "node:os";

const FPS = 30;
const IOS_LIVE_FPS = 60;
const PREVIEW_SECONDS = 1.8;
const WALK_SECONDS = 1.0;
const TOTAL_SECONDS = 23.2;
const START_TIME_HOURS = 8.25;
// 24h / 360s * 46.55 = 3.103 h/s -> 3 full day/night cycles across 23.2s, with synced cloud drift.
const DEMO_DAY_SPEED = 46.55;

// [t_sec, x, y, z, yaw, pitch] in sunlit-river meters.
const FLIGHT_KEYFRAMES = [
  [2.8,  48.25, 43.5, 180.25, -0.76, -0.04],
  [4.6,  54.00, 42.9, 174.50, -0.76, -0.05],
  [6.4,  66.50, 41.6, 166.00, -0.66, -0.07],
  [8.4,  76.50, 41.0, 152.00, -0.58, -0.10],
  [10.2, 88.00, 42.4, 145.50, -0.48, -0.06],
  [12.2, 105.0, 53.0, 145.00, -0.40, -0.04],
  [14.2, 116.0, 69.0, 147.00, -0.39, -0.11],
  [16.0, 96.00, 93.0, 164.00, -0.48, -0.20],
  [17.6, 76.00, 66.0, 174.00, -0.56, -0.11],
  [19.6, 70.00, 61.5, 177.50, -0.60, -0.09],
  [21.6, 65.00, 59.5, 179.50, -0.63, -0.08],
  [23.2, 63.00, 58.8, 180.50, -0.64, -0.08],
];

const PLATFORM_DEFAULTS = {
  macos: { size: "1728x1080" },
  web: { size: "1728x1080" },
  ios: { size: null },
};

function parseArgs(argv) {
  const opts = {
    platform: "macos",
    size: null,
    sim: null,
    orientation: null,
    mask: "ignored",
    out: null,
    contactSheet: null,
    keepFrames: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--platform" && argv[i + 1]) opts.platform = argv[++i];
    else if (a === "--size" && argv[i + 1]) opts.size = argv[++i];
    else if (a === "--sim" && argv[i + 1]) opts.sim = argv[++i];
    else if (a === "--orientation" && argv[i + 1]) opts.orientation = argv[++i];
    else if (a === "--mask" && argv[i + 1]) opts.mask = argv[++i];
    else if (a === "--out" && argv[i + 1]) opts.out = argv[++i];
    else if (a === "--contact-sheet" && argv[i + 1]) opts.contactSheet = argv[++i];
    else if (a === "--keep-frames") opts.keepFrames = true;
    else if (a === "--help" || a === "-h") {
      console.log(
        "Usage: bun tools/record-demo.mjs [--platform macos|ios|web] [--size WxH] [--sim UDID] [--orientation landscapeLeft|landscapeRight|portrait] [--mask ignored|black] --out demo.mp4 [--contact-sheet sheet.png]"
      );
      process.exit(0);
    }
  }
  if (!PLATFORM_DEFAULTS[opts.platform]) {
    throw new Error(`Unsupported platform "${opts.platform}". Use macos, ios, or web.`);
  }
  if (!opts.out) {
    throw new Error("Missing required --out <path.mp4>.");
  }
  if (opts.platform === "ios" && !opts.sim) {
    throw new Error("iOS recording requires --sim <UDID>.");
  }
  opts.size ??= PLATFORM_DEFAULTS[opts.platform].size;
  return opts;
}

function catmullRom(p0, p1, p2, p3, u) {
  const u2 = u * u;
  const u3 = u2 * u;
  return (
    0.5 *
    (2 * p1 +
      (-p0 + p2) * u +
      (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2 +
      (-p0 + 3 * p1 - 3 * p2 + p3) * u3)
  );
}

function smoothstep(edge0, edge1, x) {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

function sampleFlight(t) {
  const kfs = FLIGHT_KEYFRAMES;
  if (t <= kfs[0][0]) return kfs[0].slice(1);
  const last = kfs.length - 1;
  if (t >= kfs[last][0]) return kfs[last].slice(1);

  let seg = 0;
  while (seg < last - 1 && t > kfs[seg + 1][0]) seg++;
  const t0 = kfs[seg][0];
  const t1 = kfs[seg + 1][0];
  const u = (t - t0) / (t1 - t0);

  const kPrev = kfs[Math.max(0, seg - 1)];
  const kCurr = kfs[seg];
  const kNext = kfs[seg + 1];
  const kAfter = kfs[Math.min(last, seg + 2)];

  const out = [];
  for (let c = 1; c <= 5; c++) {
    out.push(catmullRom(kPrev[c], kCurr[c], kNext[c], kAfter[c], u));
  }
  return out;
}

class AgentSession {
  constructor(proc) {
    this.proc = proc;
    this.reader = proc.stdout.getReader();
    this.decoder = new TextDecoder();
    this.buffer = "";
  }

  async readLine() {
    while (true) {
      const nl = this.buffer.indexOf("\n");
      if (nl !== -1) {
        const line = this.buffer.slice(0, nl).trim();
        this.buffer = this.buffer.slice(nl + 1);
        if (line.length > 0) return line;
        continue;
      }
      const { value, done } = await this.reader.read();
      if (done) throw new Error("Agent process closed stdout unexpectedly.");
      this.buffer += this.decoder.decode(value, { stream: true });
    }
  }

  async send(op) {
    this.proc.stdin.write(op + "\n");
    await this.proc.stdin.flush();
    const raw = await this.readLine();
    let parsed;
    try {
      parsed = JSON.parse(raw);
    } catch {
      throw new Error(`Non-JSON reply for "${op}": ${raw.slice(0, 240)}`);
    }
    if (parsed.error) {
      throw new Error(`Op "${op}" failed: ${parsed.error}`);
    }
    return parsed;
  }

  async waitForChunks(minDone = 200, maxPolls = 60, allowClockStep = true) {
    for (let i = 0; i < maxPolls; i++) {
      const state = await this.send("state world");
      const jobs = state?.world?.renderHooks?.jobs;
      if (jobs && jobs.queued === 0 && jobs.running === 0 && jobs.done >= minDone) {
        return jobs.done;
      }
      if (allowClockStep) {
        await this.send("clock +33");
      }
      await Bun.sleep(120);
    }
    return -1;
  }

  async close() {
    this.proc.stdin.end();
    await this.proc.exited;
  }
}

function runSync(cmd, args) {
  const res = Bun.spawnSync([cmd, ...args], { stdout: "pipe", stderr: "pipe" });
  if (res.exitCode !== 0) {
    throw new Error(`${cmd} failed (exit ${res.exitCode}): ${res.stderr.toString()}`);
  }
  return res.stdout.toString();
}

function writeContactSheet(videoPath, sheetPath) {
  const resolved = resolve(sheetPath);
  mkdirSync(dirname(resolved), { recursive: true });
  runSync("ffmpeg", [
    "-y",
    "-i",
    videoPath,
    "-vf",
    "fps=1/1.45,scale=540:-1,tile=4x4",
    "-frames:v",
    "1",
    resolved,
  ]);
  console.error(`Wrote contact sheet: ${resolved}`);
}

function probeVideo(videoPath) {
  return runSync("ffprobe", [
    "-v",
    "error",
    "-select_streams",
    "v:0",
    "-show_entries",
    "stream=width,height,r_frame_rate,nb_frames,codec_name,pix_fmt,bit_rate:format=duration,size",
    "-of",
    "json",
    videoPath,
  ]).trim();
}

async function waitForRecordingStarted(proc) {
  const reader = proc.stderr.getReader();
  const decoder = new TextDecoder();
  let text = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) {
      throw new Error(`simctl recordVideo exited before starting: ${text}`);
    }
    text += decoder.decode(value, { stream: true });
    if (text.includes("Recording started")) {
      reader.releaseLock();
      return;
    }
  }
}

async function recordIosLive(opts, outPath) {
  const workDir = join(tmpdir(), `voxel-demo-ios-${Date.now()}`);
  mkdirSync(workDir, { recursive: true });
  const rawMov = join(workDir, "raw.mov");

  const agentArgs = ["exact.mjs", "agent", "ios", "--live", "--sim", opts.sim, "--stdin", "--json"];
  console.error(`Launching live iOS agent: bun ${agentArgs.join(" ")}`);
  const proc = Bun.spawn(["bun", ...agentArgs], {
    stdin: "pipe",
    stdout: "pipe",
    stderr: "inherit",
  });
  const session = new AgentSession(proc);
  let recProc = null;

  try {
    // Clean Apple 9:41 status bar for iPad and portrait iPhone captures; cleared in finally.
    Bun.spawnSync([
      "xcrun",
      "simctl",
      "status_bar",
      opts.sim,
      "override",
      "--time",
      "9:41",
      "--batteryState",
      "charged",
      "--batteryLevel",
      "100",
      "--wifiBars",
      "3",
      "--cellularBars",
      "4",
    ]);

    if (opts.orientation) {
      await session.send(`rotate ${opts.orientation}`);
      await Bun.sleep(900);
    }

    const warmed = await session.waitForChunks(400, 100, false);
    console.error(`Pre-warmed ${warmed} columns on iOS simulator ${opts.sim}.`);

    await session.send(`post world time:${START_TIME_HOURS}`);
    await session.send(`post world speed:${DEMO_DAY_SPEED}`);
    await Bun.sleep(80);

    recProc = Bun.spawn(
      [
        "xcrun",
        "simctl",
        "io",
        opts.sim,
        "recordVideo",
        "--codec=hevc",
        `--mask=${opts.mask}`,
        "--force",
        rawMov,
      ],
      { stdout: "pipe", stderr: "pipe" }
    );
    await waitForRecordingStarted(recProc);

    await session.send(`post world time:${START_TIME_HOURS}`);
    const t0 = performance.now();
    let explored = false;
    let flying = false;
    const stepMs = 1000 / IOS_LIVE_FPS;

    while (true) {
      const now = performance.now();
      const t = (now - t0) / 1000;
      if (t >= TOTAL_SECONDS) break;

      if (t >= PREVIEW_SECONDS && !explored) {
        await session.send("tap play");
        await session.send("post world look:-0.90,-0.08");
        explored = true;
      } else if (explored && t < PREVIEW_SECONDS + WALK_SECONDS) {
        const u = smoothstep(0, 1, (t - PREVIEW_SECONDS) / WALK_SECONDS);
        const yaw = -0.90 + (-0.76 - -0.90) * u;
        const pitch = -0.08 + (-0.04 - -0.08) * u;
        await session.send(`post world look:${yaw.toFixed(4)},${pitch.toFixed(4)}`);
      } else if (explored && t >= PREVIEW_SECONDS + WALK_SECONDS) {
        if (!flying) {
          await session.send("post world fly");
          flying = true;
        }
        const [x, y, z, yaw, pitch] = sampleFlight(t);
        await session.send(`post world tp:${x.toFixed(3)},${y.toFixed(3)},${z.toFixed(3)}`);
        await session.send(`post world look:${yaw.toFixed(4)},${pitch.toFixed(4)}`);
      }

      const elapsedStep = performance.now() - now;
      if (elapsedStep < stepMs) {
        await Bun.sleep(Math.max(1, Math.floor(stepMs - elapsedStep)));
      }
    }

    recProc.kill("SIGINT");
    await recProc.exited;
    recProc = null;
    await session.close();

    // Auto-rotate from QuickTime displaymatrix to true upright pixels and encode CFR 60 fps H.264.
    runSync("ffmpeg", [
      "-y",
      "-i",
      rawMov,
      "-t",
      String(TOTAL_SECONDS),
      "-r",
      String(IOS_LIVE_FPS),
      "-vf",
      "scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p",
      "-c:v",
      "libx264",
      "-profile:v",
      "high",
      "-crf",
      "21",
      "-maxrate",
      "16M",
      "-bufsize",
      "32M",
      "-preset",
      "slow",
      "-movflags",
      "+faststart",
      outPath,
    ]);

    if (opts.contactSheet) {
      writeContactSheet(outPath, opts.contactSheet);
    }
    console.log(probeVideo(outPath));
  } finally {
    if (recProc) {
      try {
        recProc.kill("SIGINT");
        await recProc.exited;
      } catch {}
    }
    Bun.spawnSync(["xcrun", "simctl", "status_bar", opts.sim, "clear"]);
    if (!opts.keepFrames && existsSync(workDir)) {
      rmSync(workDir, { recursive: true, force: true });
    }
  }
}

async function recordFrameStepped(opts, outPath) {
  const frameDir = join(tmpdir(), `voxel-demo-${opts.platform}-${Date.now()}`);
  mkdirSync(frameDir, { recursive: true });

  const agentArgs = ["exact.mjs", "agent", opts.platform];
  if (opts.size) agentArgs.push("--size", opts.size);
  if (opts.sim) agentArgs.push("--sim", opts.sim);
  agentArgs.push("--stdin", "--json");

  console.error(`Launching agent: bun ${agentArgs.join(" ")}`);
  const proc = Bun.spawn(["bun", ...agentArgs], {
    stdin: "pipe",
    stdout: "pipe",
    stderr: "inherit",
  });

  const session = new AgentSession(proc);
  const totalFrames = Math.round(TOTAL_SECONDS * FPS);
  const previewFrames = Math.round(PREVIEW_SECONDS * FPS);
  const walkEndFrame = Math.round((PREVIEW_SECONDS + WALK_SECONDS) * FPS);
  const startWall = performance.now();

  try {
    const warmed = await session.waitForChunks(400, 80);
    await session.send(`post world time:${START_TIME_HOURS}`);
    await session.send(`post world speed:${DEMO_DAY_SPEED}`);
    await session.send("clock +16");
    console.error(`Pre-warmed ${warmed} columns. Recording ${totalFrames} frames at ${FPS} fps...`);

    let explored = false;
    let flying = false;
    let simMsAccum = 0;

    for (let f = 0; f < totalFrames; f++) {
      const t = f / FPS;

      // Exact average 33.333 ms per 30 fps frame without accumulating integer rounding drift.
      const targetMs = Math.round((f + 1) * (1000 / FPS));
      const dtMs = targetMs - simMsAccum;
      simMsAccum = targetMs;

      if (f === previewFrames && !explored) {
        await session.send("tap play");
        await session.send("post world look:-0.90,-0.08");
        await session.send(`clock +${dtMs}`);
        explored = true;
      } else if (f > previewFrames && f < walkEndFrame) {
        const u = smoothstep(0, 1, (f - previewFrames) / (walkEndFrame - previewFrames));
        const yaw = -0.90 + (-0.76 - -0.90) * u;
        const pitch = -0.08 + (-0.04 - -0.08) * u;
        await session.send(`post world look:${yaw.toFixed(4)},${pitch.toFixed(4)}`);
        await session.send(`clock +${dtMs}`);
      } else if (f >= walkEndFrame) {
        if (!flying) {
          await session.send("post world fly");
          flying = true;
        }
        const [x, y, z, yaw, pitch] = sampleFlight(t);
        await session.send(`post world tp:${x.toFixed(3)},${y.toFixed(3)},${z.toFixed(3)}`);
        await session.send(`post world look:${yaw.toFixed(4)},${pitch.toFixed(4)}`);
        await session.send(`clock +${dtMs}`);
        if (f % 30 === 0) {
          await session.waitForChunks(200, 12, false);
        }
      } else {
        await session.send(`clock +${dtMs}`);
      }

      const framePath = join(frameDir, `frame_${String(f).padStart(5, "0")}.png`);
      await session.send(`screenshot ${framePath}`);

      if ((f + 1) % 60 === 0 || f === totalFrames - 1) {
        const elapsed = ((performance.now() - startWall) / 1000).toFixed(1);
        console.error(`Captured ${f + 1}/${totalFrames} frames (${elapsed}s)`);
      }
    }

    await session.close();

    // Composite onto opaque dark slate so macOS rounded-corner alpha pixels never flicker, then encode H.264.
    const filter =
      "split[a][b];[a]format=rgb24,drawbox=x=0:y=0:w=iw:h=ih:color=#0b0e14:t=fill,format=rgba[bg];[bg][b]overlay=shortest=1,scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p";
    runSync("ffmpeg", [
      "-y",
      "-framerate",
      String(FPS),
      "-i",
      join(frameDir, "frame_%05d.png"),
      "-filter_complex",
      filter,
      "-c:v",
      "libx264",
      "-profile:v",
      "high",
      "-crf",
      "21",
      "-maxrate",
      "12M",
      "-bufsize",
      "24M",
      "-preset",
      "slow",
      "-movflags",
      "+faststart",
      outPath,
    ]);

    if (opts.contactSheet) {
      writeContactSheet(outPath, opts.contactSheet);
    }
    console.log(probeVideo(outPath));
  } finally {
    if (!opts.keepFrames && existsSync(frameDir)) {
      rmSync(frameDir, { recursive: true, force: true });
    }
  }
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  const outPath = resolve(opts.out);
  mkdirSync(dirname(outPath), { recursive: true });
  if (opts.platform === "ios") {
    await recordIosLive(opts, outPath);
  } else {
    await recordFrameStepped(opts, outPath);
  }
}

await main();
