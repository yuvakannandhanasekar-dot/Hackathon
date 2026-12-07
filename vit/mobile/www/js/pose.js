// MediaPipe Pose Landmarker running on the phone (WebAssembly, GPU when available).
// processVideo() samples a clip at a fixed frame rate, like agents/pose_kinematics.scan_video.

import { FilesetResolver, PoseLandmarker } from "../vendor/mediapipe/vision_bundle.mjs";

let fileset = null;
const marks = {}, lastTs = {};
const ZERO = () => Array.from({ length: 33 }, () => [0, 0, 0, 0]);

async function create(kind) {
  fileset = fileset || await FilesetResolver.forVisionTasks(new URL("../vendor/mediapipe/wasm", import.meta.url).href);
  const opts = (delegate) => ({
    baseOptions: { modelAssetPath: new URL(`../vendor/models/pose_landmarker_${kind}.task`, import.meta.url).href, delegate },
    runningMode: "VIDEO", numPoses: 1, minPoseDetectionConfidence: 0.5, minPosePresenceConfidence: 0.5, minTrackingConfidence: 0.5,
  });
  try { return await PoseLandmarker.createFromOptions(fileset, opts("GPU")); }
  catch (e) { console.warn("GPU delegate unavailable, using CPU", e); return PoseLandmarker.createFromOptions(fileset, opts("CPU")); }
}
export function landmarker(kind = "full") {
  if (!marks[kind]) marks[kind] = create(kind).catch((e) => { delete marks[kind]; throw e; });
  return marks[kind];
}

function detect(lmk, kind, image) {
  const ts = Math.max(performance.now(), (lastTs[kind] || 0) + 1);
  lastTs[kind] = ts;
  const res = lmk.detectForVideo(image, ts);
  const p = res.landmarks && res.landmarks[0];
  return p ? p.map((q) => [q.x, q.y, q.z, q.visibility ?? 1]) : null;
}

// Live frames (lite model). Returns 33 x [x, y, z, visibility] or null.
export async function detectLive(video) {
  const lmk = await landmarker("lite");
  return detect(lmk, "lite", video);
}

const once = (el, ev, ms = 8000) => new Promise((res, rej) => {
  const t = setTimeout(() => { el.removeEventListener(ev, ok); rej(new Error(`timeout waiting for ${ev}`)); }, ms);
  const ok = () => { clearTimeout(t); el.removeEventListener(ev, ok); res(); };
  el.addEventListener(ev, ok);
});

async function videoDuration(video, hint) {
  if (Number.isFinite(video.duration) && video.duration > 0) return video.duration;
  // MediaRecorder WebM has no duration until the end is found.
  try {
    video.currentTime = 1e7;
    await once(video, "seeked", 5000);
    if (Number.isFinite(video.duration) && video.duration > 0) return video.duration;
  } catch { /* fall through */ }
  return hint || 0;
}

/**
 * Track the body in a video file or blob.
 * @returns {Promise<{lm, present, fps, aspect, brightness, duration, width, height}>}
 */
export async function processVideo(src, { fps = 30, kind = "full", durationHint = 0, onFrame, signal } = {}) {
  const lmk = await landmarker(kind);
  const video = document.createElement("video");
  video.muted = true; video.playsInline = true; video.preload = "auto"; video.crossOrigin = "anonymous";
  video.src = typeof src === "string" ? src : URL.createObjectURL(src);
  await once(video, "loadedmetadata", 15000);
  const duration = await videoDuration(video, durationHint);
  if (!duration) throw new Error("Could not read the video length. Try recording again or choose another clip.");
  const w0 = video.videoWidth, h0 = video.videoHeight;
  if (!w0 || !h0) throw new Error("This video format could not be decoded on this phone.");
  const scale = Math.min(1, 640 / w0), W = Math.round(w0 * scale), H = Math.round(h0 * scale);
  const canvas = document.createElement("canvas");
  canvas.width = W; canvas.height = H;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const small = document.createElement("canvas");
  small.width = 32; small.height = Math.max(1, Math.round(32 * H / W));
  const sctx = small.getContext("2d", { willReadFrequently: true });

  const n = Math.max(1, Math.floor(duration * fps + 1e-6));
  const lm = [], present = [], brightness = [];
  for (let i = 0; i < n; i++) {
    if (signal?.aborted) throw new DOMException("Cancelled", "AbortError");
    const t = Math.min(i / fps, Math.max(0, duration - 0.001));
    if (Math.abs(video.currentTime - t) > 1e-4 || i === 0) {
      video.currentTime = t;
      try { await once(video, "seeked", 5000); } catch { break; }
    }
    ctx.drawImage(video, 0, 0, W, H);
    if (i % 3 === 0) {
      sctx.drawImage(canvas, 0, 0, small.width, small.height);
      const d = sctx.getImageData(0, 0, small.width, small.height).data;
      let s = 0;
      for (let k = 0; k < d.length; k += 4) s += 0.299 * d[k] + 0.587 * d[k + 1] + 0.114 * d[k + 2];
      brightness.push(s / (d.length / 4));
    }
    const p = detect(lmk, kind, canvas);
    lm.push(p || ZERO());
    present.push(!!p);
    onFrame?.({ i, n, t, landmarks: p, canvas });
  }
  if (typeof src !== "string") URL.revokeObjectURL(video.src);
  return { lm, present, fps, aspect: W / H, brightness, duration, width: W, height: H };
}
