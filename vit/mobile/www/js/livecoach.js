// Real-time squat coach: port of live/live_coach.py (rep counting, depth, cues).
import * as E from "./engine.js";

export class LiveSquatCoach {
  constructor(view = null) {
    this.cfg = E.config();
    this.th = this.cfg.thresholds;
    this.forcedView = view;
    this.reset();
  }
  reset() {
    this.hist = []; this.ema = null; this.reps = 0; this.phase = "up";
    this.repDepth = 0; this.repKnee = 0; this.cue = ""; this.cueT = -1e9;
    this.depths = []; this.cueCounts = {};
  }

  // lm: 33 x [x, y, z, vis] or null; aspect: video width / height; now: ms
  process(lm, aspect, now = performance.now()) {
    const state = { reps: this.reps, cue: "", view: null, phase: this.phase, person: !!lm, drop: 0, hot: [], newCue: null };
    if (!lm) {
      state.newCue = this._say("Step into the frame", now, 4000);
      state.cue = "Step into the frame so your whole body is visible";
      return state;
    }
    this.ema = this.ema ? this.ema.map((p, j) => p.map((v, c) => 0.5 * v + 0.5 * lm[j][c])) : lm.map((p) => p.slice());
    this.hist.push(this.ema.map((p) => p.slice()));
    if (this.hist.length > 90) this.hist.shift();
    const xy = E.toXY(this.hist, aspect);
    const view = this.forcedView || E.detectView(xy, this.cfg.capture_quality.side_view_ratio)[0];
    const all = E.computeAngles(xy), last = this.hist.length - 1;
    const ang = Object.fromEntries(Object.entries(all).map(([k, v]) => [k, v[last]]));
    const H = E.bodyHeight(xy);
    const hipY = xy.map((f) => (f[23][1] + f[24][1]) / 2);
    const drop = (hipY[last] - E.percentile(hipY, 5)) / H;

    const hot = new Set();
    let cue = "";
    const near = this.ema[25][3] >= this.ema[26][3] ? "L" : "R";
    if (this.phase === "up" && drop > 0.10) {
      this.phase = "down"; this.repDepth = drop; this.repKnee = ang[`knee_flex_${near}`];
    } else if (this.phase === "down") {
      this.repDepth = Math.max(this.repDepth, drop);
      this.repKnee = Math.max(this.repKnee, ang[`knee_flex_${near}`]);
      if (drop < 0.04) {
        this.phase = "up";
        this.reps += 1;
        this.depths.push(this.repDepth);
        state.repDone = { n: this.reps, depth: this.repDepth, knee: this.repKnee };
        cue = view === "side" && this.repKnee < this.th.squat_tech.min_depth_knee_flex_deg ? "Go a little lower next rep" : `Good rep! ${this.reps}`;
      }
    }
    if (this.phase === "down") {
      if (view === "front") {
        for (const [s, joints] of [["L", [23, 25, 27]], ["R", [24, 26, 28]]]) {
          if (ang[`fppa_${s}`] > this.th.knee_alignment.fppa_deg) {
            joints.forEach((j) => hot.add(j));
            cue = `Push your ${s === "L" ? "left" : "right"} knee out`;
          }
        }
        const lean = ang.trunk_lean - E.median(all.trunk_lean);
        if (!cue && Math.abs(lean) > this.th.trunk_hip.trunk_lean_deg) { hot.add(11); hot.add(12); cue = "Keep your chest level"; }
      } else if (ang.trunk_flex - ang[`shin_${near}`] > this.th.squat_tech.trunk_shin_diff_deg) {
        [11, 12, 23, 24].forEach((j) => hot.add(j));
        cue = "Chest up";
      }
      if (!cue && view === "side" && Math.max(ang.heel_rise_L, ang.heel_rise_R) > this.th.squat_tech.heel_rise_frac * 1.5) {
        hot.add(29); hot.add(30); cue = "Keep your heels down";
      }
    }
    if (cue) state.newCue = this._say(cue, now);
    const show = now - this.cueT < 2500 ? this.cue : "";
    return Object.assign(state, { reps: this.reps, cue: show || (this.reps === 0 ? "Squat when ready" : ""), good: show.startsWith("Good"),
      view, phase: this.phase, drop, hot: [...hot], lm: this.ema, knee: ang[`knee_flex_${near}`] });
  }

  _say(text, now, gap = 2000) {
    if (text && (now - this.cueT > gap || text !== this.cue)) {
      const speak = text !== this.cue || now - this.cueT > gap;
      this.cue = text; this.cueT = now;
      if (speak) {
        const key = text.replace(/\d+$/, "").trim();
        this.cueCounts[key] = (this.cueCounts[key] || 0) + 1;
        return text;
      }
    }
    return null;
  }

  summary() {
    const d = this.depths;
    return { reps: this.reps, avgDepth: d.length ? d.reduce((a, b) => a + b, 0) / d.length : 0,
      bestDepth: d.length ? Math.max(...d) : 0, cues: Object.entries(this.cueCounts).sort((a, b) => b[1] - a[1]) };
  }
}
