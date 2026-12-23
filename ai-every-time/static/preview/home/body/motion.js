// Motion for the full-body companions (see MOTION.md for the gestures and the API).
//
// Body: Microsoft Rocketbox motion-capture takes (MIT licence), blended with C1-smooth weight curves that always start from
// where the weights are, so a new play() in the middle of a gesture never pops. The takes keep the root's own sway
// (Bip01.position, as an offset from the take's first frame): the hips shift their weight over planted feet, instead of
// the feet sliding under a frozen pelvis. Every Rocketbox take starts and ends in the same neutral standing pose, so the
// idle and the gestures all meet there.
// Authored: the thumbs-up (Rocketbox has none) is an AnimationClip built in code (thumbs.js): an override on the right
// arm, hand and fingers, an additive layer on the spine and shoulders, and a small head layer, sampled over the idle.
// Head: the photo head can only show small turns, so the takes' own head motion is kept only in part (KEEP, per gesture),
// measured in world space from the neutral posture; the rest of the head's orientation comes from the look-at.
// Look-at: a target in canvas pixels, or null for the viewer. The eyes jump first (a saccade), the head follows on a
// critically damped spring and the chest turns a little on a slower one; the eyes then counter-rotate so the gaze stays
// on the target. Shares and limits are in LOOK.
// Face: blinks (fast close, slower open; also on large gaze shifts) and brows lifted a little by the happy gestures.
import * as THREE from "three";
import { FBX } from "./clips.js";
import { buildThumb, spline, sp1, CHEER, HELLO } from "./thumbs.js";
import { makeArm, makeLeg, limbPole, solveArm } from "./ik.js";

// The gesture table (see MOTION.md). clip: a Rocketbox take (rb/anim/<clip>.fbx); from/to: the part played (seconds);
// seg: several parts instead, [from, to] of clip or [take, from, to] of another take, cross-faded over segFade (s);
// fadeIn/fadeOut: cross-fade lengths (s); keep: share of the take's own head motion kept (yaw, pitch, roll); brow: brow
// lift (0..1); relax: the relaxed-hands layer during the gesture (0..1); fingers: "hold" keeps the fingers as they were
// when the gesture started (the take's own hands do not blend in); root: scale of the hips' sideways and forward sway; hips: scale of the take's turn and tilt of the hips; rootY: scale of their rise and fall; lower: the wrist path moved by IK (one arm or a list,
// see _lower), with an optional pump (fist bumps, cm, by gesture time); bounce: the hips dip (cm, by gesture time) with the
// feet kept planted.
// thumb: the authored thumbs-up with the left hand (the screen-right arm, as in the concept); thumbR: the right hand;
// thumbs (or thumb2): both hands.
// idle: takes played one after another in a shuffled order (never the same twice in a row), each from a random point,
// cross-faded over xfade; an entry is a take or [take, from, to]. The first take is loaded with the gestures, the others
// in the background (motion.idleReady).
// the cheer's knees: the hips sink a little as the fists go up (knees bent, so the bounce is soft) and dip with each pump
// (cm, by gesture time; the feet stay planted)
export const CHEER_BOUNCE = [[0.0, 0], [0.1, -0.12], [0.34, -0.7], [0.56, -1.2], [0.7, -1.3], [0.97, -2.5], [1.25, -1.0], [1.52, -2.5],
  [1.8, -1.0], [2.07, -2.5], [2.35, -1.1], [2.55, -1.3], [3.0, -0.6], [3.4, -0.05], [3.6, 0]];
export const MOTION = {
  f: {
    idle: { clips: ["f_idle_neutral_01", ["f_idle_neutral_04", 0, 18], "f_idle_neutral_02", ["f_idle_neutral_05", 0, 24]], xfade: 1.6 },
    hello: { clip: "f_wave_01", seg: [[1.35, 2.05], [1.4, 2.05], [1.4, 2.05], [1.4, 2.45]], segFade: 0.22, holdOut: true, riseBend: ["R", 55], fadeIn: 0.5, fadeOut: 0.6, keep: [0.35, 0.45, 0.45], brow: 0.45, root: 0.2, rootY: 0.5, hips: 0.3,
      life: "L", lower: { side: "R", rest: [0, 0, 0], A: [1, 1, 1], AGate: 1, shift: [-4, -11, 0], h: [2, 18], handW: 6, gateW: 30 } },
    // r4: m lower.shift [7, -7, 2] -> [16, -9, 4]: the men's raised hand came 45 cm out from the head (off a phone's canvas);
    // now about 37 cm with the elbow still bent about 66 deg (more inward straightened the arm overhead, or gave the owner's L)
    // r4: only the take's raised wave (f 1.35-2.05 s, m 0.85-1.62 s of the take), played four times (cross-faded over
    // segFade where the hand is at the same place); the arm comes up and goes down by the fade from and to the idle
    // (upper arm and elbow turn together, so the elbow bends on the way) instead of the take's own rise and fall, which
    // swung a straight arm out sideways to shoulder height (the "rigid L" the owner and the critics saw); holdOut slows
    // the take to a stop as it fades out. The hello resolves after about 2.2 s (was 2.6-2.7 s); the hand is up by +0.35 s.
    helloOld: { authored: "helloR", fadeIn: 0.12, fadeOut: 0.3, keep: [0.35, 0.45, 0.45], brow: 0.45 },
    thumb: { authored: "thumbL", fadeIn: 0.2, fadeOut: 0.35, brow: 0.3, fingerPose: "thumb", frontArms: 1 },
    thumbR: { authored: "thumbR", fadeIn: 0.2, fadeOut: 0.35, brow: 0.3, fingerPose: "thumb", frontArms: 1 },
    thumbs: { authored: "thumbLR", fadeIn: 0.2, fadeOut: 0.35, brow: 0.35, fingerPose: "thumb", frontArms: 1 },
    thumb2: { fallback: "thumbs" },
    cheer: { authored: "cheerLR", fadeIn: 0.15, fadeOut: 0.3, keep: [0.35, 0.5, 0.45], brow: 0.7, bounce: CHEER_BOUNCE, bounceW: 14, fingerPose: "cheer", frontArms: 1 },
    yes: { clip: "f_cheer_03", from: 0.2, to: 3.0, fadeIn: 0.45, fadeOut: 0.6, keep: [0.35, 0.5, 0.45], brow: 0.45, root: 0.6, rootY: 0.3, hips: 0.4 },
    nod: { clip: "f_gestic_listen_accept_03", from: 0.15, to: 2.5, fadeIn: 0.45, fadeOut: 0.5, keep: [0.5, 1.0, 0.5], brow: 0.15, relax: 1, fingers: "hold" },
    clap: { clip: "f_claphands_01", from: 0.3, to: 4.0, fadeIn: 0.35, fadeOut: 0.7, keep: [0.35, 0.45, 0.45], brow: 0.4 },
  },
  m: {
    idle: { clips: ["m_idle_neutral_01", ["m_idle_neutral_03", 0, 24], "m_idle_neutral_02", "m_idle_neutral_09"], xfade: 1.6 },
    hello: { clip: "m_wave_01", seg: [[0.85, 1.62], [0.92, 1.62], [0.92, 1.62], [0.92, 2.0]], segFade: 0.22, holdOut: true, riseBend: ["R", 55], fadeIn: 0.5, fadeOut: 0.6, keep: [0.35, 0.45, 0.45], brow: 0.45, root: 0.7, rootY: 0.6,
      life: "L", lower: { side: "R", rest: [0, 0, 0], A: [1, 1, 1], AGate: 1, shift: [16, -9, 4], h: [2, 18], handW: 6, gateW: 30 } },
    helloOld: { authored: "helloR", fadeIn: 0.12, fadeOut: 0.3, keep: [0.35, 0.45, 0.45], brow: 0.45 },
    thumb: { authored: "thumbL", fadeIn: 0.2, fadeOut: 0.35, brow: 0.3, fingerPose: "thumb", frontArms: 1 },
    thumbR: { authored: "thumbR", fadeIn: 0.2, fadeOut: 0.35, brow: 0.3, fingerPose: "thumb", frontArms: 1 },
    thumbs: { authored: "thumbLR", fadeIn: 0.2, fadeOut: 0.35, brow: 0.35, fingerPose: "thumb", frontArms: 1 },
    thumb2: { fallback: "thumbs" },
    cheer: { authored: "cheerLR", fadeIn: 0.15, fadeOut: 0.3, keep: [0.35, 0.5, 0.45], brow: 0.7, bounce: CHEER_BOUNCE, bounceW: 14, fingerPose: "cheer", frontArms: 1 },
    yes: { clip: "m_cheer_03", from: 0.2, to: 3.4, fadeIn: 0.45, fadeOut: 0.6, keep: [0.35, 0.5, 0.45], brow: 0.45 },
    nod: { clip: "m_gestic_listen_accept_02", from: 0.0, to: 2.37, fadeIn: 0.45, fadeOut: 0.5, keep: [0.5, 0.9, 0.5], brow: 0.15, relax: 1, fingers: "hold" },
    clap: { clip: "m_claphands_01", from: 0.3, to: 4.5, fadeIn: 0.35, fadeOut: 0.7, keep: [0.35, 0.45, 0.45], brow: 0.4 },
  },
};

// Talking (while a speech bubble shows): a Rocketbox conversation take blended into the idle's share at weight, so the
// hands and head make small conversational movements over the idle and under any gesture (a reaction fades it out with
// the idle and it comes back after). Takes per gender, each played from a random point (after skip s), cross-faded over
// xfade; fadeIn/fadeOut (s); keep: share of the takes' own head motion while talking (as KEEP).
export const TALK = {
  f: ["f_gestic_talk_neutral_01", "f_gestic_talk_relaxed_01"], m: ["m_gestic_talk_neutral_02", "m_gestic_talk_neutral_01"],
  weight: 0.3, fadeIn: 0.6, fadeOut: 0.8, xfade: 1.2, skip: 1.5, keep: [0.4, 0.55, 0.5],
};

// Share of the takes' own head motion (yaw, pitch, roll) kept while idle; gestures set their own (keep).
// cross-fade (s) when a gesture replaces one that is still playing
export const INTERRUPT_FADE = 0.45;
// authored gestures: the fingers' blend in and out (s of gesture time)
export const FINGER_IN = 0.45;
export const KEEP = [0.3, 0.4, 0.4];

// Relaxed hands while idle: each finger joint is curled toward a relaxed cascade (flexion in degrees about the joint's own
// Z axis; index to little finger: knuckle, middle and end joints; thumb: its middle and end joints). Only joints straighter
// than the cascade are curled, so hands that are already relaxed stay as they are. Weighted by the idle's share of the
// pose, so the gestures keep their own hands. amp/f: a slow drift of each finger's curl (degrees, Hz), phases staggered.
export const RELAX = { mcp: [20, 26, 31, 36], pip: [34, 42, 46, 50], dip: [18, 21, 23, 25], thumb: [30, 24], strength: 1, amp: 3, f: 0.16 };

// hands-dev: the fingers like the metaverse people (Rocketbox mocap hands).
// fist: the mocap fist (all finger and thumb bones of the right hand at that moment of the take; the left hand mirrors it:
//   local (x, y, z, w) -> (-x, -y, z, w)); the "yes" takes are loaded anyway. Used by the authored gestures' fists
//   (pose: the gesture's own fist curve K.fist weights it): cheer (thumb wrapped as captured, squeeze deg more flexion at
//   each pump bottom, from CHEER.tip), thumb/thumbs (the fingers only: the thumb stays the authored straight thumb).
//   life: a slow drift (deg, Hz) so a held fist is never frozen.
// talk: share of the talking takes' own fingers that comes through while talking (the hands that gesture), over the
//   idle's relaxed hands; follows the talking weight. ease: the fingers' pose is followed on a critically damped spring
//   this fast (rad/s) where a layer starts or stops, so no layer snaps the fingers.
// hyper: PIP and DIP joints never bend backwards past this (deg; mocap blends can push them to -13).
export const FINGERS = {
  fist: { f: ["f_cheer_03", 1.53], m: ["m_cheer_03", 1.9] },
  gestures: { cheer: { thumb: true, squeeze: 8, life: [2.5, 0.7] }, thumb: { thumb: false, squeeze: 0, curl: [14, 18, 12], life: [2, 0.5] } },
  talk: 0.65, hyper: -4,
  // flexMax (review fix, face-hands-review 2026-12-23): no joint bends further than a real finger can (deg: MCP, PIP, DIP),
  // soft over the last flexKnee deg. The mocap fists (m/f_cheer_03) reach DIP 120-149 deg, which pushed the fingertips
  // through the palm (crumpled fists seen from the palm side: the left cheer fist, the thumbs-up hand)
  flexMax: [95, 105, 80], flexKnee: 15,
  // idle: no clenched hands (f_idle_neutral_04 closes the right hand into a fist from 18.5 s, now cut at 18 s): each finger
  // joint's flexion above the relaxed cascade (RELAX) is soft-limited to idleCap deg, weighted by the relaxed-hands share
  idleCap: 22,
  // clear: hanging hands kept off the thighs (Amahle's fingers went 2-3 cm into the trousers): the thigh is a capsule
  // (Thigh to Calf, radius fitted to the mesh at load, + margin cm); when a finger tip or knuckle is inside, the upper arm
  // turns out just enough (on a spring w rad/s, at most max deg)
  clear: { margin: 0.6, soft: 1.2, w: 7, max: 9 },
};

// Standing: the feet are planted where the neutral pose puts them (two-bone leg IK every frame, the take's own knee
// direction), whatever the take or the gesture does. x/z: soft limits (cm) of the hips' sideways and forward sway; soft
// (cm): (idle: scale of the idle takes' own sideways and forward sway, under the weight shifts) the hips are lowered smoothly when a leg could not reach its planted foot; bend (cm): the hips sit this much
// lower than the neutral pose, so the knees are unlocked a little (a locked knee turns a small dip into a fast bend);
// wy (rad/s): the take's own rise and fall of the hips follows on a critically damped spring this fast; wb: the same for
// the gestures' bounce.
export const ROOT = { x: 5, z: 3.0, idle: 0.5, soft: 0.4, bend: 0.35, wy: 7, wb: 5 };

// The stance: the feet are planted in a relaxed stance instead of the takes' own (the Rocketbox idle takes keep the feet
// still, all in the same narrow stance): width (cm, ankle to ankle) per gender; toeOut: each foot turned out (deg, a value
// in the range per visit); forward: one foot ahead of the other (cm, the foot and the value chosen per visit); the feet are
// centred under the hips' rest position, give or take bias (cm), so the weight shifts carry the hips over each foot in turn.
export const STANCE = { width: { f: 21, m: 24 }, toeOut: [8, 12], forward: [3.5, 6], bias: 0.8 };

// Weight shifts (idle and talking; softer under a gesture): a slow signal that never repeats (incommensurate sines with
// random phases, shaped by tanh so the weight rests on one leg for a while and moves over in about a second) moves the hips
// sideways (sway: cm each way, per gender), lifts the pelvis on the standing leg (hips: deg) and tilts the spine back the other way
// (spine: deg over the upper two spine bones), so the shoulder line tilts down toward the standing leg (contrapposto).
// under: share kept while a gesture plays.
export const WEIGHT = { sway: { f: 2.35, m: 3.0 }, hips: 3.2, spine: 5.4, f: [0.043, 0.071, 0.127], a: [0.62, 0.3, 0.12], shape: 2.2, under: 0.45 };

// Head balance (idle and talking): small slow drifts of the head (deg: yaw, pitch, roll; sums of sines, f in Hz) and a
// share (follow) of the shoulder line's tilt in the head's roll.
export const BALANCE = { yaw: 1.8, pitch: 1.3, roll: 1.3, f: [0.09, 0.157, 0.263], follow: 0.35 };

// Talking beats (while talking, faded out by any gesture): head nods on the beats (head: deg down, headDur: s), the
// shoulders lift a little with them (shoulder: deg), a slow head turn (yaw: deg) and the chest turns toward a raised hand
// (twist: deg); every gap s a hand (alternating) is lifted into view: the wrist rise s up to below cm under the eyes,
// fwd cm in front of the shoulder and in cm toward the middle, held hold s with beats of beat cm, then fall s down;
// the forearm turns the palm up by turn deg and the hand by turnHand; pole: the elbow's direction (body axes, x outward).
export const BEATS = { every: [0.42, 0.85], head: 2.6, headDur: 0.42, shoulder: 1.6, yaw: 2.2, twist: 2.5,
  hand: { first: [0.3, 0.8], gap: [0.4, 1.2], hold: [0.5, 1.1], rise: 1.2, fall: 1.3, below: 32, fwd: 30, in: -1, beat: 2.0, turn: 22, turnHand: 25, pole: [0.45, -1, -0.35] } };

// Breathing (always on, small): f: breaths per second (drifting by df), inhale: share of the cycle; chest and spine lift
// (deg, the chest opens on the inhale), shoulders (deg, the clavicles rise), amp: slow variation of the depth.
export const BREATH = { f: 0.24, df: 0.035, inhale: 0.42, chest: 1.5, spine: 0.7, shoulders: 1.9, amp: 0.25 };

// Load-time clean-up of the takes: a key whose angular speed jumps above both its neighbours by more than despike deg/s
// (a one-frame pop in the capture) is smoothed with its neighbours, a few passes; take: another threshold for some takes;
// smooth: passes of a (1/4, 1/2, 1/4) smoothing of whole tracks of some takes ({take: {bone: passes}}).
export const CLEAN = { despike: 30, passes: 8, take: {}, smooth: { f_gestic_listen_accept_03: { Bip01_Head: 1, Bip01_Neck: 1 },
  // hands-dev: the wave takes' wrist flicks (f 1.43 s, m 0.73-1.13 s in the capture) softened, the wave itself kept (82 % at 3 Hz)
  f_wave_01: { Bip01_R_Hand: 2, Bip01_R_Forearm: 1 }, m_wave_01: { Bip01_R_Hand: 2, Bip01_R_Forearm: 1 },
  // the talking takes: wrist flicks softened (they play at TALK.weight, under the idle)
  ...Object.fromEntries(["f_gestic_talk_neutral_01", "f_gestic_talk_relaxed_01", "m_gestic_talk_neutral_02", "m_gestic_talk_neutral_01"]
    .map((k) => [k, { Bip01_R_Hand: 3, Bip01_L_Hand: 3, Bip01_R_Forearm: 3, Bip01_L_Forearm: 3, Bip01_R_UpperArm: 3, Bip01_L_UpperArm: 3 }])) },
  // tracks held at their mean ({take: [bones]}): the talking takes' wrists (their quick turns read as twitches; the hands
  // that talk are BEATS')
  flat: Object.fromEntries(["f_gestic_talk_neutral_01", "f_gestic_talk_relaxed_01", "m_gestic_talk_neutral_02", "m_gestic_talk_neutral_01"]
    .map((k) => [k, ["Bip01_R_Hand", "Bip01_L_Hand"]])) };

// Look-at. depth: how far in front of the face a target on the page is taken to be (cm), which sets how far the head
// turns for a given distance on the canvas. head/spine: shares of the turn for the head and the chest; maxHead and
// maxEye: limits (radians, yaw then pitch-down then pitch-up); w*: spring frequencies (rad/s).
export const LOOK = {
  depth: 75, head: [0.66, 0.55], spine: [0.22, 0.12], maxHead: [0.42, 0.34, 0.2], maxTarget: [0.6, 0.75, 0.45],
  maxEye: [0.36, 0.3, 0.22], neck: 0.45, wHead: 8, wSpine: 3.5, wEye: 42, latency: 0.06,
  // looking down to one side (a course card): the head tilts a little toward that side (rad per rad of yaw x pitch-down)
  tilt: 0.35, maxTilt: 0.05,
  // far looks: beyond far rad of target yaw the chest takes chest (share) of the rest of the turn (at most maxChest rad)
  far: 0.3, chest: 0.45,
  // looking down to one side: the head's yaw is held to downYaw (rad) as the look goes down (pitch down from down[0] to
  // down[1] rad), the chest taking downChest of what the head gives up (the photo head turned and tilted shows the neck)
  downYaw: 0.2, down: [0.1, 0.3], downChest: 0.5, maxChest: 0.36,
  // once the head has arrived, the eyes ease back toward the middle of the head by ease (share) at the spring wEase
  ease: 0.25, wEase: 9,
};

// Idle glances while looking at the viewer (motion.glances = false turns them off): every every[0..1] s, after the
// viewer has been looked at for at least after s, the eyes jump to a nearby point (yaw, pitch: radians, pitch > 0 down)
// for dur[0..1] s and come back; the head follows by head (share of its usual share).
export const GLANCE = { every: [3.5, 8], after: 2, dur: [0.6, 1.4], yaw: [0.1, 0.32], pitch: [-0.05, 0.14], head: 0.45 };

// ---------------------------------------------------------------------------------------------------------------------
const cache = new Map();
// a Rocketbox take, keeping the root's sway as an offset from the take's first frame, added to the model's rest position
export function loadMocap(base, name, rootRest) {
  const key = `${base}|${name}|${rootRest.x.toFixed(2)},${rootRest.y.toFixed(2)},${rootRest.z.toFixed(2)}`;
  if (!cache.has(key)) {
    cache.set(key, FBX.loadAsync(`${base}rb/anim/${name}.fbx`).then((o) => {
      const c = o.animations[0];
      c.name = name;
      c.tracks = c.tracks.filter((t) => !t.name.startsWith("Bip01_Footsteps") && !t.name.startsWith("MotionExtractionHelper") && !t.name.endsWith(".scale"));
      despike(c, (CLEAN.take && CLEAN.take[name]) || CLEAN.despike, CLEAN.passes);
      for (const [bn, n] of Object.entries((CLEAN.smooth && CLEAN.smooth[name]) || {})) smoothTrack(c, bn, n);
      for (const bn of (CLEAN.flat && CLEAN.flat[name]) || []) flatTrack(c, bn);
      const rt = c.tracks.find((t) => t.name === "Bip01.position");
      if (rt) {
        const v = rt.values, x0 = v[0], y0 = v[1], z0 = v[2];
        for (let i = 0; i < v.length; i += 3) { v[i] += rootRest.x - x0; v[i + 1] += rootRest.y - y0; v[i + 2] += rootRest.z - z0; }
      }
      return c;
    }));
  }
  return cache.get(key);
}

// one-frame pops in the capture: per quaternion track, a step whose angular speed rises above both neighbouring steps by
// more than thr (deg/s) has its two keys averaged with their neighbours (1/4, 1/2, 1/4), repeated up to passes times
export function despike(clip, thr = 30, passes = 8) {
  let fixed = 0;
  for (const tr of clip.tracks) {
    if (!tr.name.endsWith(".quaternion") || tr.times.length < 6) continue;
    const v = tr.values, T = tr.times, n = T.length;
    for (let i = 1; i < n; i++) {
      const d = v[4 * i] * v[4 * i - 4] + v[4 * i + 1] * v[4 * i - 3] + v[4 * i + 2] * v[4 * i - 2] + v[4 * i + 3] * v[4 * i - 1];
      if (d < 0) for (let c = 0; c < 4; c++) v[4 * i + c] = -v[4 * i + c];
    }
    const sp = new Float64Array(n - 1), mark = new Uint8Array(n);
    for (let pass = 0; pass < passes; pass++) {
      for (let i = 0; i < n - 1; i++) {
        const d = Math.abs(v[4 * i] * v[4 * i + 4] + v[4 * i + 1] * v[4 * i + 5] + v[4 * i + 2] * v[4 * i + 6] + v[4 * i + 3] * v[4 * i + 7]);
        sp[i] = (2 * Math.acos(Math.min(1, d)) / D2R) / Math.max(1e-4, T[i + 1] - T[i]);
      }
      mark.fill(0); let any = 0;
      for (let i = 1; i < n - 2; i++) if (sp[i] - Math.max(sp[i - 1], sp[i + 1]) > thr) { mark[i] = mark[i + 1] = 1; any++; }
      if (!any) break;
      fixed += any;
      const o = v.slice();
      for (let i = 1; i < n - 1; i++) {
        if (!mark[i]) continue;
        let l = 0;
        for (let c = 0; c < 4; c++) { const x = 0.25 * o[4 * i - 4 + c] + 0.5 * o[4 * i + c] + 0.25 * o[4 * i + 4 + c]; v[4 * i + c] = x; l += x * x; }
        l = Math.sqrt(l) || 1; for (let c = 0; c < 4; c++) v[4 * i + c] /= l;
      }
    }
  }
  clip.userData = Object.assign(clip.userData || {}, { despiked: fixed });
  return fixed;
}

// one bone's quaternion track held at its mean
export function flatTrack(clip, bone) {
  const tr = clip.tracks.find((t) => t.name === `${bone}.quaternion`);
  if (!tr) return;
  const v = tr.values, n = tr.times.length, m = [0, 0, 0, 0];
  for (let i = 0; i < n; i++) { const sg = i && v[4 * i] * v[0] + v[4 * i + 1] * v[1] + v[4 * i + 2] * v[2] + v[4 * i + 3] * v[3] < 0 ? -1 : 1; for (let c = 0; c < 4; c++) m[c] += sg * v[4 * i + c]; }
  const l = Math.hypot(...m) || 1;
  for (let i = 0; i < n; i++) for (let c = 0; c < 4; c++) v[4 * i + c] = m[c] / l;
}

// passes of a (1/4, 1/2, 1/4) smoothing of one bone's quaternion track
export function smoothTrack(clip, bone, passes = 1) {
  const tr = clip.tracks.find((t) => t.name === `${bone}.quaternion`);
  if (!tr) return;
  const v = tr.values, n = tr.times.length;
  for (let p = 0; p < passes; p++) {
    const o = v.slice();
    for (let i = 1; i < n - 1; i++) {
      let l = 0;
      for (let c = 0; c < 4; c++) { const x = 0.25 * o[4 * i - 4 + c] + 0.5 * o[4 * i + c] + 0.25 * o[4 * i + 4 + c]; v[4 * i + c] = x; l += x * x; }
      l = Math.sqrt(l) || 1; for (let c = 0; c < 4; c++) v[4 * i + c] /= l;
    }
  }
}

// a weight that moves to a target along a cubic that starts with the current value and slope and ends flat (C1)
class Fade {
  constructor(w = 0) { this.w = w; this.v = 0; this.a = w; this.m = 0; this.b = w; this.t0 = 0; this.d = 1e-3; this.done = true; }
  to(b, d, now) { this.a = this.w; this.m = this.v; this.b = b; this.t0 = now; this.d = Math.max(1e-3, d); this.done = false; }
  step(now) {
    const s = Math.min(1, Math.max(0, (now - this.t0) / this.d)), d = this.d;
    const h00 = 2 * s * s * s - 3 * s * s + 1, h10 = s * s * s - 2 * s * s + s, h01 = -2 * s * s * s + 3 * s * s;
    const w = h00 * this.a + h10 * d * this.m + h01 * this.b;
    const dh00 = 6 * s * s - 6 * s, dh10 = 3 * s * s - 4 * s + 1, dh01 = -6 * s * s + 6 * s;
    this.v = s >= 1 ? 0 : (dh00 * this.a + dh10 * d * this.m + dh01 * this.b) / d;
    this.w = Math.min(1, Math.max(0, w));
    if (s >= 1) this.done = true;
    return this.w;
  }
}

// a critically damped spring (value x, velocity v) toward a target
function spring(s, target, w, dt) {
  const x = s.x - target, e = Math.exp(-w * dt);
  const nx = (x + (s.v + w * x) * dt) * e, nv = (s.v - w * (s.v + w * x) * dt) * e;
  s.x = nx + target; s.v = nv;
  return s.x;
}

// a small deterministic random generator (renders repeat exactly)
function rng(seed) { let s = seed >>> 0; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); }
// a 32-bit hash of a string (FNV-1a), for the seeds
export function hash32(str) { let h = 2166136261; for (const c of String(str)) { h ^= c.codePointAt(0); h = Math.imul(h, 16777619); } return h >>> 0; }
let instances = 0;
const u01 = (x) => Math.min(1, Math.max(0, x));
const smooth01 = (x) => { x = Math.min(1, Math.max(0, x)); return x * x * (3 - 2 * x); };
const softClamp = (x, m) => m * Math.tanh(x / m);
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const D2R = Math.PI / 180;
// an idle entry: "take" or [take, from, to] -> [take, from, to|undefined]
const idleEntry = (e) => (typeof e === "string" ? [e, 0, undefined] : [e[0], e[1] || 0, e[2]]);

const UP = new THREE.Vector3(0, 1, 0), RIGHT = new THREE.Vector3(1, 0, 0), ZAX = new THREE.Vector3(0, 0, 1);
const _pq = new THREE.Quaternion(), _qa = new THREE.Quaternion(), _qb = new THREE.Quaternion(), _qc = new THREE.Quaternion();
const _qd = new THREE.Quaternion(), _qe = new THREE.Quaternion(), _I = new THREE.Quaternion();
const _e = new THREE.Euler(), _e2 = new THREE.Euler(), _v = new THREE.Vector3(), _v2 = new THREE.Vector3(), _v3 = new THREE.Vector3(), _v4 = new THREE.Vector3();

// rotate a bone by a world-space rotation q (about its own pivot), keeping its children attached
export function rotateWorldQ(bone, q) {
  bone.parent.getWorldQuaternion(_pq);
  _qa.copy(_pq).invert().multiply(q).multiply(_pq);
  bone.quaternion.premultiply(_qa);
  bone.updateMatrixWorld(true);
}
function rotateWorld(bone, axis, angle) {
  if (!angle) return;
  rotateWorldQ(bone, _qb.setFromAxisAngle(axis, angle));
}

export class Motion {
  // opts: slug (part of the seed), seed (a fixed seed: renders repeat exactly; also ?seed= in the page's address)
  constructor(mixer, gender, base, obj, bones, opts = {}) {
    this.mixer = mixer; this.gender = gender; this.spec = MOTION[gender]; this.base = base; this.obj = obj; this.B = bones;
    const bone = (n) => obj.getObjectByName(n);
    this.bn = { root: bone("Bip01"), pelvis: bone("Bip01_Pelvis"), spine: bone("Bip01_Spine"), spine1: bone("Bip01_Spine1"),
      spine2: bone("Bip01_Spine2"), neck: bone("Bip01_Neck"), head: bone("Bip01_Head") };
    obj.updateMatrixWorld(true);
    this.restW = new THREE.Quaternion(); this.bn.head.getWorldQuaternion(this.restW);   // bind pose: the photo's own pose
    this.rootRest = this.bn.root.position.clone();
    this.headCfg = { yawK: 0.85, pitchK: 0.8, rollK: 1, maxYaw: 0.42, maxPitch: 0.3, maxRoll: 0.35 };   // set by companion3d
    this.t = 0; this.gestures = []; this.idle = []; this.idleIdx = 0; this.pools = new Map(); this.clips = {};
    this.opts = opts;
    this.setSeed(opts.seed, opts.slug);
    // look-at state (radians): target, eyes (world), head, chest
    this.lk = { ty: 0, tp: 0, eyeY: { x: 0, v: 0 }, eyeP: { x: 0, v: 0 }, headY: { x: 0, v: 0 }, headP: { x: 0, v: 0 },
      spY: { x: 0, v: 0 }, spP: { x: 0, v: 0 }, hgY: 0, hgP: 0, changedAt: -9 };
    this.blink = { next: 1.6, start: -9, dur: 0.26 };
    this.glances = true; this.gl = { next: 4, until: -1, ty: 0, tp: 0, viewerSince: 0 };
    this.brow = { x: 0, v: 0 };
    this.br = { ph: 0 };
    this.idleOrder = [];
    this.talkActs = []; this._talkOn = false; this.talkUntil = Infinity; this.talkW = 0; this._talkLast = null;
    this.keep = { y: KEEP[0], p: KEEP[1], r: KEEP[2] };
    this.current = "idle";
    this.debug = {};
    this.ready = this._init();
  }

  // the random generator: from the slug and a fixed seed when one is given (option, setSeed or ?seed=), else from the slug
  // and the time, so companions differ from each other and visits differ. Also draws the phases of the idle's drifts.
  setSeed(seed, slug) {
    const qs = typeof location !== "undefined" && location.search ? new URLSearchParams(location.search) : null;
    if (slug == null) slug = this.opts.slug ?? (qs && qs.get("slug")) ?? this.gender;
    this.slug = slug;
    if (seed == null || seed === "") seed = qs && qs.get("seed");
    this.seed = seed != null && seed !== "" ? hash32(`${seed}|${slug}`)
      : hash32(`${slug}|${Date.now()}|${typeof performance !== "undefined" ? performance.now() : 0}|${++instances}`);
    this.rand = rng(this.seed);
    const r = this.rand;
    for (let i = 0; i < 5; i++) r();
    this.ph = Array.from({ length: 12 }, () => r() * 2 * Math.PI);
    this.stanceR = [r(), r(), r(), r()];
    return this.seed;
  }

  async _init() {
    const idleNames = this.spec.idle.clips.map(idleEntry).map((e) => e[0]);
    const names = new Set([idleNames[0]]);
    for (const k of Object.keys(this.spec)) {
      const s = this.spec[k];
      if (s.clip) names.add(s.clip);
      for (const seg of s.seg || []) if (seg.length === 3) names.add(seg[0]);
    }
    await Promise.all([...names].map(async (n) => { this.clips[n] = await loadMocap(this.base, n, this.rootRest); }));
    // the neutral standing pose (the first frame of every take): reference for the head and for the authored gestures
    const a = this.mixer.clipAction(this.clips[idleEntry(this.spec.idle.clips[0])[0]]);
    a.play(); a.setEffectiveWeight(1); this.mixer.update(0); a.time = 0; this.mixer.update(0);
    this.obj.updateMatrixWorld(true);
    this.neutral = {}; this.obj.traverse((o) => { if (o.isBone) this.neutral[o.name] = { q: o.quaternion.clone(), p: o.position.clone() }; });
    this.N = new THREE.Quaternion(); this.bn.head.getWorldQuaternion(this.N); this.Ninv = this.N.clone().invert();
    this.chestNinv = this.bn.spine2.getWorldQuaternion(new THREE.Quaternion()).invert();
    this.authored = { thumbL: buildThumb(this.obj, this.neutral, this.gender, undefined, "L"),
      thumbR: buildThumb(this.obj, this.neutral, this.gender, undefined, "R"),
      thumbLR: buildThumb(this.obj, this.neutral, this.gender, undefined, "LR"),
      cheerLR: buildThumb(this.obj, this.neutral, this.gender, CHEER, "LR"),
      helloR: buildThumb(this.obj, this.neutral, this.gender, HELLO, "R") };
    this.authored.thumb = this.authored.thumbR;   // (older name)
    this._initFingers();
    this.arms = { R: makeArm(this.obj, "R"), L: makeArm(this.obj, "L") };
    this.legs = [makeLeg(this.obj, "L"), makeLeg(this.obj, "R")];
    // the planted feet: the neutral pose's feet, in the root's parent space (the companion can be moved as a whole)
    const RP = this.bn.root.parent, rpq = RP.getWorldQuaternion(new THREE.Quaternion()).invert();
    for (const l of this.legs) {
      l.P0 = new THREE.Vector3(); l.Q0 = new THREE.Quaternion(); l.pole0 = new THREE.Vector3();
      l.Pp = RP.worldToLocal(l.hd.getWorldPosition(new THREE.Vector3()));
      l.Qp = rpq.clone().multiply(l.hd.getWorldQuaternion(new THREE.Quaternion()));
      l.toe = l.hd.children.find((c) => c.isBone && /Toe0$/.test(c.name)) || null;
      l.toeQ = l.toe ? l.toe.quaternion.clone() : null;
    }
    this._stance(RP);
    this.armScale = (this.arms.R.a + this.arms.R.b) / 49.29;
    // relaxed hands: per finger joint, the extra flexion (radians) that brings the neutral hand to the relaxed cascade
    this.relax = [];
    for (const S of ["R", "L"]) {
      const add = (n, target, ph, life) => {
        const b = this.obj.getObjectByName(n), q0 = this.neutral[n] && this.neutral[n].q;
        if (!b || !q0) return;
        const a0 = (2 * Math.atan2(q0.z, q0.w)) / D2R;
        this.relax.push({ b, d: Math.max(0, target - a0) * D2R, ph, life });
      };
      for (let i = 1; i <= 4; i++) {
        const ph = i * 1.7 + (S === "L" ? 2.3 : 0);
        add(`Bip01_${S}_Finger${i}`, RELAX.mcp[i - 1], ph, 0.6);
        add(`Bip01_${S}_Finger${i}1`, RELAX.pip[i - 1], ph, 1);
        add(`Bip01_${S}_Finger${i}2`, RELAX.dip[i - 1], ph, 0.5);
      }
      add(`Bip01_${S}_Finger01`, RELAX.thumb[0], 0.9 + (S === "L" ? 2.3 : 0), 0.4);
      add(`Bip01_${S}_Finger02`, RELAX.thumb[1], 0.9 + (S === "L" ? 2.3 : 0), 0.4);
    }
    // the root's parent: the hips' bounce is a world-vertical offset
    this.rootParent = this.bn.root.parent;
    a.stop(); this.mixer.uncacheAction(a.getClip());
    this._startIdle(0, 0);
    // the other idle takes, in the background
    this.idleReady = Promise.all(idleNames.slice(1).map(async (n) => {
      try { this.clips[n] = await loadMocap(this.base, n, this.rootRest); } catch (e) { console.warn("idle take", n, e); }
    }));
    // the talking takes, after the idle ones
    this.talkReady = this.idleReady.then(() => Promise.all((TALK[this.gender] || []).map(async (n) => {
      try { this.clips[n] = await loadMocap(this.base, n, this.rootRest); } catch (e) { console.warn("talk take", n, e); }
    })));
  }

  // ---- clips and actions ------------------------------------------------------------------------------------------
  _action(clip) {
    let pool = this.pools.get(clip.name);
    if (!pool) this.pools.set(clip.name, (pool = []));
    let a = pool.find((x) => !x._busy);
    if (!a) {
      a = this.mixer.clipAction(pool.length ? clip.clone() : clip);
      a.setLoop(THREE.LoopOnce, 1); a.clampWhenFinished = true; pool.push(a);
    }
    a._busy = true; a.reset(); a.setEffectiveWeight(0); a.play();
    return a;
  }
  _release(a) { a.stop(); a._busy = false; }
  _startIdle(i, fade) {
    const list = this.spec.idle.clips.map(idleEntry);
    let k = 0, start;
    if (i > 0) {
      // the next take: a loaded one, not the one playing, in a shuffled order
      const prev = this.idle.length ? this.idle[this.idle.length - 1].name : null;
      const ok = list.map((e, j) => j).filter((j) => this.clips[list[j][0]] && list[j][0] !== prev);
      if (!this.idleOrder.length) {
        const o = ok.slice();
        for (let j = o.length - 1; j > 0; j--) { const r = Math.floor(this.rand() * (j + 1)); [o[j], o[r]] = [o[r], o[j]]; }
        this.idleOrder = o;
      }
      k = this.idleOrder.shift();
      if (k == null || !this.clips[list[k][0]] || list[k][0] === prev) k = ok.length ? ok[Math.floor(this.rand() * ok.length)] : 0;
    }
    const [name, from, to] = list[k], clip = this.clips[name];
    const end = Math.min(to ?? clip.duration, clip.duration);
    // a later take starts from a random point, leaving at least 8 s to play
    start = i > 0 ? from + this.rand() * Math.max(0, end - from - 8 - this.spec.idle.xfade) : from;
    const e = { name, clip, action: this._action(clip), fade: new Fade(fade ? 0 : 1), t0: this.t, leaving: false, end };
    e.action.time = start;
    if (fade) e.fade.to(1, fade, this.t);
    this.idle.push(e);
  }
  // resolve a gesture name; "clip:<take>[:from[:to]]" plays any take (for testing)
  _resolve(name) {
    if (this.spec[name]) return this.spec[name].fallback ? this.spec[this.spec[name].fallback] : this.spec[name];
    if (name.startsWith("clip:")) {
      const [, clip, from, to] = name.split(":");
      return { clip, from: from ? +from : 0, to: to ? +to : undefined, fadeIn: 0.35, fadeOut: 0.6, raw: true };
    }
    return null;
  }

  // ---- gestures ---------------------------------------------------------------------------------------------------
  // play a gesture once, then return to the idle. Resolves with "done" when it is over (back to the idle), or with
  // "interrupted" once a later play() has faded it out.
  play(name, o = {}) {
    // talking is a layer, not a gesture: it never interrupts a gesture or is interrupted by one
    if (name === "talk") {
      if (this._talkRes) { const r = this._talkRes; this._talkRes = null; r("interrupted"); }
      this.talk(true, o.duration ?? 3);
      return new Promise((res) => { this._talkRes = res; });
    }
    const s = this._resolve(name);
    if (!s) return Promise.resolve("unknown");
    // starts in this very frame when everything is loaded (a take named with "clip:" is loaded first)
    if (!this.neutral || (s.clip && !this.clips[s.clip])) {
      return (async () => {
        await this.ready;
        if (s.clip && !this.clips[s.clip]) this.clips[s.clip] = await loadMocap(this.base, s.clip, this.rootRest);
        return this.play(name, o);
      })();
    }
    let fadeIn = o.fadeIn ?? s.fadeIn ?? 0.3;
    // an authored gesture replacing a raised one (e.g. a hello during a cheer) cross-fades over at least INTERRUPT_FADE s,
    // so the arms travel between the two poses instead of snapping
    const interrupts = o.fadeIn == null && (this.gestures.some((g) => !g.leaving && g.fade.w > 0.05) || (this.debug.talk && this.debug.talk.hw > 0.05));
    if (interrupts) fadeIn = Math.max(fadeIn, INTERRUPT_FADE);
    for (const g of this.gestures) if (!g.leaving) this._leave(g, fadeIn, "interrupted");
    const g = { name, s, t0: this.t, fade: new Fade(0), leaving: false, why: "done", parts: [] };
    // fingers held as they were (the mixer's last output, before the hand layers)
    if (s.fingers === "hold" && this._base) g.fsnap = this._fingerIdx.map((i) => { const a = this._base, o = 7 * i; return new THREE.Quaternion(a[o], a[o + 1], a[o + 2], a[o + 3]); });
    if (s.authored) {
      g.overlay = this.authored[s.authored]; g.time = 0; g.end = g.overlay.duration;
      // replacing a raised gesture: its clock runs slower while it fades in (its own motion does not pile onto the
      // cross-fade)
      g.warp = interrupts;
    } else {
      // the part(s) of the take: seg lists several, cross-faded into one another (to shorten a hold)
      g.segs = s.seg || [[s.from || 0, s.to ?? this.clips[s.clip].duration]];
      this._part(g, 0, 0);
    }
    g.fade.to(1, fadeIn, this.t);
    this.gestures.push(g);
    this.current = name;
    return new Promise((res) => { g.resolve = res; });
  }
  _part(g, i, fade) {
    const seg = g.segs[i], clip = this.clips[seg.length === 3 ? seg[0] : g.s.clip], [from, to] = seg.slice(-2);
    const p = { i, action: this._action(clip), from, end: Math.min(to, clip.duration), t0: this.t, fade: new Fade(fade ? 0 : 1), leaving: false };
    p.action.time = from; p.time = from;
    if (fade) p.fade.to(1, fade, this.t);
    g.parts.push(p);
  }
  // ---- talking ------------------------------------------------------------------------------------------------------
  // talk(true[, seconds]) starts (or extends) the talking layer, talk(false) eases it out; also motion.talking = bool,
  // setTalking(bool) and play("talk", {duration})
  talk(on, duration) {
    if (on) {
      this.talkUntil = duration ? this.t + duration : Infinity;
      if (!this._talkOn) { this._talkOn = true; this._talkStart(TALK.fadeIn); }
    } else if (this._talkOn) {
      this._talkOn = false; this.talkUntil = Infinity;
      for (const e of this.talkActs) if (!e.leaving) { e.leaving = true; e.fade.to(0, TALK.fadeOut, this.t); }
      if (this._talkRes) { const r = this._talkRes; this._talkRes = null; r("done"); }
    }
  }
  setTalking(on) { this.talk(!!on); }
  get talking() { return this._talkOn; }
  set talking(on) { this.talk(!!on); }
  _talkStart(fade) {
    const names = (TALK[this.gender] || []).filter((n) => this.clips[n]);
    if (!names.length) return false;
    const pick = names.filter((n) => n !== this._talkLast), name = (pick.length ? pick : names)[Math.floor(this.rand() * (pick.length || names.length))];
    const clip = this.clips[name], end = clip.duration - 0.4;
    const e = { name, clip, action: this._action(clip), fade: new Fade(0), leaving: false, end };
    e.action.time = TALK.skip + this.rand() * Math.max(0, end - TALK.skip - 10);
    e.fade.to(1, fade, this.t);
    this.talkActs.push(e); this._talkLast = name;
    return true;
  }

  _leave(g, d, why) { g.leaving = true; g.why = why; g.fade.to(0, d, this.t); g.leftAt = this.t; g.outFor = d; }

  // ---- per frame ----------------------------------------------------------------------------------------------------
  update(dt, { cam, W, H, look, face } = {}) {
    if (!this.neutral) return;
    this.t += dt; this._dt = dt;
    const t = this.t;
    // gestures: next part, leave at the end of the last part, drop once faded out
    for (const g of this.gestures) {
      const fo = g.s.fadeOut ?? 0.5;
      if (g.overlay) {
        g.time += g.warp && g.fade.w < 1 ? dt * (0.2 + 0.8 * g.fade.w) : dt;
        if (!g.leaving && g.time >= g.end - fo) this._leave(g, Math.max(0.05, g.end - g.time), "done");
      } else {
        for (const p of g.parts) {
          // a gesture fading out at its end slows to a stop (holdOut) instead of running on into the take's own ending
          if (g.leaving && g.s.holdOut && g.why === "done") {
            const u = Math.min(1, (t - g.leftAt) / g.outFor);
            p.action.timeScale = (1 - u) * (1 - u);
          }
          p.time = p.action.time + dt * p.action.timeScale;
          p.fade.step(t);
        }
        const last = g.parts[g.parts.length - 1], sf = g.s.segFade ?? 0.3;
        if (!g.leaving && last.i < g.segs.length - 1 && last.time >= last.end - sf) {
          last.leaving = true; last.fade.to(0, sf, t); this._part(g, last.i + 1, sf);
        } else if (!g.leaving && last.i === g.segs.length - 1 && last.time >= last.end - fo) {
          this._leave(g, Math.max(0.05, last.end - last.time), "done");
        }
        for (const p of g.parts.filter((x) => x.leaving && x.fade.done)) { this._release(p.action); g.parts.splice(g.parts.indexOf(p), 1); }
      }
      g.fade.step(t);
    }
    for (const g of this.gestures.filter((x) => x.leaving && x.fade.done && x.fade.w <= 1e-4)) {
      for (const p of g.parts) this._release(p.action);
      this.gestures.splice(this.gestures.indexOf(g), 1);
      g.resolve && g.resolve(g.why);
    }
    const live = this.gestures.filter((x) => !x.leaving);
    this.current = live.length ? live[live.length - 1].name : "idle";
    // idle: the next take starts (cross-faded) shortly before the current one ends
    const cur = this.idle[this.idle.length - 1], xf = this.spec.idle.xfade;
    if (cur.action.time >= cur.end - xf - 1e-6 && !cur.leaving) {
      cur.leaving = true; cur.fade.to(0, xf, t);
      this.idleIdx++; this._startIdle(this.idleIdx, xf);
    }
    for (const e of this.idle) e.fade.step(t);
    // talking: ends at its time, starts once its takes are loaded, moves to another part before a take ends
    if (this._talkOn && t >= this.talkUntil) this.talk(false);
    if (this._talkOn) {
      const live = this.talkActs.filter((x) => !x.leaving);
      if (!live.length) this._talkStart(TALK.fadeIn);
      else { const c = live[live.length - 1]; if (c.action.time >= c.end - TALK.xfade) { c.leaving = true; c.fade.to(0, TALK.xfade, t); this._talkStart(TALK.xfade); } }
    }
    for (const e of this.talkActs) e.fade.step(t);
    for (const e of this.talkActs.filter((x) => x.leaving && x.fade.done)) { this._release(e.action); this.talkActs.splice(this.talkActs.indexOf(e), 1); }
    for (const e of this.idle.filter((x) => x.leaving && x.fade.done)) { this._release(e.action); this.idle.splice(this.idle.indexOf(e), 1); }
    // weights: the gestures' (take-based) weights, the idle takes share the rest
    let G = 0;
    for (const g of this.gestures) if (g.parts.length) G += g.fade.w;
    const k = G > 1 ? 1 / G : 1, rest = Math.max(0, 1 - G * k);
    for (const g of this.gestures) {
      let P = 0; for (const p of g.parts) P += p.fade.w;
      for (const p of g.parts) p.action.setEffectiveWeight(g.fade.w * k * (P > 0 ? p.fade.w / P : 1 / g.parts.length));
    }
    // the idle's share: the talking takes take up to TALK.weight of it
    let S = 0; for (const e of this.talkActs) S += e.fade.w;
    const share = TALK.weight * Math.min(1, S);
    for (const e of this.talkActs) e.action.setEffectiveWeight(S > 0 ? rest * share * e.fade.w / S : 0);
    this.talkW = share;
    let I = 0; for (const e of this.idle) I += e.fade.w;
    const ir = rest * (1 - share);
    for (const e of this.idle) e.action.setEffectiveWeight(I > 0 ? ir * e.fade.w / I : ir / this.idle.length);
    // the mixer only writes a bone whose mixed value changed since its last write (three.js PropertyMixer), so a bone whose
    // keys hold still would keep last frame's layered pose and the layers would pile up on it: every bone is first put back
    // to what the mixer gave it last frame
    if (this._base) for (let i = 0; i < this._bones.length; i++) { const b = this._bones[i], o = 7 * i, a = this._base;
      b.quaternion.set(a[o], a[o + 1], a[o + 2], a[o + 3]); b.position.set(a[o + 4], a[o + 5], a[o + 6]); }
    this.mixer.update(dt);
    if (!this._bones) { this._bones = []; this.obj.traverse((o) => { if (o.isBone) this._bones.push(o); }); this._base = new Float32Array(7 * this._bones.length); }
    for (let i = 0; i < this._bones.length; i++) { const b = this._bones[i], o = 7 * i, a = this._base;
      a[o] = b.quaternion.x; a[o + 1] = b.quaternion.y; a[o + 2] = b.quaternion.z; a[o + 3] = b.quaternion.w;
      a[o + 4] = b.position.x; a[o + 5] = b.position.y; a[o + 6] = b.position.z; }
    this.idleShare = rest;
    if (!this._fingerIdx) this._fingerIdx = this._bones.map((b, i) => (/Finger/.test(b.name) ? i : -1)).filter((i) => i >= 0);
    for (const g of this.gestures) if (g.fsnap && g.fade.w > 0) this._fingerIdx.forEach((bi, j) => this._bones[bi].quaternion.slerp(g.fsnap[j], g.fade.w));
    // the idle layers' weight (weight shifts, head balance, talking beats): the idle's share, less under an authored
    // gesture, eased (gestures fade in fast)
    let A = 0; for (const g of this.gestures) if (g.overlay) A = Math.max(A, g.fade.w);
    if (!this.iwS) { this.iwS = { x: 1, v: 0 }; this.tfS = { x: 0, v: 0 }; }
    const iw = clamp(spring(this.iwS, rest * (1 - A), 5, dt), 0, 1);
    const tf = clamp(spring(this.tfS, Math.min(1, S) * rest * (1 - A), 5, dt), 0, 1);
    this._gestGate = rest * (1 - A);
    this.idleW = iw;
    // weight shift and head balance
    const Wt = this._weight(t), wk = WEIGHT.under + (1 - WEIGHT.under) * iw, Bl = BALANCE, ph = this.ph;
    const nz = (i) => 0.6 * Math.sin(2 * Math.PI * Bl.f[i % 3] * t + ph[3 + i]) + 0.4 * Math.sin(2 * Math.PI * Bl.f[(i + 1) % 3] * 1.37 * t + ph[6 + i]);
    const tilt = Wt * (WEIGHT.hips - WEIGHT.spine) * D2R * wk;
    this._hx = { y: Bl.yaw * D2R * nz(0) * iw, p: Bl.pitch * D2R * nz(1) * iw, r: Bl.roll * D2R * nz(2) * iw + Bl.follow * tilt };
    this.debug.weight = { W: Wt, wk, iw, tf };
    // relaxed hands while idle (the takes' hands under the gestures)
    let rx = rest * (1 - share);
    for (const g of this.gestures) if (g.s.relax) rx += g.s.relax * g.fade.w;
    this._relaxHands(Math.min(1, rx));
    this._rx = Math.min(1, rx) * (1 - A);   // (not under an authored gesture's own hands)
    // the root's sideways and forward sway, scaled down for gestures that shift the weight more than the frame allows;
    // the hips' bounce of the gestures that have one
    let rs = ROOT.idle, ry = 1, dy = 0, hk = 1, bw = ROOT.wb;
    for (const g of this.gestures) {
      if (g.s.root == null && g.parts.length) rs += (1 - rs) * g.fade.w;
      if (g.s.hips != null) hk += (g.s.hips - hk) * g.fade.w;
      if (g.s.root != null) rs += (g.s.root - rs) * g.fade.w;
      if (g.s.rootY != null) ry += (g.s.rootY - ry) * g.fade.w;
      if (g.s.bounce) { dy += sp1(g.s.bounce, g.overlay ? g.time : t - g.t0) * g.fade.w; if (!g.leaving && g.s.bounceW) bw = g.s.bounceW; }
    }
    // the take's turn and tilt of the hips, scaled (hips) for takes that swing them more than the planted feet allow
    if (hk !== 1) { const r = this.bn.root; r.quaternion.copy(_qa.copy(this.neutral[r.name].q).slerp(r.quaternion, hk)); }
    rotateWorld(this.bn.root, ZAX, Wt * WEIGHT.hips * D2R * wk);
    this._ground(rs, dy, ry, bw, Wt * (WEIGHT.sway[this.gender] ?? 2.7) * wk);
    // (the thighs hang from Bip01_Spine: the counter-tilt goes on the upper spine bones, after the legs are solved)
    const sc = -Wt * WEIGHT.spine * D2R * wk / 2;
    rotateWorld(this.bn.spine1, ZAX, sc); rotateWorld(this.bn.spine2, ZAX, sc);
    this._breathe(dt);
    // lowered arms: the take's wrist path is moved (IK) toward a lower place, keeping the hand's own motion (the wave
    // beside the head, the cheer's fists beside the head)
    // r4: riseBend [side, deg]: while a take gesture fades in or out (the arm travelling between the idle and the raised
    // pose) the elbow bends up to deg more (4 w (1 - w)), so the arm never passes a straight arm held out sideways
    for (const g of this.gestures) {
      if (!g.s.riseBend || g.fade.w <= 0 || g.fade.w >= 1) continue;
      const [sd, deg] = g.s.riseBend, fa = this.obj.getObjectByName(`Bip01_${sd}_Forearm`), u = g.fade.w;
      if (fa) fa.quaternion.multiply(_qd.setFromAxisAngle(ZAX, deg * D2R * 4 * u * (1 - u) * -1));
    }
    for (const g of this.gestures) {
      if (!g.s.lower || g.fade.w <= 0) continue;
      for (const L of [].concat(g.s.lower)) this._lower(L, g.fade.w, t - g.t0, g.s.pump);
    }
    this._talkLayer(t, dt, tf);
    // authored layers over the takes
    // (the fingers blend in over FINGER_IN s of the gesture's time and back out over its last FINGER_IN s, so a hand that
    // opens or closes does it at the gesture's pace rather than at the cross-fade's)
    for (const g of this.gestures) if (g.overlay && g.fade.w > 0) g.overlay.apply(g.time, g.fade.w, "body",
      g.fade.w * smooth01(g.time / FINGER_IN) * smooth01((g.end - g.time) / FINGER_IN + 0.15));
    this._fingerLayers(dt);
    this._clearThighs(dt);
    this.obj.updateMatrixWorld(true);
    // how much of the takes' own head motion is kept: the idle's, moved toward each gesture's by its weight
    const kp = [...KEEP], tk = rest * share / TALK.weight;
    for (let i = 0; i < 3; i++) kp[i] += (TALK.keep[i] - kp[i]) * tk;
    for (const g of this.gestures) {
      const gk = g.s.keep || KEEP, w = g.fade.w;
      for (let i = 0; i < 3; i++) kp[i] += (gk[i] - kp[i]) * w;
    }
    // eased (rate 8), so a gesture's fast fade-in does not swing the head by the change of share
    if (!this.kS) this.kS = kp.map((x) => ({ x, v: 0 }));
    for (let i = 0; i < 3; i++) kp[i] = spring(this.kS[i], kp[i], 8, dt);
    this.keep = { y: kp[0], p: kp[1], r: kp[2] };
    this._look(dt, cam, W, H, look);
    for (const g of this.gestures) if (g.overlay && g.fade.w > 0) g.overlay.apply(g.time, g.fade.w, "head");
    this.obj.updateMatrixWorld(true);
    if (face) this._face(dt, face);
  }

  // ---- stance -------------------------------------------------------------------------------------------------------
  // the planted feet (STANCE): moved and turned from the neutral pose's narrow stance, in the root's parent space
  _stance(RP) {
    const S = STANCE, r = this.stanceR, [L, R] = this.legs, V = (o) => RP.worldToLocal(o.getWorldPosition(new THREE.Vector3()));
    const tip = (l) => (l.toe && l.toe.children.find((c) => c.isBone)) || l.toe || l.hd;
    const yaw = (l) => { const a = V(l.hd), b = V(tip(l)); return Math.atan2(b.x - a.x, b.z - a.z); };
    const sg = Math.sign(L.Pp.x - R.Pp.x) || 1, W = S.width[this.gender] || 22;
    const cx = this.rootRest.x + (2 * r[0] - 1) * S.bias, zm = (L.Pp.z + R.Pp.z) / 2;
    const F = S.forward[0] + r[2] * (S.forward[1] - S.forward[0]), T = (S.toeOut[0] + r[3] * (S.toeOut[1] - S.toeOut[0])) * D2R;
    const front = r[1] < 0.5 ? L : R;
    this.debug.stance = { before: [L, R].map((l) => [l.Pp.x, l.Pp.z, yaw(l) / D2R].map((x) => +x.toFixed(1))) };
    for (const l of [L, R]) {
      const sx = l === L ? sg : -sg;
      const d = sx * T - yaw(l);
      l.Pp.x = cx + sx * W / 2;
      l.Pp.z = zm + (l === front ? F / 2 : -F / 2);
      l.Qp.premultiply(new THREE.Quaternion().setFromAxisAngle(UP, d));
      l.yaw = (yaw(l) + d) / D2R;
    }
    this.debug.stance.after = [L, R].map((l) => [l.Pp.x, l.Pp.z, l.yaw].map((x) => +x.toFixed(1)));
    this.debug.stance.front = front === L ? "L" : "R";
  }

  // the weight shift signal (-1..1, WEIGHT): sines with random phases, shaped so the weight rests on one leg at a time
  _weight(t) {
    const W = WEIGHT, ph = this.ph;
    let x = 0; for (let i = 0; i < 3; i++) x += W.a[i] * Math.sin(2 * Math.PI * W.f[i] * t + ph[i]);
    return clamp(Math.tanh(W.shape * x) / Math.tanh(W.shape * 0.8), -1, 1);
  }

  // ---- talking beats and hands --------------------------------------------------------------------------------------
  // tf: how much the talking shows (0..1: the talking takes' fade, times the idle's share, eased)
  _talkLayer(t, dt, tf) {
    const Bt = BEATS, H = Bt.hand, r = this.rand;
    const tb = this.tb || (this.tb = { next: 0, beats: [], hand: null, side: r() < 0.5 ? "L" : "R", nextHand: 0, beat: 0 });
    if (this._talkOn && tf > 0.05) {
      if (t >= tb.next) { tb.beats.push({ t0: t, a: 0.55 + 0.45 * r() }); tb.next = t + Bt.every[0] + r() * (Bt.every[1] - Bt.every[0]); }
    } else tb.next = Math.max(tb.next, t + 0.2);
    tb.beats = tb.beats.filter((x) => t - x.t0 < Bt.headDur);
    let b = 0;
    for (const x of tb.beats) { const q = Math.sin(Math.PI * (t - x.t0) / Bt.headDur); b += x.a * q * q; }
    tb.beat = b;
    // a hand lifted into view now and then, the hands taking turns
    if (!this._talkOn) tb.nextHand = 0;
    else if (!tb.hand && tf > 0.5 && this.current === "idle") {
      if (!tb.nextHand) tb.nextHand = t + H.first[0] + r() * (H.first[1] - H.first[0]);
      const hold = H.hold[0] + r() * (H.hold[1] - H.hold[0]);
      // only a lift that is down again before the talking ends (a talk(true) with no end lifts while it lasts)
      if (t >= tb.nextHand && t + H.rise + hold + H.fall <= this.talkUntil) { tb.side = tb.side === "L" ? "R" : "L"; tb.hand = { side: tb.side, t0: t, hold }; }
    }
    let env = 0;
    const ease = (x) => 0.5 - 0.5 * Math.cos(Math.PI * clamp(x, 0, 1));
    if (tb.hand) {
      const u = t - tb.hand.t0, e1 = H.rise, e2 = e1 + tb.hand.hold, e3 = e2 + H.fall;
      env = u < e1 ? ease(u / e1) : u < e2 ? 1 : 1 - ease((u - e2) / H.fall);
      if (u >= e3) { tb.hand = null; env = 0; tb.nextHand = t + H.gap[0] + r() * (H.gap[1] - H.gap[0]); }
    }
    // the raised hand finishes its own way down when the talking stops; a gesture fades it out
    if (!this.hgS) this.hgS = { x: 1, v: 0 };
    const hg = clamp(spring(this.hgS, this._gestGate ?? 1, 5, dt), 0, 1);
    if (tb.hand && this._talkOn === false && env > 0 && tb.hand.t0 + H.rise + tb.hand.hold > t) tb.hand.hold = Math.max(0, t - tb.hand.t0 - H.rise);
    const hw = env * hg, side = tb.hand ? tb.hand.side : null;
    this.debug.talk = { tf, beat: b, hw, side };
    if (tf <= 1e-4 && hw <= 1e-4) return;
    // head: a nod on each beat and a slow turn
    this._hx.p += Bt.head * D2R * b * tf;
    this._hx.y += Bt.yaw * D2R * Math.sin(2 * Math.PI * 0.19 * t + this.ph[9]) * tf;
    // shoulders lift a little with the beats, more on the side of a raised hand; the chest turns that shoulder forward
    if (!this.cl) this.cl = { R: this.obj.getObjectByName("Bip01_R_Clavicle"), L: this.obj.getObjectByName("Bip01_L_Clavicle") };
    const sh = Bt.shoulder * D2R * b * tf;
    rotateWorld(this.cl.L, ZAX, sh * (side === "L" ? 1.4 * hw + 0.6 : 0.6));
    rotateWorld(this.cl.R, ZAX, -sh * (side === "R" ? 1.4 * hw + 0.6 : 0.6));
    if (hw <= 1e-4) return;
    const sx = side === "L" ? 1 : -1;
    rotateWorld(this.bn.spine2, UP, -sx * Bt.twist * D2R * hw);
    // the raised hand: two-bone IK to a point below the eyes, in front of the shoulder, blended in by hw
    const arm = this.arms[side];
    this.obj.updateMatrixWorld(true);
    const Sw = arm.ua.getWorldPosition(new THREE.Vector3()), eye = this.B.eyeR.getWorldPosition(new THREE.Vector3());
    this.obj.getWorldQuaternion(_qc);
    this.bn.spine2.getWorldQuaternion(_qd); _qd.multiply(this.chestNinv); _e.setFromQuaternion(_qd, "YXZ");
    _qc.premultiply(_qe.setFromAxisAngle(UP, _e.y));
    const P = new THREE.Vector3(-sx * H.in * this.armScale, 0, H.fwd * this.armScale).applyQuaternion(_qc).add(Sw);
    P.y = eye.y - H.below + H.beat * (b - 0.4) * (u01(env));
    const pole = new THREE.Vector3(sx * H.pole[0], H.pole[1], H.pole[2]).applyQuaternion(_qc).normalize();
    const q0 = [arm.ua.quaternion.clone(), arm.fa.quaternion.clone(), arm.hd.quaternion.clone()];
    solveArm(arm, P, pole, null);
    arm.fa.quaternion.multiply(_qb.setFromAxisAngle(RIGHT, -sx * (H.turnDir || 1) * H.turn * D2R));
    arm.ua.quaternion.copy(q0[0].slerp(arm.ua.quaternion, hw));
    arm.fa.quaternion.copy(q0[1].slerp(arm.fa.quaternion, hw));
    arm.hd.quaternion.copy(q0[2]).multiply(_qb.setFromAxisAngle(RIGHT, -sx * (H.turnDir || 1) * H.turnHand * D2R * hw));
    arm.ua.updateMatrixWorld(true);
  }

  // ---- relaxed hands -------------------------------------------------------------------------------------------------
  // each finger joint curls by its share of the relaxed cascade (RELAX), plus a slow drift; w: the idle's share
  // ---- hands-dev: fingers -------------------------------------------------------------------------------------------
  _initFingers() {
    const fb = [];
    for (const S of ["R", "L"]) for (let i = 0; i <= 4; i++) for (const k of ["", "1", "2"]) fb.push(`Bip01_${S}_Finger${i}${k}`);
    this.fb = fb.map((n) => this.obj.getObjectByName(n)).filter(Boolean);
    this.fist = null;
    const [take, at] = FINGERS.fist[this.gender] || [];
    const clip = take && (this.clips[take] || null);
    if (clip) {
      const q = new THREE.Quaternion(), fist = {};
      for (const tr of clip.tracks) {
        const n = tr.name.split(".")[0];
        if (!/_R_Finger\d+$/.test(n) || !tr.name.endsWith(".quaternion")) continue;
        q.fromArray(tr.createInterpolant().evaluate(at));
        fist[n] = q.clone(); fist[n.replace("_R_", "_L_")] = new THREE.Quaternion(-q.x, -q.y, q.z, q.w);
      }
      this.fist = fist;
    }
    // the thigh capsules (FINGERS.clear)
    this.thighs = null;
    try {
      let mesh = null; this.obj.traverse((o) => { if (o.isSkinnedMesh && !mesh) mesh = o; });
      const G = mesh.geometry, sk = mesh.skeleton, names = sk.bones.map((b) => b.name), si = G.attributes.skinIndex, sw = G.attributes.skinWeight;
      const bpos = (n) => new THREE.Vector3().setFromMatrixPosition(new THREE.Matrix4().copy(sk.boneInverses[names.indexOf(n)]).invert());
      this.thighs = {};
      for (const S of ["R", "L"]) {
        const a = bpos(`Bip01_${S}_Thigh`), b = bpos(`Bip01_${S}_Calf`), ab = b.clone().sub(a), L2 = ab.lengthSq(), ds = [], P = new THREE.Vector3();
        for (let v = 0; v < G.attributes.position.count; v += 3) {
          let dom = -1, dw = 0; for (let j = 0; j < 4; j++) if (sw.getComponent(v, j) > dw) { dw = sw.getComponent(v, j); dom = si.getComponent(v, j); }
          if (names[dom] !== `Bip01_${S}_Thigh`) continue;
          P.fromBufferAttribute(G.attributes.position, v).applyMatrix4(mesh.bindMatrix);
          const u = clamp(P.clone().sub(a).dot(ab) / L2, 0, 1); if (u < 0.08 || u > 0.7) continue;
          ds.push(P.distanceTo(a.clone().addScaledVector(ab, u)));
        }
        ds.sort((x, y) => x - y);
        const tips = []; for (let i = 0; i <= 4; i++) { let o = this.obj.getObjectByName(`Bip01_${S}_Finger${i}`); const ch = []; while (o) { ch.push(o); o = o.children.find((c) => c.isBone); } tips.push(...ch.slice(1)); }
        this.thighs[S] = { th: this.obj.getObjectByName(`Bip01_${S}_Thigh`), ca: this.obj.getObjectByName(`Bip01_${S}_Calf`), r: ds[Math.floor(ds.length * 0.9)] || 8, tips,
          ua: this.obj.getObjectByName(`Bip01_${S}_UpperArm`), s: { x: 0, v: 0 }, axis: new THREE.Vector3(0, 0, 1) };
      }
    } catch (e) { console.warn("thigh capsules", e); this.thighs = null; }
    // the talking takes' finger tracks, sampled at the talking actions' times (_talkFingers)
    this.talkFi = new Map();
    // the springs that keep the fingers from snapping where a layer starts or stops
    this.fS = null;
  }
  _fingerLayers(dt) {
    const q = _qa, z = _qb;
    // talking: the talk takes' own fingers, over the relaxed idle hands
    let tw = 0; for (const e of this.talkActs) tw += e.fade.w;
    const share = FINGERS.talk * Math.min(1, tw) * (this._gestGate ?? 1);
    if (share > 1e-3) {
      let W = 0; for (const e of this.talkActs) W += e.fade.w;
      // blend of the takes (usually one; two while they cross-fade)
      const acc = new Map();
      for (const e of this.talkActs) {
        if (e.fade.w <= 1e-4) continue;
        let fi = this.talkFi.get(e.clip);
        if (!fi) { fi = e.clip.tracks.filter((t) => /_Finger\d+\.quaternion$/.test(t.name)).map((t) => ({ bone: this.obj.getObjectByName(t.name.split(".")[0]), it: t.createInterpolant() })).filter((x) => x.bone); this.talkFi.set(e.clip, fi); }
        for (const f of fi) {
          q.fromArray(f.it.evaluate(e.action.time));
          const a = acc.get(f.bone);
          if (!a) acc.set(f.bone, { q: q.clone(), w: e.fade.w }); else { a.w += e.fade.w; a.q.slerp(q, e.fade.w / a.w); }
        }
      }
      for (const [b, a] of acc) b.quaternion.slerp(a.q, share);
    }
    // the authored gestures' fists: the mocap fist (with a squeeze on each pump and a slow drift)
    if (this.fist) for (const g of this.gestures) {
      const F = g.s.fingerPose && FINGERS.gestures[g.s.fingerPose];
      if (!F || !g.overlay || g.fade.w <= 0) continue;
      const K = g.overlay.K, t = g.time;
      const wf = g.fade.w * smooth01(t / FINGER_IN) * smooth01((g.end - t) / FINGER_IN + 0.15) * clamp(sp1(K.fist, t), 0, 1);
      if (wf <= 1e-4) continue;
      const sq = F.squeeze ? F.squeeze * clamp(sp1(K.tip, t) / 5, 0, 1) : 0;
      for (const S of g.overlay.sides.split("")) for (let i = F.thumb ? 0 : 1; i <= 4; i++) for (const k of ["", "1", "2"]) {
        const n = `Bip01_${S}_Finger${i}${k}`, b = this.obj.getObjectByName(n), fq = this.fist[n];
        if (!b || !fq) continue;
        const life = F.life ? F.life[0] * Math.sin(2 * Math.PI * F.life[1] * this.t + i * 1.3 + (S === "L" ? 2 : 0) + k.length) : 0;
        // r4: curl [MCP, PIP, DIP] deg more flexion (the thumbs-up: a tight fist under the thumb, no finger sticking out)
        const cu = F.curl && i > 0 ? F.curl[k === "" ? 0 : k === "1" ? 1 : 2] : 0;
        q.copy(fq); if (i > 0) q.multiply(z.setFromAxisAngle(ZAX, ((sq + life) * (k === "2" ? 0.6 : 1) + cu) * D2R));
        b.quaternion.slerp(q, wf);
      }
    }
    // a take-based gesture whose other hand's fingers were not captured (f_wave_01's left hand is still): the relaxed
    // hands' slow drift on that hand (gesture field life: "L" / "R")
    for (const g of this.gestures) {
      if (!g.s.life || g.fade.w <= 0 || !this.relax) continue;
      const tt = 2 * Math.PI * RELAX.f * this.t;
      for (const r of this.relax) if (r.b.name.includes(`_${g.s.life}_`)) r.b.quaternion.multiply(z.setFromAxisAngle(ZAX, RELAX.amp * D2R * r.life * Math.sin(tt + r.ph) * g.fade.w));
    }
    // idle: clenched mocap hands eased open to at most idleCap deg above the relaxed cascade
    if (FINGERS.idleCap && this._rx > 1e-3) {
      const cap = FINGERS.idleCap;
      for (const b of this.fb) {
        const mm = b.name.match(/Finger([1-4])([12]?)$/); if (!mm) continue;
        const i = +mm[1] - 1, r = (mm[2] === "" ? RELAX.mcp : mm[2] === "1" ? RELAX.pip : RELAX.dip)[i];
        const sg = b.quaternion.w < 0 ? -1 : 1, a = 2 * Math.atan2(sg * b.quaternion.z, sg * b.quaternion.w) / D2R;
        if (a <= r) continue;
        const a2 = r + cap * Math.tanh((a - r) / cap);
        b.quaternion.multiply(z.setFromAxisAngle(ZAX, (a2 - a) * D2R * this._rx));
      }
    }
    // no backward-bent middle and end joints
    const lim = FINGERS.hyper * D2R;
    for (const b of this.fb) {
      if (!/Finger[1-4][12]$/.test(b.name)) continue;
      const sg = b.quaternion.w < 0 ? -1 : 1, a = 2 * Math.atan2(sg * b.quaternion.z, sg * b.quaternion.w);
      if (a < lim) b.quaternion.multiply(z.setFromAxisAngle(ZAX, lim - a));
    }
    // no over-bent joints (FINGERS.flexMax, soft knee FINGERS.flexKnee)
    if (FINGERS.flexMax) {
      const kn = FINGERS.flexKnee * D2R;
      for (const b of this.fb) {
        const mm = b.name.match(/Finger[1-4]([12]?)$/); if (!mm) continue;
        const mx = FINGERS.flexMax[mm[1] === "" ? 0 : mm[1] === "1" ? 1 : 2] * D2R, k0 = mx - kn;
        const sg = b.quaternion.w < 0 ? -1 : 1, a = 2 * Math.atan2(sg * b.quaternion.z, sg * b.quaternion.w);
        if (a <= k0) continue;
        b.quaternion.multiply(z.setFromAxisAngle(ZAX, k0 + kn * Math.tanh((a - k0) / kn) - a));
      }
    }
    // the springs: every finger bone follows its target on a critically damped spring (FINGERS.ease); only where the
    // target jumps (a layer starting or stopping in one frame) does this show, the mocap's own motion passes through
    if (FINGERS.ease) {
      if (!this.fS) this.fS = this.fb.map((b) => ({ q: b.quaternion.clone(), v: 0 }));
      this.fb.forEach((b, i) => {
        const s = this.fS[i], d = s.q.angleTo(b.quaternion);
        const k = 1 - Math.exp(-FINGERS.ease * (dt || 1 / 30));
        if (d > 0.01) { s.q.slerp(b.quaternion, k); b.quaternion.copy(s.q); } else s.q.copy(b.quaternion);
      });
    }
  }

  // hanging hands off the thighs (FINGERS.clear)
  _clearThighs(dt) {
    if (!this.thighs || !FINGERS.clear) return;
    const C = FINGERS.clear, A = _v, B = _v2, P = _v3, Q = _v4;
    this.obj.updateMatrixWorld(true);
    this.debug.clear = {};
    for (const S of ["R", "L"]) {
      const T = this.thighs[S], other = this.thighs[S === "R" ? "R" : "L"];
      other.th.getWorldPosition(A); other.ca.getWorldPosition(B);
      const ab = B.clone().sub(A), L2 = ab.lengthSq();
      let pen = 0, out = null, tipP = null;
      for (const o of T.tips) {
        o.getWorldPosition(P);
        const u = clamp(P.clone().sub(A).dot(ab) / L2, 0, 1), c = A.clone().addScaledVector(ab, u), d = P.distanceTo(c);
        // soft onset (C.soft cm): no sudden push when a finger first touches
        const e0 = T.r + C.margin - d, s = C.soft || 1, e = e0 <= -s ? 0 : e0 >= s ? e0 : ((e0 + s) * (e0 + s)) / (4 * s);
        if (e > pen) { pen = e; out = P.clone().sub(c).setY(0).normalize(); tipP = P.clone(); }
      }
      let target = 0;
      if (pen > 0) {
        // about the chest's forward axis, outward (a fixed axis: a per-frame axis from the nearest finger could flip)
        T.ua.getWorldPosition(Q);
        target = Math.min(C.max * D2R, pen / Math.max(20, tipP.distanceTo(Q)));
      }
      this.bn.spine2.getWorldQuaternion(_qc).multiply(this.chestNinv);
      T.axis.set(0, 0, S === "R" ? -1 : 1).applyQuaternion(_qc);
      // spring toward what this frame needs (never below zero), applied about the last axis
      const a = Math.max(0, spring(T.s, target, C.w, dt || 1 / 30));
      if (a > 1e-4) rotateWorld(T.ua, T.axis, a);
      this.debug.clear[S] = [+pen.toFixed(2), +(a / D2R).toFixed(2)];
    }
  }

  _relaxHands(w) {
    if (w <= 1e-4 || !this.relax) return;
    const R = RELAX, tt = 2 * Math.PI * R.f * this.t;
    for (const r of this.relax) {
      const a = (r.d * R.strength + R.amp * D2R * r.life * Math.sin(tt + r.ph)) * w;
      if (a) r.b.quaternion.multiply(_qb.setFromAxisAngle(ZAX, a));
    }
  }

  // ---- standing --------------------------------------------------------------------------------------------------
  // The hips' sideways and forward travel is scaled by rs and soft-limited (ROOT), dy (cm) is added to their height, the
  // hips are lowered smoothly where a leg could not reach, and both legs are solved (two-bone IK, the take's own knee
  // direction) so the feet stay planted exactly where the neutral pose puts them.
  _ground(rs = 1, dy = 0, ry = 1, bw = ROOT.wb, ox = 0) {
    const r = this.bn.root.position, r0 = this.rootRest, R = ROOT, RP = this.bn.root.parent;
    r.x = r0.x + softClamp((r.x - r0.x) * rs + ox, R.x);
    r.z = r0.z + softClamp((r.z - r0.z) * rs, R.z);
    // the take's own rise and fall of the hips, scaled and smoothed (a quick dip of the hips bends the knees fast)
    if (!this.ry) this.ry = { x: 0, v: 0 };
    const yo = spring(this.ry, (r.y - r0.y) * ry, R.wy, this._dt || 1 / 30);
    // the gestures' bounce on a spring too: an interrupted bounce eases the hips back up instead of straightening the knees fast
    if (!this.bz) this.bz = { x: 0, v: 0 };
    r.y = r0.y + yo + spring(this.bz, dy, bw, this._dt || 1 / 30) - R.bend;
    this.obj.updateMatrixWorld(true);
    let low = 0;
    for (const l of this.legs) {
      const H = RP.worldToLocal(l.ua.getWorldPosition(_v));
      const hx = Math.hypot(H.x - l.Pp.x, H.z - l.Pp.z), vy = H.y - l.Pp.y, Lm = (l.a + l.b) * 0.9995;
      const e = vy - Math.sqrt(Math.max(0, Lm * Lm - hx * hx)), w = R.soft;
      low = Math.max(low, e <= -w ? 0 : e >= w ? e : ((e + w) * (e + w)) / (4 * w));
    }
    if (low > 0) { r.y -= low; this.obj.updateMatrixWorld(true); }
    this.rootLow = low;
    RP.getWorldQuaternion(_qe);
    let miss = 0;
    for (const l of this.legs) {
      l.P0.copy(l.Pp); RP.localToWorld(l.P0);
      l.Q0.copy(_qe).multiply(l.Qp);
      limbPole(l, l.pole0);
      miss = Math.max(miss, solveArm(l, l.P0, l.pole0, l.Q0));
      if (l.toe) l.toe.quaternion.copy(l.toeQ);
    }
    this.legMiss = Math.max(this.legMiss || 0, miss);
  }

  // ---- breathing -----------------------------------------------------------------------------------------------------
  _breathe(dt) {
    const B = BREATH, t = this.t, br = this.br;
    const f = B.f + B.df * (0.65 * Math.sin(2 * Math.PI * 0.031 * t + 1.3) + 0.35 * Math.sin(2 * Math.PI * 0.083 * t));
    br.ph = (br.ph + f * dt) % 1;
    const u = br.ph, ss = (x) => x * x * (3 - 2 * x);
    const x = (u < B.inhale ? ss(u / B.inhale) : 1 - ss((u - B.inhale) / (1 - B.inhale))) * (1 + B.amp * Math.sin(2 * Math.PI * 0.047 * t + 0.4));
    rotateWorld(this.bn.spine1, RIGHT, -B.spine * x * D2R);
    rotateWorld(this.bn.spine2, RIGHT, -B.chest * x * D2R);
    if (!this.cl) this.cl = { R: this.obj.getObjectByName("Bip01_R_Clavicle"), L: this.obj.getObjectByName("Bip01_L_Clavicle") };
    rotateWorld(this.cl.R, ZAX, -B.shoulders * x * D2R);
    rotateWorld(this.cl.L, ZAX, B.shoulders * x * D2R);
    this.breath = x;
  }

  // ---- the lowered wave ---------------------------------------------------------------------------------------------
  // The take's wrist path (relative to the shoulder, cm for a 49.3 cm arm) is moved from around L.from to around L.to,
  // its own swing kept at L.k (one share, or per axis x, y, z); or (L.A) the whole path scaled per axis about L.rest; phased in by the wrist's height (L.h: from, to) so the rise and the fall stay the take's.
  // The elbow is steered from the take's own toward L.pole; the hand keeps its orientation in the world (palm to the
  // viewer).
  _lower(L, w, gt = 0, pump = null) {
    const arm = this.arms[L.side || "R"], s = this.armScale;
    arm.ua.updateMatrixWorld(true);
    const S = arm.ua.getWorldPosition(_v), E = arm.fa.getWorldPosition(_v2), P = arm.hd.getWorldPosition(_v3);
    const rel = P.sub(S);
    const x = clamp((rel.y / s - L.h[0]) / (L.h[1] - L.h[0]), 0, 1), wh = x * x * (3 - 2 * x) * w;
    // the take's wide swing on the way up is kept closer to the body (soft limit, sideways), phased in smoothly
    const side = (L.side || "R") === "R" ? -1 : 1, lim = (L.xmax || 1e3) * s, xo0 = rel.x * side;
    const xl = clamp((xo0 - lim) / (0.4 * lim), 0, 1), wx = xl * xl * (3 - 2 * xl) * w;
    // per-axis scaling of the take's whole wrist path about the hanging rest (L.A, L.rest): smooth everywhere, so a fast
    // rise or fall stays as smooth as the take's; the elbow's direction moves toward L.pole on a spring
    if (L.A) {
      if (!this._ls) this._ls = new Map();
      let st = this._ls.get(L); if (!st) this._ls.set(L, (st = { x: 0, v: 0, h: { x: 0, v: 0 } }));
      // the hand keeps its orientation in the world (palm to the viewer) when raised, its own turn in the arm when low
      const hw = clamp(spring(st.h, x * x * (3 - 2 * x), L.handW || 7, this._dt || 1 / 30), 0, 1);
      // the raise gate: the wrist's height, followed on a spring (so a fast rise or fall never makes it jump)
      const gate = clamp(spring(st, x * x * (3 - 2 * x), L.gateW || 6, this._dt || 1 / 30), 0, 1);
      const pw = L.pole ? w * (1 - (L.poleGate || 0) + (L.poleGate || 0) * gate) : 0;
      if (w <= 1e-4 && pw <= 1e-4) return;
      const R0 = _v4.set(...L.rest).multiplyScalar(s);
      // the scaling is phased in by the gate (AGate: share of it that waits for the gate), so the low swings keep the take's
      // reach and the raised hand comes to its place beside the head
      const ag = 1 - (L.AGate || 0) + (L.AGate || 0) * gate, A = L.A;
      const Pf = new THREE.Vector3(R0.x + (1 + (A[0] - 1) * ag) * (rel.x - R0.x), R0.y + (1 + (A[1] - 1) * ag) * (rel.y - R0.y),
        R0.z + (1 + (A[2] - 1) * ag) * (rel.z - R0.z));
      // and a shift (cm, body axes) that comes in with the gate (the raised hand nearer the head)
      if (L.shift) Pf.add(_v4.set(...L.shift).multiplyScalar(s * gate));
      Pf.lerp(rel, 1 - w);
      const xo = Pf.x * side;
      if (xo > lim) Pf.x = side * (lim + (xo - lim) * (1 - 0.7 * w));
      Pf.add(S);
      const pole = limbPole(arm, E);
      if (pw > 0) pole.lerp(_v4.set(...L.pole).normalize(), pw).normalize();
      arm.hd.getWorldQuaternion(_qd);
      // the take's own forearm twist (about the bone), which the hinge solver drops: kept, so the hand's local turn stays
      // the take's
      const hq0 = _qa.copy(arm.hd.quaternion);
      const fq = arm.fa.quaternion, tl = Math.hypot(fq.x, fq.w) || 1;
      const tw = _qe.set(fq.x / tl, 0, 0, fq.w / tl);
      solveArm(arm, Pf, pole, null);
      arm.fa.quaternion.multiply(tw);
      arm.fa.updateMatrixWorld(true);
      arm.fa.getWorldQuaternion(_qb);
      arm.hd.quaternion.copy(hq0.slerp(_qb.invert().multiply(_qd), hw));
      arm.hd.updateMatrixWorld(true);
      return;
    }
    const wb = Math.max(wh, wx);
    if (wb <= 1e-4) return;
    const kk = [].concat(L.k), K3 = _v4.set(kk[0], kk[1] ?? kk[0], kk[2] ?? kk[0]);
    const tgt = new THREE.Vector3(...L.to).add(rel.clone().divideScalar(s).sub(new THREE.Vector3(...L.from)).multiply(K3)).multiplyScalar(s);
    // fist pumps (cm up, and forward if given), by gesture time
    if (pump) { const pp = spline(pump, gt); tgt.y += pp[0] * s; if (pp.length > 1) tgt.z += pp[1] * s; }
    const Pf = rel.lerp(tgt, wh);
    const xo = Pf.x * side;
    if (xo > lim) Pf.x = side * (lim + (xo - lim) * (1 - 0.7 * w));
    Pf.add(S);
    // the elbow: from the take's own direction (from the upper arm's frame, robust when the arm is straight) toward L.pole
    const pole = limbPole(arm, E).lerp(_v4.set(...L.pole).normalize(), wh).normalize();
    arm.hd.getWorldQuaternion(_qd);
    // the take's own arm, for the blend back to it where the IK fades out (the solver drops the forearm's own twist)
    const q0 = this._lq || (this._lq = [new THREE.Quaternion(), new THREE.Quaternion(), new THREE.Quaternion()]);
    q0[0].copy(arm.ua.quaternion); q0[1].copy(arm.fa.quaternion); q0[2].copy(arm.hd.quaternion);
    solveArm(arm, Pf, pole, _qd);
    if (wb < 1) {
      arm.ua.quaternion.copy(q0[0].slerp(arm.ua.quaternion, wb));
      arm.fa.quaternion.copy(q0[1].slerp(arm.fa.quaternion, wb));
      arm.hd.quaternion.copy(q0[2].slerp(arm.hd.quaternion, wb));
      arm.ua.updateMatrixWorld(true);
    }
  }

  // ---- head and look-at ---------------------------------------------------------------------------------------------
  _look(dt, cam, W, H, look) {
    const B = this.B, bn = this.bn, L = LOOK, lk = this.lk;
    // target angles from the eyes to the target (yaw > 0: to screen right; pitch > 0: down)
    let ty = 0, tp = 0, hs = 1;
    // idle glances while looking at the viewer (not during gestures)
    const gl = this.gl, G = GLANCE;
    if (look || !this.glances || this.current !== "idle") { gl.viewerSince = this.t; gl.until = -1; if (gl.next < this.t + G.every[0] * 0.5) gl.next = this.t + G.every[0] * 0.5; }
    else if (this.t >= gl.next && this.t - gl.viewerSince >= G.after) {
      const r = this.rand;
      gl.until = this.t + G.dur[0] + r() * (G.dur[1] - G.dur[0]);
      gl.ty = (r() < 0.5 ? -1 : 1) * (G.yaw[0] + r() * (G.yaw[1] - G.yaw[0]));
      gl.tp = G.pitch[0] + r() * (G.pitch[1] - G.pitch[0]);
      gl.next = gl.until + G.every[0] + r() * (G.every[1] - G.every[0]);
    }
    if (!look && this.t < gl.until) { ty = gl.ty; tp = gl.tp; hs = G.head; }
    if (look && cam) {
      B.eyeR.getWorldPosition(_v); B.eyeL.getWorldPosition(_v2); _v.add(_v2).multiplyScalar(0.5);
      _v3.set(10, 0, 0).applyQuaternion(cam.quaternion).add(_v);
      _v.project(cam); _v3.project(cam);
      const ex = (_v.x + 1) / 2 * W, ey = (1 - _v.y) / 2 * H, ppc = Math.abs(((_v3.x - _v.x) / 2) * W) / 10;
      const D = L.depth * ppc;
      ty = Math.atan2(look[0] - ex, D); tp = Math.atan2(look[1] - ey, Math.hypot(D, look[0] - ex));
      ty = clamp(ty, -L.maxTarget[0], L.maxTarget[0]); tp = clamp(tp, -L.maxTarget[2], L.maxTarget[1]);
    }
    if (Math.abs(ty - lk.ty) + Math.abs(tp - lk.tp) > 0.02) {
      if (Math.abs(ty - lk.ty) + Math.abs(tp - lk.tp) > 0.2) this._blinkSoon(0.02);
      lk.changedAt = this.t;
    }
    lk.ty = ty; lk.tp = tp;
    // eyes: a quick, smooth jump to the target (world angles)
    spring(lk.eyeY, ty, L.wEye, dt); spring(lk.eyeP, tp, L.wEye, dt);
    // head and chest follow, the head after a short latency
    // looking down to one side: the head's yaw is held lower (the chest takes part of it); far looks: the chest turns more
    const dn = smooth01((tp - L.down[0]) / (L.down[1] - L.down[0])), myaw = L.maxHead[0] + (L.downYaw - L.maxHead[0]) * dn;
    const hy = ty * L.head[0] * hs, give = clamp(hy, -L.maxHead[0], L.maxHead[0]) - clamp(hy, -myaw, myaw);
    const spG = clamp(ty * L.spine[0] + Math.sign(ty) * Math.max(0, Math.abs(ty) - L.far) * L.chest + give * L.downChest, -L.maxChest, L.maxChest);
    if (this.t - lk.changedAt >= L.latency) {
      lk.hgY = clamp(hy, -myaw, myaw);
      lk.hgP = clamp(tp * L.head[1] * hs, -L.maxHead[2], L.maxHead[1]);
      lk.hgR = clamp(-L.tilt * lk.hgY * Math.max(0, lk.hgP) / Math.max(1e-3, L.head[1]), -L.maxTilt, L.maxTilt);
    }
    spring(lk.headY, lk.hgY, L.wHead, dt); spring(lk.headP, lk.hgP, L.wHead, dt);
    if (!lk.headR) lk.headR = { x: 0, v: 0 };
    spring(lk.headR, lk.hgR || 0, L.wHead * 0.8, dt);
    spring(lk.spY, spG, L.wSpine, dt);
    // the eyes ease back toward the middle once the head has arrived
    if (!lk.ease) lk.ease = { x: 0, v: 0 };
    const arrived = this.t - lk.changedAt > L.latency + 0.1 && Math.abs(lk.headY.x - lk.hgY) + Math.abs(lk.headP.x - lk.hgP) < 0.03;
    spring(lk.ease, arrived ? L.ease : 0, L.wEase, dt); spring(lk.spP, Math.max(0, tp) * L.spine[1], L.wSpine, dt);
    // chest share
    rotateWorld(bn.spine1, UP, lk.spY.x * 0.45); rotateWorld(bn.spine2, UP, lk.spY.x * 0.55);
    rotateWorld(bn.spine1, RIGHT, lk.spP.x * 0.5); rotateWorld(bn.spine2, RIGHT, lk.spP.x * 0.5);
    // the head: the look plus part of the takes' own deviation from the neutral posture
    const Hq = _qc; bn.head.getWorldQuaternion(Hq);
    const dev = _qd.multiplyQuaternions(Hq, this.Ninv);
    _e.setFromQuaternion(dev, "YXZ");
    this.debug.dev = [_e.y, _e.x, _e.z];
    _e2.set(_e.x * this.keep.p, _e.y * this.keep.y, _e.z * this.keep.r, "YXZ");
    const kept = _qe.setFromEuler(_e2);
    const T = new THREE.Quaternion().setFromEuler(_e.set(lk.headP.x + (this._hx ? this._hx.p : 0), lk.headY.x + (this._hx ? this._hx.y : 0), lk.headR.x + (this._hx ? this._hx.r : 0), "YXZ")).multiply(kept).multiply(this.restW);
    // spread the correction over neck and head
    const C = _qa.copy(T).multiply(Hq.invert());
    const Cn = new THREE.Quaternion().slerpQuaternions(_I, C, L.neck);
    rotateWorldQ(bn.neck, Cn);
    bn.head.getWorldQuaternion(Hq);
    rotateWorldQ(bn.head, _qb.copy(T).multiply(Hq.invert()));
  }

  // what the photo head shows (as companion3d computes it)
  _shown() {
    const c = this.headCfg;
    this.bn.head.getWorldQuaternion(_qc); _qc.multiply(_qd.copy(this.restW).invert());
    _e.setFromQuaternion(_qc, "YXZ");
    return { yaw: softClamp(_e.y * c.yawK, c.maxYaw), pitch: softClamp(_e.x * c.pitchK, c.maxPitch), roll: softClamp(-_e.z * c.rollK, c.maxRoll) };
  }

  _blinkSoon(delay) { if (this.t - this.blink.start > 0.5) this.blink.next = Math.min(this.blink.next, delay); }

  _face(dt, face) {
    const L = LOOK, lk = this.lk, sh = this._shown();
    this.debug.shown = sh;
    // eyes in the head: the gaze (world) minus what the head shows; iris offset ~ 2 sin(angle) iris radii
    const ek = 1 - (lk.ease ? lk.ease.x : 0);
    const ey = clamp((lk.eyeY.x - sh.yaw) * ek, -L.maxEye[0], L.maxEye[0]);
    const ep = clamp((lk.eyeP.x - sh.pitch) * ek, -L.maxEye[2], L.maxEye[1]);
    face.gaze.x = 2 * Math.sin(ey); face.gaze.y = 2 * Math.sin(ep);
    // blinks: every 2.2-5.5 s, and with large gaze shifts; close in 0.07 s, open in 0.17 s
    const b = this.blink;
    b.next -= dt;
    if (b.next <= 0) { b.start = this.t; b.next = 2.2 + 3.3 * this.rand(); if (this.rand() < 0.12) b.double = true; }
    const u = this.t - b.start;
    let bl = 0;
    if (u < 0.07) bl = Math.sin((u / 0.07) * Math.PI / 2);
    else if (u < 0.1) bl = 1;
    else if (u < 0.27) { const s = (u - 0.1) / 0.17; bl = 1 - s * s * (3 - 2 * s); }
    else if (b.double && u > 0.42) { b.double = false; b.start = this.t; }
    face.blink = bl;
    // brows: lifted a little by happy gestures
    let br = 0;
    for (const g of this.gestures) br = Math.max(br, (g.s.brow || 0) * g.fade.w);
    face.brow = Math.max(0, spring(this.brow, br, 6, dt));
  }
}
