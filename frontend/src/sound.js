// Tiny Web Audio sound effects for chat events. Tones are synthesized on the
// fly (no audio files to fetch/host), so this has zero network cost and
// nothing to fail to load. Muting is persisted so a reload respects it.

const STORAGE_KEY = "support_sound_muted";

let ctx = null;
let muted = false;
try {
  muted = localStorage.getItem(STORAGE_KEY) === "1";
} catch {
  // localStorage unavailable (private mode, etc.) — default to unmuted.
}

function getContext() {
  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  if (!AudioContextClass) return null;
  if (!ctx) ctx = new AudioContextClass();
  if (ctx.state === "suspended") ctx.resume();
  return ctx;
}

function tone(audioCtx, freq, startTime, duration, peakGain, type) {
  const osc = audioCtx.createOscillator();
  const gain = audioCtx.createGain();
  osc.type = type;
  osc.frequency.value = freq;
  gain.gain.setValueAtTime(0.0001, startTime);
  gain.gain.linearRampToValueAtTime(peakGain, startTime + 0.015);
  gain.gain.exponentialRampToValueAtTime(0.0001, startTime + duration);
  osc.connect(gain);
  gain.connect(audioCtx.destination);
  osc.start(startTime);
  osc.stop(startTime + duration + 0.02);
}

export function isSoundMuted() {
  return muted;
}

export function setSoundMuted(value) {
  muted = value;
  try {
    localStorage.setItem(STORAGE_KEY, value ? "1" : "0");
  } catch {
    // ignore
  }
}

export function playSendSound() {
  if (muted) return;
  const audioCtx = getContext();
  if (!audioCtx) return;
  tone(audioCtx, 720, audioCtx.currentTime, 0.09, 0.05, "sine");
}

export function playReceiveSound() {
  if (muted) return;
  const audioCtx = getContext();
  if (!audioCtx) return;
  const t = audioCtx.currentTime;
  tone(audioCtx, 523.25, t, 0.11, 0.055, "sine");
  tone(audioCtx, 659.25, t + 0.07, 0.15, 0.055, "sine");
}

export function playErrorSound() {
  if (muted) return;
  const audioCtx = getContext();
  if (!audioCtx) return;
  tone(audioCtx, 220, audioCtx.currentTime, 0.2, 0.05, "triangle");
}
