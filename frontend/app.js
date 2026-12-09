// Talks to the backend over the WebSocket and switches between the 3 screens (setup, live, summary).
import { renderPet } from "./pet/pet.js";

const $ = (id) => document.getElementById(id);
const MOOD_LABEL = {
  nervous: "Nervous-sounding", tense: "Tense-sounding", excited: "Excited-sounding",
  confident: "Confident-sounding", low_energy: "Low energy", calm: "Calm-sounding", listening: "Listening",
};
let ws = null;
let currentMood = null;
let lastSessionId = null;
let finalText = "";

// ---------------------------------------------------------------- screens
function show(name) {
  for (const s of ["setup", "live", "summary"]) $(`screen-${s}`).classList.toggle("hidden", s !== name);
}
function setStatus(text, level = "info") {
  const el = $("status");
  el.textContent = text;
  el.className = `status ${level}`;
}
function setMood(mood, text, confidence) {
  if (mood !== currentMood) { renderPet($("pet"), mood); currentMood = mood; }
  $("moodText").textContent = text || MOOD_LABEL[mood] || mood;
  $("confBar").style.width = confidence == null ? "0%" : `${Math.round(confidence * 100)}%`;
}

// ---------------------------------------------------------------- websocket
function connect() {
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onopen = () => { $("conn").textContent = "online"; $("conn").className = "pill on"; };
  ws.onclose = () => {
    $("conn").textContent = "offline"; $("conn").className = "pill off";
    setTimeout(connect, 1500);  // backend restarting? keep trying
  };
  ws.onmessage = (ev) => handle(JSON.parse(ev.data));
}
function send(obj) { if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj)); }

function readyText(v, ok) { return v === true ? ok : v === false ? "not available" : "loading..."; }

function handle(msg) {
  switch (msg.type) {
    case "hello":
      $("emoReady").textContent = readyText(msg.emotion_ready, "ready");
      $("asrReady").textContent = readyText(msg.asr_ready, `ready (Whisper ${msg.asr_model}, ${msg.language})`);
      if (msg.session) { show("live"); }
      break;
    case "status":
      if ("emotion_ready" in msg) $("emoReady").textContent = readyText(msg.emotion_ready, "ready");
      if ("asr_ready" in msg) $("asrReady").textContent = readyText(msg.asr_ready, `ready (Whisper ${msg.asr_model})`);
      if ("mic_active" in msg) {
        $("mic").textContent = msg.mic_active ? "mic on" : "mic off";
        $("mic").className = msg.mic_active ? "pill rec" : "pill off";
      }
      setStatus(msg.message, msg.level);
      break;
    case "session_started":
      lastSessionId = msg.session_id;
      finalText = "";
      $("finalText").textContent = ""; $("confirmedText").textContent = ""; $("provText").textContent = "";
      setMood("listening", null, null);
      show("live");
      break;
    case "level":
      $("levelBar").style.width = `${Math.max(0, Math.min(100, (msg.db + 60) * 1.8))}%`;
      break;
    case "emotion":
      setMood(msg.mood, msg.mood_text, msg.confidence);
      break;
    case "transcript":
      if (msg.final) {
        if (msg.text) finalText += (finalText ? " " : "") + msg.text;
        $("finalText").textContent = finalText;
        $("confirmedText").textContent = ""; $("provText").textContent = "";
      } else {
        $("confirmedText").textContent = msg.confirmed;
        $("provText").textContent = msg.provisional;
      }
      $("transcriptBox").scrollTop = $("transcriptBox").scrollHeight;
      break;
    case "session_report":
      renderSummary(msg.report);
      show("summary");
      loadSessions();
      break;
  }
}

// ---------------------------------------------------------------- summary
function fmtPct(obj) {
  return Object.entries(obj || {}).map(([k, v]) => `<tr><td>${MOOD_LABEL[k] || k}</td><td>${v}%</td></tr>`).join("");
}
function fmtCounts(obj) {
  const e = Object.entries(obj || {});
  return e.length ? e.map(([k, v]) => `"${k}" x${v}`).join(", ") : "none detected";
}
function fmtLat(s) { return s ? `${s.median} ms (p90 ${s.p90})` : "n/a"; }

function renderSummary(r) {
  const esc = (t) => (t || "").replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
  $("summary").innerHTML = `
    <div class="summary-grid">
      <div class="stat"><b>${Math.round(r.duration_s)} s</b><span>session length</span></div>
      <div class="stat"><b>${Math.round(r.speaking_s)} s</b><span>speaking time</span></div>
      <div class="stat"><b>${r.words}</b><span>words</span></div>
      <div class="stat"><b>${r.words_per_minute ?? "n/a"}</b><span>words per minute</span></div>
    </div>
    <h2>How your voice was estimated to sound</h2>
    <table>${fmtPct(r.mood_time_percent) || "<tr><td>No mood estimates</td></tr>"}</table>
    <p><b>Filler words:</b> ${fmtCounts(r.fillers)}<br><b>Hedges:</b> ${fmtCounts(r.hedges)}</p>
    ${r.tips.length ? `<ul>${r.tips.map((t) => `<li>${esc(t)}</li>`).join("")}</ul>` : ""}
    <details><summary>Transcript</summary><p>${esc(r.transcript) || "(empty)"}</p></details>
    <details><summary>Technical measurements</summary>
      <table>
        <tr><td>Emotion update delay</td><td>${fmtLat(r.latency.emotion_update_ms)}</td></tr>
        <tr><td>Transcript delay (partial)</td><td>${fmtLat(r.latency.transcript_partial_ms)}</td></tr>
        <tr><td>Transcript delay (final)</td><td>${fmtLat(r.latency.transcript_final_ms)}</td></tr>
        <tr><td>ASR real-time factor</td><td>${r.latency.asr_rtf ? r.latency.asr_rtf.median : "n/a"}</td></tr>
      </table>
    </details>
    <p class="note">${esc(r.disclaimer)}</p>`;
}

async function loadSessions() {
  const list = await fetch("/api/sessions").then((r) => r.json()).catch(() => []);
  $("sessionList").innerHTML = list.length ? list.map((s) =>
    `<li data-id="${s.id}"><span>${new Date(s.started_at * 1000).toLocaleString()} · ${s.mode}</span>
     <span>${Math.round(s.duration_s || 0)} s · ${s.words ?? 0} words</span></li>`).join("")
    : "<li>No saved sessions</li>";
  for (const li of $("sessionList").querySelectorAll("li[data-id]")) {
    li.onclick = async () => {
      const s = await fetch(`/api/sessions/${li.dataset.id}`).then((r) => r.json());
      lastSessionId = s.id; renderSummary(s.report); show("summary");
    };
  }
}

async function loadDevices() {
  const list = await fetch("/api/devices").then((r) => r.json()).catch(() => []);
  for (const d of list) {
    const o = document.createElement("option");
    o.value = d.id; o.textContent = `${d.name} (${d.hostapi})${d.is_default ? " - default" : ""}`;
    $("device").appendChild(o);
  }
}

// ---------------------------------------------------------------- controls
$("startBtn").onclick = () => {
  const mode = $("mode").value;
  document.body.classList.remove("mode-practice", "mode-presentation", "mode-meeting");
  document.body.classList.add(`mode-${mode}`);
  const dev = $("device").value;
  send({ action: "start", device: dev === "" ? null : Number(dev), mode });
};
$("stopBtn").onclick = () => send({ action: "stop" });
$("againBtn").onclick = () => show("setup");
$("deleteBtn").onclick = async () => {
  if (lastSessionId) await fetch(`/api/sessions/${lastSessionId}`, { method: "DELETE" });
  show("setup"); loadSessions();
};
$("deleteAllBtn").onclick = async () => {
  if (!confirm("Delete all saved sessions from this laptop?")) return;
  await fetch("/api/sessions", { method: "DELETE" }); loadSessions();
};
$("compactBtn").onclick = () => document.body.classList.toggle("compact");
if (new URLSearchParams(location.search).get("compact")) document.body.classList.add("compact");

renderPet($("pet"), "listening");
loadDevices();
loadSessions();
connect();
