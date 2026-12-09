"""Main process: the FastAPI server, the WebSocket and the sessions.

Start it from the project folder with   python -m backend.main
then open http://127.0.0.1:8000 (or start the Electron window in desktop/).

The processes (see "Inference pipeline" in our System Design):
    main      this file: FastAPI + WebSocket + session manager
    capture   backend/capture.py: microphone, ring buffer, Silero VAD
    emotion   backend/emotion_worker.py: ONNX WavLM Base+ head, openSMILE, mood rules
    asr       backend/asr_worker.py: faster-whisper with local agreement
"""
from __future__ import annotations

import asyncio
import json
import multiprocessing as mp
import queue
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from backend.asr_worker import asr_process
from backend.capture import capture_process, list_input_devices
from backend.config import ROOT, load_config
from backend.emotion_worker import emotion_process
from backend.report import build_report

CFG = load_config()
SESSIONS = CFG.path(CFG.sessions_dir)
SESSIONS.mkdir(parents=True, exist_ok=True)


class Backend:
    """Starts the worker processes and keeps track of the current session."""

    def __init__(self):
        self.ctx = mp.get_context("spawn")  # spawn works the same on Windows, macOS and Linux
        self.emo_q = self.ctx.Queue(maxsize=1)
        self.asr_q = self.ctx.Queue(maxsize=CFG.asr_queue_size)
        self.out_q = self.ctx.Queue()
        self.stop_all = self.ctx.Event()
        self.capture_stop = None
        self.capture = None
        self.workers: list = []
        self.clients: set[WebSocket] = set()
        self.state = {"emotion_ready": None, "asr_ready": None, "asr_model": None,
                      "mic_active": False, "session": None}
        self.session: dict | None = None
        self.pending_utts: set[int] = set()
        self.done_utts: set[int] = set()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.aq: asyncio.Queue | None = None

    # ---------------------------------------------------------------- workers
    def start_workers(self) -> None:
        cfg = CFG.to_dict()
        self.workers = [
            self.ctx.Process(target=emotion_process, args=(cfg, self.emo_q, self.out_q, self.stop_all),
                             name="emotion", daemon=True),
            self.ctx.Process(target=asr_process, args=(cfg, self.asr_q, self.out_q, self.stop_all),
                             name="asr", daemon=True),
        ]
        for p in self.workers:
            p.start()
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        """Passes messages from the workers on to the asyncio side."""
        while not self.stop_all.is_set():
            try:
                msg = self.out_q.get(timeout=0.5)
            except queue.Empty:
                continue
            except (EOFError, OSError):
                break
            msg.setdefault("t_received", time.time())
            self.loop.call_soon_threadsafe(self.aq.put_nowait, msg)

    async def dispatch(self) -> None:
        while True:
            msg = await self.aq.get()
            self._record(msg)
            await self.broadcast(msg)

    def shutdown(self) -> None:
        self.stop_capture()
        self.stop_all.set()
        for p in self.workers:
            p.join(timeout=3)
            if p.is_alive():
                p.terminate()

    # ---------------------------------------------------------------- session
    def start_session(self, device, mode: str) -> dict:
        if self.session is not None:
            raise RuntimeError("A session is already running")
        sid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
        self.session = {"id": sid, "mode": mode, "device": device, "started_at": time.time(),
                        "ended_at": None, "config": CFG.to_dict(), "moods": [], "transcripts": [],
                        "events": []}
        self.pending_utts.clear()
        self.done_utts.clear()
        for q in (self.emo_q, self.asr_q):
            try:
                q.put_nowait({"kind": "reset"})
            except queue.Full:
                pass
        raw_path = str(SESSIONS / f"{sid}.wav") if CFG.save_raw_audio else None
        self.capture_stop = self.ctx.Event()
        self.capture = self.ctx.Process(
            target=capture_process,
            args=(CFG.to_dict(), device, self.emo_q, self.asr_q, self.out_q, self.capture_stop, raw_path),
            name="capture", daemon=True)
        self.capture.start()
        self.state["session"] = sid
        return {"type": "session_started", "session_id": sid, "mode": mode}

    def stop_capture(self) -> None:
        if self.capture is not None:
            self.capture_stop.set()
            self.capture.join(timeout=5)
            if self.capture.is_alive():
                self.capture.terminate()
            self.capture = None

    async def stop_session(self) -> dict | None:
        if self.session is None:
            return None
        await asyncio.to_thread(self.stop_capture)
        # wait a bit so the ASR worker can finish the utterances still in its queue
        deadline = time.time() + 30
        while self.pending_utts and time.time() < deadline:
            await asyncio.sleep(0.25)
        await asyncio.sleep(0.3)
        s, self.session = self.session, None
        s["ended_at"] = time.time()
        s["report"] = build_report(s)
        (SESSIONS / f"{s['id']}.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
        self.state["session"] = None
        return {"type": "session_report", "session_id": s["id"], "report": s["report"]}

    def _record(self, msg: dict) -> None:
        t = msg.get("type")
        if t == "status":
            for k in ("emotion_ready", "asr_ready", "asr_model", "mic_active"):
                if k in msg:
                    self.state[k] = msg[k]
        if t == "utterance_queued" and msg["utt_id"] not in self.done_utts:
            self.pending_utts.add(msg["utt_id"])
        if t == "transcript" and msg.get("final"):
            self.pending_utts.discard(msg["utt_id"])
            self.done_utts.add(msg["utt_id"])
        s = self.session
        if s is None:
            return
        now = time.time()
        if t == "emotion":
            s["moods"].append({k: msg.get(k) for k in (
                "mood", "candidate_mood", "top_emotion", "confidence", "probs", "loudness",
                "pitch_semitones", "latency_ms", "proc_ms", "rtf")} | {"t": now})
        elif t == "transcript":
            keep = ("utt_id", "final", "audio_s", "proc_ms", "rtf", "latency_ms", "asr_model")
            entry = {k: msg.get(k) for k in keep} | {"t": now}
            if msg.get("final"):
                entry |= {"text": msg.get("text", ""), "words": msg.get("words", [])}
            s["transcripts"].append(entry)
        elif t in ("status", "vad"):
            s["events"].append(msg | {"t": now})

    async def broadcast(self, msg: dict) -> None:
        dead = []
        for ws in self.clients:
            try:
                await ws.send_json(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)


backend = Backend()


@asynccontextmanager
async def lifespan(app: FastAPI):
    backend.loop = asyncio.get_running_loop()
    backend.aq = asyncio.Queue()
    backend.start_workers()
    task = asyncio.create_task(backend.dispatch())
    yield
    task.cancel()
    await backend.stop_session()
    backend.shutdown()


app = FastAPI(title="Chi-Chi", lifespan=lifespan)


@app.get("/api/status")
def status():
    return backend.state


@app.get("/api/devices")
def devices():
    try:
        return list_input_devices()
    except Exception as exc:
        raise HTTPException(500, f"Could not list microphones: {exc}")


@app.get("/api/sessions")
def sessions():
    out = []
    for p in sorted(SESSIONS.glob("*.json"), reverse=True):
        s = json.loads(p.read_text(encoding="utf-8"))
        r = s.get("report", {})
        out.append({"id": s["id"], "mode": s.get("mode"), "started_at": s["started_at"],
                    "duration_s": r.get("duration_s"), "words": r.get("words")})
    return out


@app.get("/api/sessions/{sid}")
def session_detail(sid: str):
    p = SESSIONS / f"{Path(sid).name}.json"
    if not p.exists():
        raise HTTPException(404, "Session not found")
    return json.loads(p.read_text(encoding="utf-8"))


@app.delete("/api/sessions/{sid}")
def delete_session(sid: str):
    removed = 0
    for ext in (".json", ".wav"):
        p = SESSIONS / f"{Path(sid).name}{ext}"
        if p.exists():
            p.unlink()
            removed += 1
    return {"removed": removed}


@app.delete("/api/sessions")
def delete_all_sessions():
    n = 0
    for p in list(SESSIONS.glob("*.json")) + list(SESSIONS.glob("*.wav")):
        p.unlink()
        n += 1
    return {"removed": n}


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    backend.clients.add(ws)
    await ws.send_json({"type": "hello", **backend.state, "language": CFG.asr_language})
    try:
        while True:
            msg = await ws.receive_json()
            action = msg.get("action")
            try:
                if action == "start":
                    reply = backend.start_session(msg.get("device"), msg.get("mode", "practice"))
                    await backend.broadcast(reply)
                elif action == "stop":
                    await backend.broadcast({"type": "status", "level": "info", "source": "main",
                                             "message": "Finishing transcription..."})
                    reply = await backend.stop_session()
                    if reply:
                        await backend.broadcast(reply)
            except Exception as exc:
                await ws.send_json({"type": "status", "level": "error", "source": "main", "message": str(exc)})
    except WebSocketDisconnect:
        backend.clients.discard(ws)


app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")


def main():
    import uvicorn
    print(f"\n  Chi-Chi running at http://{CFG.host}:{CFG.port}  (Ctrl+C to stop)\n")
    uvicorn.run(app, host=CFG.host, port=CFG.port, log_level="warning")


if __name__ == "__main__":
    mp.freeze_support()
    main()
