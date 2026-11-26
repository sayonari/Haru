"""Haru Lab: the web demo plus a page that measures a conversation frame by frame.

    python -m haru.lab --hf-repo higurashi-ai/Haru-4B     # then open http://localhost:8998/lab

Everything of :mod:`haru.server` is served unchanged; ``/lab`` is added next to
it and shares the model. A lab conversation runs over its own WebSocket
(``/api/lab/chat``) that carries raw 16-bit PCM at 24 kHz in both directions, so
no audio codec sits between the microphone and the model, and every model frame
arrives with its measurements:

* compute time of each stage (codec encode, language model, text sampling,
  audio head, codec decode), measured with the GPU synchronized,
* the time the user frame waited at the server before its step began,
* the probabilities of PAD and EOP (stay silent / start speaking),
* the text token and the new text.

Client to server: binary messages are little-endian int16 PCM; text messages
are JSON (``{"type": "ping", "t": ...}`` or ``{"type": "config", ...}`` to
change ``eop_bias``, ``temperature``, ``top_k``, ``top_p`` or ``guidance_scale``
while the conversation runs).

Server to client: text messages are JSON (``ready``, ``pong``, ``config``,
``error``); a binary message is one model frame: uint32 length of a JSON
header, the header, then 3200 int16 samples.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import struct
import threading
import time
import uuid
from collections import OrderedDict
from importlib import resources
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
import torch
from aiohttp import web

from .audio import SAMPLE_RATE
from .backends import LocalBackend
from .sampling import sample_token
from .server import (
    BUFFER_FLAGS, FRAME_SAMPLES, MAX_STORED, SYSTEM_PROMPT_MAX_CHARS, DemoServer, FrameBuffer, ServerOptions,
    build_parser,
)
from .session import DuplexConfig, DuplexSession, Frame

logger = logging.getLogger("haru.lab")

LIVE_FIELDS = {  # settings a client may change during a conversation: name -> (type, low, high)
    "eop_bias": (float, -20.0, 20.0),
    "temperature": (float, 0.0, 2.0),
    "top_k": (int, 1, 1000),
    "top_p": (float, 0.01, 1.0),
    "guidance_scale": (float, 1.0, 2.0),
}
CLIENT_SILENCE_SECONDS = 15


def _clamped(name: str, value: Any) -> float | int | None:
    kind, low, high = LIVE_FIELDS[name]
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return kind(min(max(number, low), high))


class LabSession(DuplexSession):
    """A :class:`DuplexSession` that times the stages of every frame.

    ``last_stats`` holds the measurements of the frame returned last. The GPU
    is synchronized between stages, which costs a little speed but makes the
    stage times add up to the frame's compute time.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_stats: dict[str, Any] = {}
        self._cuda = self.model.device.type == "cuda"

    def _now(self) -> float:
        if self._cuda:
            torch.cuda.synchronize(self.model.device)
        return time.perf_counter()

    @torch.no_grad()
    def step(self, user_audio):
        if self._latent is None:
            raise RuntimeError("call start() first")
        model = self.model
        t0 = self._now()
        audio = torch.as_tensor(user_audio, dtype=torch.float32).reshape(1, -1)
        if audio.shape[1] != self.frame_samples:
            raise ValueError(f"a user frame is {self.frame_samples} samples, got {audio.shape[1]}")
        user_latent = model.codec.sample(self._codec.encode(audio), self._generator).float()
        t1 = self._now()
        embeddings = model.embed(self._token[None], self._latent[None], user_latent)
        hidden = model(embeddings, self._cache)[:, -1]
        t2 = self._now()
        return self._emit(hidden, t0, {"enc": t1 - t0, "lm": t2 - t1}, t2)

    def _emit(self, hidden, started, stages=None, t2=None) -> Frame:
        model, cfg = self.model, self.config
        if t2 is None:  # frame 0: everything before is the prompt
            t2 = self._now()
            stages = {"prompt": t2 - started}
        logits = model.logits(hidden)
        if self._dry is not None:
            self._dry.apply(logits[0])
        logits[:, self._stream_ids] = model.logits_fp32(hidden, self._stream_ids)
        if cfg.eop_bias:
            logits[:, self.eop_id] += cfg.eop_bias
        probs = torch.softmax(logits[0].float(), dim=-1)
        p_pad, p_eop = float(probs[self.pad_id]), float(probs[self.eop_id])
        forced = self._force_text > 0
        if forced:
            logits[:, self._banned] = float("-inf")
            self._force_text -= 1
        token = sample_token(logits, cfg.temperature, cfg.top_k, cfg.top_p, self._generator)
        token_id = int(token)
        t3 = self._now()

        noise = torch.randn(
            1, model.config.latent_dim, device=hidden.device, dtype=model.dtype, generator=self._generator
        )
        latent = model.unscale_latents(model.head.sample(hidden, noise, cfg.guidance_scale))
        t4 = self._now()
        audio = self._codec.decode(latent[None])[0].float().clamp(-1.0, 1.0)
        pcm = audio.cpu().numpy()
        t5 = self._now()

        self._token, self._latent = token, latent
        if self._dry is not None:
            self._dry.update(token_id)
        text = self._detokenizer.push(token_id)
        frame = Frame(audio=pcm, token=token_id, text=text, index=self.index, seconds=t5 - started)
        stages = dict(stages or {})
        stages.update(txt=t3 - t2, head=t4 - t3, dec=t5 - t4)
        self.last_stats = {
            "i": frame.index,
            "token": token_id,
            "kind": "pad" if token_id == self.pad_id else "eop" if token_id == self.eop_id else "text",
            "text": text,
            "p_pad": round(p_pad, 5),
            "p_eop": round(p_eop, 5),
            "forced": forced,
            "ms": {name: round(1000 * seconds, 3) for name, seconds in stages.items()},
            "total_ms": round(1000 * frame.seconds, 3),
            "positions": self.prompt_length + self.index + 1,
            "gpu_mb": round(torch.cuda.memory_allocated(model.device) / 2**20, 1) if self._cuda else None,
        }
        self.index += 1
        frame.done = self.index >= cfg.max_frames
        return frame

    def step_with_stats(self, user_audio) -> tuple[Frame, dict[str, Any]]:
        frame = self.step(user_audio)
        return frame, self.last_stats

    def start_with_stats(self) -> tuple[Frame, dict[str, Any]]:
        frame = self.start()
        return frame, self.last_stats


def pack_frame(header: dict[str, Any], audio: np.ndarray) -> bytes:
    head = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode()
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    return struct.pack("<I", len(head)) + head + pcm


class Lab:
    """The lab routes of a :class:`DemoServer` with a :class:`LocalBackend`."""

    def __init__(self, server: DemoServer, log_dir: Path | None = None, keep_warm: bool = True):
        if not isinstance(server.backend, LocalBackend):
            raise ValueError("the lab needs the local backend")
        self.server = server
        self.backend: LocalBackend = server.backend
        self.log_dir = log_dir
        # Between two frames the worker thread has nothing to do for most of the 133 ms. A CPU core
        # that idles like this drops to a low frequency, and the next frame, whose time is mostly
        # per-operation overhead on that core, takes much longer (measured: 34 ms -> 60 ms of
        # language model time). With ``keep_warm`` the worker runs tiny tensor operations until the
        # next frame arrives, which costs one busy core during a conversation.
        self.keep_warm = keep_warm
        self.static_dir = Path(str(resources.files("haru") / "static_lab"))
        self.sessions: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def add_routes(self, app: web.Application) -> None:
        app.router.add_get("/lab", self.handle_page)
        app.router.add_get("/lab/", self.handle_page)
        app.router.add_get("/api/lab/info", self.handle_info)
        app.router.add_post("/api/lab/session", self.handle_create_session)
        app.router.add_get("/api/lab/chat", self.handle_chat)

    async def handle_page(self, _request: web.Request) -> web.StreamResponse:
        return web.FileResponse(self.static_dir / "index.html", headers={"Cache-Control": "no-store"})

    async def handle_info(self, _request: web.Request) -> web.Response:
        model = self.backend.model
        info: dict[str, Any] = {
            "ready": self.backend.ready(),
            "model": str(self.backend.model_path),
            "codec_backend": self.backend.codec_backend,
            "torch": torch.__version__,
            "frame_samples": FRAME_SAMPLES,
            "sample_rate": SAMPLE_RATE,
            "logging": self.log_dir is not None,
            "keep_warm": self.keep_warm,
            "live_fields": {name: [low, high] for name, (_, low, high) in LIVE_FIELDS.items()},
        }
        if model is not None:
            info["device"] = str(model.device)
            info["dtype"] = str(model.dtype).replace("torch.", "")
            if model.device.type == "cuda":
                info["gpu"] = torch.cuda.get_device_name(model.device)
        return web.json_response(info, headers={"Cache-Control": "no-store"})

    async def handle_create_session(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            return web.json_response({"error": "The request body is not a JSON object."}, status=400)
        system_prompt = str(body.get("system_prompt") or "").strip()
        if len(system_prompt) > SYSTEM_PROMPT_MAX_CHARS:
            return web.json_response({"error": "The system prompt is too long."}, status=400)
        reference = None
        reference_id = str(body.get("reference_audio_id") or "")
        if reference_id:
            reference = self.server._reference(reference_id)
            if reference is None:
                return web.json_response({"error": "The reference audio was not found; upload it again."}, status=404)
        config = DuplexConfig(
            max_frames=self.server.max_frames,
            speak_first=bool(body.get("speak_first")),
            codec_backend=self.backend.codec_backend,
            codec_num_stages=self.backend.codec_num_stages,
        )
        for name in LIVE_FIELDS:
            if name in body and (value := _clamped(name, body[name])) is not None:
                setattr(config, name, value)
        if isinstance(body.get("seed"), int):
            config.seed = body["seed"]
        session_id = uuid.uuid4().hex
        keep_warm = bool(body["keep_warm"]) if isinstance(body.get("keep_warm"), bool) else self.keep_warm
        self.sessions[session_id] = {"system_prompt": system_prompt, "reference": reference, "config": config, "keep_warm": keep_warm}
        while len(self.sessions) > MAX_STORED:
            self.sessions.popitem(last=False)
        return web.json_response({"id": session_id})

    async def handle_chat(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(receive_timeout=CLIENT_SILENCE_SECONDS, max_msg_size=4 * 2**20)
        await ws.prepare(request)
        session_id = request.query.get("session_id", "")
        entry = self.sessions.get(session_id)
        if entry is None or not self.backend.ready():
            message = "Session not found; reload the page." if entry is None else "The model is still loading."
            await ws.send_json({"type": "error", "message": message})
            await ws.close()
            return ws
        if self.server.slots.locked():
            await ws.send_json({"type": "waiting"})
        async with self.server.slots:
            if not ws.closed:
                try:
                    await self._converse(ws, session_id, entry)
                except (ConnectionError, asyncio.TimeoutError):
                    pass
                except Exception as error:
                    logger.exception("lab session %s failed", session_id[:8])
                    if not ws.closed:
                        await ws.send_json({"type": "error", "message": str(error)})
        await ws.close()
        return ws

    async def _converse(self, ws: web.WebSocketResponse, session_id: str, entry: dict[str, Any]) -> None:
        await self.server._discard_prepared()  # frees the memory of a conversation the demo page prepared
        config: DuplexConfig = entry["config"]
        session = LabSession(self.backend.model, entry["system_prompt"], entry["reference"], config)
        first, stats = await self.backend.run(session.start_with_stats)
        clock0 = time.perf_counter()

        def server_ms() -> float:
            return round(1000 * (time.perf_counter() - clock0), 3)

        def live() -> dict[str, Any]:
            return {**{name: getattr(config, name) for name in LIVE_FIELDS}, "keep_warm": warm["on"]}

        warm = {"on": bool(entry.get("keep_warm"))}
        wake = threading.Event()

        def spin() -> None:
            # Tensor operations release the GIL, so the event loop keeps running next to this loop.
            x = torch.ones(4096)
            deadline = time.perf_counter() + 0.5
            while not wake.is_set() and time.perf_counter() < deadline:
                x.sum()

        await ws.send_json({
            "type": "ready",
            "prompt_seconds": round(first.seconds, 3),
            "prompt_positions": session.prompt_length,
            "reference_seconds": 0.0 if session.reference is None else round(len(session.reference) / SAMPLE_RATE, 2),
            "speak_first": config.speak_first,
            "seed": config.seed,
            "config": live(),
        })
        await ws.send_bytes(pack_frame({**stats, "wait_ms": 0.0, "backlog": 0, "srv_ms": server_ms()}, first.audio))
        logger.info("lab session %s: started (prompt %d positions, %.2f s)", session_id[:8], session.prompt_length, first.seconds)

        queue: asyncio.Queue[tuple[np.ndarray, float] | None] = asyncio.Queue()
        buffer = FrameBuffer()
        user_frames: list[np.ndarray] = []
        model_frames: list[np.ndarray] = [first.audio]
        records: list[dict[str, Any]] = [stats]

        async def read() -> None:
            try:
                async for message in ws:
                    if message.type == aiohttp.WSMsgType.BINARY:
                        pcm = np.frombuffer(message.data[: len(message.data) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
                        arrived = time.perf_counter()
                        for user_frame in buffer.push(pcm):
                            queue.put_nowait((user_frame, arrived))
                            wake.set()
                    elif message.type == aiohttp.WSMsgType.TEXT:
                        try:
                            data = json.loads(message.data)
                        except ValueError:
                            continue
                        if not isinstance(data, dict):
                            continue
                        if data.get("type") == "ping":
                            await ws.send_json({"type": "pong", "t": data.get("t"), "srv_ms": server_ms()})
                        elif data.get("type") == "config":
                            for name in LIVE_FIELDS:
                                if name in data and (value := _clamped(name, data[name])) is not None:
                                    setattr(config, name, value)  # read by the next step
                            if isinstance(data.get("keep_warm"), bool):
                                warm["on"] = data["keep_warm"]
                            await ws.send_json({"type": "config", "config": live(), "frame": session.index})
            finally:
                queue.put_nowait(None)

        reader = asyncio.create_task(read())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                user_frame, arrived = item
                wake.set()
                wait = time.perf_counter() - arrived
                frame, stats = await self.backend.run(session.step_with_stats, user_frame)
                stats = {**stats, "wait_ms": round(1000 * wait, 3), "backlog": queue.qsize(), "srv_ms": server_ms(), "warm": warm["on"]}
                if warm["on"] and queue.empty():
                    wake.clear()
                    self.backend._worker.submit(spin)
                user_frames.append(user_frame)
                model_frames.append(frame.audio)
                records.append(stats)
                await ws.send_bytes(pack_frame(stats, frame.audio))
                if frame.done:
                    break
        finally:
            wake.set()
            reader.cancel()
            logger.info("lab session %s: ended after %d frames", session_id[:8], len(user_frames))
            if self.log_dir is not None and user_frames:
                try:
                    await asyncio.to_thread(self._save, session_id, entry, user_frames, model_frames, records)
                except Exception:
                    logger.exception("lab session %s: the log could not be saved", session_id[:8])

    def _save(self, session_id, entry, user_frames, model_frames, records) -> None:
        """Stereo WAV (user left, model right, as heard: frame t next to frame t), per-frame JSON lines and settings."""
        import soundfile as sf

        self.log_dir.mkdir(parents=True, exist_ok=True)
        stem = self.log_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_{session_id[:8]}"
        count = len(user_frames)
        stereo = np.stack([np.concatenate(user_frames), np.concatenate(model_frames[:count])], axis=1)
        sf.write(f"{stem}.wav", stereo, SAMPLE_RATE, subtype="PCM_16")
        with open(f"{stem}.jsonl", "w", encoding="utf-8") as file:
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
        config: DuplexConfig = entry["config"]
        meta = {
            "system_prompt": entry["system_prompt"],
            "reference_seconds": 0.0 if entry["reference"] is None else len(entry["reference"]) / SAMPLE_RATE,
            "config": {name: getattr(config, name) for name in (*LIVE_FIELDS, "speak_first", "seed", "codec_backend")},
            "frames": count,
            "model": str(self.backend.model_path),
        }
        Path(f"{stem}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        logger.info("lab session %s: saved %s.{wav,jsonl,json}", session_id[:8], stem)


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    parser.prog = "haru-lab"
    parser.add_argument(
        "--no-keep-warm", action="store_true",
        help="let the model's CPU core idle between frames (saves a busy core, but frames get slower when the CPU scales its frequency down)",
    )
    parser.add_argument("--lab-log-dir", type=Path, help="save every lab conversation here (stereo WAV, per-frame JSON lines)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    if args.backend != "local":
        parser.error("the lab needs --backend local")
    from .models.loaders import DEFAULT_REPO

    backend = LocalBackend(
        args.model or args.hf_repo or DEFAULT_REPO, args.device, args.warmup_frames,
        codec_backend=args.codec_backend, codec_num_stages=args.codec_num_stages,
    )
    options = ServerOptions(
        static_dir=args.static,
        max_sessions=args.max_sessions,
        time_limit_seconds=args.time_limit,
        default_language=args.language,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=args.seed,
        network_profile=args.network_profile,
        buffers={flag: getattr(args, flag) for flag in BUFFER_FLAGS if getattr(args, flag) is not None},
        webrtc="off" if args.webrtc == "auto" else args.webrtc,
        ice_servers_file=args.ice_servers,
    )
    server = DemoServer(backend, options)
    app = server.build_app()
    Lab(server, args.lab_log_dir, keep_warm=not args.no_keep_warm).add_routes(app)
    logger.info("serving on http://%s:%d (demo) and http://%s:%d/lab (lab); the model is loading", args.host, args.port, args.host, args.port)
    web.run_app(app, host=args.host, port=args.port, print=None, access_log=None)


if __name__ == "__main__":
    main()
