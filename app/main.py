"""FastAPI + WebSocket server for PulseBench real-time voice mock interviewer."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse

from .config import FRONTEND_PATH, VAD_ENERGY_THRESHOLD
from .interviewer import InterviewSession, TurnMetric
from .vad import EnergyVAD

app = FastAPI(
    title="PulseBench — Real-Time Voice Mock Interviewer",
    description="WebSocket voice/text technical interviewer with energy VAD, barge-in interruption, live latency waterfall, and end-of-call rubric scoring.",
    version="1.0.0",
)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_ui():
    if FRONTEND_PATH.exists():
        return FileResponse(FRONTEND_PATH)
    return HTMLResponse("<h1>PulseBench API running. Visit /docs</h1>")


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "tracks": ["aiml", "backend", "fullstack"], "vad_threshold": VAD_ENERGY_THRESHOLD}


@app.websocket("/ws/interview")
async def interview_ws(ws: WebSocket, track: str = "aiml") -> None:
    await ws.accept()
    session = InterviewSession(track=track if track in ("aiml", "backend", "fullstack") else "aiml")
    vad = EnergyVAD(threshold=VAD_ENERGY_THRESHOLD)

    await ws.send_json(
        {
            "type": "question",
            "track": session.track,
            "turn": 1,
            "text": session.current_question(),
            "rubric": session.build_rubric(),
        }
    )

    try:
        while True:
            raw = await ws.receive_text()
            msg = json.loads(raw)
            mtype = msg.get("type")

            if mtype == "set_track":
                new_track = msg.get("track", "aiml")
                session = InterviewSession(track=new_track if new_track in ("aiml", "backend", "fullstack") else "aiml")
                await ws.send_json(
                    {
                        "type": "question",
                        "track": session.track,
                        "turn": 1,
                        "text": session.current_question(),
                        "rubric": session.build_rubric(),
                    }
                )
            elif mtype == "barge_in":
                session.barge_in_count += 1
                await ws.send_json(
                    {
                        "type": "barge_in_ack",
                        "barge_ins": session.barge_in_count,
                        "rubric": session.build_rubric(),
                    }
                )
            elif mtype == "vad_probe":
                # Accept hex/base64 or synthetic amplitude probe
                amp = float(msg.get("rms", 0.04))
                active = amp >= vad.threshold
                await ws.send_json({"type": "vad_state", "rms": round(amp, 4), "speech_active": active})
            elif mtype == "answer":
                t0 = time.perf_counter()
                answer_text = str(msg.get("text", "")).strip()
                barge_in = bool(msg.get("barge_in", False))
                if barge_in:
                    session.barge_in_count += 1

                # Simulated stage timings paired with actual server processing
                vad_ms = float(msg.get("vad_ms", 18.0))
                stt_ms = float(msg.get("stt_ms", 92.0))
                depth, reply = session.score_answer(answer_text)
                ttft_ms = round((time.perf_counter() - t0) * 1000.0 + 48.0, 1)
                tts_ms = 64.0
                total_ms = round(vad_ms + stt_ms + ttft_ms + tts_ms, 1)

                turn_metric = TurnMetric(
                    turn_index=len(session.turns) + 1,
                    question=session.current_question(),
                    answer=answer_text,
                    vad_ms=vad_ms,
                    stt_ms=stt_ms,
                    ttft_ms=ttft_ms,
                    tts_first_byte_ms=tts_ms,
                    total_ms=total_ms,
                    barge_in=barge_in,
                    depth_score=depth,
                )
                session.turns.append(turn_metric)

                # Stream response tokens cleanly over WebSocket
                words = reply.split()
                for idx in range(0, len(words), 4):
                    chunk = " ".join(words[idx : idx + 4]) + " "
                    await ws.send_json({"type": "tts_chunk", "chunk": chunk})
                    await asyncio.sleep(0.01)

                await ws.send_json(
                    {
                        "type": "turn_complete",
                        "reply": reply,
                        "waterfall": {
                            "vad_ms": vad_ms,
                            "stt_ms": stt_ms,
                            "ttft_ms": ttft_ms,
                            "tts_first_byte_ms": tts_ms,
                            "total_ms": total_ms,
                        },
                        "depth_score": depth,
                        "rubric": session.build_rubric(),
                    }
                )
            elif mtype == "end_call":
                await ws.send_json({"type": "final_scorecard", "rubric": session.build_rubric()})
    except WebSocketDisconnect:
        return
