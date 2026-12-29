"""Tests for PulseBench energy VAD, WebSocket interview stream, barge-in, and rubric scoring."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.vad import EnergyVAD


def test_energy_vad_detects_speech_and_silence():
    vad = EnergyVAD(threshold=0.02, hangover_frames=1)
    loud = (np.ones(320, dtype=np.int16) * 4000).tobytes()
    quiet = np.zeros(320, dtype=np.int16).tobytes()

    assert vad.process_frame(loud)["speech_active"] is True
    assert vad.process_frame(quiet)["speech_active"] is True  # hangover
    assert vad.process_frame(quiet)["speech_active"] is False


def test_websocket_interview_turn_bargein_and_scorecard():
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200

        with client.websocket_connect("/ws/interview?track=aiml") as ws:
            q1 = ws.receive_json()
            assert q1["type"] == "question"

            ws.send_json({"type": "barge_in"})
            ack = ws.receive_json()
            assert ack["type"] == "barge_in_ack"
            assert ack["barge_ins"] == 1

            ws.send_json(
                {
                    "type": "answer",
                    "text": "We fuse BM25 and dense vectors via RRF then rerank for higher recall.",
                }
            )
            turn_done = None
            for _ in range(20):
                msg = ws.receive_json()
                if msg["type"] == "turn_complete":
                    turn_done = msg
                    break
            assert turn_done is not None
            assert turn_done["waterfall"]["total_ms"] > 100.0
            assert turn_done["rubric"]["overall_score"] >= 5.0
