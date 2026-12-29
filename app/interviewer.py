"""Adaptive technical mock interviewer, follow-up generator, and end-of-call rubric scorer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

TRACK_QUESTIONS: dict[str, list[str]] = {
    "aiml": [
        "Walk me through how you combine BM25 sparse retrieval with dense embeddings using Reciprocal Rank Fusion in DocPulse.",
        "How does HNSW traverse upper layers to achieve sub-linear search, and what trade-off does ef_search control?",
        "How do you detect covariate drift vs. concept drift in production ML pipelines like DriftWatch?",
    ],
    "backend": [
        "How do you verify GitHub webhook payloads with HMAC-SHA256 and handle duplicate delivery retries idempotently?",
        "Why use Redis Streams consumer groups over basic pub/sub for high-throughput log ingestion?",
        "How would you design a semantic cache and 429 provider failover in an LLM gateway?",
    ],
    "fullstack": [
        "How do you stream live multi-object tracking overlays over WebSockets without stalling the browser render loop?",
        "What security and rate-limiting layers do you enforce on a multi-tenant TypeScript REST API?",
        "How do you structure Human-in-the-Loop approval gates for automated code-fix agents?",
    ],
}

_KEYWORDS = {
    "aiml": {"bm25", "rrf", "fusion", "rerank", "hnsw", "ef", "recall", "psi", "ks", "drift", "label", "quantization"},
    "backend": {"hmac", "sha256", "idempotent", "redis", "stream", "consumer", "ack", "queue", "429", "failover", "cache", "cosine"},
    "fullstack": {"websocket", "canvas", "frame", "rate", "jwt", "helmet", "approval", "diff", "pytest", "sandbox"},
}


@dataclass
class TurnMetric:
    turn_index: int
    question: str
    answer: str
    vad_ms: float
    stt_ms: float
    ttft_ms: float
    tts_first_byte_ms: float
    total_ms: float
    barge_in: bool
    depth_score: float


@dataclass
class InterviewSession:
    track: str = "aiml"
    turn_idx: int = 0
    turns: list[TurnMetric] = field(default_factory=list)
    barge_in_count: int = 0

    def current_question(self) -> str:
        qs = TRACK_QUESTIONS.get(self.track, TRACK_QUESTIONS["aiml"])
        return qs[self.turn_idx % len(qs)]

    def score_answer(self, answer: str) -> tuple[float, str]:
        words = [w.strip(".,!?;:").lower() for w in answer.split()]
        vocab = _KEYWORDS.get(self.track, _KEYWORDS["aiml"])
        hits = len(set(words) & vocab)
        length_bonus = min(4.0, len(words) / 8.0)
        depth = min(10.0, round(3.0 + hits * 1.4 + length_bonus, 1))

        if hits == 0:
            followup = "Good start — can you go deeper on the exact trade-offs, failure modes, or metrics you measured?"
        else:
            followup = f"Solid points ({hits} key concepts hit). Next question: {self._advance_question()}"
        return depth, followup

    def _advance_question(self) -> str:
        self.turn_idx += 1
        return self.current_question()

    def build_rubric(self) -> dict[str, Any]:
        if not self.turns:
            return {"turns": 0, "overall_score": 0.0, "depth": 0.0, "clarity": 0.0, "tradeoffs": 0.0, "avg_turn_ms": 0.0}
        avg_depth = sum(t.depth_score for t in self.turns) / len(self.turns)
        clarity = min(10.0, round(avg_depth * 0.95 + 0.4, 1))
        tradeoffs = min(10.0, round(avg_depth * 0.9 + (0.3 if self.barge_in_count == 0 else 0.1), 1))
        overall = round((avg_depth + clarity + tradeoffs) / 3.0, 1)
        return {
            "turns": len(self.turns),
            "track": self.track,
            "barge_ins": self.barge_in_count,
            "depth": round(avg_depth, 1),
            "clarity": clarity,
            "tradeoffs": tradeoffs,
            "overall_score": overall,
            "avg_turn_ms": round(sum(t.total_ms for t in self.turns) / len(self.turns), 1),
        }
