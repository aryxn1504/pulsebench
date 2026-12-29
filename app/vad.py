"""Lightweight RMS energy Voice Activity Detection (VAD) for PCM16 frames."""

from __future__ import annotations

import numpy as np


def compute_rms_pcm16(pcm_bytes: bytes) -> float:
    if not pcm_bytes:
        return 0.0
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    return float(np.sqrt(np.mean(samples * samples))) if len(samples) else 0.0


class EnergyVAD:
    def __init__(self, threshold: float = 0.025, hangover_frames: int = 3) -> None:
        self.threshold = threshold
        self.hangover_frames = hangover_frames
        self._hangover = 0
        self.speech_active = False

    def process_frame(self, pcm_bytes: bytes) -> dict[str, float | bool]:
        rms = compute_rms_pcm16(pcm_bytes)
        if rms >= self.threshold:
            self._hangover = self.hangover_frames
            self.speech_active = True
        elif self._hangover > 0:
            self._hangover -= 1
            self.speech_active = True
        else:
            self.speech_active = False
        return {"rms": round(rms, 4), "speech_active": self.speech_active}
