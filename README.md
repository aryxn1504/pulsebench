# PulseBench — Real-Time Voice Mock Interviewer

![PulseBench Demo](assets/demo.gif)

A **Python + FastAPI + WebSocket** real-time technical mock interviewer featuring **RMS energy VAD**, **barge-in interruption**, **live latency waterfall (`VAD → STT → TTFT → TTS`)**, **browser Web Speech + TTS**, and **end-of-call rubric scoring**.

## Run Locally

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8007
pytest -v
```
