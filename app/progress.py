"""Live ASR progress for the single-worker local app."""
import json
import math
import re
from time import monotonic

# MOSS emits [start][Sxx]text[end]. Use timestamps, never generated token counts.
STAMP = re.compile(r"\[(\d+(?:\.\d+)?)\]")
active = {}


class Progress:
    def __init__(self):
        self.started = monotonic()
        self.inference = None
        self.phase = "prepare"
        self.total = self.completed = self.position = self.length = 0.0
        self.index = self.count = 0
        self.tail = ""

    def begin(self, phase, index, count, length):
        if self.inference is None:
            self.inference = monotonic()
        self.phase, self.index, self.count = phase, index, count
        self.length = length
        self.position = 0.0
        self.tail = ""

    def feed(self, text):
        buf = self.tail + text
        for match in STAMP.finditer(buf):
            secs = float(match[1])
            if self.position < secs <= self.length:
                self.position = secs
        self.tail = buf[buf.rfind("["):] if "[" in buf and buf.rfind("[") > buf.rfind("]") else ""
        self.tail = self.tail[-32:]

    def finish(self):
        self.completed += self.length
        self.position = self.length = 0.0

    def snapshot(self):
        now = monotonic()
        done = self.completed + self.position
        elapsed = now - self.inference if self.inference is not None else 0
        remaining = None
        if done > 0 and elapsed >= 2 and self.total > done:
            remaining = max(1, math.ceil((self.total - done) * elapsed / done))
        return dict(phase=self.phase, index=self.index, count=self.count,
                    percent=min(99, int(100 * done / self.total)) if self.total else 0,
                    elapsed=int(now - self.started), remaining=remaining)


async def read_transcription(response, progress):
    if not response.is_success:
        await response.aread()
        response.raise_for_status()
    if "text/event-stream" not in response.headers.get("content-type", ""):
        await response.aread()
        return response.json()
    parts = []
    async for line in response.aiter_lines():
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return {"text": "".join(parts).strip()}
        event = json.loads(data)
        if "error" in event:
            raise RuntimeError(str(event["error"])[:500])
        for choice in event.get("choices", []):
            text = choice.get("delta", {}).get("content") or ""
            if text:
                parts.append(text)
                if progress is not None:
                    progress.feed(text)
    raise RuntimeError("전사 도중 모델 연결이 끊겼습니다.")


corrections = {}


class CorrectionProgress:
    """Count completed output objects. Only validated windows are checkpointed."""
    def __init__(self, windows, resumed):
        self.started = monotonic()
        self.inference = None
        self.phase = "loading"
        self.total = len(windows)
        self.done = resumed
        self.count = sum(len(w.target_ids) for w in windows)
        self.initial = sum(len(w.target_ids) for w in windows[:resumed])
        self.saved = self.initial
        self.seen = set()

    def begin(self, window, retry=False):
        if self.inference is None:
            self.inference = monotonic()
        self.phase = "retry" if retry else "correct"
        self.targets = set(window.target_ids)
        self.seen.clear()
        self.pending = ""
        self.in_array = False

    def feed(self, text):
        self.pending += text
        if not self.in_array:
            _, sep, rest = self.pending.partition("[")
            if not sep:
                return
            self.pending = rest
            self.in_array = True
        if "}" not in text:
            return
        while True:
            self.pending = self.pending.lstrip(" \r\n\t,")
            if not self.pending.startswith("{"):
                return
            try:
                item, end = json.JSONDecoder().raw_decode(self.pending)
            except json.JSONDecodeError:
                return
            self.pending = self.pending[end:]
            key = item.get("id")
            if isinstance(key, int) and key in self.targets and isinstance(item.get("text"), str):
                self.seen.add(key)

    def finish(self, window):
        self.seen.clear()
        self.saved += len(window.target_ids)
        self.done += 1
        if self.done == self.total:
            self.phase = "merge"

    def snapshot(self):
        now = monotonic()
        position = self.saved + len(self.seen)
        measured = position - self.initial
        elapsed = now - self.inference if self.inference is not None else 0
        eta = None
        if measured and elapsed >= 2 and position < self.count:
            eta = max(1, math.ceil((self.count - position) * elapsed / measured))
        return dict(phase=self.phase, done=self.done, total=self.total,
                    percent=min(99, 100 * position // max(1, self.count)),
                    elapsed=int(now - self.started), remaining=eta)
