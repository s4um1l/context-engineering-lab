import json, time, uuid
from app import config

LEVELS = {"DEBUG":10, "INFO":20, "WARN":30, "ERROR":40}

def _enabled(level: str) -> bool:
    return LEVELS[level] >= LEVELS.get(config.LOG_LEVEL.upper(), 20)

def log(event: str, level: str="INFO", **fields):
    if not _enabled(level):
        return
    payload = {
        "ts": time.time(),
        "level": level,
        "event": event,
        **fields,
    }
    print(json.dumps(payload, ensure_ascii=False))

class Span:
    def __init__(self, name: str, trace_id: str, **attrs):
        self.name=name
        self.trace_id=trace_id
        self.attrs=attrs
        self.start=time.time()
    def __enter__(self):
        log("span.start", span=self.name, trace_id=self.trace_id, **self.attrs)
        return self
    def __exit__(self, exc_type, exc, tb):
        dur_ms = int((time.time()-self.start)*1000)
        log("span.end", span=self.name, trace_id=self.trace_id, dur_ms=dur_ms, error=str(exc) if exc else None)

def new_trace_id() -> str:
    return uuid.uuid4().hex
