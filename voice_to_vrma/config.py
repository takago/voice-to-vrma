from dataclasses import dataclass, field
from pathlib import Path
import os
import re
import math
import yaml

@dataclass(frozen=True)
class Endpoint:
    base_url: str = "http://127.0.0.1:8000/v1"
    api_key: str = field(default="", repr=False)
    model: str = ""
    timeout: float = 60
    retries: int = 2

@dataclass(frozen=True)
class ASR(Endpoint):
    model: str = "whisper"
    language: str = "auto"

@dataclass(frozen=True)
class LLM(Endpoint):
    model: str = "gemma4"
    reasoning_effort: str | None = None
    command_only: bool = True
    json_mode: bool = False

@dataclass(frozen=True)
class Motion(Endpoint):
    base_url: str = "http://127.0.0.1:28003/v1"
    model: str = "ardy"
    timeout: float = 600
    retries: int = 0
    duration: float = 4
    steps: int = 4
    stream: bool = False
    seed: int | None = None
    extra: dict = field(default_factory=dict)

@dataclass(frozen=True)
class Audio:
    device: int | str | None = None
    queue_size: int = 256
    job_queue_size: int = 8
    max_file_mb: int = 25

@dataclass(frozen=True)
class VAD:
    enabled: bool = True
    threshold: float = .5
    pre_roll_ms: int = 1000
    post_roll_ms: int = 200
    silence_ms: int = 600
    min_speech_ms: int = 250
    max_speech_ms: int = 30000

@dataclass(frozen=True)
class Config:
    asr: ASR = field(default_factory=ASR)
    llm: LLM = field(default_factory=LLM)
    motion: Motion = field(default_factory=Motion)
    audio: Audio = field(default_factory=Audio)
    vad: VAD = field(default_factory=VAD)

    def __post_init__(self):
        for e in (self.asr, self.llm, self.motion):
            if not e.base_url.startswith(('http://', 'https://')) or not e.model:
                raise ValueError('API URL and model required')
            if not math.isfinite(e.timeout) or e.timeout <= 0 or not 0 <= e.retries <= 5:
                raise ValueError('invalid timeout or retries')
        if not 1 <= self.motion.steps <= 10 or not 0 < self.motion.duration <= 60:
            raise ValueError('motion: steps 1–10, duration >0 and <=60')
        if set(self.motion.extra) - {'continuous','segments','low_latency','initialPose','targetPose','waypoints','session_id'}:
            raise ValueError('unsupported motion.extra field')
        v = self.vad
        if not 0 < v.threshold < 1 or not 0 <= v.post_roll_ms <= v.silence_ms or not 0 <= v.pre_roll_ms <= 10000 or not 32 <= v.min_speech_ms <= v.max_speech_ms <= 120000 or v.silence_ms < 32:
            raise ValueError('invalid VAD parameters')
        if min(self.audio.queue_size,self.audio.job_queue_size,self.audio.max_file_mb) < 1:
            raise ValueError('audio sizes must be positive')

    @classmethod
    def load(cls, path=None):
        data = yaml.safe_load(Path(path).read_text(encoding='utf-8')) if path else {}
        if data is None: data = {}
        if not isinstance(data, dict): raise ValueError('config must be a mapping')
        types = {'asr':ASR,'llm':LLM,'motion':Motion,'audio':Audio,'vad':VAD}
        if set(data)-set(types): raise ValueError('unknown config section')
        def expand(value):
            if isinstance(value,str):
                def sub(m):
                    name=m.group(1)
                    if name not in os.environ: raise ValueError(f'missing environment variable: {name}')
                    return os.environ[name]
                return re.sub(r'\$\{([A-Za-z_][A-Za-z0-9_]*)\}',sub,value)
            if isinstance(value,dict): return {k:expand(v) for k,v in value.items()}
            if isinstance(value,list): return [expand(v) for v in value]
            return value
        result={}
        for name, typ in types.items():
            raw=expand(data.get(name,{}))
            if name in ('asr','llm','motion'):
                for k in ('base_url','api_key','model'):
                    env=f'{name.upper()}_{k.upper()}'
                    # A configured key takes precedence over stale shell values.
                    # Empty or absent keys retain the existing environment fallback.
                    if k == 'api_key' and raw.get(k) is not None:
                        if not isinstance(raw[k], str):
                            raise ValueError(f'{name}.api_key must be a string')
                        if raw[k]:
                            continue
                    if env in os.environ: raw[k]=os.environ[env]
                    elif k == 'api_key' and raw.get(k) is None:
                        raw[k]=''
            result[name]=typ(**raw)
        return cls(**result)
