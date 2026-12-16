"""Sample-indexed segmentation, independent of the microphone and model."""
from dataclasses import dataclass
from collections import deque
from ..config import VAD

RATE=16000
FRAME=512
FRAME_BYTES=FRAME*2

@dataclass(frozen=True)
class Utterance:
    pcm: bytes
    start_sample: int
    end_sample: int

class Segmenter:
    def __init__(self, config: VAD):
        self.c=config
        self.pos=0
        self.last_sent=0
        self.history=deque()
        self.active=[]
        self.start=0
        self.trigger=0
        self.last_voice=0
        self.voiced=0

    def samples(self, ms): return ms*RATE//1000

    def feed(self, pcm: bytes, probability: float):
        if len(pcm)!=FRAME_BYTES: raise ValueError('expected 512 samples of PCM16')
        start=self.pos
        self.pos+=FRAME
        voice=probability>=self.c.threshold
        if not self.active and voice:
            self.trigger=start
            self.start=max(self.last_sent,start-self.samples(self.c.pre_roll_ms))
            self.active=[(s,b) for s,b in self.history if s+FRAME>self.start]
            self.last_voice=self.pos
            self.voiced=0
            self.active.append((start,pcm))
        elif self.active:
            self.active.append((start,pcm))
        if self.active and voice:
            self.last_voice=self.pos
            self.voiced+=FRAME
        self.history.append((start,pcm))
        cutoff=self.pos-self.samples(self.c.pre_roll_ms)-FRAME
        while self.history and self.history[0][0]+FRAME<=cutoff:
            self.history.popleft()
        if self.active and (self.pos-self.last_voice>=self.samples(self.c.silence_ms) or self.pos-self.trigger>=self.samples(self.c.max_speech_ms)):
            return self.flush()
        return None

    def flush(self):
        if not self.active: return None
        end=min(self.pos,self.last_voice+self.samples(self.c.post_roll_ms))
        start=self.start
        chunks=self.active
        self.active=[]
        if self.voiced<self.samples(self.c.min_speech_ms): return None
        out=b''.join(b[max(0,start-s)*2:min(FRAME,end-s)*2] for s,b in chunks if s<end and s+FRAME>start)
        self.last_sent=end
        return Utterance(out,start,end)

class Silero:
    def __init__(self):
        try:
            import torch
            from silero_vad import load_silero_vad
        except ImportError as e:
            raise RuntimeError('Install microphone extras: pip install -e ".[mic]"') from e
        self.torch=torch
        self.model=load_silero_vad(onnx=True)
        self.model.reset_states()
    def __call__(self, pcm):
        import numpy as np
        audio=np.frombuffer(pcm,dtype='<i2').astype('float32')/32768
        return float(self.model(self.torch.from_numpy(audio),RATE).item())
