import asyncio
import io
import threading
from collections import deque
import wave
from contextlib import asynccontextmanager
from .vad import RATE, FRAME, Segmenter, Silero


def wav_bytes(pcm):
    output=io.BytesIO()
    with wave.open(output,'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE); w.writeframes(pcm)
    return output.getvalue()

class FrameMailbox:
    """Bound PCM before scheduling onto the event loop, not after it."""
    def __init__(self, loop, capacity):
        self.loop = loop
        self.capacity = capacity
        self.frames = deque()
        self.lock = threading.Lock()
        self.wake = asyncio.Event()
        self.pending = False
        self.failed = False
        self.closed = False

    def _notify(self):
        with self.lock:
            self.pending = False
        self.wake.set()

    def push(self, data, status=False):
        with self.lock:
            if self.closed or self.failed:
                return
            if status or len(self.frames) >= self.capacity:
                self.failed = True
                self.frames.clear()
            else:
                self.frames.append(bytes(data))
            if not self.pending:
                self.pending = True
                try:
                    self.loop.call_soon_threadsafe(self._notify)
                except RuntimeError:  # the loop has already closed
                    self.closed = True
                    self.pending = False
                    self.frames.clear()

    async def _read(self):
        while True:
            with self.lock:
                if self.failed or self.closed:
                    raise RuntimeError('microphone overflow or discontinuity')
                if self.frames:
                    return self.frames.popleft()
                self.wake.clear()
            await self.wake.wait()

    async def read(self):
        return await asyncio.wait_for(self._read(), timeout=5)

    def close(self):
        with self.lock:
            self.closed = True
            self.frames.clear()
        self.wake.set()


@asynccontextmanager
async def microphone(config):
    try:
        import sounddevice as sd
    except ImportError as e:
        raise RuntimeError('Install microphone extras: pip install -e ".[mic]"') from e
    loop=asyncio.get_running_loop()
    mailbox = FrameMailbox(loop, config.queue_size)
    def callback(indata,frames,time,status):
        mailbox.push(indata, bool(status))
    try:
        with sd.RawInputStream(device=config.device,samplerate=RATE,channels=1,dtype='int16',blocksize=FRAME,callback=callback):
            yield mailbox.read
    finally:
        mailbox.close()

async def utterances(config):
    if not config.vad.enabled: raise ValueError('VAD disabled; use push-to-talk or --record-seconds')
    model=Silero()
    segmenter=Segmenter(config.vad)
    async with microphone(config.audio) as read:
        while True:
            frame=await read()
            probability=await asyncio.to_thread(model,frame)
            result=segmenter.feed(frame,probability)
            if result: yield wav_bytes(result.pcm)

async def record(config,seconds=None,stop=None):
    if seconds is not None and not 0<seconds<=config.vad.max_speech_ms/1000:
        raise ValueError('invalid recording duration')
    limit=int((seconds if seconds is not None else config.vad.max_speech_ms/1000)*RATE)*2
    pcm=bytearray()
    async with microphone(config.audio) as read:
        while len(pcm)<limit and not (stop and stop.is_set()):
            pcm.extend(await read())
    return wav_bytes(bytes(pcm[:limit]))
