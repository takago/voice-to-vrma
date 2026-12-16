import asyncio
import io
import wave
from contextlib import asynccontextmanager
from .vad import RATE, FRAME, Segmenter, Silero


def wav_bytes(pcm):
    output=io.BytesIO()
    with wave.open(output,'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE); w.writeframes(pcm)
    return output.getvalue()

@asynccontextmanager
async def microphone(config):
    try:
        import sounddevice as sd
    except ImportError as e:
        raise RuntimeError('Install microphone extras: pip install -e ".[mic]"') from e
    loop=asyncio.get_running_loop()
    q=asyncio.Queue(config.queue_size)
    failed=asyncio.Event()
    def put(data,status):
        if status or q.full(): failed.set()
        elif not failed.is_set(): q.put_nowait(data)
    def callback(indata,frames,time,status):
        loop.call_soon_threadsafe(put,bytes(indata),bool(status))
    async def read():
        if failed.is_set(): raise RuntimeError('microphone overflow or discontinuity')
        frame=await asyncio.wait_for(q.get(),timeout=5)
        if failed.is_set(): raise RuntimeError('microphone overflow or discontinuity')
        return frame
    with sd.RawInputStream(device=config.device,samplerate=RATE,channels=1,dtype='int16',blocksize=FRAME,callback=callback):
        yield read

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
