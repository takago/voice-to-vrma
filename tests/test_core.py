import asyncio
import base64
from dataclasses import replace
import json
import struct
import httpx
import pytest
from voice_to_vrma import Config, VoiceToVRMA
from voice_to_vrma.audio.vad import Segmenter,FRAME,FRAME_BYTES
from voice_to_vrma.audio.microphone import wav_bytes
from voice_to_vrma.continuous import run_continuous

# Minimal syntactically valid GLB header, only used to exercise transport.
GLB=b'glTF'+struct.pack('<II',2,12)
PCM=b'\0'*FRAME_BYTES
AUDIO=wav_bytes(PCM)

def test_vad_exact_pre_post_and_no_overlap():
    s=Segmenter(Config().vad)
    results=[]
    for p in [0]*40+[1]*12+[0]*19+[1]*12+[0]*19:
        u=s.feed(PCM,p)
        if u: results.append(u)
    a,b=results
    assert a.start_sample==40*FRAME-16000
    assert a.end_sample==52*FRAME+3200
    assert b.start_sample>=a.end_sample
    assert len(a.pcm)==2*(a.end_sample-a.start_sample)
    assert len(b.pcm)==2*(b.end_sample-b.start_sample)

def test_vad_short_and_maximum():
    s=Segmenter(replace(Config().vad,max_speech_ms=320))
    assert all(s.feed(PCM,p) is None for p in [1]*3+[0]*20)
    result=None
    for _ in range(10): result=s.feed(PCM,1)
    assert result and result.end_sample==s.pos

def test_config(tmp_path,monkeypatch):
    p=tmp_path/'c.yaml'; p.write_text('asr:\n  api_key: "${SECRET}"\n')
    monkeypatch.setenv('SECRET','abc'); monkeypatch.setenv('ASR_MODEL','custom')
    c=Config.load(p)
    assert c.asr.api_key=='abc' and c.asr.model=='custom'
    assert 'abc' not in repr(c)
    with pytest.raises(ValueError): replace(c,motion=replace(c.motion,steps=20))

def mock_handler(*,skip=False,empty=False,broken=False,events=None):
    def handle(r):
        if events is not None: events.append(r.url.path)
        if r.url.path.endswith('/audio/transcriptions'):
            assert b'name="file"' in r.content
            return httpx.Response(200,json={'text':'' if empty else '右手を振って'})
        if r.url.path.endswith('/chat/completions'):
            return httpx.Response(200,json={'choices':[{'message':{'content':json.dumps({'is_motion':not skip,'prompt':'' if skip else 'Wave the right hand.','duration':5})}}]})
        if r.url.path.endswith('/motions/generations'):
            p=json.loads(r.content)
            assert p['steps']==4 and p['duration'] in (5,6)
            if p['stream']:
                text='data: {"type":"meta"}\n\ndata: {"type":"chunk","tracks":[]}\n\ndata: '+json.dumps({'type':'final','vrma_base64':base64.b64encode(GLB).decode()})+'\n\n'
                if not broken: text+='data: [DONE]\n\n'
                return httpx.Response(200,content=text,headers={'content-type':'text/event-stream'})
            return httpx.Response(200,content=GLB)
        raise AssertionError(r.url)
    return handle

@pytest.mark.parametrize('stream',[False,True])
def test_pipeline(stream,tmp_path):
    async def run():
        events=[]
        async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler())) as client:
            p=VoiceToVRMA(Config(),client=client)
            r=await p.generate(AUDIO,stream=stream,duration=6,on_event=lambda e:events.append(e.type))
            assert r.vrma==GLB and r.duration==6
            assert r.save(tmp_path/'a.vrma').read_bytes()==GLB
            assert ('motion.chunk' in events)==stream
    asyncio.run(run())

@pytest.mark.parametrize('empty',[False,True])
def test_skip(empty):
    async def run():
        paths=[]
        async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler(skip=True,empty=empty,events=paths))) as client:
            r=await VoiceToVRMA(Config(),client=client).generate(AUDIO)
            assert r.skipped and r.vrma is None
            assert len(paths)==(1 if empty else 2)
    asyncio.run(run())

def test_incomplete_sse():
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler(broken=True))) as client:
            with pytest.raises(RuntimeError,match='incomplete'):
                await VoiceToVRMA(Config(),client=client).generate(AUDIO,stream=True)
    asyncio.run(run())

def test_adapter_and_continuous():
    async def run():
        async def adapter(payload,emit):
            await emit('motion.chunk',{'tracks':[]}); return GLB
        async def sources():
            for i in range(3): yield AUDIO
        results=[]
        async def collect(jid,result): results.append((jid,result.vrma))
        async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler())) as client:
            p=VoiceToVRMA(Config(),client=client,motion_backend=adapter)
            await run_continuous(p,sources(),on_result=collect)
        assert results==[('1',GLB),('2',GLB),('3',GLB)]
    asyncio.run(run())

def test_pre_roll_preserves_actual_samples():
    s=Segmenter(Config().vad)
    frames=[struct.pack('<h',i)*FRAME for i in range(71)]
    u=None
    for i,frame in enumerate(frames):
        result=s.feed(frame,1 if 40<=i<52 else 0)
        if result: u=result
    assert u is not None
    assert u.pcm==b''.join(frames)[2*u.start_sample:2*u.end_sample]

def test_motion_error_not_retried():
    async def run():
        count=0
        handler=mock_handler()
        def fail(r):
            nonlocal count
            if r.url.path.endswith('/motions/generations'):
                count+=1
                return httpx.Response(503,json={'error':'busy'})
            return handler(r)
        async with httpx.AsyncClient(transport=httpx.MockTransport(fail)) as client:
            with pytest.raises(httpx.HTTPStatusError):
                await VoiceToVRMA(Config(),client=client).generate(AUDIO)
        assert count==1
    asyncio.run(run())


def test_motion_sse_event_limit(monkeypatch):
    from voice_to_vrma import pipeline
    monkeypatch.setattr(pipeline, 'MAX_SSE_EVENT', 24)
    async def run():
        response = httpx.Response(200, text='data: 123456789012345\ndata: 123456789012345\n\n')
        with pytest.raises(ValueError, match='event too large'):
            _ = [event async for event in pipeline.sse(response)]
    asyncio.run(run())
