import argparse
import asyncio
from dataclasses import replace
import json
import sys
from pathlib import Path
from . import Config, VoiceToVRMA, __version__
from .audio.microphone import utterances, record
from .continuous import run_continuous

def parser():
    p=argparse.ArgumentParser(description='Voice to VRMA')
    p.add_argument('input',nargs='?')
    p.add_argument('-c','--config')
    p.add_argument('-o','--output',default='output.vrma')
    p.add_argument('--mic',action='store_true')
    p.add_argument('--continuous',action='store_true',help='continuous microphone utterances')
    p.add_argument('--stream',action=argparse.BooleanOptionalAction,default=None)
    p.add_argument('--duration',type=float)
    p.add_argument('--steps',type=int)
    p.add_argument('--language')
    p.add_argument('--record-seconds',type=float)
    p.add_argument('--ptt',action='store_true',help='Enter to begin/end manual recording (POSIX terminal)')
    p.add_argument('--device')
    p.add_argument('--events',type=Path,help='write JSONL events including joint chunks')
    p.add_argument('--version',action='version',version=__version__)
    return p

async def _run(a):
    if bool(a.input)==a.mic: raise ValueError('specify one input file or --mic')
    if (a.continuous or a.ptt or a.record_seconds is not None) and not a.mic: raise ValueError('microphone option requires --mic')
    if sum((a.continuous,a.ptt,a.record_seconds is not None))>1: raise ValueError('choose one microphone mode')
    c=Config.load(a.config)
    if a.steps is not None: c=replace(c,motion=replace(c.motion,steps=a.steps))
    if a.language: c=replace(c,asr=replace(c.asr,language=a.language))
    if a.device is not None: c=replace(c,audio=replace(c.audio,device=int(a.device) if a.device.isdecimal() else a.device))
    if a.events:
        a.events.parent.mkdir(parents=True,exist_ok=True)
    def events(e):
        if a.events:
            with a.events.open('a',encoding='utf-8') as f:
                f.write(json.dumps({'type':e.type,'job_id':e.job_id,'data':e.data},ensure_ascii=False)+'\n')
        if e.type not in ('motion.chunk','motion.final'):
            print(f'[{e.job_id or "1"} {e.type}] '+json.dumps(e.data,ensure_ascii=False),file=sys.stderr)
        else: print(f'[{e.job_id or "1"} {e.type}]',file=sys.stderr)
    async def save(jid,result):
        if result.skipped: return
        p=Path(a.output)
        if a.continuous: p=p.with_name(f'{p.stem}-{jid.zfill(4)}{p.suffix or ".vrma"}')
        result.save(p)
        print(f'[Output] {p}',file=sys.stderr)
    async with VoiceToVRMA(c) as pipe:
        if a.continuous:
            print('Listening (Ctrl+C to stop)...',file=sys.stderr)
            await run_continuous(pipe,utterances(c),on_result=save,on_event=events,stream=a.stream,duration=a.duration)
            return
        if a.ptt:
            loop=asyncio.get_running_loop()
            if sys.platform=='win32' or not sys.stdin.isatty(): raise ValueError('--ptt requires a POSIX terminal; use --record-seconds otherwise')
            async def enter(message):
                print(message,file=sys.stderr)
                fut=loop.create_future()
                def ready():
                    sys.stdin.readline()
                    if not fut.done(): fut.set_result(None)
                loop.add_reader(sys.stdin.fileno(),ready)
                try: await fut
                finally: loop.remove_reader(sys.stdin.fileno())
            await enter('Press Enter to record')
            stop=asyncio.Event()
            async def stopper():
                await enter('Recording; press Enter to finish'); stop.set()
            task=asyncio.create_task(stopper())
            try: source=await record(c,stop=stop)
            finally:
                task.cancel(); await asyncio.gather(task,return_exceptions=True)
        elif a.record_seconds is not None: source=await record(c,seconds=a.record_seconds)
        elif a.mic:
            print('Listening for one utterance...',file=sys.stderr)
            gen=utterances(c)
            try: source=await anext(gen)
            finally: await gen.aclose()
        else: source=a.input
        result=await pipe.generate(source,duration=a.duration,stream=a.stream,on_event=events)
        await save('1',result)

def main():
    p=parser(); a=p.parse_args()
    try: asyncio.run(_run(a))
    except KeyboardInterrupt: return 130
    except Exception as exc:
        print(f'Error: {exc}',file=sys.stderr); return 1
    return 0

if __name__=='__main__': raise SystemExit(main())
