"""Bounded, ordered three-stage pipeline. Queue overload drops newest utterance."""
import asyncio
from .pipeline import emit

async def run_continuous(pipeline, sources, *, on_result, on_event=None, stream=None, duration=None):
    capacity=pipeline.config.audio.job_queue_size
    audio=asyncio.Queue(capacity)
    plans=asyncio.Queue(capacity)
    async def producer():
        n=0
        async for source in sources:
            n+=1; jid=str(n)
            if audio.full():
                await emit(on_event,'dropped',{'reason':'audio queue full'},jid)
            else: audio.put_nowait((jid,source))
        await audio.put(None)
    async def prepare():
        while True:
            item=await audio.get()
            if item is None: await plans.put(None); return
            jid,source=item
            try: plan=await pipeline.prepare(source,duration=duration,on_event=on_event,job_id=jid)
            except Exception as exc:
                await emit(on_event,'failed',{'stage':'prepare','error':str(exc)},jid)
                continue
            await plans.put((jid,plan))
    async def render():
        while True:
            item=await plans.get()
            if item is None: return
            jid,plan=item
            try:
                result=await pipeline.render(plan,stream=stream,on_event=on_event,job_id=jid)
                await on_result(jid,result)
            except Exception as exc:
                await emit(on_event,'failed',{'stage':'render','error':str(exc)},jid)
    tasks=[asyncio.create_task(f()) for f in (producer,prepare,render)]
    try: await asyncio.gather(*tasks)
    finally:
        for task in tasks: task.cancel()
        await asyncio.gather(*tasks,return_exceptions=True)
        close=getattr(sources,'aclose',None)
        if close: await close()
