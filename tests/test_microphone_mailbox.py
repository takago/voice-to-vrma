import asyncio
import threading
import pytest
from voice_to_vrma.audio.microphone import FrameMailbox


def test_order_and_thread_notification():
    async def run():
        mailbox = FrameMailbox(asyncio.get_running_loop(), 3)
        read = asyncio.create_task(mailbox.read())
        await asyncio.sleep(0)
        await asyncio.to_thread(mailbox.push, b'first')
        assert await read == b'first'
        mailbox.push(b'second')
        mailbox.push(b'third')
        assert await mailbox.read() == b'second'
        assert await mailbox.read() == b'third'
        mailbox.close()
    asyncio.run(run())


def test_loop_stall_is_bounded_and_overflow_is_reported():
    async def run():
        mailbox = FrameMailbox(asyncio.get_running_loop(), 2)
        # Simulate the audio callback outrunning an event loop that cannot run.
        def producer():
            for i in range(10000):
                mailbox.push(b'frame')
        thread = threading.Thread(target=producer)
        thread.start()
        thread.join()
        assert mailbox.failed and not mailbox.frames and mailbox.pending
        with pytest.raises(RuntimeError, match='overflow'):
            await mailbox.read()
        mailbox.close()
    asyncio.run(run())


def test_close_unblocks_reader():
    async def run():
        mailbox = FrameMailbox(asyncio.get_running_loop(), 2)
        read = asyncio.create_task(mailbox.read())
        await asyncio.sleep(0)
        mailbox.close()
        with pytest.raises(RuntimeError):
            await asyncio.wait_for(read, 1)
    asyncio.run(run())
