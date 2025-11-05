import asyncio
import json
import os
import signal
import sys
from collections import defaultdict, deque

import numpy as np
import websockets

SAMPLE_RATE = 44100
CHANNELS = 2
BLOCK_SIZE = 1024  # ~23ms @ 44.1kHz

# State per room
rooms = {}

class RoomState:
    def __init__(self):
        self.teacher_ws = None
        self.muted = set()  # keyboards muted
        self.students = {}  # keyboard -> StudentState
        self.mix_task = None

class StudentState:
    def __init__(self, ws):
        self.ws = ws
        self.latest = None  # latest numpy float32 [N,2]

async def mixer_loop(room_name: str):
    rs: RoomState = rooms[room_name]
    try:
        while True:
            if rs.teacher_ws is None:
                await asyncio.sleep(0.05)
                continue
            # build mix from latest frames of unmuted students
            mix = None
            for kb, st in list(rs.students.items()):
                if kb in rs.muted:
                    continue
                buf = st.latest
                if buf is None:
                    continue
                if mix is None:
                    if buf.shape[0] >= BLOCK_SIZE:
                        mix = buf[:BLOCK_SIZE].copy()
                    else:
                        mix = np.zeros((BLOCK_SIZE, CHANNELS), dtype=np.float32)
                        mix[:buf.shape[0]] += buf
                else:
                    x = buf
                    if x.shape[0] >= BLOCK_SIZE:
                        x = x[:BLOCK_SIZE]
                    else:
                        pad = np.zeros((BLOCK_SIZE - x.shape[0], CHANNELS), dtype=np.float32)
                        x = np.vstack([x, pad])
                    mix += x
            if mix is None:
                mix = np.zeros((BLOCK_SIZE, CHANNELS), dtype=np.float32)
            mix = np.clip(mix, -1.0, 1.0)
            try:
                await rs.teacher_ws.send(mix.astype(np.float32).tobytes())
            except Exception:
                # teacher disconnected
                try:
                    await rs.teacher_ws.close()
                except Exception:
                    pass
                rs.teacher_ws = None
            await asyncio.sleep(BLOCK_SIZE / SAMPLE_RATE)
    except asyncio.CancelledError:
        return

async def handle_ws(ws):
    # Expect hello JSON first
    try:
        hello_raw = await ws.recv()
        if isinstance(hello_raw, (bytes, bytearray)):
            await ws.close(code=4000, reason="Expected JSON hello")
            return
        hello = json.loads(hello_raw)
        role = hello.get("role")
        room = str(hello.get("room") or "")
        if not role or not room:
            await ws.close(code=4001, reason="Missing role/room")
            return
        rs = rooms.get(room)
        if rs is None:
            rs = RoomState()
            rooms[room] = rs
        if role == "teacher":
            # replace any existing teacher
            if rs.teacher_ws is not None and rs.teacher_ws is not ws:
                try:
                    await rs.teacher_ws.close()
                except Exception:
                    pass
            rs.teacher_ws = ws
            if rs.mix_task is None or rs.mix_task.done():
                rs.mix_task = asyncio.create_task(mixer_loop(room))
            # control loop: receive JSON control (mute)
            while True:
                msg = await ws.recv()
                if isinstance(msg, (bytes, bytearray)):
                    # ignore binary from teacher
                    continue
                try:
                    obj = json.loads(msg)
                except Exception:
                    continue
                if obj.get("type") == "mute":
                    kb = str(obj.get("keyboard") or "")
                    m = bool(obj.get("mute"))
                    if kb:
                        if m:
                            rs.muted.add(kb)
                        else:
                            rs.muted.discard(kb)
        elif role == "student":
            kb = str(hello.get("keyboard") or "")
            if not kb:
                await ws.close(code=4002, reason="Missing keyboard")
                return
            st = StudentState(ws)
            rs.students[kb] = st
            try:
                while True:
                    data = await ws.recv()
                    if not isinstance(data, (bytes, bytearray)):
                        continue
                    try:
                        arr = np.frombuffer(data, dtype=np.float32)
                        arr = arr.reshape((-1, CHANNELS))
                        st.latest = arr
                    except Exception:
                        continue
            finally:
                rs.students.pop(kb, None)
        else:
            await ws.close(code=4003, reason="Unknown role")
            return
    except websockets.ConnectionClosed:
        return

async def main():
    # Prefer PORT env (Render/Railway), fallback to argv or 8080
    port_env = os.environ.get("PORT")
    port = int(port_env) if port_env else (int(sys.argv[1]) if len(sys.argv) > 1 else 8080)
    async with websockets.serve(handle_ws, host="0.0.0.0", port=port, ping_interval=20, ping_timeout=20, max_size=None, max_queue=None):
        print(f"Relay running on 0.0.0.0:{port}")
        stop = asyncio.get_event_loop().create_future()
        for s in (signal.SIGINT, signal.SIGTERM):
            try:
                asyncio.get_event_loop().add_signal_handler(s, stop.set_result, None)
            except NotImplementedError:
                pass
        await stop

if __name__ == "__main__":
    asyncio.run(main())
