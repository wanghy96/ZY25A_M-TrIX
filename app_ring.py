import eventlet
eventlet.monkey_patch()

import threading
import time
import os
import re
import asyncio
import queue
from collections import deque

from flask import Flask, render_template, request
from flask_socketio import SocketIO, emit
import numpy as np
from scipy.signal import welch

# Import BLE manager and SensorData from connect_to_ring
from connect_to_ring import TauRingBLEManager, SensorData

app = Flask(__name__)
app.config['SECRET_KEY'] = 'ringdemo-secret'
socketio = SocketIO(app, async_mode='eventlet')

DATA_DIR = 'data_test'  # kept for compatibility when not using ring

# BLE runtime objects
ble_manager = None
sensor_queue = queue.Queue()
processing_thread = None
ble_thread = None
processing_running = False

# Processing parameters (same as app.py)
FS = 25.0
WINDOW_SIZE = 75
STEP = 10
EPSILON = 0.1


def ble_data_callback(sensor: SensorData):
    # convert SensorData to simple imu tuple (acc_x, acc_y, acc_z)
    try:
        imu_sample = [float(sensor.acc_x), float(sensor.acc_y), float(sensor.acc_z)]
    except Exception:
        imu_sample = None
    sensor_queue.put((time.time(), imu_sample, sensor))


def run_async_coro(coro):
    # run an asyncio coroutine in a new event loop (blocking)
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def ble_connect_and_start(device_name_substr=None):
    global ble_manager
    ble_manager = TauRingBLEManager(log_callback=lambda m: print('[BLE]', m), data_callback=ble_data_callback)

    async def _scan_and_connect():
        devices = await ble_manager.scan_devices(timeout=5.0)
        target = None
        if device_name_substr:
            for d in devices:
                if device_name_substr in (d.name or ''):
                    target = d
                    break
        if not target and len(devices) > 0:
            target = devices[0]
        if not target:
            print('No BLE devices found')
            return False
        ok = await ble_manager.connect(target)
        if ok:
            print('Connected to BLE device, starting measurement if available')
        return ok

    return run_async_coro(_scan_and_connect())


def processing_loop(sid):
    global processing_running
    processing_running = True
    imu_buffer = deque(maxlen=2000)
    freq_stack = []
    power_stack = []

    while processing_running:
        try:
            ts, imu_sample, sensor_obj = sensor_queue.get(timeout=1.0)
        except queue.Empty:
            continue

        if imu_sample is not None:
            imu_buffer.append(imu_sample)

        # Every STEP samples, compute metrics if enough
        if len(imu_buffer) >= WINDOW_SIZE:
            # take last window
            arr = np.array(list(imu_buffer))
            window = arr[-WINDOW_SIZE:]

            dom_freq = None
            dom_power = None
            try:
                px, qx = welch(window[:, 0], fs=FS, nperseg=min(128, len(window)))
                py, qy = welch(window[:, 1], fs=FS, nperseg=min(128, len(window)))
                pz, qz = welch(window[:, 2], fs=FS, nperseg=min(128, len(window)))
                q_sum = qx + qy + qz
                dom_idx = int(np.argmax(q_sum))
                dom_freq = float(px[dom_idx])
                dom_power = float(q_sum[dom_idx])

                # continuity heuristic
                if dom_power > 1000 and (not freq_stack or abs(dom_freq - freq_stack[-1]) < 0.7) and (3.5 <= dom_freq <= 9):
                    freq_stack.append(dom_freq)
                    power_stack.append(dom_power)
                else:
                    # possible decay
                    if freq_stack:
                        freq_stack.pop()
                        power_stack.pop()
            except Exception as e:
                print('PSD error', e)

            cont_time = len(freq_stack) * (STEP / FS)

            payload = {
                'index': int(time.time()),
                'raw_segment': arr[-200:].tolist(),
                'dominant_frequency': dom_freq,
                'dominant_power': dom_power,
                'continuous_time': cont_time,
                'heart_rate': None,
                'hrv': None,
                'parkinson_prob': None,
            }

            socketio.emit('stream', payload, room=sid)
        # sleep a bit to simulate realtime pacing
        eventlet.sleep(EPSILON)


@socketio.on('connect')
def handle_connect():
    sid = request.sid
    print('Client connected', sid)
    emit('connected', {'sid': sid})


@socketio.on('start_stream')
def handle_start(data):
    sid = request.sid
    source = data.get('source') if isinstance(data, dict) else None
    # if source == 'ring', start BLE streaming; else fall back to file mode
    if source == 'ring':
        # start BLE connect in background
        def _ble_thread():
            ok = ble_connect_and_start()
            if not ok:
                socketio.emit('error', {'msg': 'BLE 连接失败'})
        global ble_thread
        ble_thread = threading.Thread(target=_ble_thread, daemon=True)
        ble_thread.start()

        # start processing loop thread
        global processing_thread
        processing_thread = threading.Thread(target=processing_loop, args=(sid,), daemon=True)
        processing_thread.start()
        emit('started', {'msg': 'ring stream started'})
        return

    # fallback: if filename provided, mimic app.py file streaming
    fname = data.get('filename') if isinstance(data, dict) else None
    if fname:
        filepath = os.path.join(DATA_DIR, fname)
        if not os.path.isfile(filepath):
            emit('error', {'msg': '指定文件不存在'})
            return
        # reuse file-based processing in background thread
        def _file_thread():
            # import local process_stream from app.py if available
            try:
                from app import process_stream
                process_stream(filepath, sid)
            except Exception:
                # fallback simple emulation
                arr = np.loadtxt(filepath)
                for i in range(0, len(arr), STEP):
                    payload = {'index': i, 'raw_segment': arr[max(0,i-200):i+1].tolist(), 'dominant_frequency': None, 'dominant_power': None, 'continuous_time': 0, 'heart_rate': None, 'hrv': None, 'parkinson_prob': None}
                    socketio.emit('stream', payload, room=sid)
                    eventlet.sleep(EPSILON)

        t = threading.Thread(target=_file_thread, daemon=True)
        t.start()
        emit('started', {'msg': 'file stream started'})


@socketio.on('stop_stream')
def handle_stop(data):
    global processing_running, ble_manager
    processing_running = False
    if ble_manager:
        try:
            run_async_coro(ble_manager.disconnect())
        except Exception:
            pass
    emit('stopped', {'msg': 'stopped'})


@app.route('/')
def index():
    files = [f for f in os.listdir(DATA_DIR) if f.endswith('.txt')]
    return render_template('index.html', files=files)


if __name__ == '__main__':
    socketio.run(app, host='0.0.0.0', port=5001)
