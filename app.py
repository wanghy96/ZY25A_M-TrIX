import eventlet
eventlet.monkey_patch()

from flask import Flask, render_template, request
from flask_socketio import SocketIO, emit
import time
import threading
import os
import re
import numpy as np
from scipy.signal import welch

app = Flask(__name__)
app.config['SECRET_KEY'] = 'ringdemo-secret'
socketio = SocketIO(app, async_mode='eventlet')

DATA_DIR = 'data_all_all'
# pick a demo file if exists
DEMO_FILE = None
for d in os.listdir(DATA_DIR):
    if d.endswith('.txt'):
        DEMO_FILE = os.path.join(DATA_DIR, d)
        break

EPSILON = 0.1  # seconds between timesteps; simulate realtime


def parse_file(filepath):
    data = []
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                if '[NH] Realtime data point:' in line:
                    matches = re.findall(r'(\w+)=([\-\d.]+)', line)
                    if matches:
                        values = [float(val) for key, val in matches]
                        data.append(values)
    except Exception:
        return np.empty((0, 0))
    if len(data) == 0:
        return np.empty((0, 0))
    return np.array(data)


def process_stream(filepath, sid):
    """
    Simulate streaming by reading the file and processing one timestep per EPSILON.
    Emit JSON messages with raw_data window and derived features: dominant frequency, power, continuous time.
    """
    arr = parse_file(filepath)
    if arr.size == 0:
        socketio.emit('error', {'msg': '无法读取数据或文件为空'}, room=sid)
        return

    # choose imu channels (4,5,6 or 3:6 fallback)
    if arr.shape[1] >= 7:
        imu = arr[:, 4:7]
    elif arr.shape[1] >= 4:
        imu = arr[:, 1:4]
    else:
        imu = arr

    fs = 25.0
    window_size = 75  # samples
    step = 10
    now_q = None
    alpha = 0.0

    freq_stack = []
    power_stack = []

    for i in range(0, len(imu), step):
        # take a small window ending at i
        start = max(25, i - window_size + 1)
        window = imu[start:i+1]
        raw_segment = window.tolist()

        # compute PSD via welch on the last window if long enough
        dom_freq = None
        dom_power = None
        
        freq_threshold = 0.7  # adjust this threshold based on your data
        freq_range = (3.5, 9)
        curr_skipped = 0
        skip_limit = 2
        power_threshold = 1000
        
        if len(window) >= window_size:
            try:
                px, qx = welch(window[-window_size:, 0], fs=fs, nperseg=min(128, len(window)))
                py, qy = welch(window[-window_size:, 1], fs=fs, nperseg=min(128, len(window))) if window.shape[1] > 1 else (px, qx)
                pz, qz = welch(window[-window_size:, 2], fs=fs, nperseg=min(128, len(window))) if window.shape[1] > 2 else (px, qx)
                q_sum = qx + qy + qz
                if now_q is None:
                    now_q = q_sum.copy()
                else:
                    now_q = alpha * now_q + (1 - alpha) * q_sum
                dom_idx = int(np.argmax(now_q))
                dom_freq = float(px[dom_idx])
                dom_power = float(now_q[dom_idx])
                # simple continuity heuristic

                if dom_power > power_threshold and (freq_stack == [] or abs(dom_freq- freq_stack[-1]) < freq_threshold) and (freq_range[0] <= dom_freq <= freq_range[1]):
                    freq_stack.append(dom_freq)
                    power_stack.append(dom_power)
                    curr_skipped = 0
                elif curr_skipped < skip_limit:
                    curr_skipped += 1
                else:
                    curr_skipped = 0
                    freq_stack=[dom_freq]
                    power_stack=[dom_power]
                    
            except Exception as e:
                print("PSD computation error:", e)
                pass

        cont_time = len(freq_stack) * (10.0 / fs)  # rough seconds

        print(f'Index {i}: Dominant Frequency={dom_freq}, Power={dom_power}, Continuous Time={cont_time}')
        payload = {
            'index': int(i),
            'raw_segment': raw_segment[-200:],
            'dominant_frequency': dom_freq,
            'dominant_power': dom_power,
            'continuous_time': cont_time,
            # placeholders for heart rate, hrv etc.
            'heart_rate': None,
            'hrv': None,
            # Parkinson probability placeholder (to be implemented)
            'parkinson_prob': None,
        }

        socketio.emit('stream', payload, room=sid)
        eventlet.sleep(EPSILON)


@socketio.on('connect')
def handle_connect():
    sid = None
    try:
        sid = request.sid
    except Exception:
        pass
    print('Client connected', sid)
    emit('connected', {'sid': sid})


@socketio.on('start_stream')
def handle_start(data):
    # data can include filename or use demo
    sid = None
    try:
        from flask import request
        sid = request.sid
    except Exception:
        pass
    fname = data.get('filename') if isinstance(data, dict) else None
    if fname:
        filepath = os.path.join(DATA_DIR, fname)
        if not os.path.isfile(filepath):
            emit('error', {'msg': '指定文件不存在'})
            return
    elif DEMO_FILE:
        filepath = DEMO_FILE
    else:
        emit('error', {'msg': '没有可用的示例文件'})
        return

    # run processing in background
    thread = threading.Thread(target=process_stream, args=(filepath, sid), daemon=True)
    thread.start()
    emit('started', {'msg': 'stream started'})


@app.route('/')
def index():
    # list available files
    files = [f for f in os.listdir(DATA_DIR) if f.endswith('.txt')]
    return render_template('index.html', files=files)


if __name__ == '__main__':
    # For local development
    socketio.run(app, host='0.0.0.0', port=5000)
