#!/usr/bin/env python3
"""
τ-Ring BLE Testing Tool (GUI Version)

Features:
1. Auto scan and connect to τ-Ring device
2. Send start/stop measurement commands
3. Real-time parse and display PPG, IMU, temperature data
4. Real-time waveform visualization
5. Save data to CSV file

Author: Based on τ-Ring Protocol Documentation
Date: 2025-11-18
"""

import asyncio
import struct
import csv
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
from datetime import datetime
from collections import deque
from typing import Optional, List, Dict
import threading

try:
    from bleak import BleakClient, BleakScanner
    from bleak.backends.device import BLEDevice
except ImportError:
    print("Error: Please install bleak library")
    print("Run: pip install bleak")
    exit(1)

try:
    import matplotlib
    matplotlib.use('TkAgg')  # Use TkAgg backend
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
    import matplotlib.animation as animation
except ImportError:
    print("Error: Please install matplotlib library")
    print("Run: pip install matplotlib")
    exit(1)

try:
    import numpy as np
except ImportError:
    print("Error: Please install numpy library")
    print("Run: pip install numpy")
    exit(1)


# ==================== Protocol Constants ====================

# BLE UUID
SERVICE_UUID = "BAE80001-4F05-4503-8E65-3AF1F7329D1F"
RX_CHAR_UUID = "BAE80011-4F05-4503-8E65-3AF1F7329D1F"  # Notify
TX_CHAR_UUID = "BAE80010-4F05-4503-8E65-3AF1F7329D1F"  # Write

# Protocol Commands
CMD_REALTIME_DATA = 0x3C
SUBCMD_START_MEASUREMENT = 0x00
SUBCMD_REALTIME_WAVEFORM = 0x01
SUBCMD_STOP_COLLECTION = 0x04

# Data Point Size
DATA_POINT_SIZE = 30
FRAME_HEADER_SIZE = 4
DATA_HEADER_SIZE = 10


# ==================== Protocol Utilities ====================

class ProtocolUtils:
    """Protocol utility class"""

    current_frame_id = 1

    @classmethod
    def next_frame_id(cls) -> int:
        """Get next frame ID"""
        frame_id = cls.current_frame_id
        cls.current_frame_id = (cls.current_frame_id + 1) % 256
        return frame_id

    @staticmethod
    def read_uint32_le(data: bytes, offset: int) -> int:
        """Read 4-byte unsigned integer (little-endian)"""
        return struct.unpack('<I', data[offset:offset+4])[0]

    @staticmethod
    def read_int16_le(data: bytes, offset: int) -> int:
        """Read 2-byte signed integer (little-endian)"""
        return struct.unpack('<h', data[offset:offset+2])[0]

    @staticmethod
    def read_uint64_le(data: bytes, offset: int) -> int:
        """Read 8-byte unsigned integer (little-endian)"""
        return struct.unpack('<Q', data[offset:offset+8])[0]

    @staticmethod
    def build_start_measurement_cmd(collect_time: int = 30,
                                    green_current: int = 20,
                                    ir_current: int = 20,
                                    red_current: int = 20) -> bytes:
        """
        Build start measurement command

        Args:
            collect_time: Collection time (seconds)
            green_current: Green LED current (0-50)
            ir_current: IR LED current (0-50)
            red_current: Red LED current (0-50)

        Returns:
            11-byte command data
        """
        frame_id = ProtocolUtils.next_frame_id()
        command = bytes([
            0x00,           # FrameType
            frame_id,       # FrameId
            0x3C,           # Cmd
            0x00,           # SubCmd
            collect_time,   # Collection time
            0x19,           # Frequency 25Hz
            green_current,  # Green LED current
            ir_current,     # IR LED current
            red_current,    # Red LED current
            0x01,           # Progress response
            0x01            # Waveform response
        ])
        return command

    @staticmethod
    def build_stop_collection_cmd() -> bytes:
        """Build stop collection command"""
        frame_id = ProtocolUtils.next_frame_id()
        command = bytes([
            0x00,       # FrameType
            frame_id,   # FrameId
            0x3C,       # Cmd
            0x04        # SubCmd
        ])
        return command


# ==================== Data Structures ====================

class SensorData:
    """Sensor data point"""

    def __init__(self, timestamp: int, seq: int):
        self.timestamp = timestamp
        self.seq = seq

        # PPG data
        self.green = 0
        self.red = 0
        self.ir = 0

        # Accelerometer
        self.acc_x = 0
        self.acc_y = 0
        self.acc_z = 0

        # Gyroscope
        self.gyro_x = 0
        self.gyro_y = 0
        self.gyro_z = 0

        # Temperature
        self.temp0 = 0
        self.temp1 = 0
        self.temp2 = 0

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            'timestamp': self.timestamp,
            'seq': self.seq,
            'green': self.green,
            'red': self.red,
            'ir': self.ir,
            'acc_x': self.acc_x,
            'acc_y': self.acc_y,
            'acc_z': self.acc_z,
            'gyro_x': self.gyro_x,
            'gyro_y': self.gyro_y,
            'gyro_z': self.gyro_z,
            'temp0': self.temp0,
            'temp1': self.temp1,
            'temp2': self.temp2
        }


# ==================== BLE Manager ====================

class TauRingBLEManager:
    """τ-Ring BLE connection and communication manager"""

    def __init__(self, log_callback, data_callback):
        self.client: Optional[BleakClient] = None
        self.connected = False
        self.log_callback = log_callback
        self.data_callback = data_callback
        self.loop = None

    def log(self, message: str):
        """Log message"""
        timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        self.log_callback(f"[{timestamp}] {message}")

    async def scan_devices(self, timeout: float = 5.0) -> List[BLEDevice]:
        """Scan BLE devices"""
        self.log("Scanning BLE devices...")
        devices = await BleakScanner.discover(timeout=timeout)
        self.log(f"Scan complete, found {len(devices)} devices")
        return devices

    async def connect(self, device: BLEDevice) -> bool:
        """Connect to device"""
        try:
            self.log(f"Connecting to: {device.name} ({device.address})")

            self.client = BleakClient(device.address)
            await self.client.connect()

            # Enable notifications
            await self.client.start_notify(RX_CHAR_UUID, self._notification_handler)

            self.connected = True
            self.log("✓ Connected successfully!")
            return True

        except Exception as e:
            self.log(f"✗ Connection failed: {e}")
            return False

    async def disconnect(self):
        """Disconnect from device"""
        if self.client and self.connected:
            try:
                await self.client.stop_notify(RX_CHAR_UUID)
                await self.client.disconnect()
                self.connected = False
                self.log("✓ Disconnected")
            except Exception as e:
                self.log(f"Error during disconnect: {e}")

    async def send_command(self, command: bytes):
        """Send command"""
        if not self.connected or not self.client:
            self.log("✗ Not connected to device")
            return

        try:
            await self.client.write_gatt_char(TX_CHAR_UUID, command)
            hex_str = ' '.join(f'{b:02X}' for b in command)
            self.log(f"→ Sent command: {hex_str}")
        except Exception as e:
            self.log(f"✗ Send command failed: {e}")

    def _notification_handler(self, sender, data: bytearray):
        """BLE notification handler"""
        try:
            # Parse data
            if len(data) < FRAME_HEADER_SIZE:
                return

            frame_type = data[0]
            frame_id = data[1]
            cmd = data[2]
            subcmd = data[3]

            hex_str = ' '.join(f'{b:02X}' for b in data[:min(20, len(data))])
            if len(data) > 20:
                hex_str += "..."
            self.log(f"← Received data: {hex_str}")

            # Handle realtime waveform data
            if cmd == CMD_REALTIME_DATA and subcmd == SUBCMD_REALTIME_WAVEFORM:
                self._parse_realtime_waveform(data)
            elif cmd == CMD_REALTIME_DATA and subcmd == 0x02:  # Standard waveform response
                self.log("← Standard waveform data (subcmd=0x02)")
                self._parse_realtime_waveform(data)  # Same format as 0x01
            elif cmd == CMD_REALTIME_DATA and subcmd == SUBCMD_START_MEASUREMENT:
                self.log("✓ Device confirmed: Measurement started")
            elif cmd == CMD_REALTIME_DATA and subcmd == SUBCMD_STOP_COLLECTION:
                self.log("✓ Device confirmed: Measurement stopped")

        except Exception as e:
            self.log(f"✗ Data processing error: {e}")
            import traceback
            self.log(traceback.format_exc())

    def _parse_realtime_waveform(self, data: bytes):
        """Parse realtime waveform data"""
        try:
            if len(data) < FRAME_HEADER_SIZE + DATA_HEADER_SIZE:
                self.log(f"⚠ Data too short: {len(data)} bytes")
                return

            # Parse data header
            seq = data[4]
            data_num = data[5]
            timestamp = ProtocolUtils.read_uint64_le(data, 6)

            self.log(f"Realtime data: seq={seq}, data_num={data_num}, timestamp={timestamp}")

            # Parse each data point
            for i in range(data_num):
                offset = FRAME_HEADER_SIZE + DATA_HEADER_SIZE + i * DATA_POINT_SIZE

                if offset + DATA_POINT_SIZE > len(data):
                    self.log(f"⚠ Data point {i} incomplete")
                    break

                sensor_data = self._parse_data_point(data, offset, timestamp, seq)

                # Debug: log first data point values
                if i == 0:
                    self.log(f"Data point: green={sensor_data.green}, red={sensor_data.red}, ir={sensor_data.ir}")

                # Callback with data
                if self.data_callback:
                    self.data_callback(sensor_data)

        except Exception as e:
            self.log(f"✗ Parse waveform error: {e}")
            import traceback
            self.log(traceback.format_exc())

    def _parse_data_point(self, data: bytes, offset: int, timestamp: int, seq: int) -> SensorData:
        """Parse single data point (30 bytes)"""
        sensor_data = SensorData(timestamp, seq)

        # PPG data (12 bytes)
        sensor_data.green = ProtocolUtils.read_uint32_le(data, offset)
        sensor_data.red = ProtocolUtils.read_uint32_le(data, offset + 4)
        sensor_data.ir = ProtocolUtils.read_uint32_le(data, offset + 8)

        # Accelerometer (6 bytes)
        sensor_data.acc_x = ProtocolUtils.read_int16_le(data, offset + 12)
        sensor_data.acc_y = ProtocolUtils.read_int16_le(data, offset + 14)
        sensor_data.acc_z = ProtocolUtils.read_int16_le(data, offset + 16)

        # Gyroscope (6 bytes)
        sensor_data.gyro_x = ProtocolUtils.read_int16_le(data, offset + 18)
        sensor_data.gyro_y = ProtocolUtils.read_int16_le(data, offset + 20)
        sensor_data.gyro_z = ProtocolUtils.read_int16_le(data, offset + 22)

        # Temperature (6 bytes)
        sensor_data.temp0 = ProtocolUtils.read_int16_le(data, offset + 24)
        sensor_data.temp1 = ProtocolUtils.read_int16_le(data, offset + 26)
        sensor_data.temp2 = ProtocolUtils.read_int16_le(data, offset + 28)

        return sensor_data


# ==================== GUI Application ====================

class TauRingTestGUI:
    """τ-Ring Test GUI Application"""

    def __init__(self, root):
        self.root = root
        self.root.title("τ-Ring BLE Testing Tool")
        self.root.geometry("1400x900")

        # BLE Manager
        self.ble_manager = TauRingBLEManager(
            log_callback=self.add_log,
            data_callback=self.on_data_received
        )

        # Scanned devices
        self.scanned_devices: List[BLEDevice] = []

        # Data recording
        self.recording = False
        self.csv_writer = None
        self.csv_file = None
        self.data_count = 0

        # Waveform data buffers (max 1000 points)
        self.max_points = 1000
        self.data_buffers = {
            'green': deque(maxlen=self.max_points),
            'red': deque(maxlen=self.max_points),
            'ir': deque(maxlen=self.max_points),
            'acc_x': deque(maxlen=self.max_points),
            'acc_y': deque(maxlen=self.max_points),
            'acc_z': deque(maxlen=self.max_points),
            'gyro_x': deque(maxlen=self.max_points),
            'gyro_y': deque(maxlen=self.max_points),
            'gyro_z': deque(maxlen=self.max_points),
            'temp0': deque(maxlen=self.max_points),
            'temp1': deque(maxlen=self.max_points),
            'temp2': deque(maxlen=self.max_points),
        }

        # Create UI
        self.create_widgets()

        # Async event loop
        self.loop = None
        self.loop_thread = None
        self.start_async_loop()

    def create_widgets(self):
        """Create UI components"""

        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(2, weight=1)

        # ===== Left Control Panel =====
        control_frame = ttk.LabelFrame(main_frame, text="Control Panel", padding="10")
        control_frame.grid(row=0, column=0, rowspan=3, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 10))

        # Device scanning
        ttk.Label(control_frame, text="Device Selection:").grid(row=0, column=0, sticky=tk.W, pady=5)

        self.scan_button = ttk.Button(control_frame, text="Scan Devices", command=self.scan_devices)
        self.scan_button.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=5)

        self.device_listbox = tk.Listbox(control_frame, height=6)
        self.device_listbox.grid(row=2, column=0, sticky=(tk.W, tk.E), pady=5)

        self.connect_button = ttk.Button(control_frame, text="Connect", command=self.connect_device)
        self.connect_button.grid(row=3, column=0, sticky=(tk.W, tk.E), pady=5)

        self.disconnect_button = ttk.Button(control_frame, text="Disconnect", command=self.disconnect_device, state='disabled')
        self.disconnect_button.grid(row=4, column=0, sticky=(tk.W, tk.E), pady=5)

        # Measurement parameters
        ttk.Separator(control_frame, orient='horizontal').grid(row=5, column=0, sticky=(tk.W, tk.E), pady=10)
        ttk.Label(control_frame, text="Measurement Parameters:").grid(row=6, column=0, sticky=tk.W, pady=5)

        ttk.Label(control_frame, text="Collection Time (sec):").grid(row=7, column=0, sticky=tk.W)
        self.collect_time_var = tk.IntVar(value=30)
        self.collect_time_spin = ttk.Spinbox(control_frame, from_=1, to=300, textvariable=self.collect_time_var, width=10)
        self.collect_time_spin.grid(row=8, column=0, sticky=(tk.W, tk.E), pady=5)

        ttk.Label(control_frame, text="Green Current (0-50):").grid(row=9, column=0, sticky=tk.W)
        self.green_current_var = tk.IntVar(value=20)
        self.green_current_spin = ttk.Spinbox(control_frame, from_=0, to=50, textvariable=self.green_current_var, width=10)
        self.green_current_spin.grid(row=10, column=0, sticky=(tk.W, tk.E), pady=5)

        ttk.Label(control_frame, text="IR Current (0-50):").grid(row=11, column=0, sticky=tk.W)
        self.ir_current_var = tk.IntVar(value=20)
        self.ir_current_spin = ttk.Spinbox(control_frame, from_=0, to=50, textvariable=self.ir_current_var, width=10)
        self.ir_current_spin.grid(row=12, column=0, sticky=(tk.W, tk.E), pady=5)

        ttk.Label(control_frame, text="Red Current (0-50):").grid(row=13, column=0, sticky=tk.W)
        self.red_current_var = tk.IntVar(value=20)
        self.red_current_spin = ttk.Spinbox(control_frame, from_=0, to=50, textvariable=self.red_current_var, width=10)
        self.red_current_spin.grid(row=14, column=0, sticky=(tk.W, tk.E), pady=5)

        # Measurement control
        ttk.Separator(control_frame, orient='horizontal').grid(row=15, column=0, sticky=(tk.W, tk.E), pady=10)

        self.start_button = ttk.Button(control_frame, text="Start Measurement", command=self.start_measurement, state='disabled')
        self.start_button.grid(row=16, column=0, sticky=(tk.W, tk.E), pady=5)

        self.stop_button = ttk.Button(control_frame, text="Stop Measurement", command=self.stop_measurement, state='disabled')
        self.stop_button.grid(row=17, column=0, sticky=(tk.W, tk.E), pady=5)

        # Data recording status
        ttk.Separator(control_frame, orient='horizontal').grid(row=18, column=0, sticky=(tk.W, tk.E), pady=10)
        ttk.Label(control_frame, text="Data Recording:").grid(row=19, column=0, sticky=tk.W, pady=5)

        self.data_count_label = ttk.Label(control_frame, text="Data points: 0")
        self.data_count_label.grid(row=20, column=0, sticky=tk.W)

        self.recording_label = ttk.Label(control_frame, text="● Not recording", foreground="gray")
        self.recording_label.grid(row=21, column=0, sticky=tk.W, pady=5)

        # ===== Right Top: Waveform Plots =====
        plot_frame = ttk.LabelFrame(main_frame, text="Real-time Waveforms", padding="10")
        plot_frame.grid(row=0, column=1, rowspan=2, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Create plots
        self.create_plots(plot_frame)

        # ===== Right Bottom: Log =====
        log_frame = ttk.LabelFrame(main_frame, text="Log", padding="10")
        log_frame.grid(row=2, column=1, sticky=(tk.W, tk.E, tk.N, tk.S))

        self.log_text = scrolledtext.ScrolledText(log_frame, height=10, state='disabled')
        self.log_text.pack(fill=tk.BOTH, expand=True)

        # Clear log button
        clear_log_button = ttk.Button(log_frame, text="Clear Log", command=self.clear_log)
        clear_log_button.pack(side=tk.RIGHT, padx=5, pady=5)

    def create_plots(self, parent):
        """Create waveform plots"""
        # Create figure
        self.fig = Figure(figsize=(10, 8), dpi=80)
        self.fig.subplots_adjust(hspace=0.4, wspace=0.3)

        # 4 rows x 3 columns layout
        self.axes = {}
        self.lines = {}
        plot_configs = [
            ('green', 'PPG Green', 0, 0),
            ('red', 'PPG Red', 0, 1),
            ('ir', 'PPG IR', 0, 2),
            ('acc_x', 'Accel X', 1, 0),
            ('acc_y', 'Accel Y', 1, 1),
            ('acc_z', 'Accel Z', 1, 2),
            ('gyro_x', 'Gyro X', 2, 0),
            ('gyro_y', 'Gyro Y', 2, 1),
            ('gyro_z', 'Gyro Z', 2, 2),
            ('temp0', 'Temp 0', 3, 0),
            ('temp1', 'Temp 1', 3, 1),
            ('temp2', 'Temp 2', 3, 2),
        ]

        for key, title, row, col in plot_configs:
            ax = self.fig.add_subplot(4, 3, row * 3 + col + 1)
            ax.set_title(title, fontsize=9)
            ax.set_xlabel('Sample', fontsize=8)
            ax.set_ylabel('Value', fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(True, alpha=0.3)

            # Create empty line
            line, = ax.plot([], [], linewidth=1)

            self.axes[key] = ax
            self.lines[key] = line

        # Add to tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, parent)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Draw initial canvas
        self.canvas.draw()

        # Start animation update
        self.anim = animation.FuncAnimation(
            self.fig, self.update_plots, interval=200, blit=False
        )

    def update_plots(self, frame):
        """Update waveform plots"""
        updated = False
        for key in self.data_buffers.keys():
            if len(self.data_buffers[key]) > 0:
                data = list(self.data_buffers[key])
                x_data = list(range(len(data)))

                # Update line data
                self.lines[key].set_data(x_data, data)

                # Rescale axes
                ax = self.axes[key]
                ax.relim()
                ax.autoscale_view()
                updated = True

        # Debug: print update status occasionally
        if frame % 50 == 0 and updated:
            print(f"DEBUG: Plot update #{frame}, green buffer size = {len(self.data_buffers['green'])}")

        # Force canvas redraw
        if updated:
            try:
                self.canvas.draw_idle()
            except:
                pass

        return list(self.lines.values())

    # Async event loop
    def start_async_loop(self):
        """Start async event loop"""
        def run_loop():
            self.loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self.loop)
            self.loop.run_forever()

        self.loop_thread = threading.Thread(target=run_loop, daemon=True)
        self.loop_thread.start()

    def run_async(self, coro):
        """Run coroutine in async loop"""
        if self.loop:
            asyncio.run_coroutine_threadsafe(coro, self.loop)

    # ===== Log Functions =====

    def add_log(self, message: str):
        """Add log message"""
        def _add():
            self.log_text.config(state='normal')
            self.log_text.insert(tk.END, message + '\n')
            self.log_text.see(tk.END)
            self.log_text.config(state='disabled')

        self.root.after(0, _add)

    def clear_log(self):
        """Clear log"""
        self.log_text.config(state='normal')
        self.log_text.delete(1.0, tk.END)
        self.log_text.config(state='disabled')

    # ===== BLE Operations =====

    def scan_devices(self):
        """Scan devices"""
        self.device_listbox.delete(0, tk.END)
        self.scanned_devices.clear()
        self.scan_button.config(state='disabled')

        async def _scan():
            devices = await self.ble_manager.scan_devices(timeout=5.0)

            self.scanned_devices = devices

            def _update_list():
                for device in devices:
                    name = device.name or "Unknown Device"
                    self.device_listbox.insert(tk.END, f"{name} ({device.address})")
                self.scan_button.config(state='normal')

            self.root.after(0, _update_list)

        self.run_async(_scan())

    def connect_device(self):
        """Connect to device"""
        selection = self.device_listbox.curselection()
        if not selection:
            messagebox.showwarning("Warning", "Please select a device first")
            return

        device = self.scanned_devices[selection[0]]

        self.connect_button.config(state='disabled')

        async def _connect():
            success = await self.ble_manager.connect(device)

            def _update_ui():
                if success:
                    self.disconnect_button.config(state='normal')
                    self.start_button.config(state='normal')
                else:
                    self.connect_button.config(state='normal')

            self.root.after(0, _update_ui)

        self.run_async(_connect())

    def disconnect_device(self):
        """Disconnect from device"""
        async def _disconnect():
            await self.ble_manager.disconnect()

            def _update_ui():
                self.connect_button.config(state='normal')
                self.disconnect_button.config(state='disabled')
                self.start_button.config(state='disabled')
                self.stop_button.config(state='disabled')

            self.root.after(0, _update_ui)

        self.run_async(_disconnect())

    # ===== Measurement Control =====

    def start_measurement(self):
        """Start measurement"""
        # Prepare CSV file
        self.start_recording()

        # Clear old data
        for key in self.data_buffers.keys():
            self.data_buffers[key].clear()

        # Build command
        command = ProtocolUtils.build_start_measurement_cmd(
            collect_time=self.collect_time_var.get(),
            green_current=self.green_current_var.get(),
            ir_current=self.ir_current_var.get(),
            red_current=self.red_current_var.get()
        )

        async def _start():
            await self.ble_manager.send_command(command)

            def _update_ui():
                self.start_button.config(state='disabled')
                self.stop_button.config(state='normal')

            self.root.after(0, _update_ui)

        self.run_async(_start())

    def stop_measurement(self):
        """Stop measurement"""
        command = ProtocolUtils.build_stop_collection_cmd()

        async def _stop():
            await self.ble_manager.send_command(command)

            def _update_ui():
                self.start_button.config(state='normal')
                self.stop_button.config(state='disabled')
                self.stop_recording()

            self.root.after(0, _update_ui)

        self.run_async(_stop())

    # ===== Data Processing =====

    def on_data_received(self, sensor_data: SensorData):
        """Process received data"""
        # Update buffers in main thread
        def _update_buffers():
            self.data_buffers['green'].append(sensor_data.green)
            self.data_buffers['red'].append(sensor_data.red)
            self.data_buffers['ir'].append(sensor_data.ir)
            self.data_buffers['acc_x'].append(sensor_data.acc_x)
            self.data_buffers['acc_y'].append(sensor_data.acc_y)
            self.data_buffers['acc_z'].append(sensor_data.acc_z)
            self.data_buffers['gyro_x'].append(sensor_data.gyro_x)
            self.data_buffers['gyro_y'].append(sensor_data.gyro_y)
            self.data_buffers['gyro_z'].append(sensor_data.gyro_z)
            self.data_buffers['temp0'].append(sensor_data.temp0)
            self.data_buffers['temp1'].append(sensor_data.temp1)
            self.data_buffers['temp2'].append(sensor_data.temp2)

            # Debug: print buffer sizes every 10 data points
            if self.data_count % 10 == 0:
                green_len = len(self.data_buffers['green'])
                print(f"DEBUG: Buffer size = {green_len}, green={sensor_data.green}, red={sensor_data.red}")

            # Save to CSV
            if self.recording and self.csv_writer:
                self.csv_writer.writerow(sensor_data.to_dict())
                self.csv_file.flush()  # Ensure data is written
                self.data_count += 1
                self.data_count_label.config(text=f"Data points: {self.data_count}")

        # Schedule update in main thread
        self.root.after(0, _update_buffers)

    def start_recording(self):
        """Start recording data"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"tau_ring_data_{timestamp}.csv"

        self.csv_file = open(filename, 'w', newline='')
        self.csv_writer = csv.DictWriter(
            self.csv_file,
            fieldnames=['timestamp', 'seq', 'green', 'red', 'ir',
                       'acc_x', 'acc_y', 'acc_z',
                       'gyro_x', 'gyro_y', 'gyro_z',
                       'temp0', 'temp1', 'temp2']
        )
        self.csv_writer.writeheader()

        self.recording = True
        self.data_count = 0

        self.recording_label.config(text=f"● Recording to: {filename}", foreground="red")
        self.add_log(f"Started recording data to: {filename}")

    def stop_recording(self):
        """Stop recording data"""
        if self.recording:
            self.csv_file.close()
            self.recording = False
            self.recording_label.config(text="● Not recording", foreground="gray")
            self.add_log(f"Recording stopped, total {self.data_count} data points")

    def on_closing(self):
        """Window close event"""
        if self.recording:
            self.stop_recording()

        if self.ble_manager.connected:
            asyncio.run_coroutine_threadsafe(
                self.ble_manager.disconnect(), self.loop
            )

        if self.loop:
            self.loop.call_soon_threadsafe(self.loop.stop)

        self.root.destroy()


# ==================== Main Program ====================

def main():
    """Main function"""
    root = tk.Tk()
    app = TauRingTestGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()


if __name__ == "__main__":
    print("=" * 60)
    print("τ-Ring BLE Testing Tool")
    print("=" * 60)
    print()
    main()
