"""
Layer 4 CGC - UR10 Real-time Data Recorder (Port 30003)

This module provides a lightweight real-time data recorder for UR robots using
the 30003 "Real-time" interface (125 Hz). It is implemented using only the
Python standard library and is intended for:

- Recording joint positions, velocities, and currents.
- Recording TCP pose.
- Recording robot / safety mode for anomaly detection.
- Saving data to CSV files (with timestamps).
- Generating optional visualizations (if matplotlib is available).

IMPORTANT:
- The binary layout of the 30003 stream can vary between UR software versions.
  The parsing logic here is based on the public "Real-time client" specification
  and may need to be adjusted for your specific controller version.
- This module is designed to run its data acquisition in a background thread so
  it does not block main MoveJ execution.
"""

import csv
import socket
import struct
import threading
import time
import math
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any

from Layer4CGC_movej_config import ROBOT_CONFIG


@dataclass
class RealtimeSample:
    """Single real-time snapshot from the UR primary (30003) interface."""

    timestamp_controller: float          # Controller timestamp (if available), seconds
    timestamp_local: float               # Local system time (time.time())

    q_actual_deg: List[float]           # 6 joint angles (deg)
    qd_actual_deg_s: List[float]        # 6 joint velocities (deg/s)
    i_actual: List[float]               # 6 joint currents (A) - approximate

    tcp_pose: List[float]               # [x, y, z, rx, ry, rz] in SI units

    robot_mode: Optional[int]           # UR robot mode code (if parsed)
    safety_mode: Optional[int]          # UR safety mode code (if parsed)

    protective_stop: bool               # True if protective stop detected
    emergency_stop: bool                # True if emergency stop detected

    raw_floats: List[float]             # Entire decoded float payload (for debugging)


class URRealtimeDataRecorder:
    """
    Real-time data recorder for UR robots using the 30003 interface.

    Usage:
        recorder = URRealtimeDataRecorder()
        recorder.start()          # Starts background thread, connects to 30003
        ... run MoveJ motions ...
        recorder.stop()
        recorder.save_csv_and_plots()
    """

    def __init__(
        self,
        ip: Optional[str] = None,
        port: int = 30003,
        base_log_dir: Optional[Path] = None,
    ):
        self.ip = ip or ROBOT_CONFIG.ip
        self.port = port

        if base_log_dir is None:
            base_log_dir = Path(__file__).parent / "data" / "Layer4CGC" / "realtime_logs"
        base_log_dir.mkdir(parents=True, exist_ok=True)
        self.base_log_dir = base_log_dir

        self._sock: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._samples: List[RealtimeSample] = []

        self.session_timestamp: Optional[str] = None
        self.session_dir: Optional[Path] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def start(self) -> bool:
        """Start background acquisition thread."""
        if self._thread and self._thread.is_alive():
            print("[URRealtimeDataRecorder] Already running.")
            return True

        self.session_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_dir = self.base_log_dir / self.session_timestamp
        self.session_dir.mkdir(parents=True, exist_ok=True)

        self._stop_event.clear()
        self._samples = []

        self._thread = threading.Thread(
            target=self._run_loop, name="URRealtimeDataRecorder", daemon=True
        )
        self._thread.start()
        print(
            f"[URRealtimeDataRecorder] Started acquisition thread "
            f"(ip={self.ip}, port={self.port})"
        )
        return True

    def stop(self, timeout: float = 5.0):
        """Signal background thread to stop and wait for it."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                print("[URRealtimeDataRecorder] Warning: acquisition thread did not stop in time.")
        self._close_socket()
        print("[URRealtimeDataRecorder] Stopped acquisition.")

    def get_samples_copy(self) -> List[RealtimeSample]:
        """Return a thread-safe copy of collected samples."""
        with self._lock:
            return list(self._samples)

    def save_csv_and_plots(self):
        """Save collected data to CSV and (optionally) generate plots."""
        if self.session_dir is None:
            print("[URRealtimeDataRecorder] No session directory; nothing to save.")
            return

        samples = self.get_samples_copy()
        if not samples:
            print("[URRealtimeDataRecorder] No samples recorded; skipping save.")
            return

        # Step 8 artifact: realtime data CSV for academic reporting
        csv_path = self.session_dir / "step8_result_realtime_data.csv"
        self._save_csv(csv_path, samples)
        self._save_plots(samples)

    # ------------------------------------------------------------------
    # Internal: socket / acquisition loop
    # ------------------------------------------------------------------
    def _open_socket(self):
        self._close_socket()
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(2.0)
        s.connect((self.ip, self.port))
        self._sock = s
        print(f"[URRealtimeDataRecorder] Connected to {self.ip}:{self.port}")

    def _close_socket(self):
        if self._sock:
            try:
                self._sock.close()
            except Exception:
                pass
            finally:
                self._sock = None

    def _run_loop(self):
        """Background loop: connect and continuously read packets until stopped."""
        try:
            self._open_socket()
        except Exception as e:
            print(f"[URRealtimeDataRecorder] ✗ Failed to connect to real-time port: {e}")
            return

        sock = self._sock
        if not sock:
            return

        sock.settimeout(1.0)

        while not self._stop_event.is_set():
            try:
                header = self._recv_all(4)
                if not header:
                    print("[URRealtimeDataRecorder] Connection closed by robot.")
                    break
                (packet_size,) = struct.unpack("!i", header)

                # Sanity check
                if packet_size < 8 or packet_size > 4096:
                    print(f"[URRealtimeDataRecorder] Abnormal packet size: {packet_size}")
                    # Attempt to resync / skip
                    self._sock.recv(1024)
                    continue

                payload = self._recv_all(packet_size - 4)
                if not payload:
                    break

                # First 4 bytes of payload: message type (int)
                if len(payload) < 4:
                    continue
                (msg_type,) = struct.unpack("!i", payload[:4])

                # Real-time client "primary" state type (commonly 16)
                if msg_type != 16:
                    # Unknown type; skip but keep running
                    continue

                floats, parsed = self._parse_primary_realtime(payload[4:])
                if parsed is not None:
                    with self._lock:
                        self._samples.append(parsed)

            except socket.timeout:
                continue
            except Exception as e:
                print(f"[URRealtimeDataRecorder] Error in acquisition loop: {e}")
                break

        self._close_socket()

    def _recv_all(self, n: int) -> bytes:
        """Receive exactly n bytes (or return b'' on failure)."""
        data = b""
        while len(data) < n and not self._stop_event.is_set():
            try:
                chunk = self._sock.recv(n - len(data)) if self._sock else b""
            except socket.timeout:
                continue
            except Exception:
                return b""
            if not chunk:
                return b""
            data += chunk
        return data

    # ------------------------------------------------------------------
    # Parsing helpers
    # ------------------------------------------------------------------
    def _parse_primary_realtime(
        self, payload: bytes
    ) -> (List[float], Optional[RealtimeSample]):
        """
        Parse the primary real-time data payload (after the 4-byte msg_type).

        NOTE:
            The exact layout depends on the UR software version. This
            implementation follows a common layout where the state is a flat
            array of big-endian doubles.
        """
        # Interpret payload (excluding msg_type) as 8-byte big-endian doubles.
        if len(payload) < 8:
            return [], None

        # Drop any trailing bytes that are not a full double
        n_doubles = len(payload) // 8
        floats = list(struct.unpack("!" + "d" * n_doubles, payload[: n_doubles * 8]))

        # Very conservative, version-dependent mapping.
        # This mapping is based on older UR "real-time client" specs and may
        # require adjustment for your controller version.
        #
        # Common mapping (for 30003, 3.x series) roughly:
        #   0:  timestamp
        #   1-6: q_target
        #   7-12: qd_target
        #   13-18: qdd_target
        #   19-24: i_target
        #   25-30: M_target
        #   31-36: q_actual
        #   37-42: qd_actual
        #   43-48: i_actual
        #   (later entries include TCP pose, robot/safety mode, etc.)

        try:
            ts = floats[0] if len(floats) > 0 else 0.0

            def slice6(start_index: int) -> List[float]:
                return floats[start_index : start_index + 6] if len(floats) >= start_index + 6 else [0.0] * 6

            q_actual = slice6(31)
            qd_actual = slice6(37)
            i_actual = slice6(43)

            # TCP pose: for some versions it's around index 56; here we use a
            # very common mapping (x, y, z, rx, ry, rz).
            tcp_start = 56
            tcp_pose = floats[tcp_start : tcp_start + 6] if len(floats) >= tcp_start + 6 else [0.0] * 6

            # Robot / safety mode fields: these are often encoded as ints
            # in a mode sub-structure. Here we attempt to read them from
            # plausible positions, but they might differ by version.
            robot_mode = None
            safety_mode = None
            try:
                # Treat these as raw doubles and cast to int
                robot_mode = int(floats[70]) if len(floats) > 70 else None
                safety_mode = int(floats[71]) if len(floats) > 71 else None
            except Exception:
                pass

            protective_stop = safety_mode in (3, 4)  # values depend on UR version
            emergency_stop = safety_mode in (1, 2)

            sample = RealtimeSample(
                timestamp_controller=ts,
                timestamp_local=time.time(),
                q_actual_deg=[math.degrees(v) for v in q_actual],
                qd_actual_deg_s=[math.degrees(v) for v in qd_actual],
                i_actual=i_actual,
                tcp_pose=tcp_pose,
                robot_mode=robot_mode,
                safety_mode=safety_mode,
                protective_stop=protective_stop,
                emergency_stop=emergency_stop,
                raw_floats=floats,
            )
            return floats, sample
        except Exception as e:
            print(f"[URRealtimeDataRecorder] Warning: failed to parse payload: {e}")
            return floats, None

    # ------------------------------------------------------------------
    # CSV + plotting
    # ------------------------------------------------------------------
    def _save_csv(self, csv_path: Path, samples: List[RealtimeSample]):
        fieldnames = [
            "timestamp_controller",
            "timestamp_local",
        ]
        # Joint-related headers
        for j in range(6):
            fieldnames.append(f"q_actual_deg_{j+1}")
        for j in range(6):
            fieldnames.append(f"qd_actual_deg_s_{j+1}")
        for j in range(6):
            fieldnames.append(f"i_actual_{j+1}")
        # TCP pose
        pose_labels = ["x", "y", "z", "rx", "ry", "rz"]
        for k in range(6):
            fieldnames.append(f"tcp_{pose_labels[k]}")
        # Modes and flags
        fieldnames.extend(
            [
                "robot_mode",
                "safety_mode",
                "protective_stop",
                "emergency_stop",
            ]
        )

        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for s in samples:
                row: Dict[str, Any] = {
                    "timestamp_controller": s.timestamp_controller,
                    "timestamp_local": s.timestamp_local,
                    "robot_mode": s.robot_mode,
                    "safety_mode": s.safety_mode,
                    "protective_stop": int(s.protective_stop),
                    "emergency_stop": int(s.emergency_stop),
                }
                for j in range(6):
                    row[f"q_actual_deg_{j+1}"] = s.q_actual_deg[j] if j < len(s.q_actual_deg) else ""
                    row[f"qd_actual_deg_s_{j+1}"] = (
                        s.qd_actual_deg_s[j] if j < len(s.qd_actual_deg_s) else ""
                    )
                    row[f"i_actual_{j+1}"] = s.i_actual[j] if j < len(s.i_actual) else ""
                for k in range(6):
                    row[f"tcp_{pose_labels[k]}"] = s.tcp_pose[k] if k < len(s.tcp_pose) else ""
                writer.writerow(row)

        print(f"[URRealtimeDataRecorder] Saved CSV to {csv_path}")

    def _save_plots(self, samples: List[RealtimeSample]):
        """Generate basic plots if matplotlib is available."""
        if not samples or self.session_dir is None:
            return

        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print(
                "[URRealtimeDataRecorder] matplotlib not available; "
                "skipping realtime plots."
            )
            return

        t = [s.timestamp_controller for s in samples]
        if all(ts == 0.0 for ts in t):
            # Fallback to local timestamps if controller timestamps are zeros
            t = [s.timestamp_local - samples[0].timestamp_local for s in samples]

        # Joint angles
        fig1, ax1 = plt.subplots(figsize=(10, 6))
        for j in range(6):
            ax1.plot(t, [s.q_actual_deg[j] for s in samples], label=f"J{j+1}")
        ax1.set_xlabel("Time")
        ax1.set_ylabel("Joint angle (deg)")
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="best")
        fig1.suptitle("Realtime Joint Angles (30003 stream)")
        fig1.tight_layout()
        # Step 8 artifact: realtime joint angle profile
        path1 = self.session_dir / "step8_result_realtime_joint_angles.png"
        fig1.savefig(path1, dpi=200)
        plt.close(fig1)
        print(f"[URRealtimeDataRecorder] Saved plot: {path1}")

        # Joint velocities
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        for j in range(6):
            ax2.plot(t, [s.qd_actual_deg_s[j] for s in samples], label=f"dJ{j+1}/dt")
        ax2.set_xlabel("Time")
        ax2.set_ylabel("Joint velocity (deg/s)")
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc="best")
        fig2.suptitle("Realtime Joint Velocities (30003 stream)")
        fig2.tight_layout()
        # Step 8 artifact: realtime joint velocity profile
        path2 = self.session_dir / "step8_result_realtime_joint_velocities.png"
        fig2.savefig(path2, dpi=200)
        plt.close(fig2)
        print(f"[URRealtimeDataRecorder] Saved plot: {path2}")

        # Joint currents
        fig3, ax3 = plt.subplots(figsize=(10, 6))
        for j in range(6):
            ax3.plot(t, [s.i_actual[j] for s in samples], label=f"I{j+1}")
        ax3.set_xlabel("Time")
        ax3.set_ylabel("Joint current (A)")
        ax3.grid(True, alpha=0.3)
        ax3.legend(loc="best")
        fig3.suptitle("Realtime Joint Currents (30003 stream)")
        fig3.tight_layout()
        # Step 8 artifact: realtime joint current profile
        path3 = self.session_dir / "step8_result_realtime_joint_currents.png"
        fig3.savefig(path3, dpi=200)
        plt.close(fig3)
        print(f"[URRealtimeDataRecorder] Saved plot: {path3}")



