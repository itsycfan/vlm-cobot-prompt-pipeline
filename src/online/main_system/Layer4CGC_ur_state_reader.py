"""Layer 4 CGC UR State Reader: Safe read-only state reading from UR10 robot via port 30003 without triggering safety stops."""

import socket
import struct
import math
from typing import Dict, Optional, List


def decode_ur_packet_v1(data: bytes) -> Optional[Dict]:
    """Decode method 1: Fixed offsets, big-endian format."""
    if len(data) < 1116:
        return None
    result = {}
    try:
        if len(data) >= 4:
            result['packet_size'] = struct.unpack('>i', data[:4])[0]
        if len(data) >= 492:  # TCP pose at offset 444
            cartesian = struct.unpack('>6d', data[444:492])
            result['tcp_pose'] = {'x': cartesian[0], 'y': cartesian[1], 'z': cartesian[2],
                                  'rx': cartesian[3], 'ry': cartesian[4], 'rz': cartesian[5]}
        if len(data) >= 300:  # Joints at offset 252
            joints = struct.unpack('>6d', data[252:300])
            result['joints_rad'] = list(joints)
            result['joints_deg'] = [math.degrees(j) for j in joints]
        if len(data) >= 348:  # Velocities at offset 300
            joint_velocities = struct.unpack('>6d', data[300:348])
            result['joint_velocities_rad_s'] = list(joint_velocities)
            result['joint_velocities_deg_s'] = [math.degrees(v) for v in joint_velocities]
        if len(data) >= 12:  # Timestamp at offset 4
            result['timestamp'] = struct.unpack('>d', data[4:12])[0]
        return result
    except Exception:
        return None


def decode_ur_packet_v2(data: bytes) -> Optional[Dict]:
    """Decode method 2: RTDE protocol, big-endian format."""
    if len(data) < 8:
        return None
    result = {}
    try:
        packet_size = struct.unpack("!i", data[:4])[0]
        if len(data) < packet_size or len(data[4:packet_size]) < 4:
            return None
        payload = data[4:packet_size]
        msg_type = struct.unpack("!i", payload[:4])[0]
        if msg_type != 16:  # Only process real-time data
            return None
        payload_data = payload[4:]
        n_doubles = len(payload_data) // 8
        if n_doubles < 60:
            return None
        floats = list(struct.unpack("!" + "d" * n_doubles, payload_data[:n_doubles * 8]))
        result['timestamp'] = floats[0] if len(floats) > 0 else 0.0
        result['joints_rad'] = floats[31:37] if len(floats) >= 37 else [0.0] * 6
        result['joints_deg'] = [math.degrees(q) for q in result['joints_rad']]
        result['joint_velocities_rad_s'] = floats[37:43] if len(floats) >= 43 else [0.0] * 6
        result['joint_velocities_deg_s'] = [math.degrees(v) for v in result['joint_velocities_rad_s']]
        tcp_pose = floats[56:62] if len(floats) >= 62 else [0.0] * 6
        result['tcp_pose'] = {'x': tcp_pose[0], 'y': tcp_pose[1], 'z': tcp_pose[2],
                              'rx': tcp_pose[3], 'ry': tcp_pose[4], 'rz': tcp_pose[5]}
        if len(floats) > 70:
            result['robot_mode'] = int(floats[70])
            result['safety_mode'] = int(floats[71]) if len(floats) > 71 else None
        result['packet_size'] = packet_size
        return result
    except Exception:
        return None


def decode_ur_packet_v3(data: bytes, velocity_offset: int = 312) -> Optional[Dict]:
    """Decode method 3: Fixed offsets, little-endian format (CB3 v3.0+)."""
    if len(data) < 1220:
        return None
    result = {}
    try:
        if len(data) >= 300:  # Joints at offset 252
            joints = struct.unpack_from('<6d', data, 252)
            result['joints_rad'] = list(joints)
            result['joints_deg'] = [math.degrees(j) for j in joints]
        if len(data) >= velocity_offset + 48:  # Velocities at velocity_offset
            joint_velocities = struct.unpack_from('<6d', data, velocity_offset)
            result['joint_velocities_rad_s'] = list(joint_velocities)
            result['joint_velocities_deg_s'] = [math.degrees(v) for v in joint_velocities]
        if len(data) >= 420:  # Currents at offset 372
            result['joint_currents'] = list(struct.unpack_from('<6d', data, 372))
        if len(data) >= 492:  # TCP pose at offset 444
            cartesian = struct.unpack_from('<6d', data, 444)
            result['tcp_pose'] = {'x': cartesian[0], 'y': cartesian[1], 'z': cartesian[2],
                                  'rx': cartesian[3], 'ry': cartesian[4], 'rz': cartesian[5]}
        if len(data) >= 588:  # TCP speed at offset 540
            result['tcp_speed'] = list(struct.unpack_from('<6d', data, 540))
        if len(data) >= 12:  # Timestamp at offset 4
            result['timestamp'] = struct.unpack_from('<Q', data, 4)[0]
        return result
    except Exception:
        return None


class URStateReader:
    """Safe read-only state reader for UR10 robot via port 30003 (no commands sent)."""
    
    def __init__(self, robot_ip: str = '192.168.1.100', state_port: int = 30003):
        self.robot_ip = robot_ip
        self.state_port = state_port
        self.sock: Optional[socket.socket] = None
        self.connected: bool = False
    
    def connect(self, timeout: float = 3.0) -> bool:
        """Connect to state port (read-only, safe connection)."""
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.sock.settimeout(timeout)
            self.sock.connect((self.robot_ip, self.state_port))
            self.connected = True
            return True
        except (socket.timeout, ConnectionRefusedError, Exception):
            self.connected = False
            self.sock = None
            return False
    
    def disconnect(self):
        try:
            if self.sock:
                self.sock.close()
        except Exception:
            pass
        finally:
            self.sock = None
            self.connected = False
    
    def _validate_joints(self, joints: List[float]) -> bool:
        """Validate joints are in reasonable range."""
        return len(joints) == 6 and all(-200.0 <= j <= 200.0 for j in joints) and all(abs(j) < 1e10 for j in joints)
    
    def _validate_velocities(self, velocities: List[float]) -> bool:
        """Validate velocities are in reasonable range."""
        return len(velocities) == 6 and all(-180.0 < v < 180.0 for v in velocities) and all(abs(v) < 1e10 for v in velocities)
    
    def read_state(self, method: str = 'auto', timeout: float = 1.0, velocity_offset: int = 312) -> Optional[Dict]:
        """Read one state packet from robot. Method: 'v1', 'v2', 'v3', or 'auto'."""
        if not self.connected or not self.sock:
            return None
        try:
            self.sock.settimeout(timeout)
            
            # Try v3 first (recommended method)
            if method in ('v3', 'auto'):
                try:
                    data = self.sock.recv(1220)
                    if len(data) >= 1220:
                        decoded = decode_ur_packet_v3(data, velocity_offset=velocity_offset)
                        if decoded and 'joints_deg' in decoded and 'joint_velocities_deg_s' in decoded:
                            if self._validate_joints(decoded['joints_deg']) and self._validate_velocities(decoded['joint_velocities_deg_s']):
                                return decoded
                        if method == 'v3':
                            return None
                except (socket.timeout, Exception):
                    if method == 'v3':
                        return None
            
            # Try v1 (fixed offset, big-endian)
            if method in ('v1', 'auto'):
                try:
                    header = self.sock.recv(4)
                    if len(header) == 4:
                        packet_size = struct.unpack('>i', header)[0]
                        remaining = packet_size - 4
                        if 0 < remaining <= 4096:
                            payload = b''
                            while len(payload) < remaining:
                                chunk = self.sock.recv(remaining - len(payload))
                                if not chunk:
                                    break
                                payload += chunk
                            if len(payload) == remaining:
                                decoded = decode_ur_packet_v1(header + payload)
                                if decoded and 'tcp_pose' in decoded and 'joints_deg' in decoded:
                                    tcp = decoded['tcp_pose']
                                    joints = decoded.get('joints_deg', [])
                                    if (-10.0 < tcp['x'] < 10.0 and -10.0 < tcp['y'] < 10.0 and -5.0 < tcp['z'] < 5.0) and self._validate_joints(joints):
                                        return decoded
                except (socket.timeout, Exception):
                    if method == 'v1':
                        return None
            
            # Try v2 (RTDE protocol)
            if method in ('v2', 'auto'):
                try:
                    header = self.sock.recv(4)
                    if len(header) == 4:
                        packet_size = struct.unpack("!i", header)[0]
                        if 8 <= packet_size <= 4096:
                            payload = self.sock.recv(packet_size - 4)
                            if len(payload) == packet_size - 4:
                                decoded = decode_ur_packet_v2(header + payload)
                                if decoded and 'joints_deg' in decoded and self._validate_joints(decoded.get('joints_deg', [])):
                                    return decoded
                except (socket.timeout, Exception):
                    if method == 'v2':
                        return None
            
            return None
        except Exception:
            return None
    
    def get_current_joints_deg(self, max_attempts: int = 5) -> Optional[List[float]]:
        """Get current joint positions in degrees."""
        if not self.connected:
            return None
        for _ in range(max_attempts):
            state = self.read_state()
            if state and 'joints_deg' in state:
                joints = state['joints_deg']
                if self._validate_joints(joints):
                    return joints
        return None
    
    def get_current_joints_rad(self, max_attempts: int = 5) -> Optional[List[float]]:
        """Get current joint positions in radians."""
        if not self.connected:
            return None
        for _ in range(max_attempts):
            state = self.read_state()
            if state and 'joints_rad' in state:
                joints = state['joints_rad']
                if len(joints) == 6:
                    return joints
        return None
    
    def get_current_tcp_pose(self, max_attempts: int = 5) -> Optional[Dict]:
        """Get current TCP pose."""
        if not self.connected:
            return None
        for _ in range(max_attempts):
            state = self.read_state()
            if state and 'tcp_pose' in state:
                return state['tcp_pose']
        return None


def get_ur_current_joints_deg(robot_ip: str, state_port: int = 30003, timeout: float = 3.0) -> Optional[List[float]]:
    """Convenience function: connect, read joints in degrees, disconnect."""
    reader = URStateReader(robot_ip, state_port)
    try:
        if reader.connect(timeout=timeout):
            return reader.get_current_joints_deg(max_attempts=3)
    finally:
        reader.disconnect()
    return None


def get_ur_current_joints_rad(robot_ip: str, state_port: int = 30003, timeout: float = 3.0) -> Optional[List[float]]:
    """Convenience function: connect, read joints in radians, disconnect."""
    reader = URStateReader(robot_ip, state_port)
    try:
        if reader.connect(timeout=timeout):
            return reader.get_current_joints_rad(max_attempts=3)
    finally:
        reader.disconnect()
    return None


def main():
    """Main flow for independent testing of UR State Reader."""
    print("=" * 60)
    print("UR State Reader Test")
    print("=" * 60)
    
    # Test 1: Decoder functions with mock data
    print("\n[Test 1] Decoder Functions")
    mock_data_v1 = b'\x00' * 1220  # Mock data for testing
    print(f"decode_ur_packet_v1: {decode_ur_packet_v1(mock_data_v1) is not None}")
    print(f"decode_ur_packet_v2: {decode_ur_packet_v2(mock_data_v1[:100]) is not None}")
    print(f"decode_ur_packet_v3: {decode_ur_packet_v3(mock_data_v1) is not None}")
    
    # Test 2: URStateReader initialization
    print("\n[Test 2] URStateReader Initialization")
    reader = URStateReader(robot_ip='192.168.1.100', state_port=30003)
    print(f"Reader initialized: IP={reader.robot_ip}, Port={reader.state_port}")
    print(f"Connection status: {reader.connected}")
    
    # Test 3: Connection test (will fail without robot, but tests the code path)
    print("\n[Test 3] Connection Test")
    print("Attempting connection (will fail if robot not available)...")
    connected = reader.connect(timeout=1.0)
    print(f"Connection result: {connected}")
    if connected:
        print("✓ Connected successfully")
        # Try to read state
        state = reader.read_state(method='v3', timeout=0.5)
        if state:
            print(f"✓ State read successfully: {list(state.keys())}")
            if 'joints_deg' in state:
                print(f"  Joints (deg): {[f'{j:.2f}' for j in state['joints_deg']]}")
            if 'tcp_pose' in state:
                tcp = state['tcp_pose']
                print(f"  TCP pose: ({tcp['x']:.3f}, {tcp['y']:.3f}, {tcp['z']:.3f})")
        else:
            print("⚠ State read failed or timeout")
        reader.disconnect()
    else:
        print("⚠ Connection failed (expected if robot not available)")
    
    # Test 4: Convenience functions
    print("\n[Test 4] Convenience Functions")
    print("Testing get_ur_current_joints_deg (will fail if robot not available)...")
    joints_deg = get_ur_current_joints_deg('192.168.1.100', timeout=1.0)
    if joints_deg:
        print(f"✓ Got joints (deg): {[f'{j:.2f}' for j in joints_deg]}")
    else:
        print("⚠ Failed to get joints (expected if robot not available)")
    
    print("\n" + "=" * 60)
    print("All tests completed!")
    print("Note: Connection tests require a robot at the specified IP address.")
    print("=" * 60)


if __name__ == "__main__":
    main()

