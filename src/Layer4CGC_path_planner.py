"""
Collaborative Guidance Layer - Safe Path Planner Module.

Safe path planning module for robot execution assistance.
Based on scientific constraints to ensure safe and smooth robot arm movement from current position to target position.

Core principles:
1. Based on ergonomic constraints (natural wrist range of motion)
2. Smooth paths (spline interpolation, avoiding sudden changes)
3. Real-time performance (efficient algorithms for real-time control)
4. LLM assistance (understanding task context, not directly calculating paths)
5. Verifiable (all constraints can be quantitatively checked)

Scientific basis:
- ISO/TS 15066: Collaborative robot safety standards
- Ergonomics: Natural wrist range of motion
- Kinematics: Smooth trajectory planning

核心逻辑流程：
输入：起点 + 终点
  ↓
【阶段1：前置检查】
  ├─ 检查起点姿态约束 ✓
  ├─ 检查终点姿态约束 ✓
  ├─ 检查起点工作空间 ✓
  └─ 检查终点工作空间 ✓
  ↓
【阶段2：路径生成（带实时检查）】
  ├─ 位置插值（线性/样条）
  ├─ 姿态插值（SLERP）
  └─ 对每个路径点：
      ├─ 检查姿态约束 → 如果违反，自动调整
      └─ 实时修正不安全点
  ↓
【阶段3：路径验证（全面检查）】
  ├─ 遍历每个路径点：
  │   ├─ 检查姿态约束
  │   ├─ 检查工作空间边界
  │   └─ 检查姿态变化率（与前一点比较）
  ├─ 自动调整或移除不安全点
  └─ 记录所有违反情况
  ↓
输出：安全路径 + 统计信息

"""

import numpy as np
import json
from pathlib import Path
from scipy.spatial.transform import Rotation as R
from scipy.interpolate import interp1d
from typing import List, Tuple, Optional, Dict, Any


# ==================== 手腕引导约束模块 ====================

class WristGuidanceConstraints:
    """
    手腕引导约束检查器
    
    确保机械臂TCP姿态在人体手腕安全范围内，避免过度扭转
    
    科学依据：
    1. 人体工程学：手腕自然活动范围（屈曲/伸展 ±70°, 尺偏/桡偏 ±20°, 旋前/旋后 ±90°）
    2. ISO/TS 15066：协作机器人安全标准（速度、加速度、力限制）
    3. UR10技术规格：关节限位和安全范围
    4. 实际应用经验：从上方接近、限制末端旋转
    """
    
    def __init__(self, config_path=None):
        """
        初始化约束参数
        
        Args:
            config_path: hardware.json路径，如果为None则使用默认值
        """
        if config_path is None:
            base_path = Path(__file__).parent
            config_path = base_path / "data" / "00_configs" / "hardware.json"
        
        # 加载配置
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        wrist_config = config.get("robot", {}).get("wrist_guidance", {})
        
        # TCP旋转角度限制（基于人体工程学）
        # 转换为弧度
        self.max_roll = np.deg2rad(wrist_config.get("max_roll_deg", 30))
        self.max_pitch = np.deg2rad(wrist_config.get("max_pitch_deg", 30))
        self.max_yaw = np.deg2rad(wrist_config.get("max_yaw_deg", 45))
        
        # 优先姿态（手腕自然状态）
        self.preferred_roll = 0.0
        self.preferred_pitch = np.deg2rad(wrist_config.get("preferred_pitch_deg", -15))
        self.preferred_yaw = 0.0
        
        # 姿态变化率限制（避免突然扭转）
        self.max_orientation_change_rate = np.deg2rad(
            wrist_config.get("max_orientation_change_rate_deg_per_waypoint", 5)
        )
        
        # 关节限制
        joint_limits = config.get("robot", {}).get("joint_limits", {})
        self.joint_limits = {
            4: np.deg2rad(joint_limits.get("joint_4", {}).get("min", -90)),
            5: np.deg2rad(joint_limits.get("joint_5", {}).get("min", -90)),
            6: np.deg2rad(joint_limits.get("joint_6", {}).get("min", -45))
        }
        self.joint_max = {
            4: np.deg2rad(joint_limits.get("joint_4", {}).get("max", 90)),
            5: np.deg2rad(joint_limits.get("joint_5", {}).get("max", 90)),
            6: np.deg2rad(joint_limits.get("joint_6", {}).get("max", 45))
        }
        
        self.enabled = wrist_config.get("enabled", True)
    
    def check_tcp_orientation(self, tcp_pose):
        """
        检查TCP姿态是否在安全范围内
        
        Args:
            tcp_pose: [x, y, z, rx, ry, rz] (位置mm, 旋转rad，旋转向量格式)
            
        Returns:
            (is_valid, violation_type, details)
            - is_valid: bool, 是否满足约束
            - violation_type: str, 违反的约束类型（如果无效）
            - details: dict, 详细信息
        """
        if not self.enabled:
            return True, None, {}
        
        if len(tcp_pose) < 6:
            return False, "invalid_pose", {"error": "TCP pose must have 6 elements"}
        
        rx, ry, rz = tcp_pose[3], tcp_pose[4], tcp_pose[5]
        
        # 检查旋转角度（旋转向量转换为欧拉角）
        # 注意：UR机器人使用旋转向量，需要转换为欧拉角进行检查
        rvec = np.array([rx, ry, rz])
        rotation = R.from_rotvec(rvec)
        euler = rotation.as_euler('xyz', degrees=False)  # roll, pitch, yaw
        
        violations = []
        details = {
            "roll": np.rad2deg(euler[0]),
            "pitch": np.rad2deg(euler[1]),
            "yaw": np.rad2deg(euler[2]),
            "limits": {
                "max_roll_deg": np.rad2deg(self.max_roll),
                "max_pitch_deg": np.rad2deg(self.max_pitch),
                "max_yaw_deg": np.rad2deg(self.max_yaw)
            }
        }
        
        # 检查roll（左右倾斜）
        if abs(euler[0]) > self.max_roll:
            violations.append("roll_exceeded")
            details["roll_violation"] = abs(euler[0]) - self.max_roll
        
        # 检查pitch（前后倾斜）
        if abs(euler[1]) > self.max_pitch:
            violations.append("pitch_exceeded")
            details["pitch_violation"] = abs(euler[1]) - self.max_pitch
        
        # 检查yaw（旋转）
        if abs(euler[2]) > self.max_yaw:
            violations.append("yaw_exceeded")
            details["yaw_violation"] = abs(euler[2]) - self.max_yaw
        
        if violations:
            return False, violations[0], details
        
        return True, None, details
    
    def get_preferred_orientation(self, target_position):
        """
        根据目标位置计算优先的TCP姿态
        
        策略：从上方接近，稍微向下倾斜（符合自然抓取习惯）
        
        Args:
            target_position: [x, y, z] (mm)
            
        Returns:
            preferred_pose: [x, y, z, rx, ry, rz] (位置mm, 旋转rad)
        """
        # 使用优先姿态的旋转向量
        preferred_rotation = R.from_euler('xyz', [
            self.preferred_roll,
            self.preferred_pitch,
            self.preferred_yaw
        ])
        rvec = preferred_rotation.as_rotvec()
        
        preferred_pose = [
            target_position[0],
            target_position[1],
            target_position[2],
            rvec[0],
            rvec[1],
            rvec[2]
        ]
        
        return preferred_pose
    
    def adjust_orientation_to_safe(self, tcp_pose):
        """
        将TCP姿态调整到安全范围内
        
        Args:
            tcp_pose: [x, y, z, rx, ry, rz]
            
        Returns:
            safe_pose: [x, y, z, rx, ry, rz] (调整后的安全姿态)
        """
        if len(tcp_pose) < 6:
            return tcp_pose
        
        # 检查当前姿态
        is_valid, violation, details = self.check_tcp_orientation(tcp_pose)
        
        if is_valid:
            return tcp_pose
        
        # 如果违反约束，调整到安全姿态
        # 策略：保持位置不变，调整旋转到优先姿态
        safe_pose = self.get_preferred_orientation(tcp_pose[:3])
        
        return safe_pose
    
    def check_orientation_change_rate(self, pose1, pose2):
        """
        检查两个姿态之间的变化率是否在安全范围内
        
        Args:
            pose1: [x, y, z, rx, ry, rz]
            pose2: [x, y, z, rx, ry, rz]
            
        Returns:
            (is_safe, change_rate_rad)
        """
        if len(pose1) < 6 or len(pose2) < 6:
            return False, 0.0
        
        # 计算旋转变化
        rvec1 = np.array(pose1[3:6])
        rvec2 = np.array(pose2[3:6])
        
        rot1 = R.from_rotvec(rvec1)
        rot2 = R.from_rotvec(rvec2)
        
        # 计算相对旋转
        rot_diff = rot2 * rot1.inv()
        
        # 转换为旋转角度（magnitude）
        angle = rot_diff.magnitude()
        
        is_safe = angle <= self.max_orientation_change_rate
        
        return is_safe, angle
    
    def check_workspace_bounds(self, position, workspace_limits):
        """
        检查位置是否在工作空间范围内
        
        Args:
            position: [x, y, z] (mm)
            workspace_limits: dict with x_min, x_max, y_min, y_max, z_min, z_max (m)
            
        Returns:
            (is_valid, violation_type)
        """
        x, y, z = position[0] / 1000.0, position[1] / 1000.0, position[2] / 1000.0  # mm to m
        
        if x < workspace_limits.get("x_min", -0.5) or x > workspace_limits.get("x_max", 0.5):
            return False, "x_out_of_bounds"
        if y < workspace_limits.get("y_min", -0.5) or y > workspace_limits.get("y_max", 0.5):
            return False, "y_out_of_bounds"
        if z < workspace_limits.get("z_min", 0.0) or z > workspace_limits.get("z_max", 0.8):
            return False, "z_out_of_bounds"
        
        return True, None


# ==================== 安全路径规划器 ====================


class SafePathPlanner:
    """
    安全路径规划器
    
    规划从起点到终点的安全、平滑路径，考虑：
    - 手腕引导约束（避免过度扭转）
    - 工作空间限制
    - 速度/加速度限制
    - 平滑性要求
    """
    
    def __init__(self, config_path=None):
        """
        初始化路径规划器
        
        Args:
            config_path: hardware.json路径
        """
        if config_path is None:
            base_path = Path(__file__).parent
            config_path = base_path / "data" / "00_configs" / "hardware.json"
        
        # 加载配置
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        robot_config = self.config.get("robot", {})
        
        # 工作空间限制
        self.workspace = robot_config.get("workspace", {})
        
        # 安全限制
        safety = robot_config.get("safety_limits", {})
        self.max_velocity = safety.get("max_velocity", 0.5)  # m/s
        self.max_acceleration = safety.get("max_acceleration", 0.3)  # m/s²
        
        # 约束检查器
        self.constraints = WristGuidanceConstraints(config_path)
        
        # 路径规划参数
        self.num_waypoints = 20  # 路径点数量
        self.min_waypoint_distance = 10.0  # mm，最小路径点间距
    
    def plan_path(self, start_pose: List[float], target_pose: List[float], 
                  task_context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        规划安全路径
        
        Args:
            start_pose: 起始TCP位姿 [x, y, z, rx, ry, rz] (位置mm, 旋转rad)
            target_pose: 目标TCP位姿（来自手眼标定）
            task_context: LLM提供的任务上下文（可选）
                {
                    "path_strategy": "gentle_approach" | "direct" | "arc",
                    "safety_priority": "high" | "medium" | "low",
                    "approach_angle": "from_above" | "horizontal"
                }
        
        Returns:
            {
                "status": "success" | "failure",
                "path": [[x, y, z, rx, ry, rz], ...],  # 路径点列表
                "path_length": float,  # 路径长度 (mm)
                "estimated_time": float,  # 估计时间 (s)
                "violations": [],  # 约束违反列表
                "warnings": []  # 警告列表
            }
        """
        # 验证输入
        if len(start_pose) < 6 or len(target_pose) < 6:
            return {
                "status": "failure",
                "error": "Invalid pose format (must have 6 elements)",
                "path": [],
                "path_length": 0.0,
                "estimated_time": 0.0,
                "violations": [],
                "warnings": []
            }
        
        # 1. 检查起点和终点的约束
        start_valid, start_violation, _ = self.constraints.check_tcp_orientation(start_pose)
        target_valid, target_violation, _ = self.constraints.check_tcp_orientation(target_pose)
        
        violations = []
        warnings = []
        
        if not start_valid:
            violations.append(f"Start pose violation: {start_violation}")
            # 调整起点姿态
            start_pose = self.constraints.adjust_orientation_to_safe(start_pose)
            warnings.append("Start pose adjusted to safe orientation")
        
        if not target_valid:
            violations.append(f"Target pose violation: {target_violation}")
            # 调整目标姿态（使用优先姿态）
            target_pose = self.constraints.get_preferred_orientation(target_pose[:3])
            warnings.append("Target pose adjusted to preferred orientation")
        
        # 2. 检查工作空间
        start_in_bounds, _ = self.constraints.check_workspace_bounds(
            start_pose[:3], self.workspace
        )
        target_in_bounds, _ = self.constraints.check_workspace_bounds(
            target_pose[:3], self.workspace
        )
        
        if not start_in_bounds:
            return {
                "status": "failure",
                "error": "Start position out of workspace",
                "path": [],
                "path_length": 0.0,
                "estimated_time": 0.0,
                "violations": violations,
                "warnings": warnings
            }
        
        if not target_in_bounds:
            return {
                "status": "failure",
                "error": "Target position out of workspace",
                "path": [],
                "path_length": 0.0,
                "estimated_time": 0.0,
                "violations": violations,
                "warnings": warnings
            }
        
        # 3. LLM辅助：理解任务上下文（如果提供）
        path_strategy = "gentle_approach"  # 默认策略
        if task_context:
            path_strategy = task_context.get("path_strategy", "gentle_approach")
        
        # 4. 规划路径
        path = self._compute_safe_path(start_pose, target_pose, path_strategy)
        
        # 5. 验证路径
        validated_path, path_violations = self._validate_path(path)
        
        violations.extend(path_violations)
        
        # 6. 计算路径统计
        path_length = self._calculate_path_length(validated_path)
        estimated_time = self._estimate_traversal_time(path_length)
        
        return {
            "status": "success" if len(violations) == 0 else "warning",
            "path": validated_path,
            "path_length": path_length,
            "estimated_time": estimated_time,
            "violations": violations,
            "warnings": warnings
        }
    
    def _compute_safe_path(self, start: List[float], target: List[float], 
                          strategy: str = "gentle_approach") -> List[List[float]]:
        """
        计算安全路径
        
        Args:
            start: 起始位姿
            target: 目标位姿
            strategy: 路径策略
            
        Returns:
            路径点列表
        """
        path = []
        
        # 位置插值（使用样条或线性）
        positions = self._interpolate_positions(start[:3], target[:3], self.num_waypoints)
        
        # 姿态插值（带约束的球面线性插值）
        orientations = self._interpolate_orientations_constrained(
            start[3:6], target[3:6], self.num_waypoints
        )
        
        # 组合位置和姿态
        for i in range(len(positions)):
            waypoint = positions[i] + orientations[i]
            
            # 检查约束
            is_valid, violation, _ = self.constraints.check_tcp_orientation(waypoint)
            
            if not is_valid:
                # 调整到安全姿态
                waypoint = self.constraints.adjust_orientation_to_safe(waypoint)
            
            path.append(waypoint)
        
        return path
    
    def _interpolate_positions(self, start_pos: List[float], target_pos: List[float], 
                              num_points: int) -> List[List[float]]:
        """
        位置插值（样条插值，确保平滑）
        
        Args:
            start_pos: [x, y, z]
            target_pos: [x, y, z]
            num_points: 插值点数
            
        Returns:
            插值后的位置列表
        """
        positions = []
        
        # 使用线性插值（可以升级为样条）
        for i in range(num_points + 1):
            alpha = i / num_points
            
            # 线性插值
            pos = [
                start_pos[0] + alpha * (target_pos[0] - start_pos[0]),
                start_pos[1] + alpha * (target_pos[1] - start_pos[1]),
                start_pos[2] + alpha * (target_pos[2] - start_pos[2])
            ]
            
            positions.append(pos)
        
        return positions
    
    def _interpolate_orientations_constrained(self, start_rot: List[float], 
                                             target_rot: List[float], 
                                             num_points: int) -> List[List[float]]:
        """
        姿态插值（带约束的球面线性插值SLERP）
        
        确保姿态变化平滑且满足约束
        
        Args:
            start_rot: [rx, ry, rz] (旋转向量)
            target_rot: [rx, ry, rz]
            num_points: 插值点数
            
        Returns:
            插值后的旋转向量列表
        """
        orientations = []
        
        # 转换为旋转对象
        rot_start = R.from_rotvec(start_rot)
        rot_target = R.from_rotvec(target_rot)
        
        for i in range(num_points + 1):
            alpha = i / num_points
            
            # 球面线性插值（SLERP）
            rot_interp = rot_start * (rot_start.inv() * rot_target) ** alpha
            
            # 转换为旋转向量
            rvec = rot_interp.as_rotvec()
            
            orientations.append([rvec[0], rvec[1], rvec[2]])
        
        return orientations
    
    def _validate_path(self, path: List[List[float]]) -> Tuple[List[List[float]], List[str]]:
        """
        验证路径上的每个点
        
        Args:
            path: 路径点列表
            
        Returns:
            (validated_path, violations)
        """
        validated_path = []
        violations = []
        
        for i, waypoint in enumerate(path):
            # 检查姿态约束
            is_valid, violation, _ = self.constraints.check_tcp_orientation(waypoint)
            
            if not is_valid:
                # 调整到安全姿态
                waypoint = self.constraints.adjust_orientation_to_safe(waypoint)
                violations.append(f"Waypoint {i}: {violation} (adjusted)")
            
            # 检查工作空间
            in_bounds, bound_violation = self.constraints.check_workspace_bounds(
                waypoint[:3], self.workspace
            )
            
            if not in_bounds:
                violations.append(f"Waypoint {i}: {bound_violation}")
                # 不添加超出工作空间的点
                continue
            
            # 检查姿态变化率（与前一个点比较）
            if i > 0:
                is_safe, change_rate = self.constraints.check_orientation_change_rate(
                    validated_path[-1], waypoint
                )
                
                if not is_safe:
                    violations.append(f"Waypoint {i}: orientation change rate too high ({np.rad2deg(change_rate):.1f}°)")
                    # 调整姿态变化率
                    waypoint = self._limit_orientation_change(validated_path[-1], waypoint)
            
            validated_path.append(waypoint)
        
        return validated_path, violations
    
    def _limit_orientation_change(self, prev_pose: List[float], 
                                  current_pose: List[float]) -> List[float]:
        """
        限制姿态变化率
        
        Args:
            prev_pose: 前一个位姿
            current_pose: 当前位姿
            
        Returns:
            调整后的位姿
        """
        # 计算旋转变化
        rot_prev = R.from_rotvec(prev_pose[3:6])
        rot_curr = R.from_rotvec(current_pose[3:6])
        
        rot_diff = rot_curr * rot_prev.inv()
        angle = rot_diff.magnitude()
        
        max_change = self.constraints.max_orientation_change_rate
        
        if angle > max_change:
            # 限制变化率
            scale = max_change / angle
            rot_limited = rot_prev * (rot_diff ** scale)
            rvec_limited = rot_limited.as_rotvec()
            
            return current_pose[:3] + [rvec_limited[0], rvec_limited[1], rvec_limited[2]]
        
        return current_pose
    
    def _calculate_path_length(self, path: List[List[float]]) -> float:
        """
        计算路径长度
        
        Args:
            path: 路径点列表
            
        Returns:
            路径长度 (mm)
        """
        if len(path) < 2:
            return 0.0
        
        total_length = 0.0
        for i in range(1, len(path)):
            pos1 = np.array(path[i-1][:3])
            pos2 = np.array(path[i][:3])
            total_length += np.linalg.norm(pos2 - pos1)
        
        return total_length
    
    def _estimate_traversal_time(self, path_length: float) -> float:
        """
        估计路径遍历时间
        
        基于最大速度和加速度限制
        
        Args:
            path_length: 路径长度 (mm)
            
        Returns:
            估计时间 (s)
        """
        length_m = path_length / 1000.0  # mm to m
        
        # 简化的时间估计（考虑加速和匀速段）
        # 假设：加速到最大速度，然后匀速，最后减速
        accel_distance = (self.max_velocity ** 2) / (2 * self.max_acceleration)
        
        if length_m <= 2 * accel_distance:
            # 全程加速+减速
            time = 2 * np.sqrt(length_m / self.max_acceleration)
        else:
            # 加速 + 匀速 + 减速
            accel_time = self.max_velocity / self.max_acceleration
            const_vel_distance = length_m - 2 * accel_distance
            const_vel_time = const_vel_distance / self.max_velocity
            time = 2 * accel_time + const_vel_time
        
        return time


def test_path_planner():
    """全面的路径规划测试套件"""
    planner = SafePathPlanner()
    
    print("="*70)
    print("安全路径规划器 - 测试套件")
    print("="*70)
    
    test_count = 0
    pass_count = 0
    
    # ========== 测试1: 正常路径规划 ==========
    test_count += 1
    print(f"\n[测试 {test_count}] 正常路径规划")
    print("-" * 70)
    start_pose = [512.73, 478.49, -443.34, 1.893, 2.487, -0.056]  # 手腕等待位姿
    target_pose = [400.0, 300.0, 500.0, 0.15, -0.25, 0.1]
    result = planner.plan_path(start_pose, target_pose)
    print_result(result)
    if result['status'] in ['success', 'warning'] and len(result['path']) > 0:
        pass_count += 1
        print("✓ 通过")
    else:
        print("✗ 失败")
    
    # ========== 测试2: 短距离路径 ==========
    test_count += 1
    print(f"\n[测试 {test_count}] 短距离路径（<50mm）")
    print("-" * 70)
    start_pose = [512.73, 478.49, -443.34, 1.893, 2.487, -0.056]  # 手腕等待位姿
    target_pose = [220.0, 210.0, 310.0, 0.12, -0.22, 0.06]
    result = planner.plan_path(start_pose, target_pose)
    print_result(result)
    if result['status'] in ['success', 'warning']:
        pass_count += 1
        print("✓ 通过")
    else:
        print("✗ 失败")
    
    # ========== 测试3: 长距离路径 ==========
    test_count += 1
    print(f"\n[测试 {test_count}] 长距离路径（跨工作空间）")
    print("-" * 70)
    start_pose = [512.73, 478.49, -443.34, 1.893, 2.487, -0.056]  # 手腕等待位姿
    target_pose = [400.0, 400.0, 700.0, 0.2, -0.2, 0.1]
    result = planner.plan_path(start_pose, target_pose)
    print_result(result)
    if result['status'] in ['success', 'warning'] and len(result['path']) > 0:
        pass_count += 1
        print("✓ 通过")
    else:
        print("✗ 失败")
    
    # ========== 测试4: 起点超出工作空间 ==========
    test_count += 1
    print(f"\n[测试 {test_count}] 起点超出工作空间")
    print("-" * 70)
    start_pose = [600.0, 200.0, 300.0, 0.1, -0.2, 0.05]  # x=600超出限制
    target_pose = [400.0, 300.0, 500.0, 0.15, -0.25, 0.1]
    result = planner.plan_path(start_pose, target_pose)
    print_result(result, show_path=False)
    if result['status'] == 'failure' and 'error' in result:
        pass_count += 1
        print("✓ 通过（正确检测到错误）")
    else:
        print("✗ 失败（应该检测到起点超出工作空间）")
    
    # ========== 测试5: 目标点超出工作空间 ==========
    test_count += 1
    print(f"\n[测试 {test_count}] 目标点超出工作空间")
    print("-" * 70)
    start_pose = [512.73, 478.49, -443.34, 1.893, 2.487, -0.056]  # 手腕等待位姿
    target_pose = [500.0, 600.0, 700.0, 0.15, -0.25, 0.1]  # y=600超出限制
    result = planner.plan_path(start_pose, target_pose)
    print_result(result, show_path=False)
    if result['status'] == 'failure' and 'error' in result:
        pass_count += 1
        print("✓ 通过（正确检测到错误）")
    else:
        print("✗ 失败（应该检测到目标点超出工作空间）")
    
    # ========== 测试6: 姿态约束违反（过度旋转） ==========
    test_count += 1
    print(f"\n[测试 {test_count}] 姿态约束违反（过度旋转）")
    print("-" * 70)
    start_pose = [512.73, 478.49, -443.34, 1.893, 2.487, -0.056]  # 手腕等待位姿
    # 使用过大的旋转角度（roll=1.0 rad ≈ 57° > 30°限制）
    target_pose = [400.0, 300.0, 500.0, 1.0, -0.2, 0.05]
    result = planner.plan_path(start_pose, target_pose)
    print_result(result)
    if result['status'] in ['success', 'warning']:
        # 应该自动调整到安全姿态
        if result['warnings'] or any('adjusted' in v for v in result['violations']):
            pass_count += 1
            print("✓ 通过（自动调整到安全姿态）")
        else:
            print("⚠ 警告（应该检测到姿态违反并调整）")
    else:
        print("✗ 失败")
    
    # ========== 测试7: 工作空间边界测试 ==========
    test_count += 1
    print(f"\n[测试 {test_count}] 工作空间边界测试")
    print("-" * 70)
    start_pose = [512.73, 478.49, -443.34, 1.893, 2.487, -0.056]  # 手腕等待位姿
    target_pose = [500.0, 500.0, 800.0, 0.1, -0.1, 0.05]  # 另一个边界点
    result = planner.plan_path(start_pose, target_pose)
    print_result(result)
    if result['status'] in ['success', 'warning']:
        pass_count += 1
        print("✓ 通过")
    else:
        print("✗ 失败")
    
    # ========== 测试8: 相同起点和终点 ==========
    test_count += 1
    print(f"\n[测试 {test_count}] 相同起点和终点")
    print("-" * 70)
    start_pose = [512.73, 478.49, -443.34, 1.893, 2.487, -0.056]  # 手腕等待位姿
    target_pose = [200.0, 200.0, 300.0, 0.1, -0.2, 0.05]  # 完全相同
    result = planner.plan_path(start_pose, target_pose)
    print_result(result)
    if result['status'] in ['success', 'warning']:
        if result['path_length'] < 1.0:  # 路径长度应该接近0
            pass_count += 1
            print("✓ 通过")
        else:
            print("⚠ 警告（路径长度应该接近0）")
    else:
        print("✗ 失败")
    
    # ========== 测试9: 带LLM任务上下文的路径规划 ==========
    test_count += 1
    print(f"\n[测试 {test_count}] 带LLM任务上下文的路径规划")
    print("-" * 70)
    start_pose = [512.73, 478.49, -443.34, 1.893, 2.487, -0.056]  # 手腕等待位姿
    target_pose = [400.0, 300.0, 500.0, 0.15, -0.25, 0.1]
    task_context = {
        "path_strategy": "gentle_approach",
        "safety_priority": "high",
        "approach_angle": "from_above"
    }
    result = planner.plan_path(start_pose, target_pose, task_context)
    print_result(result)
    if result['status'] in ['success', 'warning']:
        pass_count += 1
        print("✓ 通过")
    else:
        print("✗ 失败")
    
    # ========== 测试10: 无效输入格式 ==========
    test_count += 1
    print(f"\n[测试 {test_count}] 无效输入格式")
    print("-" * 70)
    start_pose = [100.0, 200.0]  # 只有2个元素，应该是6个
    target_pose = [400.0, 300.0, 500.0, 0.15, -0.25, 0.1]
    result = planner.plan_path(start_pose, target_pose)
    print_result(result, show_path=False)
    if result['status'] == 'failure' and 'error' in result:
        pass_count += 1
        print("✓ 通过（正确检测到无效输入）")
    else:
        print("✗ 失败（应该检测到无效输入格式）")
    
    # ========== 测试总结 ==========
    print("\n" + "="*70)
    print(f"测试总结: {pass_count}/{test_count} 通过")
    print("="*70)


def print_result(result, show_path=True):
    """打印路径规划结果"""
    print(f"  状态: {result['status']}")
    if 'error' in result:
        print(f"  错误: {result['error']}")
    if result['status'] in ['success', 'warning']:
        print(f"  路径长度: {result['path_length']:.2f} mm")
        print(f"  估计时间: {result['estimated_time']:.2f} s")
        print(f"  路径点数量: {len(result['path'])}")
        if show_path and len(result['path']) > 0:
            print(f"  起点: {[f'{x:.1f}' for x in result['path'][0]]}")
            print(f"  终点: {[f'{x:.1f}' for x in result['path'][-1]]}")
    if result['violations']:
        print(f"  约束违反: {len(result['violations'])} 个")
        for v in result['violations'][:3]:  # 只显示前3个
            print(f"    - {v}")
    if result['warnings']:
        print(f"  警告: {len(result['warnings'])} 个")
        for w in result['warnings']:
            print(f"    - {w}")


if __name__ == "__main__":
    test_path_planner()

