"""
双目视觉系统标定与深度计算 - 水平并排相机配置版本 v4.0
Stereo Vision Calibration and Depth Computation for Side-by-Side Camera Setup

============================================================================
适用于：
- 水平并排相机配置（相机几乎平行，都朝正前方）
- 标准水平双目视觉系统
- 棋盘格标定板：7×10格子（6×9内角点）

关键优化（针对水平并排配置）：
1. 【标定优化】
   - 允许内参优化（CALIB_USE_INTRINSIC_GUESS）
   - 更严格的亚像素精度（100次迭代，0.0001精度）
   - 不固定K3，允许完整畸变校正

2. 【校正优化】
   - RECTIFY_ALPHA = -1 （自动选择，平衡有效区域和分辨率）
   - 使用 CALIB_ZERO_DISPARITY（水平并排相机标准配置）

3. 【视差计算优化】
   - 视差搜索范围全为正：[0, num_disparities]
   - 标准块大小：BLOCK_SIZE = 7-9（适合小旋转角度）
   - 标准speckle窗口：SPECKLE_WINDOW_SIZE = 100
   - 标准speckle范围：SPECKLE_RANGE = 16
   - 添加WLS滤波后处理（提高视差图质量）

4. 【深度计算优化】
   - 添加离群值滤除（使用百分位数）
   - 改进深度范围过滤

5. 【诊断功能】
   - 标定质量诊断（RMS误差、旋转角度、ROI分析）
   - 视差图质量诊断（有效比例、水平条纹检测）

使用方法：
1. 修改 Config 类中的路径和参数
2. 将标定图像放在 IMAGE_DIR/left/ 和 IMAGE_DIR/right/
3. 运行 python Layer3SVA_stereo_calibration_parameter_calculation.py

目录结构示例：
    data/
    └── Layer3SVA/
        └── calibration_models/
            └── test_images_capture/
                ├── left/
                │   ├── image_001.jpg
                │   ├── image_002.jpg
                │   └── ...
                └── right/
                    ├── image_001.jpg
                    ├── image_002.jpg
                    └── ...

============================================================================
作者：Claude AI
日期：2024-12
版本：4.0 - 针对水平并排相机配置优化
============================================================================
"""

import cv2
import numpy as np
import json
from pathlib import Path
from glob import glob
from datetime import datetime
from typing import Tuple, Optional, Dict, Any

# ==================== 辅助函数 ====================
def convert_to_json_serializable(obj):
    """
    将numpy类型转换为JSON可序列化的Python原生类型
    
    Args:
        obj: 需要转换的对象
    
    Returns:
        JSON可序列化的对象
    """
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_to_json_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_json_serializable(item) for item in obj]
    else:
        return obj

# ==================== 配置参数 ====================
class Config:
    """配置参数类"""
    
    # 路径配置（请根据实际情况修改）
    BASE_PATH = Path(__file__).parent
    IMAGE_DIR = BASE_PATH / "data" / "Layer3SVA" / "calibration_models" / "test_images_capture"
    OUTPUT_DIR = BASE_PATH / "data" / "Layer3SVA" / "calibration_models"
    
    # 棋盘格参数
    CHESSBOARD_SIZE = (6, 9)  # 内角点数 (列, 行)
    SQUARE_SIZE = 37.0  # mm - 请精确测量！
    
    # 相机配置 - 水平并排
    CAMERA_CONFIG = "side_by_side"  # "diagonal" 或 "side_by_side"
    
    # 水平并排相机参数
    EXPECTED_BASELINE = 200.0  # 预期基线长度（mm）- 请根据实际测量调整
    TARGET_DISTANCE = 1000.0  # 目标工作距离（mm）
    
    # 深度范围（用于视差计算）
    MIN_DEPTH_CM = 20  # 最近物体距离（cm）
    MAX_DEPTH_CM = 200  # 最远物体距离（cm）
    
    # 立体校正参数
    # 对于水平并排相机，使用自动选择或平衡值
    RECTIFY_ALPHA = -1  # -1=自动, 0=最小黑边, 0.5=平衡, 1=保留全部
    
    # 立体匹配参数
    STEREO_ALGORITHM = "SGBM_OPTIMIZED"  # "BM", "SGBM", "SGBM_IMPROVED", "SGBM_OPTIMIZED"
    
    # 视差参数 - 针对水平并排相机优化
    DISPARITY_MIN = 0    # 水平并排相机视差全为正
    DISPARITY_NUM = 128  # 总搜索范围（可根据基线和工作距离调整）
    BLOCK_SIZE = 7       # 标准块大小（适合小旋转角度）
    UNIQUENESS_RATIO = 10  # 标准值
    SPECKLE_WINDOW_SIZE = 100  # 标准speckle窗口
    SPECKLE_RANGE = 16   # 标准speckle范围
    
    # WLS滤波参数（用于后处理）
    USE_WLS_FILTER = True  # 使用 WLS 滤波提高视差图质量
    WLS_LAMBDA = 8000      # WLS 平滑参数
    WLS_SIGMA = 1.5        # WLS 边缘敏感参数
    
    # 图像预处理
    IMAGE_PREPROCESSING = "CLAHE"  # "NONE", "CLAHE", "COMBINED"


# ==================== 图像预处理 ====================
def preprocess_image(img: np.ndarray, method: str = "CLAHE") -> np.ndarray:
    """
    图像预处理以提高立体匹配质量
    
    Args:
        img: 输入图像（BGR或灰度）
        method: 预处理方法
    
    Returns:
        预处理后的图像
    """
    if method == "NONE":
        return img
    
    # 转换为灰度
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()
    
    if method == "CLAHE":
        # 自适应直方图均衡化
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        processed = clahe.apply(gray)
    
    elif method == "COMBINED":
        # CLAHE + 去噪
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        processed = clahe.apply(gray)
        processed = cv2.bilateralFilter(processed, 9, 75, 75)
    
    else:
        processed = gray
    
    return processed


# ==================== 标定函数 ====================
def find_chessboard_corners(image_paths: list, chessboard_size: tuple) -> Tuple[list, list, tuple]:
    """
    在图像中检测棋盘格角点 - 增强版（更严格的亚像素精度）
    
    Returns:
        (角点列表, 有效图像索引, 图像尺寸)
    """
    corners_list = []
    valid_indices = []
    img_size = None
    
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK
    # 更严格的亚像素精度要求
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.0001)
    
    for i, path in enumerate(image_paths):
        img = cv2.imread(str(path))
        if img is None:
            print(f"  ✗ 图像 {i+1}: 无法读取")
            continue
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if img_size is None:
            img_size = gray.shape[::-1]
        
        ret, corners = cv2.findChessboardCorners(gray, chessboard_size, flags)
        
        if ret:
            # 使用更大的窗口进行亚像素精细化
            corners = cv2.cornerSubPix(gray, corners, (15, 15), (-1, -1), criteria)
            corners_list.append(corners)
            valid_indices.append(i)
            print(f"  ✓ 图像 {i+1}: 检测成功")
        else:
            print(f"  ✗ 图像 {i+1}: 未检测到棋盘格")
    
    return corners_list, valid_indices, img_size


def calibrate_single_camera(objpoints: list, imgpoints: list, img_size: tuple) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    单相机标定 - 增强版（允许完整畸变校正）
    
    关键改进：不固定K3，允许完整畸变校正，提高标定精度
    
    Returns:
        (RMS误差, 内参矩阵K, 畸变系数D)
    """
    # 初始猜测
    initial_K = np.array([
        [1400, 0, img_size[0]/2],
        [0, 1400, img_size[1]/2],
        [0, 0, 1]
    ], dtype=np.float64)
    
    # 不固定任何参数，允许完整优化
    flags = 0
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    
    ret, K, D, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, img_size,
        initial_K.copy(), None,
        flags=flags,
        criteria=criteria
    )
    return ret, K, D


def calibrate_stereo(objpoints: list, imgpoints_l: list, imgpoints_r: list,
                     K_l: np.ndarray, D_l: np.ndarray, K_r: np.ndarray, D_r: np.ndarray,
                     img_size: tuple) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    立体标定 - 增强版（允许内参优化）
    
    关键改进：
    1. 使用 CALIB_USE_INTRINSIC_GUESS 允许内参微调
    2. 更多迭代次数和更高精度要求
    
    Returns:
        (RMS误差, K_l, D_l, K_r, D_r, R, T)
    """
    # 允许内参优化以提高标定精度
    flags = cv2.CALIB_USE_INTRINSIC_GUESS  # 允许优化内参
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 300, 1e-7)
    
    ret, K_l, D_l, K_r, D_r, R, T, E, F = cv2.stereoCalibrate(
        objpoints, imgpoints_l, imgpoints_r,
        K_l.copy(), D_l.copy(), K_r.copy(), D_r.copy(), img_size,
        criteria=criteria,
        flags=flags
    )
    
    return ret, K_l, D_l, K_r, D_r, R, T


def compute_rectification(K_l: np.ndarray, D_l: np.ndarray, K_r: np.ndarray, D_r: np.ndarray,
                          R: np.ndarray, T: np.ndarray, img_size: tuple,
                          alpha: float = -1) -> Tuple[np.ndarray, ...]:
    """
    计算立体校正参数 - 水平并排相机优化版
    
    对于水平并排相机：
    - 使用 CALIB_ZERO_DISPARITY（标准配置）
    - alpha=-1 自动选择，或使用平衡值
    
    Returns:
        (R1, R2, P1, P2, Q, roi1, roi2, map1_l, map2_l, map1_r, map2_r)
    """
    # 水平并排相机使用 CALIB_ZERO_DISPARITY
    flags = cv2.CALIB_ZERO_DISPARITY
    
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K_l, D_l, K_r, D_r, img_size, R, T,
        alpha=alpha,
        flags=flags,
        newImageSize=img_size  # 保持原始分辨率
    )
    
    # 计算重映射矩阵
    map1_l, map2_l = cv2.initUndistortRectifyMap(K_l, D_l, R1, P1, img_size, cv2.CV_32FC1)
    map1_r, map2_r = cv2.initUndistortRectifyMap(K_r, D_r, R2, P2, img_size, cv2.CV_32FC1)
    
    return R1, R2, P1, P2, Q, roi1, roi2, map1_l, map2_l, map1_r, map2_r


# ==================== 视差计算 ====================
def calculate_disparity_range(baseline_mm: float, focal_length_px: float,
                              min_depth_cm: float = 20, max_depth_cm: float = 200,
                              camera_config: str = "side_by_side",
                              image_width: int = None,
                              config: Config = None) -> Tuple[int, int]:
    """
    根据相机配置计算视差搜索范围 - 水平并排相机优化版
    
    对于水平并排相机，视差全为正，根据基线和深度范围计算
    
    Returns:
        (min_disparity, num_disparities)
    """
    # 如果提供了配置对象，使用配置中的参数
    if config is not None:
        min_disp = config.DISPARITY_MIN
        num_disp = config.DISPARITY_NUM
    else:
        # 限制搜索范围的最大值（避免内存问题）
        MAX_DISP_RANGE = 256  # 最大视差搜索范围
        
        if camera_config == "diagonal":
            # 会聚式相机：可能需要负视差
            min_disp = -160
            num_disp = 320  # 搜索范围: -160 到 160
        else:
            # 水平并排相机：视差全为正
            min_depth_mm = min_depth_cm * 10.0
            max_disp = baseline_mm * focal_length_px / min_depth_mm
            
            min_disp = 0
            num_disp = min(int(max_disp * 1.2), MAX_DISP_RANGE)
        
        # 确保 num_disp 是 16 的倍数
        num_disp = ((num_disp // 16) + 1) * 16
        num_disp = min(num_disp, MAX_DISP_RANGE)
        num_disp = max(num_disp, 64)  # 最小64（水平并排相机通常不需要太大范围）
    
    return min_disp, num_disp


def compute_disparity_sgbm(left_gray: np.ndarray, right_gray: np.ndarray,
                           min_disp: int, num_disp: int,
                           improved: bool = True,
                           config: Config = None) -> np.ndarray:
    """
    使用SGBM算法计算视差图 - 优化版
    
    Args:
        left_gray: 校正后的左图（灰度）
        right_gray: 校正后的右图（灰度）
        min_disp: 最小视差
        num_disp: 视差数量
        improved: 是否使用改进参数
        config: 配置对象（用于获取优化参数）
    
    Returns:
        视差图（float32）
    """
    # 使用配置中的块大小，或自适应选择
    if config is not None:
        block_size = config.BLOCK_SIZE
        uniqueness_ratio = config.UNIQUENESS_RATIO
        speckle_window_size = config.SPECKLE_WINDOW_SIZE
        speckle_range = config.SPECKLE_RANGE
    else:
        # 自适应窗口大小（水平并排相机使用标准块大小）
        if num_disp > 256:
            block_size = 9
        else:
            block_size = 7
        uniqueness_ratio = 10
        speckle_window_size = 100
        speckle_range = 16
    
    # 确保块大小是奇数
    if block_size % 2 == 0:
        block_size += 1
    
    # 惩罚参数
    cn = 1  # 灰度图通道数
    if improved:
        P1 = 8 * cn * block_size ** 2
        P2 = 32 * cn * block_size ** 2
        disp12_max_diff = 1
    else:
        P1 = 8 * block_size ** 2
        P2 = 32 * block_size ** 2
        disp12_max_diff = 1
    
    stereo = cv2.StereoSGBM_create(
        minDisparity=min_disp,
        numDisparities=num_disp,
        blockSize=block_size,
        P1=P1,
        P2=P2,
        disp12MaxDiff=disp12_max_diff,
        uniquenessRatio=uniqueness_ratio,
        speckleWindowSize=speckle_window_size,
        speckleRange=speckle_range,
        preFilterCap=63,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
    )
    
    # 计算视差（16倍定点数）
    disparity = stereo.compute(left_gray, right_gray).astype(np.float32) / 16.0
    
    return disparity


def compute_disparity_bm(left_gray: np.ndarray, right_gray: np.ndarray,
                         min_disp: int, num_disp: int) -> np.ndarray:
    """
    使用BM算法计算视差图（更快但精度较低）
    """
    block_size = 15
    
    stereo = cv2.StereoBM_create(numDisparities=num_disp, blockSize=block_size)
    stereo.setMinDisparity(min_disp)
    stereo.setTextureThreshold(10)
    stereo.setUniquenessRatio(15)
    stereo.setSpeckleWindowSize(100)
    stereo.setSpeckleRange(32)
    stereo.setDisp12MaxDiff(1)
    
    disparity = stereo.compute(left_gray, right_gray).astype(np.float32) / 16.0
    
    return disparity


def filter_disparity(disparity: np.ndarray, left_gray: np.ndarray,
                     min_disp: int) -> np.ndarray:
    """
    视差图后处理滤波
    """
    # 设置无效值为0（包括inf和nan）
    invalid_mask = (
        (disparity < min_disp) | 
        (disparity == 0) |
        np.isinf(disparity) | 
        np.isnan(disparity)
    )
    disparity[invalid_mask] = 0
    
    # 中值滤波去除噪声（只对有效区域）
    valid_mask = ~invalid_mask
    if np.any(valid_mask):
        # 将视差转换为uint8进行滤波
        disp_range = disparity.max() - min_disp if np.any(valid_mask) else 255
        if disp_range > 0:
            disparity_uint8 = np.clip((disparity - min_disp) / disp_range * 255, 0, 255).astype(np.uint8)
            disparity_filtered_uint8 = cv2.medianBlur(disparity_uint8, 5)
            disparity_filtered = disparity_filtered_uint8.astype(np.float32) / 255.0 * disp_range + min_disp
        else:
            disparity_filtered = disparity.copy()
        
        # 恢复无效区域
        disparity_filtered[invalid_mask] = 0
    else:
        disparity_filtered = np.zeros_like(disparity)
    
    return disparity_filtered


def compute_disparity(left_rect: np.ndarray, right_rect: np.ndarray,
                      min_disp: int, num_disp: int,
                      algorithm: str = "SGBM_IMPROVED",
                      preprocess: str = "CLAHE",
                      config: Config = None) -> np.ndarray:
    """
    完整的视差计算流程 - 优化版（支持WLS滤波）
    
    Returns:
        滤波后的视差图
    """
    # 预处理
    if preprocess != "NONE":
        left_proc = preprocess_image(left_rect, preprocess)
        right_proc = preprocess_image(right_rect, preprocess)
    else:
        left_proc = left_rect
        right_proc = right_rect
    
    # 确保是灰度图
    if len(left_proc.shape) == 3:
        left_gray = cv2.cvtColor(left_proc, cv2.COLOR_BGR2GRAY)
        right_gray = cv2.cvtColor(right_proc, cv2.COLOR_BGR2GRAY)
    else:
        left_gray = left_proc
        right_gray = right_proc
    
    # 计算视差
    if algorithm == "BM":
        disparity = compute_disparity_bm(left_gray, right_gray, min_disp, num_disp)
    elif algorithm == "SGBM":
        disparity = compute_disparity_sgbm(left_gray, right_gray, min_disp, num_disp, 
                                          improved=False, config=config)
    elif algorithm == "SGBM_OPTIMIZED":
        # 使用优化的SGBM参数
        disparity = compute_disparity_sgbm(left_gray, right_gray, min_disp, num_disp, 
                                          improved=True, config=config)
        
        # 如果启用WLS滤波，进行后处理
        if config is not None and config.USE_WLS_FILTER:
            try:
                # 创建右匹配器
                left_matcher = cv2.StereoSGBM_create(
                    minDisparity=min_disp,
                    numDisparities=num_disp,
                    blockSize=config.BLOCK_SIZE if config.BLOCK_SIZE % 2 == 1 else config.BLOCK_SIZE + 1,
                    P1=8 * config.BLOCK_SIZE ** 2,
                    P2=32 * config.BLOCK_SIZE ** 2,
                    disp12MaxDiff=1,
                    uniquenessRatio=config.UNIQUENESS_RATIO,
                    speckleWindowSize=config.SPECKLE_WINDOW_SIZE,
                    speckleRange=config.SPECKLE_RANGE,
                    preFilterCap=63,
                    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
                )
                right_matcher = cv2.ximgproc.createRightMatcher(left_matcher)
                right_disp = right_matcher.compute(right_gray, left_gray).astype(np.float32) / 16.0
                
                # WLS 滤波
                wls_filter = cv2.ximgproc.createDisparityWLSFilter(left_matcher)
                wls_filter.setLambda(config.WLS_LAMBDA)
                wls_filter.setSigmaColor(config.WLS_SIGMA)
                
                filtered_disp = wls_filter.filter(disparity, left_gray, None, right_disp)
                
                # 清理WLS滤波可能产生的inf和nan值
                invalid_wls = np.isinf(filtered_disp) | np.isnan(filtered_disp)
                if np.any(invalid_wls):
                    # 用原始视差值替换inf/nan
                    filtered_disp[invalid_wls] = disparity[invalid_wls]
                    # 如果原始值也是无效的，设为0
                    still_invalid = np.isinf(filtered_disp) | np.isnan(filtered_disp) | (filtered_disp < min_disp)
                    filtered_disp[still_invalid] = 0
                
                disparity = filtered_disp
            except Exception as e:
                print(f"  ⚠️ WLS滤波失败，使用基本滤波: {e}")
                # 如果WLS失败，使用基本滤波
                disparity = filter_disparity(disparity, left_gray, min_disp)
        else:
            # 基本滤波
            disparity = filter_disparity(disparity, left_gray, min_disp)
    else:  # SGBM_IMPROVED
        disparity = compute_disparity_sgbm(left_gray, right_gray, min_disp, num_disp, 
                                          improved=True, config=config)
        # 基本滤波
        disparity = filter_disparity(disparity, left_gray, min_disp)
    
    return disparity


# ==================== 深度计算 ====================
def compute_depth(disparity: np.ndarray, Q: np.ndarray,
                  min_depth: float = 100, max_depth: float = 5000,
                  baseline_mm: float = None, focal_length_px: float = None) -> np.ndarray:
    """
    从视差图计算深度图 - 优化版（添加离群值滤除和动态深度范围）
    
    Args:
        disparity: 视差图
        Q: 重投影矩阵
        min_depth: 最小有效深度（mm），如果为None则自动计算
        max_depth: 最大有效深度（mm），如果为None则自动计算
        baseline_mm: 基线长度（mm），用于自动计算深度范围
        focal_length_px: 焦距（像素），用于自动计算深度范围
    
    Returns:
        深度图（mm）
    """
    # 使用Q矩阵重投影到3D
    # 注意：reprojectImageTo3D可以接受float32格式的视差图
    # 但需要确保视差值不为0且有效
    points_3d = cv2.reprojectImageTo3D(disparity, Q, handleMissingValues=True)
    
    # 提取深度（Z坐标）
    depth = points_3d[:, :, 2]
    
    # 检查Q矩阵的有效性
    if Q[3, 2] == 0:
        print(f"  ⚠️ 警告: Q矩阵的[3,2]元素为0，这可能导致深度计算错误")
    else:
        # Q[3,2]应该是-1/Tx，其中Tx是基线（以像素为单位）
        tx_from_q = -1.0 / Q[3, 2]
        print(f"  从Q矩阵提取的Tx: {tx_from_q:.2f} 像素")
        if baseline_mm is not None:
            # 估算像素大小（假设焦距已知）
            if focal_length_px is not None:
                # 粗略估算：如果Tx和baseline一致，说明像素大小约1mm
                print(f"  基线: {baseline_mm:.2f} mm, Tx: {tx_from_q:.2f} 像素")
    
    # 先检查原始深度值的范围（在过滤之前）
    valid_disp_for_depth = (disparity > 0) & ~np.isinf(disparity) & ~np.isnan(disparity)
    if np.any(valid_disp_for_depth):
        raw_depth_values = depth[valid_disp_for_depth]
        raw_depth_valid = raw_depth_values[(raw_depth_values > 0) & ~np.isinf(raw_depth_values) & ~np.isnan(raw_depth_values)]
        if len(raw_depth_valid) > 0:
            print(f"  原始深度值范围（过滤前）: [{raw_depth_valid.min()/10:.1f}, {raw_depth_valid.max()/10:.1f}] cm")
            print(f"  原始深度值均值: {raw_depth_valid.mean()/10:.1f} cm")
            print(f"  原始深度值中位数: {np.median(raw_depth_valid)/10:.1f} cm")
            
            # 检查有多少深度值在预期范围内
            if baseline_mm is not None and focal_length_px is not None:
                # 根据视差估算深度
                valid_disps = disparity[valid_disp_for_depth]
                estimated_depths = baseline_mm * focal_length_px / valid_disps
                estimated_depths_valid = estimated_depths[(estimated_depths > 0) & ~np.isinf(estimated_depths) & ~np.isnan(estimated_depths)]
                if len(estimated_depths_valid) > 0:
                    print(f"  根据视差估算的深度范围: [{estimated_depths_valid.min()/10:.1f}, {estimated_depths_valid.max()/10:.1f}] cm")
        else:
            print(f"  ⚠️ 警告: 重投影后没有有效的深度值！")
            print(f"  可能原因: Q矩阵配置问题或视差值无效")
    
    # 如果提供了基线和焦距，根据视差范围动态计算深度范围
    if baseline_mm is not None and focal_length_px is not None:
        # 找到有效视差范围（排除接近0的值）
        valid_disp_mask = (disparity > 0.1) & ~np.isinf(disparity) & ~np.isnan(disparity)  # 至少0.1像素
        if np.any(valid_disp_mask):
            valid_disparities = disparity[valid_disp_mask]
            min_disp = np.min(valid_disparities)
            max_disp = np.max(valid_disparities)
            
            # 根据视差计算深度范围：depth = baseline * focal / disparity
            # 最小视差对应最大深度，最大视差对应最小深度
            if min_disp > 0.1:  # 避免除以接近0的值
                calculated_max_depth = baseline_mm * focal_length_px / min_disp
                # 限制最大深度为合理值（比如10米）
                calculated_max_depth = min(calculated_max_depth, 10000)
            else:
                calculated_max_depth = max_depth if max_depth else 10000
            
            if max_disp > 0.1:
                calculated_min_depth = baseline_mm * focal_length_px / max_disp
                # 确保最小深度合理（至少10cm）
                calculated_min_depth = max(calculated_min_depth, 100)
            else:
                calculated_min_depth = min_depth if min_depth else 100
            
            # 使用计算出的范围，但保留用户指定的限制
            if min_depth is None or min_depth < calculated_min_depth * 0.8:
                min_depth = max(calculated_min_depth * 0.8, 50)  # 至少50mm
            
            if max_depth is None or max_depth > calculated_max_depth * 1.2:
                max_depth = min(calculated_max_depth * 1.2, 10000)  # 最多10m
            
            print(f"  计算的深度范围: [{min_depth/10:.1f}, {max_depth/10:.1f}] cm")
    
    # 在过滤前统计各种情况
    before_filter_count = np.sum((depth > 0) & ~np.isinf(depth) & ~np.isnan(depth))
    
    # 详细分析过滤原因
    mask_too_small = (depth > 0) & (depth <= min_depth) & ~np.isinf(depth) & ~np.isnan(depth)
    mask_too_large = (depth > 0) & (depth >= max_depth) & ~np.isinf(depth) & ~np.isnan(depth)
    mask_inf = np.isinf(depth)
    mask_nan = np.isnan(depth)
    mask_disp_invalid = (disparity <= 0) | np.isinf(disparity) | np.isnan(disparity)
    
    if before_filter_count > 0:
        print(f"  过滤前有效深度像素: {before_filter_count}")
        if np.any(mask_too_small):
            too_small_depths = depth[mask_too_small]
            print(f"    深度过小 (<{min_depth/10:.1f}cm): {np.sum(mask_too_small)} 个, 范围: [{too_small_depths.min()/10:.1f}, {too_small_depths.max()/10:.1f}] cm")
        if np.any(mask_too_large):
            too_large_depths = depth[mask_too_large]
            print(f"    深度过大 (>={max_depth/10:.1f}cm): {np.sum(mask_too_large)} 个, 范围: [{too_large_depths.min()/10:.1f}, {too_large_depths.max()/10:.1f}] cm")
        if np.any(mask_inf):
            print(f"    深度为inf: {np.sum(mask_inf)} 个")
        if np.any(mask_nan):
            print(f"    深度为nan: {np.sum(mask_nan)} 个")
        if np.any(mask_disp_invalid):
            print(f"    视差无效: {np.sum(mask_disp_invalid)} 个")
    
    # 过滤无效值
    invalid_mask = (
        (depth <= min_depth) | 
        (depth >= max_depth) | 
        np.isinf(depth) | 
        np.isnan(depth) |
        (disparity <= 0) |  # 视差必须大于0
        np.isinf(disparity) |  # 视差不能是inf
        np.isnan(disparity)  # 视差不能是nan
    )
    depth[invalid_mask] = 0
    after_filter_count = np.sum(depth > 0)
    
    if before_filter_count > 0:
        print(f"  过滤后有效深度像素: {after_filter_count} (过滤掉 {before_filter_count - after_filter_count} 个)")
    
    # 去除离群值（使用百分位数）
    valid_depth = depth[depth > 0]
    if len(valid_depth) > 100:
        p5, p95 = np.percentile(valid_depth, [5, 95])
        # 更宽松的离群值过滤
        outlier_mask = (depth > 0) & ((depth < p5 * 0.3) | (depth > p95 * 2.0))
        depth[outlier_mask] = 0
    
    return depth


# ==================== 诊断函数 ====================
def diagnose_calibration(calib_data: Dict, img_size: tuple) -> Dict[str, Any]:
    """
    诊断标定质量
    
    Args:
        calib_data: 标定数据字典
        img_size: 图像尺寸
    
    Returns:
        诊断结果字典
    """
    diagnosis = {
        "warnings": [],
        "suggestions": [],
        "quality_score": 100
    }
    
    # 检查 RMS 误差
    rms_stereo = calib_data.get("rms_stereo", 0)
    if rms_stereo > 1.0:
        diagnosis["warnings"].append(f"立体标定RMS较高 ({rms_stereo:.2f})，建议 < 1.0")
        diagnosis["quality_score"] -= 20
        diagnosis["suggestions"].append("增加标定图像数量或改善图像质量")
    
    # 检查旋转矩阵
    R = np.array(calib_data["R"])
    rotation_angle = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)) * 180 / np.pi
    if rotation_angle > 30:
        diagnosis["warnings"].append(f"检测到较大旋转角度（{rotation_angle:.1f}°），可能不是标准水平并排配置")
        diagnosis["suggestions"].append("检查相机安装，确保相机几乎平行朝前")
    elif rotation_angle < 5:
        diagnosis["suggestions"].append(f"旋转角度很小（{rotation_angle:.1f}°），这是理想的水平并排配置")
    
    # 检查基线
    baseline = calib_data.get("baseline_mm", 0)
    if baseline > 500:
        diagnosis["warnings"].append(f"基线较长 ({baseline:.0f}mm)")
        diagnosis["suggestions"].append("远距离测量精度好，但近距离可能有盲区")
    elif baseline < 50:
        diagnosis["warnings"].append(f"基线较短 ({baseline:.0f}mm)")
        diagnosis["suggestions"].append("近距离测量精度好，但远距离精度可能受限")
    
    # 检查ROI
    roi1 = calib_data.get("roi1", [0, 0, 0, 0])
    roi2 = calib_data.get("roi2", [0, 0, 0, 0])
    if len(roi1) == 4 and len(roi2) == 4:
        roi1_area = roi1[2] * roi1[3]
        roi2_area = roi2[2] * roi2[3]
        img_area = img_size[0] * img_size[1]
        
        min_roi_ratio = min(roi1_area, roi2_area) / img_area if img_area > 0 else 0
        if min_roi_ratio < 0.3:
            diagnosis["warnings"].append(f"有效视野区域较小 ({min_roi_ratio*100:.1f}%)")
            diagnosis["quality_score"] -= 15
            diagnosis["suggestions"].append("尝试 RECTIFY_ALPHA = 0 以最大化有效区域")
    
    return diagnosis


def diagnose_disparity(disparity: np.ndarray, min_disp: int) -> Dict[str, Any]:
    """
    诊断视差图质量
    
    Args:
        disparity: 视差图
        min_disp: 最小视差值
    
    Returns:
        诊断结果字典
    """
    diagnosis = {
        "warnings": [],
        "suggestions": [],
        "stats": {}
    }
    
    valid_mask = (disparity > min_disp) & (disparity != 0)
    valid_ratio = np.sum(valid_mask) / disparity.size if disparity.size > 0 else 0
    
    diagnosis["stats"]["valid_ratio"] = float(valid_ratio)
    
    if valid_ratio < 0.5:
        diagnosis["warnings"].append(f"有效视差比例低 ({valid_ratio*100:.1f}%)")
        diagnosis["suggestions"].append("增大 numDisparities 或调整 minDisparity")
    
    if np.any(valid_mask):
        valid_disp = disparity[valid_mask]
        
        # 检查视差分布
        disp_std = float(np.std(valid_disp))
        disp_range = float(valid_disp.max() - valid_disp.min())
        
        diagnosis["stats"]["std"] = disp_std
        diagnosis["stats"]["range"] = disp_range
        
        if disp_range < 20:
            diagnosis["warnings"].append(f"视差范围过窄 ({disp_range:.1f} px)")
            diagnosis["suggestions"].append("场景深度变化小，或匹配参数需要调整")
        
        # 检查水平条纹（视差图质量问题的典型特征）
        row_means = []
        for i in range(disparity.shape[0]):
            row_valid = valid_mask[i, :]
            if np.any(row_valid):
                row_means.append(np.mean(disparity[i, row_valid]))
        
        if len(row_means) > 10:
            row_variation = float(np.std(np.diff(row_means))) if len(row_means) > 1 else 0.0
            diagnosis["stats"]["row_variation"] = row_variation
            
            if row_variation > 5:
                diagnosis["warnings"].append("检测到可能的水平条纹伪影")
                diagnosis["suggestions"].append("增大 blockSize 和 speckleWindowSize")
    
    return diagnosis


# ==================== 可视化 ====================
def visualize_rectification(left_rect: np.ndarray, right_rect: np.ndarray,
                            output_path: Path) -> np.ndarray:
    """
    可视化校正结果，绘制水平线检查对齐
    """
    vis = np.hstack([left_rect, right_rect])
    h, w = vis.shape[:2]
    
    # 绘制水平线
    for y in range(0, h, 40):
        cv2.line(vis, (0, y), (w, y), (0, 255, 0), 1)
    
    cv2.imwrite(str(output_path), vis)
    return vis


def visualize_disparity(disparity: np.ndarray, output_path: Path,
                        min_disp: int = None) -> np.ndarray:
    """
    可视化视差图
    """
    # 有效视差掩码（过滤inf和nan）
    if min_disp is not None:
        valid_mask = (disparity > min_disp) & ~np.isinf(disparity) & ~np.isnan(disparity)
    else:
        valid_mask = (disparity > 0) & ~np.isinf(disparity) & ~np.isnan(disparity)
    
    if np.any(valid_mask):
        valid_disp = disparity[valid_mask]
        disp_min, disp_max = valid_disp.min(), valid_disp.max()
        
        # 归一化到0-255
        disp_normalized = np.zeros_like(disparity)
        if disp_max > disp_min:
            disp_normalized[valid_mask] = (disparity[valid_mask] - disp_min) / (disp_max - disp_min + 1e-6) * 255
        else:
            disp_normalized[valid_mask] = 128  # 如果所有值相同，设为中间值
        disp_normalized = np.clip(disp_normalized, 0, 255).astype(np.uint8)
        
        # 应用颜色映射
        disp_color = cv2.applyColorMap(disp_normalized, cv2.COLORMAP_JET)
        disp_color[~valid_mask] = [0, 0, 0]  # 无效区域设为黑色
    else:
        disp_color = np.zeros((*disparity.shape, 3), dtype=np.uint8)
    
    cv2.imwrite(str(output_path), disp_color)
    return disp_color


def visualize_depth(depth: np.ndarray, output_path: Path,
                    max_depth: float = 2000) -> np.ndarray:
    """
    可视化深度图
    """
    valid_mask = (depth > 0) & (depth < max_depth)
    
    if np.any(valid_mask):
        # 归一化（近处亮，远处暗）
        depth_normalized = np.zeros_like(depth)
        depth_normalized[valid_mask] = (1 - depth[valid_mask] / max_depth) * 255
        depth_normalized = np.clip(depth_normalized, 0, 255).astype(np.uint8)
        
        # 应用颜色映射
        depth_color = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_TURBO)
        depth_color[~valid_mask] = [0, 0, 0]
    else:
        depth_color = np.zeros((*depth.shape, 3), dtype=np.uint8)
    
    cv2.imwrite(str(output_path), depth_color)
    return depth_color


# ==================== 主函数 ====================
def run_calibration(config: Config = None) -> Optional[Dict[str, Any]]:
    """
    运行完整的标定流程
    
    Returns:
        标定结果字典，失败返回None
    """
    if config is None:
        config = Config()
    
    print("=" * 70)
    print("双目立体标定 - 水平并排相机配置")
    print("=" * 70)
    print(f"棋盘格: {config.CHESSBOARD_SIZE} 内角点")
    print(f"方块大小: {config.SQUARE_SIZE} mm")
    print(f"相机配置: {config.CAMERA_CONFIG}")
    print(f"校正alpha: {config.RECTIFY_ALPHA}")
    print(f"图像目录: {config.IMAGE_DIR}")
    print("=" * 70)
    
    # 加载图像
    left_imgs = sorted(glob(str(config.IMAGE_DIR / "left/*.jpg")))
    right_imgs = sorted(glob(str(config.IMAGE_DIR / "right/*.jpg")))
    
    if not left_imgs or not right_imgs:
        print(f"✗ 未找到图像")
        return None
    
    print(f"\n找到 {len(left_imgs)} 对图像")
    
    # 检测棋盘格
    print("\n检测左相机图像...")
    corners_l, valid_l, img_size = find_chessboard_corners(left_imgs, config.CHESSBOARD_SIZE)
    
    print("\n检测右相机图像...")
    corners_r, valid_r, _ = find_chessboard_corners(right_imgs, config.CHESSBOARD_SIZE)
    
    # 找到两边都有效的图像对
    valid_pairs = list(set(valid_l) & set(valid_r))
    valid_pairs.sort()
    
    if len(valid_pairs) < 5:
        print(f"\n✗ 有效图像对太少 ({len(valid_pairs)}), 至少需要5对")
        return None
    
    print(f"\n有效图像对: {len(valid_pairs)}")
    
    # 准备标定数据
    objp = np.zeros((config.CHESSBOARD_SIZE[0] * config.CHESSBOARD_SIZE[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:config.CHESSBOARD_SIZE[0], 0:config.CHESSBOARD_SIZE[1]].T.reshape(-1, 2)
    objp *= config.SQUARE_SIZE
    
    objpoints = []
    imgpoints_l = []
    imgpoints_r = []
    
    for idx in valid_pairs:
        objpoints.append(objp)
        imgpoints_l.append(corners_l[valid_l.index(idx)])
        imgpoints_r.append(corners_r[valid_r.index(idx)])
    
    # 单相机标定
    print("\n单相机标定...")
    rms_l, K_l, D_l = calibrate_single_camera(objpoints, imgpoints_l, img_size)
    print(f"  左相机 RMS: {rms_l:.4f}")
    
    rms_r, K_r, D_r = calibrate_single_camera(objpoints, imgpoints_r, img_size)
    print(f"  右相机 RMS: {rms_r:.4f}")
    
    # 立体标定
    print("\n立体标定...")
    rms_stereo, K_l, D_l, K_r, D_r, R, T = calibrate_stereo(
        objpoints, imgpoints_l, imgpoints_r, K_l, D_l, K_r, D_r, img_size
    )
    print(f"  立体标定 RMS: {rms_stereo:.4f}")
    
    # 分析T向量和旋转角度
    baseline_mm = float(np.linalg.norm(T))
    rotation_angle = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)) * 180 / np.pi
    
    print(f"\n平移向量分析:")
    print(f"  T = [{T[0,0]:.2f}, {T[1,0]:.2f}, {T[2,0]:.2f}] mm")
    print(f"  基线长度: {baseline_mm:.2f} mm ({baseline_mm/10:.2f} cm)")
    print(f"  相机间旋转角度: {rotation_angle:.1f}°")
    
    if abs(baseline_mm - config.EXPECTED_BASELINE) > config.EXPECTED_BASELINE * 0.2:
        print(f"  ⚠️ 警告: 基线与预期值 {config.EXPECTED_BASELINE}mm 差异较大")
    
    if rotation_angle > 30:
        print(f"  ⚠️ 注意: 检测到较大旋转角度（{rotation_angle:.1f}°）")
        print(f"  如果相机是水平并排配置，请检查安装是否正确")
    elif rotation_angle < 5:
        print(f"  ✓ 旋转角度很小（{rotation_angle:.1f}°），符合水平并排配置")
    
    # 立体校正
    print("\n计算校正参数...")
    R1, R2, P1, P2, Q, roi1, roi2, map1_l, map2_l, map1_r, map2_r = compute_rectification(
        K_l, D_l, K_r, D_r, R, T, img_size, alpha=config.RECTIFY_ALPHA
    )
    
    print(f"  ROI1: {roi1}")
    print(f"  ROI2: {roi2}")
    
    # 保存结果
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    calib_data = {
        "chessboard_size": list(config.CHESSBOARD_SIZE),
        "square_size_mm": config.SQUARE_SIZE,
        "image_size": list(img_size),
        "camera_config": config.CAMERA_CONFIG,
        "rectify_alpha": config.RECTIFY_ALPHA,
        "valid_pairs": len(valid_pairs),
        "left_K": K_l.tolist(),
        "left_D": D_l.tolist(),
        "right_K": K_r.tolist(),
        "right_D": D_r.tolist(),
        "R": R.tolist(),
        "T": T.tolist(),
        "Q": Q.tolist(),
        "roi1": list(roi1),
        "roi2": list(roi2),
        "baseline_mm": baseline_mm,
        "rms_left": float(rms_l),
        "rms_right": float(rms_r),
        "rms_stereo": float(rms_stereo),
    }
    
    with open(config.OUTPUT_DIR / "calibration.json", "w") as f:
        json.dump(calib_data, f, indent=2)
    
    np.save(str(config.OUTPUT_DIR / "map1_l.npy"), map1_l)
    np.save(str(config.OUTPUT_DIR / "map2_l.npy"), map2_l)
    np.save(str(config.OUTPUT_DIR / "map1_r.npy"), map1_r)
    np.save(str(config.OUTPUT_DIR / "map2_r.npy"), map2_r)
    
    # 添加旋转角度到标定数据
    calib_data["rotation_angle_deg"] = float(rotation_angle)
    
    # 诊断标定质量
    diagnosis = diagnose_calibration(calib_data, img_size)
    if diagnosis["warnings"]:
        print("\n⚠️ 诊断警告:")
        for w in diagnosis["warnings"]:
            print(f"  - {w}")
    if diagnosis["suggestions"]:
        print("\n💡 建议:")
        for s in diagnosis["suggestions"]:
            print(f"  - {s}")
    
    print("\n" + "=" * 70)
    print("标定完成！")
    print("=" * 70)
    print(f"结果保存到: {config.OUTPUT_DIR}")
    
    return {
        "K_l": K_l, "D_l": D_l, "K_r": K_r, "D_r": D_r,
        "R": R, "T": T, "Q": Q,
        "map1_l": map1_l, "map2_l": map2_l,
        "map1_r": map1_r, "map2_r": map2_r,
        "img_size": img_size,
        "baseline_mm": baseline_mm,
        "calib_data": calib_data
    }


def run_depth_computation(calib_result: Dict[str, Any] = None,
                          left_img_path: str = None,
                          right_img_path: str = None,
                          config: Config = None,
                          test_type: str = "auto") -> Optional[Dict[str, Any]]:
    """
    运行深度计算
    
    Args:
        calib_result: 标定结果（来自run_calibration）
        left_img_path: 左图路径（如果不提供则使用默认测试图像）
        right_img_path: 右图路径
        config: 配置
        test_type: 测试类型标识 ("chessboard", "real", "auto")
                   - "chessboard": 使用棋盘格图像
                   - "real": 使用真实测试图像
                   - "auto": 自动选择
    
    Returns:
        深度计算结果
    """
    if config is None:
        config = Config()
    
    print("\n" + "=" * 70)
    if test_type == "chessboard":
        print("深度计算 - 棋盘格图像测试")
    elif test_type == "real":
        print("深度计算 - 真实图像测试")
    else:
        print("深度计算")
    print("=" * 70)
    
    # 加载标定结果
    if calib_result is None:
        print("加载标定数据...")
        try:
            with open(config.OUTPUT_DIR / "calibration.json", "r") as f:
                calib_data = json.load(f)
            
            map1_l = np.load(str(config.OUTPUT_DIR / "map1_l.npy"))
            map2_l = np.load(str(config.OUTPUT_DIR / "map2_l.npy"))
            map1_r = np.load(str(config.OUTPUT_DIR / "map1_r.npy"))
            map2_r = np.load(str(config.OUTPUT_DIR / "map2_r.npy"))
            
            Q = np.array(calib_data["Q"])
            baseline_mm = calib_data["baseline_mm"]
            img_size = tuple(calib_data["image_size"])
            
            K_l = np.array(calib_data["left_K"])
        except Exception as e:
            print(f"✗ 加载标定数据失败: {e}")
            return None
    else:
        map1_l = calib_result["map1_l"]
        map2_l = calib_result["map2_l"]
        map1_r = calib_result["map1_r"]
        map2_r = calib_result["map2_r"]
        Q = calib_result["Q"]
        baseline_mm = calib_result["baseline_mm"]
        img_size = calib_result["img_size"]
        K_l = calib_result["K_l"]
    
    # 加载测试图像
    if left_img_path is None or right_img_path is None:
        if test_type == "chessboard":
            # 使用棋盘格标定图像（直接从标定图像目录中选择）
            print(f"  查找棋盘格标定图像...")
            left_imgs = sorted(glob(str(config.IMAGE_DIR / "left/*.jpg")))
            right_imgs = sorted(glob(str(config.IMAGE_DIR / "right/*.jpg")))
            
            # 直接使用标定图像目录中的图像，不需要过滤
            # 因为标定图像目录中的图像本身就是棋盘格图像
            if left_imgs and right_imgs:
                # 确保左右图像数量一致
                min_count = min(len(left_imgs), len(right_imgs))
                
                if min_count > 0:
                    # 使用中间的一对图像（避免使用第一对或最后一对）
                    mid_idx = min_count // 2
                    left_img_path = left_imgs[mid_idx]
                    right_img_path = right_imgs[mid_idx]
                    
                    # 显示选择的图像对信息
                    left_name = Path(left_img_path).name
                    right_name = Path(right_img_path).name
                    
                    print(f"  使用棋盘格标定图像:")
                    print(f"    左图: {left_name}")
                    print(f"    右图: {right_name}")
                    print(f"    (第{mid_idx+1}对，共{min_count}对)")
                else:
                    print("✗ 未找到棋盘格标定图像（图像列表为空）")
                    return None
            else:
                print("✗ 未找到棋盘格标定图像")
                if not left_imgs:
                    print(f"  左图目录为空: {config.IMAGE_DIR / 'left'}")
                if not right_imgs:
                    print(f"  右图目录为空: {config.IMAGE_DIR / 'right'}")
                return None
                
        elif test_type == "real":
            # 使用真实测试图像
            print(f"  查找真实测试图像...")
            real_test_dir = config.OUTPUT_DIR / "real_test_image"
            if real_test_dir.exists():
                real_test_left = sorted(glob(str(real_test_dir / "*left*.jpg")))
                real_test_right = sorted(glob(str(real_test_dir / "*right*.jpg")))
                if real_test_left and real_test_right:
                    left_img_path = real_test_left[0]
                    right_img_path = real_test_right[0]
                    print(f"  使用real_test_image文件夹中的测试图像")
                else:
                    print("✗ real_test_image文件夹中未找到测试图像")
                    return None
            else:
                print("✗ real_test_image文件夹不存在")
                return None
        else:  # auto
            # 自动选择：首先查找real_test_image文件夹中的测试图像
            real_test_dir = config.OUTPUT_DIR / "real_test_image"
            if real_test_dir.exists():
                real_test_left = sorted(glob(str(real_test_dir / "*left*.jpg")))
                real_test_right = sorted(glob(str(real_test_dir / "*right*.jpg")))
                if real_test_left and real_test_right:
                    left_img_path = real_test_left[0]
                    right_img_path = real_test_right[0]
                    print(f"  使用real_test_image文件夹中的测试图像")
            
            # 如果real_test_image中没有，查找标定图像目录中的测试图像
            if left_img_path is None or right_img_path is None:
                test_left = sorted(glob(str(config.IMAGE_DIR / "left/*test*.jpg")))
                test_right = sorted(glob(str(config.IMAGE_DIR / "right/*test*.jpg")))
                
                if test_left and test_right:
                    left_img_path = test_left[0]
                    right_img_path = test_right[0]
                else:
                    # 使用最后一对标定图像
                    left_imgs = sorted(glob(str(config.IMAGE_DIR / "left/*.jpg")))
                    right_imgs = sorted(glob(str(config.IMAGE_DIR / "right/*.jpg")))
                    if left_imgs and right_imgs:
                        left_img_path = left_imgs[-1]
                        right_img_path = right_imgs[-1]
                    else:
                        print("✗ 未找到测试图像")
                        return None
    
    print(f"左图: {Path(left_img_path).name}")
    print(f"右图: {Path(right_img_path).name}")
    
    # 验证左右图像文件名
    left_name = Path(left_img_path).name.lower()
    right_name = Path(right_img_path).name.lower()
    if "left" not in left_name and "right" in left_name:
        print("  ⚠️ 警告: 左图文件名可能包含'right'，请检查图像是否正确对应")
    if "right" not in right_name and "left" in right_name:
        print("  ⚠️ 警告: 右图文件名可能包含'left'，请检查图像是否正确对应")
    
    left_img = cv2.imread(left_img_path)
    right_img = cv2.imread(right_img_path)
    
    if left_img is None or right_img is None:
        print("✗ 无法读取图像")
        return None
    
    print(f"  左图尺寸: {left_img.shape}")
    print(f"  右图尺寸: {right_img.shape}")
    
    # 立体校正
    print("\n立体校正...")
    left_rect = cv2.remap(left_img, map1_l, map2_l, cv2.INTER_LINEAR)
    right_rect = cv2.remap(right_img, map1_r, map2_r, cv2.INTER_LINEAR)
    
    # 计算有效区域（非黑色像素）
    left_valid = np.sum(left_rect > 0) / left_rect.size
    right_valid = np.sum(right_rect > 0) / right_rect.size
    
    print(f"  ✓ 校正完成")
    print(f"  左图有效像素比例: {left_valid*100:.1f}%")
    print(f"  右图有效像素比例: {right_valid*100:.1f}%")
    
    # 如果有效区域太小，给出警告和建议
    if left_valid < 0.3 or right_valid < 0.3:
        print(f"\n  ⚠️ 警告: 校正后有效区域较小（<30%）")
        print(f"  可能原因:")
        print(f"    1. 相机旋转角度较大，导致重叠区域小")
        print(f"    2. RECTIFY_ALPHA 参数设置不当")
        print(f"  建议:")
        print(f"    1. 检查相机安装，确保相机几乎平行朝前")
        print(f"    2. 尝试调整 RECTIFY_ALPHA 参数（当前={config.RECTIFY_ALPHA}）")
        print(f"    3. 使用 alpha=-1（自动）或 alpha=0.5（平衡）可能获得更好的结果")
        print(f"    4. 考虑使用ROI裁剪，只处理有效重叠区域")
    
    # 应用ROI裁剪（如果ROI信息可用）
    roi1 = None
    roi2 = None
    
    if calib_result is not None:
        if "calib_data" in calib_result:
            roi1 = calib_result["calib_data"].get("roi1", None)
            roi2 = calib_result["calib_data"].get("roi2", None)
    else:
        # 从加载的标定数据中获取ROI
        try:
            with open(config.OUTPUT_DIR / "calibration.json", "r") as f:
                calib_data = json.load(f)
            roi1 = calib_data.get("roi1", None)
            roi2 = calib_data.get("roi2", None)
        except:
            pass
    
    if roi1 and roi2 and len(roi1) == 4 and len(roi2) == 4:
        x1, y1, w1, h1 = roi1
        x2, y2, w2, h2 = roi2
        
        print(f"\n  ROI1 (左相机): ({x1}, {y1}, {w1}, {h1}) - 面积: {w1*h1} 像素")
        print(f"  ROI2 (右相机): ({x2}, {y2}, {w2}, {h2}) - 面积: {w2*h2} 像素")
        
        # 计算重叠ROI（两个ROI的交集）
        overlap_x = max(x1, x2)
        overlap_y = max(y1, y2)
        overlap_w = min(x1 + w1, x2 + w2) - overlap_x
        overlap_h = min(y1 + h1, y2 + h2) - overlap_y
        
        if overlap_w > 0 and overlap_h > 0:
            overlap_area = overlap_w * overlap_h
            total_area = left_rect.shape[0] * left_rect.shape[1]
            overlap_ratio = overlap_area / total_area if total_area > 0 else 0
            
            print(f"  重叠ROI: ({overlap_x}, {overlap_y}, {overlap_w}, {overlap_h})")
            print(f"  重叠区域面积: {overlap_area} 像素 ({overlap_ratio*100:.1f}% of image)")
            
            if overlap_ratio < 0.3:
                print(f"  ⚠️ 重叠区域很小，这会导致视差计算的有效区域受限")
    
    # 计算视差范围
    focal_length_px = K_l[0, 0]
    min_disp, num_disp = calculate_disparity_range(
        baseline_mm, focal_length_px,
        min_depth_cm=config.MIN_DEPTH_CM,
        max_depth_cm=config.MAX_DEPTH_CM,
        camera_config=config.CAMERA_CONFIG,
        image_width=img_size[0],
        config=config
    )
    
    print(f"\n视差参数:")
    print(f"  基线: {baseline_mm:.2f} mm")
    print(f"  焦距: {focal_length_px:.2f} px")
    print(f"  搜索范围: [{min_disp}, {min_disp + num_disp}] px")
    if hasattr(config, 'USE_WLS_FILTER') and config.USE_WLS_FILTER:
        print(f"  WLS滤波: 启用 (lambda={config.WLS_LAMBDA}, sigma={config.WLS_SIGMA})")
    
    # 计算视差
    print(f"\n计算视差图 (算法: {config.STEREO_ALGORITHM})...")
    disparity = compute_disparity(
        left_rect, right_rect,
        min_disp, num_disp,
        algorithm=config.STEREO_ALGORITHM,
        preprocess=config.IMAGE_PREPROCESSING,
        config=config
    )
    
    # 统计视差（过滤inf和nan）
    valid_mask = (disparity > min_disp) & (disparity != 0) & ~np.isinf(disparity) & ~np.isnan(disparity)
    valid_count = np.sum(valid_mask)
    total_count = disparity.size
    
    # 检查inf和nan的数量
    inf_count = np.sum(np.isinf(disparity))
    nan_count = np.sum(np.isnan(disparity))
    if inf_count > 0 or nan_count > 0:
        print(f"  ⚠️ 警告: 视差图中发现 {inf_count} 个inf值和 {nan_count} 个nan值")
    
    print(f"  有效像素: {valid_count} ({100*valid_count/total_count:.2f}%)")
    
    if valid_count > 0:
        valid_disp = disparity[valid_mask]
        print(f"  视差范围: [{valid_disp.min():.2f}, {valid_disp.max():.2f}] px")
        print(f"  视差均值: {valid_disp.mean():.2f} px")
        
        # 根据视差估算深度范围（只对合理的视差值）
        if baseline_mm and focal_length_px:
            # 只使用大于0.1的视差值来估算，避免除以接近0
            reasonable_disp = valid_disp[valid_disp > 0.1]
            if len(reasonable_disp) > 0:
                estimated_min_depth = baseline_mm * focal_length_px / reasonable_disp.max()
                estimated_max_depth = baseline_mm * focal_length_px / reasonable_disp.min()
                # 限制在合理范围内
                estimated_min_depth = max(estimated_min_depth, 50)  # 至少5cm
                estimated_max_depth = min(estimated_max_depth, 10000)  # 最多10m
                print(f"  估算深度范围: [{estimated_min_depth/10:.1f}, {estimated_max_depth/10:.1f}] cm")
            else:
                print(f"  ⚠️ 警告: 没有合理的视差值用于估算深度范围")
    else:
        print("  ⚠️ 警告: 无有效视差值!")
    
    # 诊断视差图质量
    disp_diagnosis = diagnose_disparity(disparity, min_disp)
    if disp_diagnosis["warnings"]:
        print("\n  ⚠️ 视差图诊断:")
        for w in disp_diagnosis["warnings"]:
            print(f"    - {w}")
    if disp_diagnosis["suggestions"]:
        print("  💡 建议:")
        for s in disp_diagnosis["suggestions"]:
            print(f"    - {s}")
    
    # 计算深度
    print("\n计算深度图...")
    depth = compute_depth(disparity, Q,
                          min_depth=config.MIN_DEPTH_CM * 10,
                          max_depth=config.MAX_DEPTH_CM * 10,
                          baseline_mm=baseline_mm,
                          focal_length_px=focal_length_px)
    
    valid_depth_mask = depth > 0
    valid_depth_count = np.sum(valid_depth_mask)
    
    print(f"  有效深度像素: {valid_depth_count} ({100*valid_depth_count/total_count:.2f}%)")
    
    if valid_depth_count > 0:
        valid_depth = depth[valid_depth_mask]
        print(f"  深度范围: [{valid_depth.min():.2f}, {valid_depth.max():.2f}] mm")
        print(f"  深度均值: {valid_depth.mean():.2f} mm")
    
    # 保存结果
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 根据测试类型添加前缀
    if test_type == "chessboard":
        prefix = f"{timestamp}_chessboard"
    elif test_type == "real":
        prefix = f"{timestamp}_real"
    else:
        prefix = timestamp
    
    print("\n保存结果...")
    
    # 校正图像对
    rect_path = config.OUTPUT_DIR / f"{prefix}_rectified.jpg"
    visualize_rectification(left_rect, right_rect, rect_path)
    print(f"  ✓ {rect_path.name}")
    
    # 视差图
    disp_path = config.OUTPUT_DIR / f"{prefix}_disparity.jpg"
    visualize_disparity(disparity, disp_path, min_disp)
    print(f"  ✓ {disp_path.name}")
    
    # 深度图
    depth_path = config.OUTPUT_DIR / f"{prefix}_depth.jpg"
    visualize_depth(depth, depth_path, max_depth=config.MAX_DEPTH_CM * 10)
    print(f"  ✓ {depth_path.name}")
    
    # 保存数据
    results = {
        "timestamp": timestamp,
        "test_type": test_type,
        "left_image": str(left_img_path),
        "right_image": str(right_img_path),
        "disparity_range": {"min": int(min_disp), "num": int(num_disp)},
        "valid_disparity_ratio": float(valid_count / total_count),
        "valid_depth_ratio": float(valid_depth_count / total_count),
    }
    
    if valid_count > 0:
        results["disparity_stats"] = {
            "min": float(valid_disp.min()),
            "max": float(valid_disp.max()),
            "mean": float(valid_disp.mean()),
        }
    
    if valid_depth_count > 0:
        results["depth_stats"] = {
            "min_mm": float(valid_depth.min()),
            "max_mm": float(valid_depth.max()),
            "mean_mm": float(valid_depth.mean()),
        }
    
    # 添加诊断信息到结果（转换为JSON可序列化格式）
    results["disparity_diagnosis"] = convert_to_json_serializable(disp_diagnosis)
    
    # 确保所有numpy类型都已转换
    results = convert_to_json_serializable(results)
    
    results_path = config.OUTPUT_DIR / f"{prefix}_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  ✓ {results_path.name}")
    
    print("\n" + "=" * 70)
    print("深度计算完成！")
    print("=" * 70)
    
    return {
        "left_rect": left_rect,
        "right_rect": right_rect,
        "disparity": disparity,
        "depth": depth,
        "results": results
    }


# ==================== 入口点 ====================
def main():
    """主函数"""
    config = Config()
    
    # 运行标定
    calib_result = run_calibration(config)
    
    if calib_result is not None:
        print("\n" + "=" * 70)
        print("开始测试两组图像")
        print("=" * 70)
        
        # 第一组：棋盘格标定图像
        print("\n" + "-" * 70)
        print("第一组测试：棋盘格标定图像")
        print("-" * 70)
        result_chessboard = run_depth_computation(
            calib_result, 
            config=config,
            test_type="chessboard"
        )
        
        # 第二组：真实测试图像
        print("\n" + "-" * 70)
        print("第二组测试：真实测试图像")
        print("-" * 70)
        result_real = run_depth_computation(
            calib_result,
            config=config,
            test_type="real"
        )
        
        # 总结
        print("\n" + "=" * 70)
        print("两组测试完成！")
        print("=" * 70)
        if result_chessboard:
            print("\n✓ 棋盘格图像测试完成")
        if result_real:
            print("✓ 真实图像测试完成")
        print(f"\n所有结果保存在: {config.OUTPUT_DIR}")


if __name__ == "__main__":
    main()