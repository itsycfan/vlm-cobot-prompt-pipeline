"""
Spatial Vision Layer - VLM Localization Module.

This module implements VLM-based coarse localization for unified 3D interpretation.
Uses grid-based approach with Claude Vision for identifying operation planes and target components.
"""

import cv2
import json
import os
import base64
import requests
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Union


class GridBasedLocalizationSystem:
    """网格定位系统 - 使用Claude Vision，两轮定位"""
    
    def __init__(self, large_grid_count: int = 6, debug_output_dir: str = None):
        """
        Initialize grid-based localization system
        
        Args:
            large_grid_count: Number of grids per dimension (default: 6, meaning 6x6 = 36 grids total)
                             Grid size will be automatically calculated based on image dimensions
            debug_output_dir: Output directory for debug images and metadata
        """
        self.large_grid_count = large_grid_count  # 第一轮网格数量（每边分成N个网格）
        self.large_grid_size = None  # 将在预处理时根据图片尺寸自动计算
        self.subgrid_size = 3  # 第二轮九宫格（3x3）
        self.grid_metadata = None
        self.large_grid_metadata = None
        self.subgrid_metadata = None
        
        # 生成时间戳（格式：YYYYMMDD_HHMMSS）- 需要在 execution_report 之前定义
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Execution report for detailed logging
        self.execution_report = {
            'timestamp': self.timestamp,
            'steps': []
        }
        
        # Load API configurations (Claude as primary, GPT as fallback)
        # Use same approach as Layer2STD_frame_selection.py
        current_dir = Path(__file__).parent
        system_json_path = current_dir / "data" / "00_configs" / "system.json"
        if system_json_path.exists():
            with open(system_json_path, 'r', encoding='utf-8') as f:
                system_config = json.load(f)
                
                # Claude configuration (primary)
                vlm_config = system_config.get("vlm", {})
                self.claude_model = vlm_config.get("model", "claude-sonnet-4-5-20250929")
                self.claude_api_key = vlm_config.get("api_key", "")
                self.claude_base_url = vlm_config.get("base_url", "https://api.anthropic.com/v1")
                self.claude_temperature = vlm_config.get("temperature", 0.1)
                self.claude_max_tokens = vlm_config.get("max_tokens", 4096)
                self.claude_timeout = vlm_config.get("timeout", 30)
                
                # GPT configuration (fallback)
                llm_config = system_config.get("llm", {})
                self.gpt_model = llm_config.get("model", "gpt-4o")
                self.gpt_api_key = llm_config.get("api_key", "")
                self.gpt_base_url = llm_config.get("base_url", "https://api.openai.com/v1")
                self.gpt_temperature = llm_config.get("temperature", 0.7)
                self.gpt_max_tokens = llm_config.get("max_tokens", 2000)
                self.gpt_timeout = llm_config.get("timeout", 30)
        else:
            # Defaults
            self.claude_model = "claude-sonnet-4-5-20250929"
            self.claude_api_key = ""
            self.claude_base_url = "https://api.anthropic.com/v1"
            self.claude_temperature = 0.1
            self.claude_max_tokens = 4096
            self.claude_timeout = 30
            
            self.gpt_model = "gpt-4o"
            self.gpt_api_key = ""
            self.gpt_base_url = "https://api.openai.com/v1"
            self.gpt_temperature = 0.7
            self.gpt_max_tokens = 2000
            self.gpt_timeout = 30
        
        if debug_output_dir:
            self.debug_output_dir = Path(debug_output_dir)
        else:
            # 存储在 localization_results 下，使用带时间戳的子文件夹
            self.debug_output_dir = Path(f'./data/Layer3SVA/localization_results/{self.timestamp}_grid_localization')
        
        self.debug_output_dir.mkdir(parents=True, exist_ok=True)
    
    def preprocess_image(self, image_path: str) -> Dict:
        """第一轮：基于图片尺寸平均分绘制大网格并标注编号"""
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")
        
        h, w = image.shape[:2]
        grid_image = image.copy()
        
        # 根据图片尺寸和网格数量，计算每个网格的实际像素大小（平均分）
        num_cols = self.large_grid_count
        num_rows = self.large_grid_count
        
        # 计算实际的网格尺寸（基于图片尺寸平均分）
        grid_width = w / num_cols
        grid_height = h / num_rows
        
        # 绘制大网格线（基于平均分的网格）- 稍微加粗确保VLM能看清
        for col in range(num_cols + 1):
            x = int(col * grid_width)
            cv2.line(grid_image, (x, 0), (x, h), (0, 255, 0), 2)
        for row in range(num_rows + 1):
            y = int(row * grid_height)
            cv2.line(grid_image, (0, y), (w, y), (0, 255, 0), 2)
        
        # 在每个大格子上标注编号（从左上角开始，从左到右，从上到下）
        grid_id = 0
        for row_idx in range(num_rows):
            for col_idx in range(num_cols):
                # 计算格子中心位置（基于平均分的网格）
                center_x = int((col_idx + 0.5) * grid_width)
                center_y = int((row_idx + 0.5) * grid_height)
                
                # 绘制编号文字（去掉白色背景，稍微加粗确保VLM能看清）
                text = str(grid_id)
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.7
                thickness = 2
                (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
                
                # 绘制编号文字（无背景）
                cv2.putText(grid_image, text,
                          (center_x - text_width // 2, center_y + text_height // 2),
                          font, font_scale, (0, 255, 0), thickness)
                
                grid_id += 1
        
        # 保存第一轮网格图像
        grid_image_path = self.debug_output_dir / f'{self.timestamp}_round1_large_grid_image.jpg'
        cv2.imwrite(str(grid_image_path), grid_image)
        
        # 保存第一轮元数据
        self.large_grid_metadata = {
            'grid_count': self.large_grid_count,
            'grid_width': grid_width,
            'grid_height': grid_height,
            'rows': num_rows,
            'cols': num_cols,
            'image_width': w,
            'image_height': h,
            'grid_image_path': str(grid_image_path),
            'total_grids': num_rows * num_cols
        }
        
        metadata_path = self.debug_output_dir / f'{self.timestamp}_round1_large_grid_metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(self.large_grid_metadata, f, indent=2)
        
        print(f"✓ Round 1: Large grid preprocessed: {num_cols}×{num_rows} cells")
        print(f"  Grid size: {grid_width:.1f}×{grid_height:.1f} pixels (based on image {w}×{h} pixels)")
        print(f"  Total grids: {num_rows * num_cols}")
        
        return self.large_grid_metadata
    
    def crop_large_grid(self, image_path: str, grid_row: int, grid_col: int) -> str:
        """裁剪出指定的大格子"""
        if not self.large_grid_metadata:
            raise ValueError("Large grid metadata not initialized.")
        
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")
        
        # 使用metadata中的网格尺寸计算大格子的像素坐标
        grid_width = self.large_grid_metadata['grid_width']
        grid_height = self.large_grid_metadata['grid_height']
        
        x1 = int(grid_col * grid_width)
        y1 = int(grid_row * grid_height)
        x2 = int((grid_col + 1) * grid_width)
        y2 = int((grid_row + 1) * grid_height)
        
        # 裁剪
        cropped = image[y1:y2, x1:x2]
        
        # 保存裁剪后的图像
        cropped_path = self.debug_output_dir / f'{self.timestamp}_round2_cropped_grid_{grid_row}_{grid_col}.jpg'
        cv2.imwrite(str(cropped_path), cropped)
        
        return str(cropped_path)
    
    def crop_merged_grids(self, image_path: str, grid_cells: List[Dict]) -> str:
        """裁剪合并的多个大格子"""
        if not self.large_grid_metadata:
            raise ValueError("Large grid metadata not initialized.")
        
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")
        
        grid_width = self.large_grid_metadata['grid_width']
        grid_height = self.large_grid_metadata['grid_height']
        
        # 找到所有格子的边界
        min_col = min(cell['grid_col'] for cell in grid_cells)
        max_col = max(cell['grid_col'] for cell in grid_cells)
        min_row = min(cell['grid_row'] for cell in grid_cells)
        max_row = max(cell['grid_row'] for cell in grid_cells)
        
        x1 = int(min_col * grid_width)
        y1 = int(min_row * grid_height)
        x2 = int((max_col + 1) * grid_width)
        y2 = int((max_row + 1) * grid_height)
        
        # 裁剪合并区域
        cropped = image[y1:y2, x1:x2]
        
        # 保存裁剪后的图像
        cells_str = "_".join([f"{c['grid_row']}_{c['grid_col']}" for c in grid_cells])
        cropped_path = self.debug_output_dir / f'{self.timestamp}_round2_cropped_merged_{cells_str}.jpg'
        cv2.imwrite(str(cropped_path), cropped)
        
        return str(cropped_path)
    
    def are_adjacent(self, cell1: Dict, cell2: Dict) -> bool:
        """检查两个格子是否相邻（水平或垂直相邻）"""
        row1, col1 = cell1['grid_row'], cell1['grid_col']
        row2, col2 = cell2['grid_row'], cell2['grid_col']
        
        # 水平相邻
        if row1 == row2 and abs(col1 - col2) == 1:
            return True
        # 垂直相邻
        if col1 == col2 and abs(row1 - row2) == 1:
            return True
        
        return False
    
    def find_high_confidence_groups(self, points: List[Dict], confidence_threshold: float = 0.7) -> List[List[Dict]]:
        """找到高置信度的格子组（相邻的格子会被合并）"""
        # 过滤出高置信度的格子
        high_conf_points = [p for p in points if p.get('confidence', 0) >= confidence_threshold]
        
        if not high_conf_points:
            # 如果没有高置信度的，返回置信度最高的单个格子
            if points:
                return [[max(points, key=lambda x: x.get('confidence', 0))]]
            return []
        
        # 按置信度排序
        high_conf_points.sort(key=lambda x: x.get('confidence', 0), reverse=True)
        
        # 分组：相邻的高置信度格子会被合并
        groups = []
        used = set()
        
        for point in high_conf_points:
            if (point['grid_row'], point['grid_col']) in used:
                continue
            
            # 创建新组
            group = [point]
            used.add((point['grid_row'], point['grid_col']))
            
            # 查找相邻的高置信度格子
            for other_point in high_conf_points:
                if (other_point['grid_row'], other_point['grid_col']) in used:
                    continue
                
                if self.are_adjacent(point, other_point):
                    group.append(other_point)
                    used.add((other_point['grid_row'], other_point['grid_col']))
            
            groups.append(group)
        
        return groups
    
    def create_subgrid(self, cropped_image_path: str, grid_row: int, grid_col: int) -> Dict:
        """第二轮：将大格子分成3x3九宫格"""
        image = cv2.imread(cropped_image_path)
        if image is None:
            raise ValueError(f"Cannot read image: {cropped_image_path}")
        
        h, w = image.shape[:2]
        subgrid_image = image.copy()
        
        # 计算每个小格子的尺寸
        subgrid_cell_width = w // self.subgrid_size
        subgrid_cell_height = h // self.subgrid_size
        
        # 绘制九宫格线（稍微加粗确保VLM能看清）
        for i in range(1, self.subgrid_size):
            x = i * subgrid_cell_width
            cv2.line(subgrid_image, (x, 0), (x, h), (255, 0, 0), 2)
        for i in range(1, self.subgrid_size):
            y = i * subgrid_cell_height
            cv2.line(subgrid_image, (0, y), (w, y), (255, 0, 0), 2)
        
        # 在每个小格子上标注编号（0-8，从左到右，从上到下）
        subgrid_id = 0
        for sub_row in range(self.subgrid_size):
            for sub_col in range(self.subgrid_size):
                center_x = sub_col * subgrid_cell_width + subgrid_cell_width // 2
                center_y = sub_row * subgrid_cell_height + subgrid_cell_height // 2
                
                # 绘制编号文字（去掉白色背景，稍微加粗确保VLM能看清）
                text = str(subgrid_id)
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.6
                thickness = 2
                (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
                
                # 绘制编号文字（无背景）
                cv2.putText(subgrid_image, text,
                          (center_x - text_width // 2, center_y + text_height // 2),
                          font, font_scale, (255, 0, 0), thickness)
                
                subgrid_id += 1
        
        # 保存第二轮网格图像
        subgrid_image_path = self.debug_output_dir / f'{self.timestamp}_round2_subgrid_{grid_row}_{grid_col}.jpg'
        cv2.imwrite(str(subgrid_image_path), subgrid_image)
        
        # 保存第二轮元数据
        self.subgrid_metadata = {
            'parent_grid': {'row': grid_row, 'col': grid_col},
            'subgrid_size': self.subgrid_size,
            'cell_width': subgrid_cell_width,
            'cell_height': subgrid_cell_height,
            'image_width': w,
            'image_height': h,
            'subgrid_image_path': str(subgrid_image_path)
        }
        
        metadata_path = self.debug_output_dir / f'{self.timestamp}_round2_subgrid_metadata_{grid_row}_{grid_col}.json'
        with open(metadata_path, 'w') as f:
            json.dump(self.subgrid_metadata, f, indent=2)
        
        print(f"✓ Round 2: Subgrid created: {self.subgrid_size}×{self.subgrid_size} cells")
        
        return self.subgrid_metadata
    
    def localize_with_vlm_round1(self, instruction: str, grid_image_path: str) -> List[Dict]:
        """第一轮：使用VLM识别大格子"""
        
        if not self.large_grid_metadata:
            raise ValueError("Large grid metadata not initialized.")
        
        step_start_time = datetime.now()
        
        prompt = f"""You are an assembly point localization expert using a grid-based reference system.

The image is divided into a {self.large_grid_metadata['cols']}×{self.large_grid_metadata['rows']} grid.
Each grid cell is approximately {self.large_grid_metadata['grid_width']:.0f}×{self.large_grid_metadata['grid_height']:.0f} pixels (based on image dimensions {self.large_grid_metadata['image_width']}×{self.large_grid_metadata['image_height']}).
Each grid cell has a number label (starting from 0, from top-left, going left to right, top to bottom).

ASSEMBLY INSTRUCTION:
{instruction}

TASK:
Identify which large grid cell(s) contain the assembly operation point(s).
Look at the numbered labels on each grid cell.
For each point, provide:
1. Grid row (0-{self.large_grid_metadata['rows']-1})
2. Grid col (0-{self.large_grid_metadata['cols']-1})
3. Confidence (0.0-1.0)

Return ONLY valid JSON, no other text:
{{
    "points": [
        {{"grid_row": <int>, "grid_col": <int>, "confidence": <float>}},
        ...
    ]
}}"""
        
        try:
            result = self._call_api_with_fallback(prompt, grid_image_path)
            step_end_time = datetime.now()
            
            if result:
                points = result.get('points', [])
            else:
                points = []
            
            # Record step in execution report
            self.execution_report['steps'].append({
                'step': 'Round 1 - VLM Large Grid Localization',
                'timestamp_start': step_start_time.isoformat(),
                'timestamp_end': step_end_time.isoformat(),
                'duration_seconds': (step_end_time - step_start_time).total_seconds(),
                'parameters': {
                    'grid_size': f"{self.large_grid_metadata['cols']}×{self.large_grid_metadata['rows']}",
                    'grid_cell_size': f"{self.large_grid_metadata['grid_width']:.0f}×{self.large_grid_metadata['grid_height']:.0f} pixels",
                    'image_size': f"{self.large_grid_metadata['image_width']}×{self.large_grid_metadata['image_height']} pixels"
                },
                'vlm_response': result,
                'detected_points': points,
                'instruction': instruction
            })
            
        except Exception as e:
            step_end_time = datetime.now()
            print(f"Failed to call VLM or parse response: {e}")
            points = []
            
            # Record error in execution report
            self.execution_report['steps'].append({
                'step': 'Round 1 - VLM Large Grid Localization',
                'timestamp_start': step_start_time.isoformat(),
                'timestamp_end': step_end_time.isoformat(),
                'duration_seconds': (step_end_time - step_start_time).total_seconds(),
                'error': str(e),
                'instruction': instruction
            })
        
        return points
    
    def localize_with_vlm_round2(self, instruction: str, subgrid_image_path: str) -> List[Dict]:
        """第二轮：使用VLM在九宫格中识别小格子"""
        
        if not self.subgrid_metadata:
            raise ValueError("Subgrid metadata not initialized.")
        
        step_start_time = datetime.now()
        
        prompt = f"""You are an assembly point localization expert using a grid-based reference system.

The image shows a cropped region divided into a {self.subgrid_size}×{self.subgrid_size} subgrid (9 cells).
Each subgrid cell has a number label (0-8, from top-left, going left to right, top to bottom).

ASSEMBLY INSTRUCTION:
{instruction}

TASK:
Identify which subgrid cell(s) contain the assembly operation point(s).
Look at the numbered labels on each subgrid cell (0-8).
For each point, provide:
1. Subgrid row (0-{self.subgrid_size-1})
2. Subgrid col (0-{self.subgrid_size-1})
3. Confidence (0.0-1.0)

Return ONLY valid JSON, no other text:
{{
    "points": [
        {{"subgrid_row": <int>, "subgrid_col": <int>, "confidence": <float>}},
        ...
    ]
}}"""
        
        try:
            result = self._call_api_with_fallback(prompt, subgrid_image_path)
            step_end_time = datetime.now()
            
            if result:
                points = result.get('points', [])
            else:
                points = []
            
            # Record step in execution report
            self.execution_report['steps'].append({
                'step': 'Round 2 - VLM Subgrid Localization',
                'timestamp_start': step_start_time.isoformat(),
                'timestamp_end': step_end_time.isoformat(),
                'duration_seconds': (step_end_time - step_start_time).total_seconds(),
                'parameters': {
                    'subgrid_size': f"{self.subgrid_size}×{self.subgrid_size}",
                    'parent_grid': self.subgrid_metadata.get('parent_grid'),
                    'cell_size': f"{self.subgrid_metadata['cell_width']}×{self.subgrid_metadata['cell_height']} pixels"
                },
                'vlm_response': result,
                'detected_points': points,
                'instruction': instruction
            })
            
        except Exception as e:
            step_end_time = datetime.now()
            print(f"Failed to call VLM or parse response: {e}")
            points = []
            
            # Record error in execution report
            self.execution_report['steps'].append({
                'step': 'Round 2 - VLM Subgrid Localization',
                'timestamp_start': step_start_time.isoformat(),
                'timestamp_end': step_end_time.isoformat(),
                'duration_seconds': (step_end_time - step_start_time).total_seconds(),
                'error': str(e),
                'instruction': instruction
            })
        
        return points
    
    def grid_to_pixel(self, large_grid_row: int, large_grid_col: int, 
                     subgrid_row: int = None, subgrid_col: int = None) -> Dict:
        """将网格坐标转换为像素坐标（支持两轮定位）"""
        if not self.large_grid_metadata:
            raise ValueError("Large grid metadata not initialized.")
        
        # 使用metadata中的网格尺寸计算大格子的起始像素坐标
        grid_width = self.large_grid_metadata['grid_width']
        grid_height = self.large_grid_metadata['grid_height']
        
        large_x = large_grid_col * grid_width
        large_y = large_grid_row * grid_height
        
        if subgrid_row is not None and subgrid_col is not None:
            # 第二轮：在大格子内的九宫格坐标
            if not self.subgrid_metadata:
                raise ValueError("Subgrid metadata not initialized.")
            
            cell_width = self.subgrid_metadata['cell_width']
            cell_height = self.subgrid_metadata['cell_height']
            
            # 计算小格子在大格子内的相对坐标
            subgrid_x = subgrid_col * cell_width + cell_width // 2
            subgrid_y = subgrid_row * cell_height + cell_height // 2
            
            # 转换为原图的绝对像素坐标
            pixel_x = large_x + subgrid_x
            pixel_y = large_y + subgrid_y
            
            grid_id = f"Large({large_grid_row},{large_grid_col})_Sub({subgrid_row},{subgrid_col})"
        else:
            # 第一轮：只使用大格子中心
            pixel_x = large_x + grid_width / 2
            pixel_y = large_y + grid_height / 2
            grid_id = f"Large({large_grid_row},{large_grid_col})"
        
        return {
            'grid_id': grid_id,
            'pixel_x': int(pixel_x),
            'pixel_y': int(pixel_y),
            'large_grid': {'row': large_grid_row, 'col': large_grid_col},
            'subgrid': {'row': subgrid_row, 'col': subgrid_col} if subgrid_row is not None else None
        }
    
    def process_task(self, instruction: str, original_image_path: str) -> List[Dict]:
        """处理装配任务 - 两轮定位，支持相邻格子合并"""
        
        task_start_time = datetime.now()
        print(f"\nProcessing: {instruction}")
        
        # Record task start
        self.execution_report['task_start'] = task_start_time.isoformat()
        self.execution_report['instruction'] = instruction
        
        # 第一轮：识别大格子
        print("\n[Round 1] Identifying large grid cell...")
        step_start_time = datetime.now()
        large_grid_image_path = self.large_grid_metadata['grid_image_path']
        large_grid_points = self.localize_with_vlm_round1(instruction, large_grid_image_path)
        
        if not large_grid_points:
            print("  ❌ No large grid cells identified in Round 1")
            self.execution_report['task_end'] = datetime.now().isoformat()
            return []
        
        # 查找高置信度的格子组（相邻的会被合并）
        confidence_threshold = 0.7
        grid_groups = self.find_high_confidence_groups(large_grid_points, confidence_threshold)
        
        if not grid_groups:
            # 如果没有高置信度的，使用置信度最高的单个格子
            best_large_grid = max(large_grid_points, key=lambda x: x.get('confidence', 0))
            grid_groups = [[best_large_grid]]
        
        # 选择置信度最高的组（如果合并了多个格子，使用平均置信度）
        best_group = max(grid_groups, key=lambda g: sum(c.get('confidence', 0) for c in g) / len(g))
        
        # 记录合并信息
        if len(best_group) > 1:
            print(f"  ✓ Round 1: Merged {len(best_group)} adjacent high-confidence grids")
            for cell in best_group:
                print(f"    - Grid ({cell['grid_row']}, {cell['grid_col']}), Confidence: {cell['confidence']:.2f}")
        else:
            cell = best_group[0]
            print(f"  ✓ Round 1 result: Large grid ({cell['grid_row']}, {cell['grid_col']}), Confidence: {cell['confidence']:.2f}")
        
        # 裁剪合并的格子区域
        if len(best_group) > 1:
            cropped_path = self.crop_merged_grids(original_image_path, best_group)
            # 使用第一个格子作为主要参考（用于后续的坐标转换）
            main_cell = best_group[0]
        else:
            main_cell = best_group[0]
            cropped_path = self.crop_large_grid(original_image_path, main_cell['grid_row'], main_cell['grid_col'])
        
        large_grid_row = main_cell['grid_row']
        large_grid_col = main_cell['grid_col']
        large_grid_confidence = sum(c.get('confidence', 0) for c in best_group) / len(best_group)
        
        step_end_time = datetime.now()
        self.execution_report['steps'].append({
            'step': 'Round 1 - Grid Selection and Merging',
            'timestamp_start': step_start_time.isoformat(),
            'timestamp_end': step_end_time.isoformat(),
            'duration_seconds': (step_end_time - step_start_time).total_seconds(),
            'selected_cells': [{'row': c['grid_row'], 'col': c['grid_col'], 'confidence': c['confidence']} for c in best_group],
            'merged': len(best_group) > 1,
            'average_confidence': large_grid_confidence
        })
        
        # 第二轮：在大格子内创建九宫格
        print("\n[Round 2] Creating subgrid and identifying precise location...")
        step_start_time = datetime.now()
        self.create_subgrid(cropped_path, large_grid_row, large_grid_col)
        step_end_time = datetime.now()
        self.execution_report['steps'].append({
            'step': 'Round 2 - Subgrid Creation',
            'timestamp_start': step_start_time.isoformat(),
            'timestamp_end': step_end_time.isoformat(),
            'duration_seconds': (step_end_time - step_start_time).total_seconds(),
            'parent_grid': {'row': large_grid_row, 'col': large_grid_col},
            'subgrid_size': f"{self.subgrid_size}×{self.subgrid_size}"
        })
        
        # 第二轮：在九宫格中识别小格子
        subgrid_image_path = self.subgrid_metadata['subgrid_image_path']
        subgrid_points = self.localize_with_vlm_round2(instruction, subgrid_image_path)
        
        if not subgrid_points:
            print("  ❌ No subgrid cells identified in Round 2, using large grid center")
            # 如果第二轮失败，使用大格子中心
            pixel_coords = self.grid_to_pixel(large_grid_row, large_grid_col)
            result = {
                **pixel_coords,
                'confidence': large_grid_confidence * 0.5,  # 降低置信度
                'instruction': instruction,
                'round': 1,
                'merged_grids': len(best_group) > 1,
                'merged_grid_cells': [{'row': c['grid_row'], 'col': c['grid_col']} for c in best_group] if len(best_group) > 1 else None
            }
            self.execution_report['task_end'] = datetime.now().isoformat()
            return [result]
        
        # 查找高置信度的子格子组（相邻的会被合并）
        subgrid_groups = self.find_high_confidence_groups(
            [{'grid_row': p['subgrid_row'], 'grid_col': p['subgrid_col'], 'confidence': p['confidence']} 
             for p in subgrid_points], 
            confidence_threshold
        )
        
        if not subgrid_groups:
            # 如果没有高置信度的，使用置信度最高的单个格子
            best_subgrid = max(subgrid_points, key=lambda x: x.get('confidence', 0))
            subgrid_groups = [[{'grid_row': best_subgrid['subgrid_row'], 'grid_col': best_subgrid['subgrid_col'], 'confidence': best_subgrid['confidence']}]]
        
        # 选择置信度最高的组
        best_subgroup = max(subgrid_groups, key=lambda g: sum(c.get('confidence', 0) for c in g) / len(g))
        
        # 记录合并信息
        if len(best_subgroup) > 1:
            print(f"  ✓ Round 2: Merged {len(best_subgroup)} adjacent high-confidence subgrids")
            for cell in best_subgroup:
                print(f"    - Subgrid ({cell['grid_row']}, {cell['grid_col']}), Confidence: {cell['confidence']:.2f}")
        else:
            cell = best_subgroup[0]
            print(f"  ✓ Round 2 result: Subgrid ({cell['grid_row']}, {cell['grid_col']}), Confidence: {cell['confidence']:.2f}")
        
        # 计算合并区域的中心点（如果合并了多个 subgrid）
        if len(best_subgroup) > 1:
            # 计算合并区域的中心
            avg_row = sum(c['grid_row'] for c in best_subgroup) / len(best_subgroup)
            avg_col = sum(c['grid_col'] for c in best_subgroup) / len(best_subgroup)
            subgrid_row = int(round(avg_row))
            subgrid_col = int(round(avg_col))
        else:
            main_subcell = best_subgroup[0]
            subgrid_row = main_subcell['grid_row']
            subgrid_col = main_subcell['grid_col']
        
        subgrid_confidence = sum(c.get('confidence', 0) for c in best_subgroup) / len(best_subgroup)
        
        step_start_time = datetime.now()
        # 计算最终像素坐标
        pixel_coords = self.grid_to_pixel(large_grid_row, large_grid_col, subgrid_row, subgrid_col)
        
        # 综合置信度
        combined_confidence = (large_grid_confidence + subgrid_confidence) / 2
        
        result = {
            **pixel_coords,
            'confidence': combined_confidence,
            'large_grid_confidence': large_grid_confidence,
            'subgrid_confidence': subgrid_confidence,
            'instruction': instruction,
            'round': 2,
            'merged_large_grids': len(best_group) > 1,
            'merged_large_grid_cells': [{'row': c['grid_row'], 'col': c['grid_col']} for c in best_group] if len(best_group) > 1 else None,
            'merged_subgrids': len(best_subgroup) > 1,
            'merged_subgrid_cells': [{'row': c['grid_row'], 'col': c['grid_col']} for c in best_subgroup] if len(best_subgroup) > 1 else None
        }
        
        step_end_time = datetime.now()
        self.execution_report['steps'].append({
            'step': 'Round 2 - Subgrid Selection and Merging',
            'timestamp_start': step_start_time.isoformat(),
            'timestamp_end': step_end_time.isoformat(),
            'duration_seconds': (step_end_time - step_start_time).total_seconds(),
            'selected_subgrids': [{'row': c['grid_row'], 'col': c['grid_col'], 'confidence': c['confidence']} for c in best_subgroup],
            'merged': len(best_subgroup) > 1,
            'average_confidence': subgrid_confidence
        })
        
        print(f"  ✓ Final result: Pixel ({result['pixel_x']}, {result['pixel_y']}), Combined Conf: {combined_confidence:.2f}")
        
        self.execution_report['task_end'] = datetime.now().isoformat()
        self.execution_report['total_duration_seconds'] = (datetime.fromisoformat(self.execution_report['task_end']) - datetime.fromisoformat(self.execution_report['task_start'])).total_seconds()
        
        return [result]
    
    def _encode_image(self, image_path: Union[str, Path]) -> tuple:
        """Encode image to base64 and detect media type."""
        image_path = Path(image_path)
        with open(image_path, "rb") as f:
            image_data = base64.b64encode(f.read()).decode('utf-8')
        
        # Detect media type from file extension
        ext = image_path.suffix.lower()
        if ext in ['.jpg', '.jpeg']:
            media_type = 'image/jpeg'
        elif ext == '.png':
            media_type = 'image/png'
        elif ext == '.gif':
            media_type = 'image/gif'
        elif ext == '.webp':
            media_type = 'image/webp'
        else:
            media_type = 'image/jpeg'  # default
        
        return image_data, media_type
    
    def _call_api_with_fallback(self, prompt: str, image_path: Union[str, Path]) -> Optional[Dict]:
        """
        Call API with automatic fallback: try Claude first, then GPT if Claude fails.
        
        Args:
            prompt: Text prompt
            image_path: Path to image file
        
        Returns:
            Parsed JSON response as dict, or None if both APIs failed.
        """
        # Try Claude first (primary)
        if self.claude_api_key:
            response_text = self._call_claude_api(prompt, image_path)
            if response_text:
                result = self._parse_json_response(response_text)
                if result:
                    return result
                else:
                    print("  ⚠ Claude API response parsing failed, falling back to GPT...")
        else:
            print("  ⚠ Claude API key not configured, using GPT...")
        
        # Fallback to GPT
        if self.gpt_api_key:
            response_text = self._call_gpt_api(prompt, image_path)
            if response_text:
                result = self._parse_json_response(response_text)
                if result:
                    return result
                else:
                    print("  ⚠ GPT API response parsing also failed")
        else:
            print("  ⚠ GPT API key not configured, cannot proceed")
        
        return None
    
    def _call_claude_api(self, prompt: str, image_path: Union[str, Path]) -> Optional[str]:
        """Call Claude API with image and text prompt."""
        try:
            if not self.claude_api_key:
                return None
            
            image_data, media_type = self._encode_image(image_path)
            
            # Build messages for Claude API
            messages = [{
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": image_data
                        }
                    },
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }]
            
            payload = {
                "model": self.claude_model,
                "messages": messages,
                "max_tokens": self.claude_max_tokens,
                "temperature": self.claude_temperature,
                "system": "You must respond with valid JSON only. Do not include any markdown formatting, code blocks, or additional text. Return only the raw JSON object."
            }
            
            headers = {
                "x-api-key": self.claude_api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json"
            }
            
            response = requests.post(
                f"{self.claude_base_url}/messages",
                headers=headers,
                json=payload,
                timeout=self.claude_timeout
            )
            
            response.raise_for_status()
            result = response.json()
            
            if "content" in result and len(result["content"]) > 0:
                return result["content"][0]["text"]
            else:
                return None
                
        except Exception as e:
            print(f"  ⚠ Claude API call failed: {e}")
            return None
    
    def _call_gpt_api(self, prompt: str, image_path: Union[str, Path]) -> Optional[str]:
        """Call GPT API (GPT-4o with vision) with image and text prompt."""
        try:
            if not self.gpt_api_key:
                return None
            
            image_data, media_type = self._encode_image(image_path)
            
            # GPT-4o vision uses different format
            messages = [
                {
                    "role": "system",
                    "content": "You must respond with valid JSON only. Do not include any markdown formatting, code blocks, or additional text. Return only the raw JSON object."
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{media_type};base64,{image_data}"
                            }
                        },
                        {
                            "type": "text",
                            "text": prompt
                        }
                    ]
                }
            ]
            
            payload = {
                "model": self.gpt_model,
                "messages": messages,
                "max_tokens": self.gpt_max_tokens,
                "temperature": self.gpt_temperature
            }
            
            headers = {
                "Authorization": f"Bearer {self.gpt_api_key}",
                "Content-Type": "application/json"
            }
            
            response = requests.post(
                f"{self.gpt_base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=self.gpt_timeout
            )
            
            response.raise_for_status()
            result = response.json()
            
            if "choices" in result and len(result["choices"]) > 0:
                return result["choices"][0]["message"]["content"]
            else:
                return None
                
        except Exception as e:
            print(f"  ⚠ GPT API call failed: {e}")
            return None
    
    def _parse_json_response(self, text: str) -> Optional[Dict]:
        """
        Parse API response JSON with robust error handling.
        Handles both plain JSON and JSON wrapped in markdown code blocks.
        """
        try:
            # First, try to extract JSON from markdown code blocks if present
            cleaned_text = text
            if "```json" in text:
                # Extract content between ```json and ```
                start_marker = text.find("```json") + 7
                end_marker = text.find("```", start_marker)
                if end_marker > start_marker:
                    cleaned_text = text[start_marker:end_marker].strip()
            elif "```" in text:
                # Extract content between ``` and ```
                start_marker = text.find("```") + 3
                end_marker = text.find("```", start_marker)
                if end_marker > start_marker:
                    cleaned_text = text[start_marker:end_marker].strip()
            
            # Extract JSON using simple method
            start = cleaned_text.find('{')
            end = cleaned_text.rfind('}') + 1
            if start < 0 or end <= start:
                # Try to fix truncated JSON by appending missing closing brackets/braces
                if cleaned_text.count('{') > cleaned_text.count('}'):
                    cleaned_text += '}' * (cleaned_text.count('{') - cleaned_text.count('}'))
                if cleaned_text.count('[') > cleaned_text.count(']'):
                    cleaned_text += ']' * (cleaned_text.count('[') - cleaned_text.count(']'))
                
                start = cleaned_text.find('{')
                end = cleaned_text.rfind('}') + 1
                if start < 0 or end <= start:
                    return None
            
            data = json.loads(cleaned_text[start:end])
            return data
            
        except Exception as e:
            # Save problematic response for debugging
            debug_file = self.debug_output_dir / f'{self.timestamp}_json_parse_error.txt'
            with open(debug_file, 'w', encoding='utf-8') as f:
                f.write(f"Original response:\n{text}\n\nError: {e}\n")
            print(f"  ⚠ JSON parsing failed, saved to: {debug_file}")
            return None
    
    def visualize_results(self, results: List[Dict], original_image_path: str = None) -> str:
        """在网格图像上标记结果"""
        # 使用原始图像或第一轮网格图像
        if original_image_path and Path(original_image_path).exists():
            grid_image = cv2.imread(original_image_path)
        elif self.large_grid_metadata:
            grid_image = cv2.imread(self.large_grid_metadata['grid_image_path'])
        else:
            raise ValueError("No image available for visualization")
        
        for i, result in enumerate(results, 1):
            px, py = result['pixel_x'], result['pixel_y']
            confidence = result['confidence']
            
            # 绘制定位点（使用更细的线条）
            cv2.circle(grid_image, (px, py), 15, (0, 0, 255), 2)
            cv2.circle(grid_image, (px, py), 5, (0, 0, 255), -1)
            
            # 绘制标签（使用更细的字体）
            label = f"P{i} {confidence:.2f}"
            if result.get('round') == 2:
                label += " (R2)"
            cv2.putText(grid_image, label, (px + 20, py - 15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
        result_image_path = self.debug_output_dir / f'{self.timestamp}_result_visualization.jpg'
        cv2.imwrite(str(result_image_path), grid_image)
        
        return str(result_image_path)
    
    def generate_detailed_report(self) -> Dict:
        """生成详细的执行报告"""
        report = {
            'execution_summary': {
                'timestamp': self.execution_report['timestamp'],
                'task_start': self.execution_report.get('task_start'),
                'task_end': self.execution_report.get('task_end'),
                'total_duration_seconds': self.execution_report.get('total_duration_seconds'),
                'instruction': self.execution_report.get('instruction'),
                'total_steps': len(self.execution_report['steps'])
            },
            'system_configuration': {
                'large_grid_count': self.large_grid_count,
                'subgrid_size': self.subgrid_size,
                'large_grid_metadata': self.large_grid_metadata,
                'subgrid_metadata': self.subgrid_metadata
            },
            'detailed_steps': self.execution_report['steps']
        }
        
        return report
    
    def save_detailed_report(self, report: Dict = None) -> str:
        """保存详细报告到文件"""
        if report is None:
            report = self.generate_detailed_report()
        
        report_path = self.debug_output_dir / f'{self.timestamp}_detailed_report.json'
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        return str(report_path)


def main():
    """主程序 - 交互式测试"""
    
    print("=" * 80)
    print("Grid-Based Assembly Point Localization with Claude Vision")
    print("=" * 80)
    
    # 获取图像路径：从 frame_results 最新文件夹中读取 jpg 文件
    current_dir = Path(__file__).parent
    frame_results_path = current_dir / "data" / "Layer2STD" / "frame_results"
    
    image_path = None
    
    # 查找最新的文件夹（排除 debug 文件夹）
    if frame_results_path.exists():
        folders = [
            f for f in frame_results_path.iterdir() 
            if f.is_dir() and f.name != "debug"
        ]
        
        if folders:
            # 按修改时间排序，获取最新的文件夹
            folders.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            latest_folder = folders[0]
            
            # 在该文件夹中查找 jpg 文件
            jpg_files = list(latest_folder.glob("*.jpg")) + list(latest_folder.glob("*.JPG"))
            
            if jpg_files:
                # 如果有多个 jpg 文件，选择第一个（或可以按名称排序选择最新的）
                image_path = sorted(jpg_files)[0]
                print(f"✓ Found image in latest frame_results folder: {latest_folder.name}")
            else:
                print(f"⚠ No JPG files found in latest folder: {latest_folder}")
        else:
            print(f"⚠ No folders found in frame_results: {frame_results_path}")
    else:
        print(f"⚠ frame_results path does not exist: {frame_results_path}")
    
    # 如果没找到，回退到原来的逻辑
    if image_path is None or not image_path.exists():
        print("⚠ Falling back to test.jpg in current directory...")
        image_path = current_dir / "test.jpg"
        
        if not image_path.exists():
            for alt_name in ["test.JPG", "test.jpeg", "test.png"]:
                alt_path = current_dir / alt_name
                if alt_path.exists():
                    image_path = alt_path
                    break
    
    if not image_path or not image_path.exists():
        print(f"❌ Image not found: {image_path}")
        return
    
    print(f"✓ Image loaded: {image_path}")
    
    # 设置输出目录
    try:
        config_path = current_dir / "data" / "configs" / "system.json"
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        output_dir_str = config["paths"]["execution"]["localization_results"]
        if not os.path.isabs(output_dir_str):
            output_dir = current_dir.parent / output_dir_str
        else:
            output_dir = Path(output_dir_str)
        # 使用带时间戳的子文件夹
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        debug_output_dir = output_dir / f"{timestamp}_grid_localization"
    except Exception:
        # 使用带时间戳的子文件夹
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        debug_output_dir = current_dir / "data" / "Layer3SVA" / "localization_results" / f"{timestamp}_grid_localization"
    
    # 初始化系统（使用6x6网格，网格大小将根据图片尺寸自动计算）
    system = GridBasedLocalizationSystem(large_grid_count=6, debug_output_dir=str(debug_output_dir))
    
    # 预处理图像（第一轮：基于图片尺寸平均分创建大网格并标注编号）
    print("\n[Step 1] Image Preprocessing - Round 1: Large Grid")
    system.preprocess_image(str(image_path))
    
    # 输入指令
    print("\n[Step 2] Assembly Task Input")
    instruction = input("\n请输入装配指令: ").strip()
    
    if not instruction:
        print("\n❌ No instruction provided")
        return
    
    # 处理任务（两轮定位）
    all_results = system.process_task(instruction, str(image_path))
    
    if not all_results:
        print("\n❌ No results")
        return
    
    # 保存结果
    print("\n[Step 3] Save Results")
    result_file = system.debug_output_dir / f'{system.timestamp}_localization_results.json'
    with open(result_file, 'w') as f:
        json.dump({
            'large_grid_metadata': system.large_grid_metadata,
            'subgrid_metadata': system.subgrid_metadata,
            'results': all_results
        }, f, indent=2)
    
    print(f"✓ Results saved to: {result_file}")
    
    # 生成并保存详细报告
    print("\n[Step 4] Generate Detailed Report")
    detailed_report = system.generate_detailed_report()
    report_path = system.save_detailed_report(detailed_report)
    print(f"✓ Detailed report saved to: {report_path}")
    
    # 可视化
    print("\n[Step 5] Visualization")
    vis_path = system.visualize_results(all_results, str(image_path))
    print(f"✓ Visualization saved to: {vis_path}")
    
    print("\n" + "=" * 80)
    print(f"Total points localized: {len(all_results)}")
    print("=" * 80)


if __name__ == "__main__":
    main()