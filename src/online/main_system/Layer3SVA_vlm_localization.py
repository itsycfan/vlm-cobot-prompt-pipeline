"""
Layer3SVA VLM Localization: Grid-based VLM localization system using Claude/GPT Vision for two-round assembly point detection.
"""

import json
import os
import base64
import requests
import cv2
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Union, Any

try:
    import importlib
    _prompt_module = importlib.import_module('Layer3SVA_prompt_localization')
    build_round1_localization_prompt = _prompt_module.build_round1_localization_prompt
    build_round2_localization_prompt = _prompt_module.build_round2_localization_prompt
except ImportError:
    build_round1_localization_prompt = None
    build_round2_localization_prompt = None


class GridBasedLocalizationSystem:
    """Grid-based VLM localization system with two-round detection."""
    
    def __init__(self, large_grid_count: int = 6, debug_output_dir: str = None):
        self.large_grid_count = large_grid_count
        self.subgrid_size = 3
        self.large_grid_metadata = None
        self.subgrid_metadata = None
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.execution_report = {'timestamp': self.timestamp, 'steps': []}
        
        project_root = Path(__file__).resolve().parent.parent.parent
        
        # Load API configurations
        config = None
        try:
            import importlib
            config = importlib.import_module('infra_config').get_config()
        except Exception:
            pass
        
        def _get_config_value(key: str, default: Any) -> Any:
            return config.get(key, default) if config else default
        
        # Claude configuration (primary)
        self.claude_model = _get_config_value("vlm.model", "claude-sonnet-4-5-20250929")
        self.claude_api_key = _get_config_value("vlm.api_key", "")
        self.claude_base_url = _get_config_value("vlm.base_url", "https://api.anthropic.com/v1")
        self.claude_temperature = _get_config_value("vlm.temperature", 0.1)
        self.claude_max_tokens = _get_config_value("vlm.max_tokens", 4096)
        self.claude_timeout = _get_config_value("vlm.timeout", 30)
        
        # GPT configuration (fallback)
        self.gpt_model = _get_config_value("llm.model", "gpt-4o")
        self.gpt_api_key = _get_config_value("llm.api_key", "")
        self.gpt_base_url = _get_config_value("llm.base_url", "https://api.openai.com/v1")
        self.gpt_temperature = _get_config_value("llm.temperature", 0.7)
        self.gpt_max_tokens = _get_config_value("llm.max_tokens", 2000)
        self.gpt_timeout = _get_config_value("llm.timeout", 30)
        
        # Setup debug output directory
        if debug_output_dir:
            self.debug_output_dir = Path(debug_output_dir)
        else:
            self.debug_output_dir = project_root / "data" / "Layer3SVA" / "localization_results" / f"{self.timestamp}_grid_localization"
        self.debug_output_dir.mkdir(parents=True, exist_ok=True)
    
    def preprocess_image(self, image_path: str) -> Dict:
        """Create large grid overlay on image with numbered cells."""
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")
        
        h, w = image.shape[:2]
        grid_image = image.copy()
        num_cols = num_rows = self.large_grid_count
        grid_width = w / num_cols
        grid_height = h / num_rows
        
        # Draw grid lines
        for col in range(num_cols + 1):
            cv2.line(grid_image, (int(col * grid_width), 0), (int(col * grid_width), h), (0, 255, 0), 2)
        for row in range(num_rows + 1):
            cv2.line(grid_image, (0, int(row * grid_height)), (w, int(row * grid_height)), (0, 255, 0), 2)
        
        # Label each grid cell with number
        grid_id = 0
        for row_idx in range(num_rows):
            for col_idx in range(num_cols):
                center_x = int((col_idx + 0.5) * grid_width)
                center_y = int((row_idx + 0.5) * grid_height)
                text = str(grid_id)
                font = cv2.FONT_HERSHEY_SIMPLEX
                (text_width, text_height), _ = cv2.getTextSize(text, font, 0.7, 2)
                cv2.putText(grid_image, text, (center_x - text_width // 2, center_y + text_height // 2),
                           font, 0.7, (0, 255, 0), 2)
                grid_id += 1
        
        # Save grid image and metadata
        grid_image_path = self.debug_output_dir / f'{self.timestamp}_round1_large_grid_image.jpg'
        cv2.imwrite(str(grid_image_path), grid_image)
        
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
        
        with open(self.debug_output_dir / f'{self.timestamp}_round1_large_grid_metadata.json', 'w') as f:
            json.dump(self.large_grid_metadata, f, indent=2)
        
        print(f"✓ Round 1: Large grid preprocessed: {num_cols}×{num_rows} cells")
        print(f"  Grid size: {grid_width:.1f}×{grid_height:.1f} pixels")
        
        return self.large_grid_metadata
    
    def crop_large_grid(self, image_path: str, grid_row: int, grid_col: int) -> str:
        """Crop specified large grid cell from image."""
        if not self.large_grid_metadata:
            raise ValueError("Large grid metadata not initialized")
        
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")
        
        grid_width = self.large_grid_metadata['grid_width']
        grid_height = self.large_grid_metadata['grid_height']
        x1, y1 = int(grid_col * grid_width), int(grid_row * grid_height)
        x2, y2 = int((grid_col + 1) * grid_width), int((grid_row + 1) * grid_height)
        
        cropped = image[y1:y2, x1:x2]
        cropped_path = self.debug_output_dir / f'{self.timestamp}_round2_cropped_grid_{grid_row}_{grid_col}.jpg'
        cv2.imwrite(str(cropped_path), cropped)
        
        return str(cropped_path)
    
    def crop_merged_grids(self, image_path: str, grid_cells: List[Dict]) -> str:
        """Crop merged region containing multiple grid cells."""
        if not self.large_grid_metadata:
            raise ValueError("Large grid metadata not initialized")
        
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")
        
        grid_width = self.large_grid_metadata['grid_width']
        grid_height = self.large_grid_metadata['grid_height']
        
        min_col = min(cell['grid_col'] for cell in grid_cells)
        max_col = max(cell['grid_col'] for cell in grid_cells)
        min_row = min(cell['grid_row'] for cell in grid_cells)
        max_row = max(cell['grid_row'] for cell in grid_cells)
        
        x1, y1 = int(min_col * grid_width), int(min_row * grid_height)
        x2, y2 = int((max_col + 1) * grid_width), int((max_row + 1) * grid_height)
        
        cropped = image[y1:y2, x1:x2]
        cells_str = "_".join([f"{c['grid_row']}_{c['grid_col']}" for c in grid_cells])
        cropped_path = self.debug_output_dir / f'{self.timestamp}_round2_cropped_merged_{cells_str}.jpg'
        cv2.imwrite(str(cropped_path), cropped)
        
        return str(cropped_path)
    
    def are_adjacent(self, cell1: Dict, cell2: Dict) -> bool:
        """Check if two grid cells are adjacent (horizontally or vertically)."""
        row1, col1 = cell1['grid_row'], cell1['grid_col']
        row2, col2 = cell2['grid_row'], cell2['grid_col']
        return (row1 == row2 and abs(col1 - col2) == 1) or (col1 == col2 and abs(row1 - row2) == 1)
    
    def find_high_confidence_groups(self, points: List[Dict], confidence_threshold: float = 0.7) -> List[List[Dict]]:
        """Find high-confidence grid cell groups, merging adjacent cells."""
        high_conf_points = [p for p in points if p.get('confidence', 0) >= confidence_threshold]
        
        if not high_conf_points:
            return [[max(points, key=lambda x: x.get('confidence', 0))]] if points else []
        
        high_conf_points.sort(key=lambda x: x.get('confidence', 0), reverse=True)
        
        groups = []
        used = set()
        
        for point in high_conf_points:
            if (point['grid_row'], point['grid_col']) in used:
                continue
            
            group = [point]
            used.add((point['grid_row'], point['grid_col']))
            
            # Find adjacent high-confidence cells
            for other_point in high_conf_points:
                if (other_point['grid_row'], other_point['grid_col']) in used:
                    continue
                if self.are_adjacent(point, other_point):
                    group.append(other_point)
                    used.add((other_point['grid_row'], other_point['grid_col']))
            
            groups.append(group)
        
        return groups
    
    def create_subgrid(self, cropped_image_path: str, grid_row: int, grid_col: int) -> Dict:
        """Create 3x3 subgrid on cropped image with numbered cells."""
        image = cv2.imread(cropped_image_path)
        if image is None:
            raise ValueError(f"Cannot read image: {cropped_image_path}")
        
        h, w = image.shape[:2]
        subgrid_image = image.copy()
        subgrid_cell_width = w // self.subgrid_size
        subgrid_cell_height = h // self.subgrid_size
        
        # Draw subgrid lines
        for i in range(1, self.subgrid_size):
            cv2.line(subgrid_image, (i * subgrid_cell_width, 0), (i * subgrid_cell_width, h), (255, 0, 0), 2)
            cv2.line(subgrid_image, (0, i * subgrid_cell_height), (w, i * subgrid_cell_height), (255, 0, 0), 2)
        
        # Label each subgrid cell (0-8)
        subgrid_id = 0
        for sub_row in range(self.subgrid_size):
            for sub_col in range(self.subgrid_size):
                center_x = sub_col * subgrid_cell_width + subgrid_cell_width // 2
                center_y = sub_row * subgrid_cell_height + subgrid_cell_height // 2
                text = str(subgrid_id)
                font = cv2.FONT_HERSHEY_SIMPLEX
                (text_width, text_height), _ = cv2.getTextSize(text, font, 0.6, 2)
                cv2.putText(subgrid_image, text, (center_x - text_width // 2, center_y + text_height // 2),
                           font, 0.6, (255, 0, 0), 2)
                subgrid_id += 1
        
        # Save subgrid image and metadata
        subgrid_image_path = self.debug_output_dir / f'{self.timestamp}_round2_subgrid_{grid_row}_{grid_col}.jpg'
        cv2.imwrite(str(subgrid_image_path), subgrid_image)
        
        self.subgrid_metadata = {
            'parent_grid': {'row': grid_row, 'col': grid_col},
            'subgrid_size': self.subgrid_size,
            'cell_width': subgrid_cell_width,
            'cell_height': subgrid_cell_height,
            'image_width': w,
            'image_height': h,
            'subgrid_image_path': str(subgrid_image_path)
        }
        
        with open(self.debug_output_dir / f'{self.timestamp}_round2_subgrid_metadata_{grid_row}_{grid_col}.json', 'w') as f:
            json.dump(self.subgrid_metadata, f, indent=2)
        
        print(f"✓ Round 2: Subgrid created: {self.subgrid_size}×{self.subgrid_size} cells")
        
        return self.subgrid_metadata
    
    def localize_with_vlm_round1(self, instruction: str, grid_image_path: str) -> List[Dict]:
        """Round 1: Use VLM to identify large grid cells."""
        if not self.large_grid_metadata:
            raise ValueError("Large grid metadata not initialized")
        
        step_start_time = datetime.now()
        
        if not build_round1_localization_prompt:
            raise ValueError("Failed to import build_round1_localization_prompt")
        prompt = build_round1_localization_prompt(instruction, self.large_grid_metadata)
        
        try:
            result = self._call_api_with_fallback(prompt, grid_image_path)
            points = result.get('points', []) if result else []
            
            step_end_time = datetime.now()
            self.execution_report['steps'].append({
                'step': 'Round 1 - VLM Large Grid Localization',
                'timestamp_start': step_start_time.isoformat(),
                'timestamp_end': step_end_time.isoformat(),
                'duration_seconds': (step_end_time - step_start_time).total_seconds(),
                'parameters': {
                    'grid_size': f"{self.large_grid_metadata['cols']}×{self.large_grid_metadata['rows']}",
                    'grid_cell_size': f"{self.large_grid_metadata['grid_width']:.0f}×{self.large_grid_metadata['grid_height']:.0f} pixels"
                },
                'vlm_response': result,
                'detected_points': points,
                'instruction': instruction
            })
        except Exception as e:
            step_end_time = datetime.now()
            print(f"Failed to call VLM or parse response: {e}")
            points = []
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
        """Round 2: Use VLM to identify subgrid cells."""
        if not self.subgrid_metadata:
            raise ValueError("Subgrid metadata not initialized")
        
        step_start_time = datetime.now()
        
        if not build_round2_localization_prompt:
            raise ValueError("Failed to import build_round2_localization_prompt")
        prompt = build_round2_localization_prompt(instruction, self.subgrid_size)
        
        try:
            result = self._call_api_with_fallback(prompt, subgrid_image_path)
            points = result.get('points', []) if result else []
            
            step_end_time = datetime.now()
            self.execution_report['steps'].append({
                'step': 'Round 2 - VLM Subgrid Localization',
                'timestamp_start': step_start_time.isoformat(),
                'timestamp_end': step_end_time.isoformat(),
                'duration_seconds': (step_end_time - step_start_time).total_seconds(),
                'parameters': {
                    'subgrid_size': f"{self.subgrid_size}×{self.subgrid_size}",
                    'parent_grid': self.subgrid_metadata.get('parent_grid')
                },
                'vlm_response': result,
                'detected_points': points,
                'instruction': instruction
            })
        except Exception as e:
            step_end_time = datetime.now()
            print(f"Failed to call VLM or parse response: {e}")
            points = []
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
        """Convert grid coordinates to pixel coordinates."""
        if not self.large_grid_metadata:
            raise ValueError("Large grid metadata not initialized")
        
        grid_width = self.large_grid_metadata['grid_width']
        grid_height = self.large_grid_metadata['grid_height']
        large_x = large_grid_col * grid_width
        large_y = large_grid_row * grid_height
        
        if subgrid_row is not None and subgrid_col is not None:
            if not self.subgrid_metadata:
                raise ValueError("Subgrid metadata not initialized")
            
            cell_width = self.subgrid_metadata['cell_width']
            cell_height = self.subgrid_metadata['cell_height']
            subgrid_x = subgrid_col * cell_width + cell_width // 2
            subgrid_y = subgrid_row * cell_height + cell_height // 2
            pixel_x = large_x + subgrid_x
            pixel_y = large_y + subgrid_y
            grid_id = f"Large({large_grid_row},{large_grid_col})_Sub({subgrid_row},{subgrid_col})"
        else:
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
        """Process assembly task with two-round localization, supporting adjacent cell merging."""
        task_start_time = datetime.now()
        print(f"\nProcessing: {instruction}")
        self.execution_report['task_start'] = task_start_time.isoformat()
        self.execution_report['instruction'] = instruction
        
        # Round 1: Identify large grid cells
        print("\n[Round 1] Identifying large grid cell...")
        step_start_time = datetime.now()
        large_grid_points = self.localize_with_vlm_round1(instruction, self.large_grid_metadata['grid_image_path'])
        
        if not large_grid_points:
            print("  ❌ No large grid cells identified in Round 1")
            self.execution_report['task_end'] = datetime.now().isoformat()
            return []
        
        # Find high-confidence groups (adjacent cells merged)
        confidence_threshold = 0.7
        grid_groups = self.find_high_confidence_groups(large_grid_points, confidence_threshold)
        if not grid_groups:
            grid_groups = [[max(large_grid_points, key=lambda x: x.get('confidence', 0))]]
        
        best_group = max(grid_groups, key=lambda g: sum(c.get('confidence', 0) for c in g) / len(g))
        
        if len(best_group) > 1:
            print(f"  ✓ Round 1: Merged {len(best_group)} adjacent grids")
            for cell in best_group:
                print(f"    - Grid ({cell['grid_row']}, {cell['grid_col']}), Conf: {cell['confidence']:.2f}")
        else:
            cell = best_group[0]
            print(f"  ✓ Round 1: Grid ({cell['grid_row']}, {cell['grid_col']}), Conf: {cell['confidence']:.2f}")
        
        # Crop selected region
        main_cell = best_group[0]
        cropped_path = (self.crop_merged_grids(original_image_path, best_group) if len(best_group) > 1
                       else self.crop_large_grid(original_image_path, main_cell['grid_row'], main_cell['grid_col']))
        
        large_grid_row, large_grid_col = main_cell['grid_row'], main_cell['grid_col']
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
        
        # Round 2: Create subgrid and identify precise location
        print("\n[Round 2] Creating subgrid and identifying precise location...")
        step_start_time = datetime.now()
        self.create_subgrid(cropped_path, large_grid_row, large_grid_col)
        step_end_time = datetime.now()
        self.execution_report['steps'].append({
            'step': 'Round 2 - Subgrid Creation',
            'timestamp_start': step_start_time.isoformat(),
            'timestamp_end': step_end_time.isoformat(),
            'duration_seconds': (step_end_time - step_start_time).total_seconds(),
            'parent_grid': {'row': large_grid_row, 'col': large_grid_col}
        })
        
        # Round 2: Identify subgrid cells
        subgrid_points = self.localize_with_vlm_round2(instruction, self.subgrid_metadata['subgrid_image_path'])
        
        if not subgrid_points:
            print("  ❌ No subgrid cells identified, using large grid center")
            pixel_coords = self.grid_to_pixel(large_grid_row, large_grid_col)
            result = {
                **pixel_coords,
                'confidence': large_grid_confidence * 0.5,
                'instruction': instruction,
                'round': 1,
                'merged_grids': len(best_group) > 1,
                'merged_grid_cells': [{'row': c['grid_row'], 'col': c['grid_col']} for c in best_group] if len(best_group) > 1 else None
            }
            self.execution_report['task_end'] = datetime.now().isoformat()
            return [result]
        
        # Find high-confidence subgrid groups
        subgrid_groups = self.find_high_confidence_groups(
            [{'grid_row': p['subgrid_row'], 'grid_col': p['subgrid_col'], 'confidence': p['confidence']} 
             for p in subgrid_points], confidence_threshold)
        
        if not subgrid_groups:
            best_subgrid = max(subgrid_points, key=lambda x: x.get('confidence', 0))
            subgrid_groups = [[{'grid_row': best_subgrid['subgrid_row'], 'grid_col': best_subgrid['subgrid_col'], 
                              'confidence': best_subgrid['confidence']}]]
        
        best_subgroup = max(subgrid_groups, key=lambda g: sum(c.get('confidence', 0) for c in g) / len(g))
        
        if len(best_subgroup) > 1:
            print(f"  ✓ Round 2: Merged {len(best_subgroup)} adjacent subgrids")
            for cell in best_subgroup:
                print(f"    - Subgrid ({cell['grid_row']}, {cell['grid_col']}), Conf: {cell['confidence']:.2f}")
        else:
            cell = best_subgroup[0]
            print(f"  ✓ Round 2: Subgrid ({cell['grid_row']}, {cell['grid_col']}), Conf: {cell['confidence']:.2f}")
        
        # Calculate center of merged region
        if len(best_subgroup) > 1:
            subgrid_row = int(round(sum(c['grid_row'] for c in best_subgroup) / len(best_subgroup)))
            subgrid_col = int(round(sum(c['grid_col'] for c in best_subgroup) / len(best_subgroup)))
        else:
            subgrid_row, subgrid_col = best_subgroup[0]['grid_row'], best_subgroup[0]['grid_col']
        
        subgrid_confidence = sum(c.get('confidence', 0) for c in best_subgroup) / len(best_subgroup)
        pixel_coords = self.grid_to_pixel(large_grid_row, large_grid_col, subgrid_row, subgrid_col)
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
        
        step_start_time = datetime.now()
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
        
        print(f"  ✓ Final: Pixel ({result['pixel_x']}, {result['pixel_y']}), Conf: {combined_confidence:.2f}")
        
        self.execution_report['task_end'] = datetime.now().isoformat()
        self.execution_report['total_duration_seconds'] = (
            datetime.fromisoformat(self.execution_report['task_end']) - 
            datetime.fromisoformat(self.execution_report['task_start'])
        ).total_seconds()
        
        return [result]
    
    def _encode_image(self, image_path: Union[str, Path]) -> tuple:
        """Encode image to base64 and detect media type."""
        image_path = Path(image_path)
        with open(image_path, "rb") as f:
            image_data = base64.b64encode(f.read()).decode('utf-8')
        
        ext = image_path.suffix.lower()
        media_types = {'.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.png': 'image/png', 
                      '.gif': 'image/gif', '.webp': 'image/webp'}
        media_type = media_types.get(ext, 'image/jpeg')
        
        return image_data, media_type
    
    def _call_api_with_fallback(self, prompt: str, image_path: Union[str, Path]) -> Optional[Dict]:
        """Call API with automatic fallback: try Claude first, then GPT if Claude fails."""
        # Try Claude first
        if self.claude_api_key:
            response_text = self._call_claude_api(prompt, image_path)
            if response_text:
                result = self._parse_json_response(response_text)
                if result:
                    return result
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
                print("  ⚠ GPT API response parsing also failed")
        else:
            print("  ⚠ GPT API key not configured")
        
        return None
    
    def _call_claude_api(self, prompt: str, image_path: Union[str, Path]) -> Optional[str]:
        """Call Claude API with image and text prompt."""
        try:
            if not self.claude_api_key:
                return None
            
            image_data, media_type = self._encode_image(image_path)
            
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": image_data}},
                    {"type": "text", "text": prompt}
                ]
            }]
            
            response = requests.post(
                f"{self.claude_base_url}/messages",
                headers={
                    "x-api-key": self.claude_api_key,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json"
                },
                json={
                    "model": self.claude_model,
                    "messages": messages,
                    "max_tokens": self.claude_max_tokens,
                    "temperature": self.claude_temperature,
                    "system": "You must respond with valid JSON only. Do not include any markdown formatting, code blocks, or additional text. Return only the raw JSON object."
                },
                timeout=self.claude_timeout
            )
            
            response.raise_for_status()
            result = response.json()
            return result["content"][0]["text"] if "content" in result and len(result["content"]) > 0 else None
                
        except Exception as e:
            print(f"  ⚠ Claude API call failed: {e}")
            return None
    
    def _call_gpt_api(self, prompt: str, image_path: Union[str, Path]) -> Optional[str]:
        """Call GPT API (GPT-4o with vision) with image and text prompt."""
        try:
            if not self.gpt_api_key:
                return None
            
            image_data, media_type = self._encode_image(image_path)
            
            response = requests.post(
                f"{self.gpt_base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.gpt_api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": self.gpt_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": "You must respond with valid JSON only. Do not include any markdown formatting, code blocks, or additional text. Return only the raw JSON object."
                        },
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{image_data}"}},
                                {"type": "text", "text": prompt}
                            ]
                        }
                    ],
                    "max_tokens": self.gpt_max_tokens,
                    "temperature": self.gpt_temperature
                },
                timeout=self.gpt_timeout
            )
            
            response.raise_for_status()
            result = response.json()
            return result["choices"][0]["message"]["content"] if "choices" in result and len(result["choices"]) > 0 else None
                
        except Exception as e:
            print(f"  ⚠ GPT API call failed: {e}")
            return None
    
    def _parse_json_response(self, text: str) -> Optional[Dict]:
        """Parse API response JSON, handling markdown code blocks and truncated JSON."""
        try:
            # Extract JSON from markdown code blocks if present
            cleaned_text = text
            if "```json" in text:
                start = text.find("```json") + 7
                end = text.find("```", start)
                if end > start:
                    cleaned_text = text[start:end].strip()
            elif "```" in text:
                start = text.find("```") + 3
                end = text.find("```", start)
                if end > start:
                    cleaned_text = text[start:end].strip()
            
            # Extract JSON object
            start = cleaned_text.find('{')
            end = cleaned_text.rfind('}') + 1
            if start < 0 or end <= start:
                # Fix truncated JSON
                if cleaned_text.count('{') > cleaned_text.count('}'):
                    cleaned_text += '}' * (cleaned_text.count('{') - cleaned_text.count('}'))
                if cleaned_text.count('[') > cleaned_text.count(']'):
                    cleaned_text += ']' * (cleaned_text.count('[') - cleaned_text.count(']'))
                start = cleaned_text.find('{')
                end = cleaned_text.rfind('}') + 1
                if start < 0 or end <= start:
                    return None
            
            return json.loads(cleaned_text[start:end])
            
        except Exception as e:
            debug_file = self.debug_output_dir / f'{self.timestamp}_json_parse_error.txt'
            with open(debug_file, 'w', encoding='utf-8') as f:
                f.write(f"Original response:\n{text}\n\nError: {e}\n")
            print(f"  ⚠ JSON parsing failed, saved to: {debug_file}")
            return None
    
    def visualize_results(self, results: List[Dict], original_image_path: str = None) -> str:
        """Visualize localization results on image."""
        if original_image_path and Path(original_image_path).exists():
            grid_image = cv2.imread(original_image_path)
        elif self.large_grid_metadata:
            grid_image = cv2.imread(self.large_grid_metadata['grid_image_path'])
        else:
            raise ValueError("No image available for visualization")
        
        for i, result in enumerate(results, 1):
            px, py = result['pixel_x'], result['pixel_y']
            confidence = result['confidence']
            cv2.circle(grid_image, (px, py), 15, (0, 0, 255), 2)
            cv2.circle(grid_image, (px, py), 5, (0, 0, 255), -1)
            label = f"P{i} {confidence:.2f}"
            if result.get('round') == 2:
                label += " (R2)"
            cv2.putText(grid_image, label, (px + 20, py - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
        result_image_path = self.debug_output_dir / f'{self.timestamp}_result_visualization.jpg'
        cv2.imwrite(str(result_image_path), grid_image)
        return str(result_image_path)
    
    def generate_detailed_report(self) -> Dict:
        """Generate detailed execution report."""
        return {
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
    
    def save_detailed_report(self, report: Dict = None) -> str:
        """Save detailed report to file."""
        if report is None:
            report = self.generate_detailed_report()
        
        report_path = self.debug_output_dir / f'{self.timestamp}_detailed_report.json'
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        return str(report_path)


def main():
    """
    Main function for testing grid-based VLM localization.
    
    Flow:
    1. Find latest image from frame_results or use test image
    2. Initialize localization system
    3. Preprocess image (create large grid)
    4. Get assembly instruction from user
    5. Process task (two-round localization)
    6. Save results and generate reports
    """
    print("=" * 80)
    print("Grid-Based Assembly Point Localization with VLM")
    print("=" * 80)
    
    project_root = Path(__file__).resolve().parent.parent.parent
    frame_results_path = project_root / "data" / "Layer2STD" / "frame_results"
    
    # Find latest image from frame_results
    image_path = None
    if frame_results_path.exists():
        folders = [f for f in frame_results_path.iterdir() if f.is_dir() and f.name != "debug"]
        if folders:
            latest_folder = max(folders, key=lambda x: x.stat().st_mtime)
            jpg_files = list(latest_folder.glob("*.jpg")) + list(latest_folder.glob("*.JPG"))
            if jpg_files:
                image_path = sorted(jpg_files)[0]
                print(f"✓ Found image: {latest_folder.name}/{image_path.name}")
    
    # Fallback to test image
    if not image_path or not image_path.exists():
        current_dir = Path(__file__).resolve().parent
        for alt_name in ["test.jpg", "test.JPG", "test.jpeg", "test.png"]:
            alt_path = current_dir / alt_name
            if alt_path.exists():
                image_path = alt_path
                print(f"✓ Using test image: {alt_name}")
                break
    
    if not image_path or not image_path.exists():
        print(f"❌ Image not found. Please provide an image in frame_results or current directory.")
        return
    
    # Setup output directory
    try:
        config_path = project_root / "data" / "00_configs" / "system.json"
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        output_dir_str = config["paths"]["execution"]["localization_results"]
        output_dir = project_root / output_dir_str if not os.path.isabs(output_dir_str) else Path(output_dir_str)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        debug_output_dir = output_dir / f"{timestamp}_grid_localization"
    except Exception:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        debug_output_dir = project_root / "data" / "Layer3SVA" / "localization_results" / f"{timestamp}_grid_localization"
    
    # Initialize system
    system = GridBasedLocalizationSystem(large_grid_count=6, debug_output_dir=str(debug_output_dir))
    
    # Preprocess image
    print("\n[Step 1] Preprocessing image...")
    system.preprocess_image(str(image_path))
    
    # Get instruction
    print("\n[Step 2] Assembly Task Input")
    instruction = input("Enter assembly instruction: ").strip()
    if not instruction:
        print("❌ No instruction provided")
        return
    
    # Process task
    print("\n[Step 3] Processing task...")
    all_results = system.process_task(instruction, str(image_path))
    
    if not all_results:
        print("❌ No results")
        return
    
    # Save results
    print("\n[Step 4] Saving results...")
    result_file = system.debug_output_dir / f'{system.timestamp}_localization_results.json'
    with open(result_file, 'w') as f:
        json.dump({
            'large_grid_metadata': system.large_grid_metadata,
            'subgrid_metadata': system.subgrid_metadata,
            'results': all_results
        }, f, indent=2)
    print(f"✓ Results saved to: {result_file}")
    
    # Generate report
    detailed_report = system.generate_detailed_report()
    report_path = system.save_detailed_report(detailed_report)
    print(f"✓ Detailed report saved to: {report_path}")
    
    # Visualize
    vis_path = system.visualize_results(all_results, str(image_path))
    print(f"✓ Visualization saved to: {vis_path}")
    
    print("\n" + "=" * 80)
    print(f"✓ Total points localized: {len(all_results)}")
    print("=" * 80)


if __name__ == "__main__":
    main()