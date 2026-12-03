"""
Layer3SVA Core: VLM-based spatial vision analysis - finds images, performs localization, converts pixels to 3D coordinates.
"""

import json
import re
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Union

import numpy as np

# Add parent directory to path for imports
_parent_dir = Path(__file__).resolve().parent.parent
if str(_parent_dir) not in sys.path:
    sys.path.insert(0, str(_parent_dir))

# Import VLM localization system
try:
    import importlib
    _vlm_module = importlib.import_module('main_system.Layer3SVA_vlm_localization')
    GridBasedLocalizationSystem = _vlm_module.GridBasedLocalizationSystem
except ImportError:
    GridBasedLocalizationSystem = None
    print("Warning: Failed to import GridBasedLocalizationSystem")


class Layer3SVACore:
    """Core module for Layer3 Spatial Vision Analysis."""
    
    def __init__(self, project_root: Optional[Path] = None):
        self.project_root = project_root or Path(__file__).resolve().parent.parent.parent
        self.frame_selection_results_dir = self.project_root / "data" / "Layer2STD" / "frame_selection_results"
        self.localization_results_dir = self.project_root / "data" / "Layer3SVA" / "localization_results"
        self.key_points_records_file = self.project_root / "data" / "Layer3SVA" / "key_points_records.json"
        
        # Initialize VLM localization system
        self.localization_system = None
        if GridBasedLocalizationSystem:
            try:
                self.localization_system = GridBasedLocalizationSystem(large_grid_count=6)
            except Exception as e:
                print(f"Warning: Failed to initialize GridBasedLocalizationSystem: {e}")
        
        self.key_points_records = None
        self._key_points_loaded = False
    
    def find_latest_image(self) -> Optional[Dict[str, Any]]:
        """Find the latest image from frame_selection_results."""
        if not self.frame_selection_results_dir.exists():
            print(f"Error: Directory not found: {self.frame_selection_results_dir}")
            return None
        
        folders = [f for f in self.frame_selection_results_dir.iterdir() if f.is_dir() and f.name != "debug"]
        if not folders:
            print(f"Error: No folders found in {self.frame_selection_results_dir}")
            return None
        
        latest_folder = max(folders, key=lambda x: x.stat().st_mtime)
        print(f"Found latest folder: {latest_folder.name}")
        
        # Find image files
        image_extensions = ['.jpg', '.jpeg', '.JPG', '.JPEG', '.png', '.PNG']
        image_files = []
        for ext in image_extensions:
            image_files.extend(latest_folder.glob(f"*{ext}"))
        
        if not image_files:
            print(f"Error: No image files found in {latest_folder}")
            return None
        
        image_path = sorted(image_files)[0]
        result_json_path = latest_folder / "frame_selection_result.json"
        
        frame_info = {
            'image_path': image_path,
            'frame_name': image_path.name,
            'camera_side': 'unknown',
            'frame_index': None,
            'folder_path': latest_folder,
            'result_json': result_json_path if result_json_path.exists() else None
        }
        
        # Load metadata from JSON if available
        if result_json_path.exists():
            try:
                with open(result_json_path, 'r', encoding='utf-8') as f:
                    result_data = json.load(f)
                selected_frame = result_data.get('selected_frame', {})
                frame_info['camera_side'] = selected_frame.get('camera_side', 'unknown')
                frame_info['frame_index'] = selected_frame.get('frame_index')
                frame_info['assembly_instructions'] = result_data.get('assembly_instructions', '')
            except Exception as e:
                print(f"Warning: Failed to parse JSON: {e}")
        
        # Infer camera side from filename
        if frame_info['camera_side'] == 'unknown':
            name_lower = image_path.name.lower()
            if 'left' in name_lower:
                frame_info['camera_side'] = 'left'
            elif 'right' in name_lower:
                frame_info['camera_side'] = 'right'
        
        # Infer frame index from filename
        if frame_info['frame_index'] is None:
            match = re.search(r'frame[_\s]*(\d+)', image_path.name, re.IGNORECASE)
            if match:
                frame_info['frame_index'] = int(match.group(1))
        
        return frame_info
    
    def extract_assembly_instructions(self, task_data: Dict[str, Any]) -> str:
        """Extract assembly instructions from task_data."""
        if not task_data:
            return ""
        
        instruction_text = task_data.get('instruction_text', '')
        data_by_header = task_data.get('data_by_header', {})
        
        def get_by_header(possible_names: list) -> str:
            for name in possible_names:
                if name in data_by_header:
                    value = data_by_header[name]
                    if value and str(value).strip():
                        return str(value).strip()
                # Case-insensitive match
                for key in data_by_header.keys():
                    if key.lower() == name.lower():
                        value = data_by_header[key]
                        if value and str(value).strip():
                            return str(value).strip()
            return ""
        
        task_description = get_by_header(['TaskDescription', 'Task Description', 'Description', 'Task']) or instruction_text or ""
        
        if task_description and instruction_text and task_description != instruction_text:
            return f"{task_description}\n\nAdditional details: {instruction_text}"
        return task_description or instruction_text or "Standard assembly operation"
    
    def perform_localization(self, image_path: Union[str, Path], instruction: str) -> Optional[List[Dict[str, Any]]]:
        """Perform VLM-based localization on the image."""
        if not self.localization_system:
            print("Error: Localization system not initialized")
            return None
        
        if not instruction or not instruction.strip():
            print("Error: No instruction provided")
            return None
        
        image_path = Path(image_path)
        if not image_path.exists():
            print(f"Error: Image not found: {image_path}")
            return None
        
        try:
            print("\n[Step 1] Preprocessing image and creating grid...")
            self.localization_system.preprocess_image(str(image_path))
            
            print(f"\n[Step 2] Performing VLM localization...")
            results = self.localization_system.process_task(instruction, str(image_path))
            
            if not results:
                print("Warning: No localization results returned")
                return None
            
            # Save results
            print("\n[Step 3] Saving localization results...")
            result_file = self.localization_system.debug_output_dir / f'{self.localization_system.timestamp}_localization_results.json'
            with open(result_file, 'w', encoding='utf-8') as f:
                json.dump({
                    'large_grid_metadata': self.localization_system.large_grid_metadata,
                    'subgrid_metadata': self.localization_system.subgrid_metadata,
                    'results': results
                }, f, indent=2, ensure_ascii=False)
            
            print(f"✓ Localization results saved to: {result_file}")
            
            # Generate and save detailed report
            detailed_report = self.localization_system.generate_detailed_report()
            report_path = self.localization_system.save_detailed_report(detailed_report)
            print(f"✓ Detailed report saved to: {report_path}")
            
            # Visualization
            vis_path = self.localization_system.visualize_results(results, str(image_path))
            print(f"✓ Visualization saved to: {vis_path}")
            
            return results
            
        except Exception as e:
            print(f"Error during localization: {e}")
            traceback.print_exc()
            return None
    
    def load_key_points_records(self):
        """Load key points records from JSON file."""
        if self._key_points_loaded:
            return
        
        try:
            if not self.key_points_records_file.exists():
                print(f"Warning: Key points records file not found: {self.key_points_records_file}")
                return
            
            with open(self.key_points_records_file, "r", encoding="utf-8") as f:
                self.key_points_records = json.load(f)
            
            print(f"✓ Loaded {len(self.key_points_records)} key points records")
            self._key_points_loaded = True
            
        except Exception as e:
            print(f"Error loading key points records: {e}")
            traceback.print_exc()
    
    def find_corresponding_right_image(self, left_image_path: Union[str, Path], frame_index: Optional[int] = None) -> Optional[Path]:
        """Find corresponding right image for a left image."""
        left_image_path = Path(left_image_path)
        
        # Extract frame_index from filename if not provided
        if frame_index is None:
            match = re.search(r'frame[_\s]*(\d+)', left_image_path.name, re.IGNORECASE)
            if match:
                frame_index = int(match.group(1))
        
        folder = left_image_path.parent
        
        # Try different naming patterns if frame_index is known
        if frame_index is not None:
            patterns = [
                f"frame_{frame_index:04d}_right.jpg", f"frame_{frame_index:04d}_right.JPG",
                f"frame_{frame_index}_right.jpg", f"frame_{frame_index}_right.JPG",
                f"*frame*{frame_index:04d}*right*.jpg", f"*frame*{frame_index:04d}*right*.JPG",
                f"*frame*{frame_index}*right*.jpg", f"*frame*{frame_index}*right*.JPG",
            ]
            for pattern in patterns:
                matches = list(folder.glob(pattern))
                if matches:
                    return matches[0]
        
        # Try to find any right image in the same folder
        right_images = list(folder.glob("*right*.jpg")) + list(folder.glob("*right*.JPG"))
        if right_images:
            if frame_index is not None:
                for img in right_images:
                    match = re.search(r'frame[_\s]*(\d+)', img.name, re.IGNORECASE)
                    if match and int(match.group(1)) == frame_index:
                        return img
            return sorted(right_images)[0]
        
        # Search in extracted_frames folder
        extracted_frames_dir = self.project_root / "data" / "Layer1MMP" / "extracted_frames"
        if extracted_frames_dir.exists():
            folders = sorted([f for f in extracted_frames_dir.iterdir() if f.is_dir()], 
                           key=lambda x: x.stat().st_mtime, reverse=True)
            for folder in folders:
                if frame_index is not None:
                    patterns = [
                        f"frame_{frame_index:04d}_right.jpg", f"frame_{frame_index:04d}_right.JPG",
                        f"frame_{frame_index}_right.jpg", f"frame_{frame_index}_right.JPG",
                    ]
                    for pattern in patterns:
                        matches = list(folder.glob(pattern))
                        if matches:
                            return matches[0]
                else:
                    right_images = list(folder.glob("*right*.jpg")) + list(folder.glob("*right*.JPG"))
                    if right_images:
                        return sorted(right_images)[0]
        
        return None
    
    # Resolution of the images on which the operational points were taught
    # (Logitech C270 capture, 1280 x 960). Used when a record does not state
    # its own image size and its calibration image cannot be read.
    DEFAULT_CALIBRATION_IMAGE_SIZE = (1280, 960)

    @staticmethod
    def _read_image_size(path: Union[str, Path]) -> Optional[tuple]:
        """Return (width, height) of an image file, or None if it cannot be read."""
        try:
            import cv2
            img = cv2.imread(str(path))
            if img is None:
                return None
            h, w = img.shape[:2]
            return (int(w), int(h))
        except Exception:
            return None

    def _calibration_image_size(self, record: Dict[str, Any], camera_side: str) -> tuple:
        """Image size (width, height) on which the record's pixel coordinates were taught."""
        size = record.get('image_size')
        if isinstance(size, (list, tuple)) and len(size) == 2:
            return (int(size[0]), int(size[1]))
        rel = (record.get('image_files') or {}).get(f'original_{camera_side}')
        if rel:
            for base in (self.key_points_records_file.parent,
                         self.key_points_records_file.parent / 'key_point_records'):
                size = self._read_image_size(base / rel)
                if size:
                    return size
        return self.DEFAULT_CALIBRATION_IMAGE_SIZE

    def pixel_to_3d_coordinate(self, pixel_x: int, pixel_y: int, image_path: Union[str, Path], 
                               camera_side: str = 'left', frame_index: Optional[int] = None) -> Optional[Dict[str, Any]]:
        """Convert pixel coordinates to 3D spatial coordinates by finding closest match in key_points_records.

        The localisation pixel refers to the image that was localised (image_path),
        whereas the calibrated pixels refer to the images on which the operational
        points were taught. Before the nearest-neighbour search, the localisation
        pixel is rescaled to the calibration image size, so that both are compared
        in the same pixel frame. (Earlier versions compared them directly; with
        768 x 576 localisation frames and 1280 x 960 calibration images this
        biased the search whenever a camera had more than one calibrated entry.)
        The search is restricted to the active camera; no maximum matching
        distance is applied, and the distance (in calibration pixels) is returned.
        """
        self.load_key_points_records()
        
        if not self.key_points_records:
            print("Error: Key points records not loaded or empty")
            return None
        
        camera_side_lower = camera_side.lower()
        if camera_side_lower not in ['left', 'right']:
            print(f"Error: Invalid camera_side: {camera_side}. Must be 'left' or 'right'")
            return None
        
        try:
            best_match = None
            min_distance = float('inf')
            query_size = self._read_image_size(image_path) if image_path else None
            
            # Find closest matching pixel coordinate (in the calibration pixel frame)
            for record in self.key_points_records:
                camera_pixels = record.get('pixel_coordinates', {}).get(camera_side_lower)
                if not isinstance(camera_pixels, list) or len(camera_pixels) == 0:
                    continue
                
                calib_w, calib_h = self._calibration_image_size(record, camera_side_lower)
                if query_size:
                    sx, sy = calib_w / query_size[0], calib_h / query_size[1]
                else:
                    sx = sy = 1.0
                    print("Warning: localised image size unknown; pixel not rescaled")
                qx, qy = pixel_x * sx, pixel_y * sy
                
                for pixel_pair in camera_pixels:
                    if not isinstance(pixel_pair, list) or len(pixel_pair) < 2:
                        continue
                    
                    record_x, record_y = int(pixel_pair[0]), int(pixel_pair[1])
                    distance = np.sqrt((qx - record_x)**2 + (qy - record_y)**2)
                    
                    if distance < min_distance:
                        min_distance = distance
                        best_match = {'record': record, 'pixel_x': record_x, 'pixel_y': record_y, 'distance': distance,
                                      'query_scaled': (float(qx), float(qy)), 'scale': (float(sx), float(sy))}
            
            if best_match is None:
                print(f"Error: No matching pixel coordinates found for camera_side={camera_side}")
                return None
            
            # Extract TCP coordinates
            tcp_coords = best_match['record'].get('tcp_coordinates', {})
            if not tcp_coords:
                print("Error: No TCP coordinates found in matched record")
                return None
            
            result = {
                'x_3d': float(tcp_coords.get('x', 0.0)),
                'y_3d': float(tcp_coords.get('y', 0.0)),
                'z_3d': float(tcp_coords.get('z', 0.0)),
                'rx': float(tcp_coords.get('rx', 0.0)),
                'ry': float(tcp_coords.get('ry', 0.0)),
                'rz': float(tcp_coords.get('rz', 0.0)),
                'pixel_x': pixel_x,
                'pixel_y': pixel_y,
                'matched_pixel_x': best_match['pixel_x'],
                'matched_pixel_y': best_match['pixel_y'],
                'distance': float(best_match['distance']),
                'pixel_scaled_x': best_match['query_scaled'][0],
                'pixel_scaled_y': best_match['query_scaled'][1],
                'pixel_scale': best_match['scale'],
                'point_name': best_match['record'].get('point_name', 'unknown'),
                'timestamp': best_match['record'].get('timestamp', 'unknown')
            }
            
            print(f"  Matched to point '{result['point_name']}' "
                  f"(pixel: [{best_match['pixel_x']}, {best_match['pixel_y']}], "
                  f"distance: {min_distance:.2f} pixels)")
            
            return result
                
        except Exception as e:
            print(f"Error converting pixel to 3D: {e}")
            traceback.print_exc()
            return None
    
    def process_complete_workflow(self, task_data: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """Execute the complete Layer3 workflow: find image, extract instructions, localize, convert to 3D."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        print("=" * 80)
        print("Layer3SVA Complete Workflow")
        print("=" * 80)
        print(f"Timestamp: {timestamp}\n")
        
        # Step 1: Find latest image
        print("[Step 1] Finding latest image...")
        image_info = self.find_latest_image()
        if not image_info:
            print("❌ Failed to find latest image")
            return None
        
        print(f"✓ Found image: {image_info['image_path']}")
        print(f"  Camera: {image_info['camera_side']}, Frame index: {image_info['frame_index']}")
        
        # Step 2: Extract assembly instructions
        print("\n[Step 2] Extracting assembly instructions...")
        instruction = ""
        if task_data:
            instruction = self.extract_assembly_instructions(task_data)
            print(f"✓ Extracted from task_data: {instruction[:100]}...")
        
        if not instruction and image_info.get('result_json'):
            try:
                with open(image_info['result_json'], 'r', encoding='utf-8') as f:
                    instruction = json.load(f).get('assembly_instructions', '')
                if instruction:
                    print(f"✓ Extracted from JSON: {instruction[:100]}...")
            except Exception as e:
                print(f"Warning: Failed to read JSON: {e}")
        
        if not instruction:
            print("❌ No assembly instructions found")
            return None
        
        # Step 3: Perform VLM localization
        print("\n[Step 3] Performing VLM localization...")
        localization_results = self.perform_localization(image_info['image_path'], instruction)
        if not localization_results:
            print("❌ Localization failed")
            return None
        
        print(f"✓ Localization completed: {len(localization_results)} point(s) found")
        
        # Step 4: Convert pixel coordinates to 3D
        print("\n[Step 4] Converting pixel coordinates to 3D...")
        coordinates_3d = []
        for i, loc_result in enumerate(localization_results):
            pixel_x, pixel_y = loc_result.get('pixel_x'), loc_result.get('pixel_y')
            if pixel_x is None or pixel_y is None:
                print(f"Warning: Result {i+1} missing pixel coordinates")
                continue
            
            print(f"\n  Processing point {i+1}: pixel ({pixel_x}, {pixel_y})")
            coord_3d = self.pixel_to_3d_coordinate(
                pixel_x, pixel_y, image_info['image_path'],
                camera_side=image_info['camera_side'], frame_index=image_info['frame_index']
            )
            
            if coord_3d:
                coord_3d['localization_result'] = loc_result
                coordinates_3d.append(coord_3d)
                print(f"  ✓ 3D: X={coord_3d['x_3d']:.2f}mm, Y={coord_3d['y_3d']:.2f}mm, Z={coord_3d['z_3d']:.2f}mm")
                print(f"    Matched: {coord_3d.get('point_name', 'unknown')} "
                      f"(distance: {coord_3d.get('distance', 0):.2f} pixels)")
            else:
                print(f"  ❌ Failed to convert to 3D")
        
        # Step 5: Save complete results
        print("\n[Step 5] Saving complete results...")
        debug_output_dir = Path(self.localization_system.debug_output_dir) if self.localization_system else None
        
        def make_json_serializable(obj):
            """Convert Path objects and other non-serializable types to strings."""
            if isinstance(obj, Path):
                return str(obj)
            elif isinstance(obj, dict):
                return {key: make_json_serializable(value) for key, value in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [make_json_serializable(item) for item in obj]
            elif isinstance(obj, (int, float, str, bool, type(None))):
                return obj
            elif hasattr(obj, '__dict__'):
                return make_json_serializable(obj.__dict__)
            else:
                return str(obj)
        
        complete_results = {
            'timestamp': timestamp,
            'image_info': make_json_serializable(image_info),
            'assembly_instruction': instruction,
            'localization_results': make_json_serializable(localization_results),
            'coordinates_3d': make_json_serializable(coordinates_3d),
            'debug_output_dir': str(debug_output_dir) if debug_output_dir else None,
            'localization_timestamp': self.localization_system.timestamp if self.localization_system else None,
            'large_grid_metadata': make_json_serializable(self.localization_system.large_grid_metadata) if self.localization_system else None,
            'subgrid_metadata': make_json_serializable(self.localization_system.subgrid_metadata) if self.localization_system else None
        }
        
        # Save results
        if debug_output_dir:
            results_file = debug_output_dir / f"{timestamp}_complete_results.json"
        else:
            self.localization_results_dir.mkdir(parents=True, exist_ok=True)
            results_file = self.localization_results_dir / f"{timestamp}_complete_results.json"
        
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(complete_results, f, indent=2, ensure_ascii=False)
        print(f"✓ Complete results saved to: {results_file}")
        
        # Summary
        print("\n" + "=" * 80)
        print("Workflow Summary:")
        image_path_value = image_info.get('image_path', 'Unknown')
        image_name = Path(image_path_value).name if isinstance(image_path_value, (Path, str)) else str(image_path_value)
        print(f"  Image: {image_name}")
        print(f"  Localization points: {len(localization_results)}")
        print(f"  3D coordinates: {len(coordinates_3d)}")
        if debug_output_dir:
            print(f"  Debug output directory: {debug_output_dir}")
        print("=" * 80)
        
        return complete_results


def main():
    """
    Main function for testing Layer3SVA workflow.
    
    Flow:
    1. Initialize Layer3SVACore
    2. Execute complete workflow (finds latest image, performs localization, converts to 3D)
    3. Display results summary
    """
    print("Initializing Layer3SVACore...")
    core = Layer3SVACore()
    
    if not core.localization_system:
        print("❌ Error: Localization system not available. Please check imports.")
        return
    
    print("Executing complete workflow...\n")
    results = core.process_complete_workflow(task_data=None)
    
    if results:
        print("\n" + "=" * 80)
        print("✓ Workflow completed successfully!")
        print(f"✓ Found {len(results.get('localization_results', []))} localization point(s)")
        print(f"✓ Converted {len(results.get('coordinates_3d', []))} point(s) to 3D coordinates")
        print("=" * 80)
    else:
        print("\n" + "=" * 80)
        print("❌ Workflow failed")
        print("=" * 80)


if __name__ == "__main__":
    main()

