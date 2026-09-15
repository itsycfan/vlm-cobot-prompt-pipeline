"""Layer1MMP GUI Service: Connects backend data with Perception Layer GUI, loads and displays stereo frames."""

import sys
import os
import re
import traceback
import importlib
from pathlib import Path
from typing import Optional, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    Logger = importlib.import_module('infra_log').Logger
except ImportError:
    Logger = None


class Layer1MMPGUIService:
    """Service connecting Layer1MMP data with GUI Perception Panel."""
    
    def __init__(self, perception_panel, extracted_frames_path: Optional[str] = None):
        self.perception_panel = perception_panel
        self.extracted_frames_path = extracted_frames_path or (
            "/Users/fanyuchen/Library/CloudStorage/OneDrive-PolitecnicodiTorino/"
            "Yuchen 2023-2026/11 VLM+Prompt+Cobot+Cams/code/data/Layer1MMP/extracted_frames"
        )
        self.logger = Logger(__name__) if Logger else None
        self._connect_signals()
    
    def _connect_signals(self):
        """Connect GUI button signals to service methods."""
        if hasattr(self.perception_panel, 'get_frames_btn'):
            self.perception_panel.get_frames_btn.clicked.connect(self.on_get_latest_frames)
        else:
            print(f"[Layer1MMP Service] ERROR: perception_panel missing 'get_frames_btn'")
    
    def on_get_latest_frames(self):
        """Handle get latest frames button click."""
        try:
            latest_folder = self._get_latest_stereo_frames_folder()
            if latest_folder is None:
                self._log_error("No left frames folder found", is_warning=True)
                return
            
            left_frames, right_frames = self._load_frames_from_folder(latest_folder)
            # Update GUI with up to 5 frames per camera
            self.perception_panel.update_left_frames(left_frames[:5])
            self.perception_panel.update_right_frames(right_frames[:5])
            
            if self.logger:
                self.logger.info(f"Loaded {len(left_frames)} left and {len(right_frames)} right frames from {latest_folder.name}")
        except Exception as e:
            self._log_error(f"Failed to get latest frames: {e}")
    
    def _get_latest_stereo_frames_folder(self) -> Optional[Path]:
        """Get the latest folder ending with '_left'."""
        try:
            extracted_frames_dir = Path(self.extracted_frames_path)
            if not extracted_frames_dir.exists():
                self._log_error(f"Extracted frames path does not exist: {extracted_frames_dir}")
                return None
            
            folders = [f for f in extracted_frames_dir.iterdir() 
                      if f.is_dir() and f.name.endswith('_left')]
            
            if not folders:
                self._log_error(f"No folders ending with '_left' found in {extracted_frames_dir}", is_warning=True)
                return None
            
            # Sort by modification time (newest first)
            folders.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            return folders[0]
        except Exception as e:
            self._log_error(f"Failed to get latest stereo frames folder: {e}")
            return None
    
    def _load_frames_from_folder(self, folder_path: Path) -> tuple[List[str], List[str]]:
        """Load frames from folder and separate by camera side."""
        left_frames, right_frames = [], []
        try:
            image_files = sorted(folder_path.glob("*.jpg")) + sorted(folder_path.glob("*.png"))
            
            for image_file in image_files:
                filename = image_file.name.lower()
                if filename.endswith(('_left.jpg', '_left.png')):
                    left_frames.append(str(image_file))
                elif filename.endswith(('_right.jpg', '_right.png')):
                    right_frames.append(str(image_file))
            
            # Sort by frame number extracted from filename
            def extract_frame_number(path_str: str) -> int:
                match = re.search(r'frame_(\d+)', Path(path_str).name)
                return int(match.group(1)) if match else 0
            
            left_frames.sort(key=extract_frame_number)
            right_frames.sort(key=extract_frame_number)
            
            if self.logger:
                self.logger.debug(f"Found {len(left_frames)} left and {len(right_frames)} right frames")
        except Exception as e:
            self._log_error(f"Failed to load frames from folder {folder_path}: {e}")
        
        return left_frames, right_frames
    
    def _log_error(self, error_msg: str, is_warning: bool = False):
        """Helper method for error logging."""
        print(f"[Layer1MMP Service] {'WARNING' if is_warning else 'ERROR'}: {error_msg}")
        if self.logger:
            (self.logger.warning if is_warning else self.logger.error)(error_msg)
        if not is_warning:
            traceback.print_exc()


def main():
    """Simple test function to verify workflow functionality."""
    print("=" * 60)
    print("Layer1MMP GUI Service - Workflow Test")
    print("=" * 60)
    
    # Mock PerceptionPanel for testing
    class MockSignal:
        def __init__(self):
            self.connected = False
            self.handler = None
        
        def connect(self, handler):
            self.connected = True
            self.handler = handler
            print("[Test] Button signal connected")
    
    class MockButton:
        def __init__(self):
            self.clicked = MockSignal()
    
    class MockPerceptionPanel:
        def __init__(self):
            self.get_frames_btn = MockButton()
            self.left_frames_received = []
            self.right_frames_received = []
        
        def update_left_frames(self, frame_paths):
            self.left_frames_received = frame_paths
            print(f"[Test] update_left_frames called with {len(frame_paths)} frames")
            for i, path in enumerate(frame_paths[:3]):  # Show first 3
                print(f"  Left frame {i+1}: {Path(path).name}")
        
        def update_right_frames(self, frame_paths):
            self.right_frames_received = frame_paths
            print(f"[Test] update_right_frames called with {len(frame_paths)} frames")
            for i, path in enumerate(frame_paths[:3]):  # Show first 3
                print(f"  Right frame {i+1}: {Path(path).name}")
    
    # Initialize service
    print("\n[Test] Initializing service...")
    mock_panel = MockPerceptionPanel()
    service = Layer1MMPGUIService(mock_panel)
    
    # Test 1: Check button connection
    print("\n[Test 1] Button connection test:")
    if mock_panel.get_frames_btn.clicked.connected:
        print("  ✓ Button signal connected successfully")
    else:
        print("  ✗ Button signal connection failed")
        return
    
    # Test 2: Test workflow by calling handler directly
    print("\n[Test 2] Workflow execution test:")
    try:
        service.on_get_latest_frames()
        
        if mock_panel.left_frames_received or mock_panel.right_frames_received:
            print(f"  ✓ Workflow executed successfully")
            print(f"  - Left frames: {len(mock_panel.left_frames_received)}")
            print(f"  - Right frames: {len(mock_panel.right_frames_received)}")
        else:
            print("  ⚠ Workflow executed but no frames found (this is OK if folder is empty)")
    except Exception as e:
        print(f"  ✗ Workflow execution failed: {e}")
        traceback.print_exc()
    
    # Test 3: Test folder detection
    print("\n[Test 3] Folder detection test:")
    latest_folder = service._get_latest_stereo_frames_folder()
    if latest_folder:
        print(f"  ✓ Latest folder found: {latest_folder.name}")
        print(f"  - Path: {latest_folder}")
    else:
        print("  ⚠ No folder found (this is OK if path doesn't exist)")
    
    print("\n" + "=" * 60)
    print("Test completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()