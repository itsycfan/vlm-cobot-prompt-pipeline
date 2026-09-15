"""
Multimodal Perception Layer - Vision Capture Module.

This module handles multi-view video capture from cameras or video files.
Supports both local video files and real-time camera input for multi-view information acquisition.
"""

import cv2
from pathlib import Path
from typing import Optional, Union
import os

try:
    import importlib
    _config_module = importlib.import_module('infra_config')
    get_config = _config_module.get_config
except ImportError:
    get_config = None

try:
    import importlib
    _log_module = importlib.import_module('infra_log')
    Logger = _log_module.Logger
except ImportError:
    Logger = None


class VisionCapture:
    """
    Video capture handler for perception layer.
    
    Supports:
    - Local video file input
    - Real-time camera input
    - Video stream saving
    """
    
    def __init__(self, config=None):
        """
        Initialize vision capture.
        
        Args:
            config: Config instance. If None, uses global config.
        """
        if config is None and get_config:
            try:
                config = get_config()
            except Exception:
                config = None
        
        self.config = config
        
        # Initialize logger
        self.logger = None
        if Logger:
            try:
                self.logger = Logger(__name__)
            except Exception:
                self.logger = None
        
        # Get paths from config
        if self.config:
            self.raw_videos_path = self.config.get_path("paths.perception.raw_videos")
            self.reference_videos_path = self.config.get_path("paths.perception.reference_videos")
        else:
            # Fallback paths
            current_dir = Path(__file__).parent
            self.raw_videos_path = str(current_dir / "data" / "Layer1MMP" / "raw_videos")
            self.reference_videos_path = str(current_dir / "data" / "Layer1MMP" / "reference_videos")
        
        # Ensure directories exist
        os.makedirs(self.raw_videos_path, exist_ok=True)
        os.makedirs(self.reference_videos_path, exist_ok=True)
    
    def find_video(self, video_name: str, folder: Optional[str] = None) -> Optional[str]:
        """
        Find video file by name.
        
        Args:
            video_name: Video file name (can be partial match)
            folder: Optional folder to search. If None, searches in raw_videos_path.
            
        Returns:
            Full path to video file, or None if not found.
        """
        if folder is None:
            search_folder = self.raw_videos_path
        else:
            search_folder = folder
        
        if not os.path.exists(search_folder):
            if self.logger:
                self.logger.warning(f"Video folder not found: {search_folder}")
            return None
        
        # Search for video files
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv']
        
        for file in os.listdir(search_folder):
            file_lower = file.lower()
            name_lower = video_name.lower()
            
            # Check if name matches and has video extension
            if name_lower in file_lower:
                if any(file_lower.endswith(ext) for ext in video_extensions):
                    video_path = os.path.join(search_folder, file)
                    if self.logger:
                        self.logger.debug(f"Found video: {video_path}")
                    return video_path
        
        if self.logger:
            self.logger.warning(f"Video not found: {video_name} in {search_folder}")
        return None
    
    def find_reference_video(self, video_name: str) -> Optional[str]:
        """
        Find reference video file.
        
        Args:
            video_name: Reference video file name
            
        Returns:
            Full path to reference video, or None if not found.
        """
        return self.find_video(video_name, self.reference_videos_path)
    
    def open_video(self, video_path: Union[str, Path]) -> Optional[cv2.VideoCapture]:
        """
        Open video file for reading.
        
        Args:
            video_path: Path to video file
            
        Returns:
            OpenCV VideoCapture object, or None if failed.
        """
        video_path = str(video_path)
        
        if not os.path.exists(video_path):
            if self.logger:
                self.logger.error(f"Video file not found: {video_path}")
            return None
        
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            if self.logger:
                self.logger.error(f"Failed to open video: {video_path}")
            return None
        
        if self.logger:
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.logger.info(f"Opened video: {video_path} (FPS: {fps}, Frames: {frame_count})")
        
        return cap
    
    def open_camera(self, camera_id: int = 0) -> Optional[cv2.VideoCapture]:
        """
        Open camera for real-time capture.
        
        Args:
            camera_id: Camera device ID (default: 0)
            
        Returns:
            OpenCV VideoCapture object, or None if failed.
        """
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            if self.logger:
                self.logger.error(f"Failed to open camera: {camera_id}")
            return None
        
        if self.logger:
            self.logger.info(f"Opened camera: {camera_id}")
        
        return cap
    
    def get_video_info(self, video_path: Union[str, Path]) -> Optional[dict]:
        """
        Get video file information.
        
        Args:
            video_path: Path to video file
            
        Returns:
            Dictionary with video info (fps, frame_count, width, height), or None if failed.
        """
        cap = self.open_video(video_path)
        if not cap:
            return None
        
        info = {
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        }
        
        cap.release()
        
        if self.logger:
            self.logger.debug(f"Video info: {info}")
        
        return info
    
    def save_frame(self, frame, output_path: Union[str, Path]) -> bool:
        """
        Save a single frame to disk.
        
        Args:
            frame: OpenCV frame (numpy array)
            output_path: Path to save frame
            
        Returns:
            True if successful, False otherwise.
        """
        try:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            success = cv2.imwrite(str(output_path), frame)
            
            if success and self.logger:
                self.logger.debug(f"Saved frame: {output_path}")
            
            return success
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to save frame: {e}")
            return False


def main():
    """Test function for VisionCapture module."""
    print("=" * 60)
    print("Testing VisionCapture Module")
    print("=" * 60)
    
    # Initialize
    capture = VisionCapture()
    print(f"\n✓ VisionCapture initialized")
    print(f"  Raw videos path: {capture.raw_videos_path}")
    print(f"  Reference videos path: {capture.reference_videos_path}")
    
    # Test finding video - try multiple locations
    print("\n1. Testing video search...")
    
    # Try to find video in raw_videos folder first
    test_video = capture.find_video("OK1")
    
    # If not found, try test/videos folder
    if not test_video:
        if capture.config:
            try:
                test_videos_path = capture.config.get_path("paths.test.videos")
                test_video = capture.find_video("OK1", folder=test_videos_path)
            except Exception:
                # Fallback: try relative path
                current_dir = Path(__file__).parent
                test_videos_path = str(current_dir / "data" / "test" / "videos")
                test_video = capture.find_video("OK1", folder=test_videos_path)
        else:
            # Fallback: try relative path
            current_dir = Path(__file__).parent
            test_videos_path = str(current_dir / "data" / "test" / "videos")
            test_video = capture.find_video("OK1", folder=test_videos_path)
    
    if test_video:
        print(f"  ✓ Found video: {test_video}")
        
        # Test video info
        print("\n2. Testing video info...")
        info = capture.get_video_info(test_video)
        if info:
            print(f"  ✓ Video info: {info}")
        
        # Test opening video
        print("\n3. Testing video opening...")
        cap = capture.open_video(test_video)
        if cap:
            print(f"  ✓ Video opened successfully")
            cap.release()
    else:
        print(f"  ⚠ No test video found (searched in raw_videos and test/videos folders)")
        print(f"     Note: find_video() supports partial matching (e.g., 'OK1' matches 'OK1.mp4', 'OK1_test.mp4', etc.)")
    
    print("\n" + "=" * 60)
    print("Test completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()

