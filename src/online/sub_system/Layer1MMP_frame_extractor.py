"""
Multimodal Perception Layer - Frame Extractor Module.

This module extracts key frames from videos using MediaPipe hand detection
to identify critical action moments. Extracts hand features (trajectory, pose, velocity)
to form operator "behavior signatures" for multi-operator identification.
Provides multi-view information acquisition for the system.
"""

import cv2
import numpy as np
import base64
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Union
from datetime import datetime
import os
import sys

# Add parent directory to path to enable imports from main_system
_current_dir = Path(__file__).resolve().parent
_parent_dir = _current_dir.parent  # code/online
if str(_parent_dir) not in sys.path:
    sys.path.insert(0, str(_parent_dir))

try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

# Global flag to enable/disable visualization features.
# For now we disable all heavy visualization and focus on key frame extraction only.
ENABLE_VISUALIZATION = False

try:
    import mediapipe as mp
    # Verify that mediapipe has the solutions attribute (check if it's the correct package)
    if hasattr(mp, 'solutions'):
        MP_AVAILABLE = True
    else:
        MP_AVAILABLE = False
        print("Warning: mediapipe module found but missing 'solutions' attribute.")
        print("This may indicate an incorrect or incomplete installation.")
        print("Please reinstall with: pip uninstall mediapipe && pip install mediapipe")
except ImportError:
    MP_AVAILABLE = False
except Exception as e:
    MP_AVAILABLE = False
    print(f"Warning: Error importing mediapipe: {e}")

try:
    import importlib
    _config_module = importlib.import_module('main_system.infra_config')
    get_config = _config_module.get_config
except ImportError:
    get_config = None

try:
    import importlib
    _log_module = importlib.import_module('main_system.infra_log')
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
            # Fallback paths: use project-level `code/data/Layer1MMP/...`.
            project_root = Path(__file__).resolve().parent.parent.parent  # .../code
            self.raw_videos_path = str(project_root / "data" / "Layer1MMP" / "raw_videos")
            self.reference_videos_path = str(project_root / "data" / "Layer1MMP" / "reference_videos")
        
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


class FrameExtractor:
    """Key frame extractor using MediaPipe hand detection."""
    
    def __init__(self, config=None):
        """Initialize frame extractor."""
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
        
        # Initialize MediaPipe hands
        self.hands = None
        if MP_AVAILABLE:
            mp_hands = mp.solutions.hands
            mp_drawing = mp.solutions.drawing_utils
            
            # Get MediaPipe config from parameters
            min_detection = 0.5
            min_tracking = 0.5
            if self.config:
                mediapipe_config = self.config.get("perception.mediapipe", {})
                min_detection = mediapipe_config.get("min_detection_confidence", 0.5)
                min_tracking = mediapipe_config.get("min_tracking_confidence", 0.5)
            
            self.hands = mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                min_detection_confidence=min_detection,
                min_tracking_confidence=min_tracking
            )
            
            if self.logger:
                self.logger.info("MediaPipe hands initialized")
        else:
            if self.logger:
                self.logger.warning("MediaPipe not available, using basic motion detection")
        
        # Get frame extraction parameters (with defaults)
        # Increased key_frames_count from 5 to 30 for richer temporal coverage.
        self.key_frames_count = 15
        self.ref_frames_count = 6
        self.image_width = 768
        self.jpeg_quality = 85
        
        if self.config:
            # Try to get from config, but use defaults if not found
            # Default key_frames increased to 30.
            self.key_frames_count = self.config.get("decision.key_frames", 15)
            self.ref_frames_count = self.config.get("decision.ref_frames", 6)
            self.image_width = self.config.get("decision.image_width", 768)
            self.jpeg_quality = self.config.get("decision.jpeg_quality", 85)
    
    def extract(
        self,
        video_path: str,
        n_frames: Optional[int] = None,
        use_hand_detection: bool = True
    ) -> List[Dict]:
        """Extract key frames from video."""
        if n_frames is None:
            n_frames = self.key_frames_count
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            if self.logger:
                self.logger.error(f"Failed to open video: {video_path}")
            return []
        
        # Read all frames
        frames = []
        idx = 0
        
        if self.logger:
            self.logger.info(f"Extracting frames from: {video_path}")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frames.append({
                'frame': frame,
                'idx': idx,
                'score': 0.0,
                'hand_features': None
            })
            idx += 1
        
        cap.release()
        
        if len(frames) == 0:
            if self.logger:
                self.logger.warning("No frames extracted from video")
            return []
        
        if self.logger:
            self.logger.info(f"Read {len(frames)} frames, selecting top {n_frames}")
        
        # Calculate motion scores and hand features
        if use_hand_detection and self.hands:
            self._score_frames_with_hands(frames)
        else:
            self._score_frames_basic(frames)
        
        # Select top N frames
        sorted_frames = sorted(frames, key=lambda x: x['score'], reverse=True)
        selected = sorted_frames[:min(n_frames, len(sorted_frames))]
        selected = sorted(selected, key=lambda x: x['idx'])  # Sort by original index
        
        # Encode to base64
        result = []
        for frame_info in selected:
            b64 = self._encode(frame_info['frame'])
            if b64:
                result.append({
                    'frame_idx': frame_info['idx'],
                    'image_base64': b64,
                    'score': frame_info['score'],
                    'hand_features': frame_info['hand_features']
                })
        
        if self.logger:
            self.logger.info(f"Extracted {len(result)} key frames")
        
        return result
    
    def _score_frames_with_hands(self, frames: List[Dict]) -> None:
        """Score frames using MediaPipe hand detection."""
        prev_hand_positions = None
        prev_hand_landmarks = None
        prev_gray = None  # For fallback motion detection
        
        for frame_info in frames:
            frame = frame_info['frame']
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Detect hands
            results = self.hands.process(frame_rgb)
            
            hand_features = {
                'num_hands': 0,
                'hand_positions': [],
                'landmarks': [],
                'velocity': 0.0
            }
            
            if results.multi_hand_landmarks:
                hand_features['num_hands'] = len(results.multi_hand_landmarks)
                
                current_hand_positions = []
                current_landmarks = []
                
                for hand_landmarks in results.multi_hand_landmarks:
                    # Calculate hand center position
                    h, w = frame.shape[:2]
                    x_coords = [lm.x * w for lm in hand_landmarks.landmark]
                    y_coords = [lm.y * h for lm in hand_landmarks.landmark]
                    
                    center_x = np.mean(x_coords)
                    center_y = np.mean(y_coords)
                    current_hand_positions.append((center_x, center_y))
                    
                    # Store landmarks
                    landmarks = [(lm.x, lm.y, lm.z) for lm in hand_landmarks.landmark]
                    current_landmarks.append(landmarks)
                
                hand_features['hand_positions'] = current_hand_positions
                hand_features['landmarks'] = current_landmarks
                
                # Calculate velocity (movement from previous frame)
                if prev_hand_positions is not None:
                    velocity = 0.0
                    for i, pos in enumerate(current_hand_positions):
                        if i < len(prev_hand_positions):
                            prev_pos = prev_hand_positions[i]
                            dist = np.sqrt((pos[0] - prev_pos[0])**2 + (pos[1] - prev_pos[1])**2)
                            velocity += dist
                    
                    if len(current_hand_positions) > 0:
                        velocity /= len(current_hand_positions)
                    
                    hand_features['velocity'] = velocity
                    frame_info['score'] = velocity  # Use velocity as motion score
                else:
                    frame_info['score'] = 1.0  # First frame gets base score
                
                prev_hand_positions = current_hand_positions
                prev_hand_landmarks = current_landmarks
            else:
                # No hands detected - use basic motion detection as fallback
                if prev_gray is not None:
                    diff = cv2.absdiff(prev_gray, gray)
                    frame_info['score'] = np.mean(diff)
                else:
                    frame_info['score'] = 0.0
            
            # Update prev_gray for next iteration
            prev_gray = gray
            frame_info['hand_features'] = hand_features
    
    def _score_frames_basic(self, frames: List[Dict]) -> None:
        """Score frames using basic motion detection."""
        prev_gray = None
        
        for frame_info in frames:
            frame = frame_info['frame']
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            if prev_gray is not None:
                diff = cv2.absdiff(prev_gray, gray)
                frame_info['score'] = np.mean(diff)
            else:
                frame_info['score'] = 0.0
            
            prev_gray = gray
    
    def _encode(self, frame: np.ndarray) -> str:
        """Encode frame to base64 JPEG."""
        try:
            h, w = frame.shape[:2]
            
            # Resize if too wide
            if w > self.image_width:
                scale = self.image_width / w
                new_h = int(h * scale)
                frame = cv2.resize(frame, (self.image_width, new_h))
            
            # Encode to JPEG
            encode_params = [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
            success, buffer = cv2.imencode('.jpg', frame, encode_params)
            
            if not success:
                if self.logger:
                    self.logger.warning("Failed to encode frame")
                return ""
            
            # Convert to base64
            b64 = base64.b64encode(buffer).decode('utf-8')
            return b64
            
        except Exception as e:
            if self.logger:
                self.logger.error(f"Frame encoding error: {e}")
            return ""
    
    def extract_operator_signature(
        self,
        video_path: str,
        n_frames: int = 30
    ) -> Optional[Dict]:
        """Extract operator behavior signature from video."""
        if not self.hands:
            if self.logger:
                self.logger.warning("MediaPipe not available, cannot extract operator signature")
            return None
        
        frames = self.extract(video_path, n_frames, use_hand_detection=True)
        
        if not frames:
            return None
        
        # Aggregate hand features across frames
        signature = {
            'avg_velocity': 0.0,
            'avg_num_hands': 0.0,
            'trajectory_pattern': [],
            'pose_pattern': []
        }
        
        velocities = []
        num_hands_list = []
        
        for frame in frames:
            hand_features = frame.get('hand_features')
            if hand_features:
                if hand_features['velocity'] > 0:
                    velocities.append(hand_features['velocity'])
                num_hands_list.append(hand_features['num_hands'])
                
                if hand_features['hand_positions']:
                    signature['trajectory_pattern'].extend(hand_features['hand_positions'])
        
        if velocities:
            signature['avg_velocity'] = np.mean(velocities)
        if num_hands_list:
            signature['avg_num_hands'] = np.mean(num_hands_list)
        
        if self.logger:
            self.logger.info(f"Extracted operator signature: {signature}")
        
        return signature
    
    def save_frames(
        self,
        frames: List[Dict],
        output_dir: Union[str, Path],
        video_name: str = "frames",
        add_timestamp: bool = True,
        camera_side: Optional[str] = None
    ) -> str:
        """Save extracted frames to disk."""
        output_dir = Path(output_dir)
        
        # Generate folder name with timestamp if requested
        if add_timestamp:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            folder_name = f"{timestamp}_{video_name}"
        else:
            folder_name = video_name
        
        video_dir = output_dir / folder_name
        video_dir.mkdir(parents=True, exist_ok=True)
        
        saved_count = 0
        
        for frame in frames:
            frame_idx = frame['frame_idx']
            image_data = base64.b64decode(frame['image_base64'])
            
            # Add camera side identifier to filename if provided
            if camera_side:
                frame_path = video_dir / f"frame_{frame_idx:04d}_{camera_side}.jpg"
            else:
                frame_path = video_dir / f"frame_{frame_idx:04d}.jpg"
            
            try:
                with open(frame_path, 'wb') as f:
                    f.write(image_data)
                saved_count += 1
            except Exception as e:
                if self.logger:
                    self.logger.error(f"Failed to save frame {frame_idx}: {e}")
        
        if self.logger:
            self.logger.info(f"Saved {saved_count} frames to {video_dir}")
        
        return str(video_dir)
    
    def generate_visualizations(
        self,
        video_path: str,
        frames: List[Dict],
        output_dir: Union[str, Path],
        video_name: str = "visualizations",
        add_timestamp: bool = True,
        include_all_frames: bool = True
    ) -> Dict[str, str]:
        """Generate comprehensive visualizations for paper presentation.

        Visualization is currently disabled (focus on key frame extraction only).
        """
        if not MATPLOTLIB_AVAILABLE or not ENABLE_VISUALIZATION:
            if self.logger:
                self.logger.warning("Visualization disabled or Matplotlib not available, skipping generate_visualizations")
            return {}
        
        output_dir = Path(output_dir)
        
        # Generate folder name with timestamp if requested
        if add_timestamp:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            folder_name = f"{timestamp}_{video_name}_viz"
        else:
            folder_name = f"{video_name}_viz"
        
        viz_dir = output_dir / folder_name
        viz_dir.mkdir(parents=True, exist_ok=True)
        
        saved_paths = {}
        
        # Get all frame scores if requested (for complete visualization)
        all_frames_data = None
        if include_all_frames:
            all_frames_data = self._get_all_frame_scores(video_path)
        
        # 1. Motion score curve
        score_plot_path = self._plot_motion_scores(frames, viz_dir, video_name, all_frames_data)
        if score_plot_path:
            saved_paths['motion_scores'] = score_plot_path
        
        # 2. Hand trajectory visualization
        trajectory_plot_path = self._plot_hand_trajectory(frames, viz_dir, video_name)
        if trajectory_plot_path:
            saved_paths['hand_trajectory'] = trajectory_plot_path
        
        # 3. Velocity distribution
        velocity_hist_path = self._plot_velocity_distribution(frames, viz_dir, video_name)
        if velocity_hist_path:
            saved_paths['velocity_distribution'] = velocity_hist_path
        
        # 4. Hand detection overlay on frames
        print("4. Generating hand detection overlays...")
        overlay_paths = self._create_detection_overlays(video_path, frames, viz_dir, video_name)
        if overlay_paths:
            saved_paths['detection_overlays'] = overlay_paths
            print(f"  ✓ Generated {len(overlay_paths)} detection overlay images")
        else:
            print("  ⚠ Detection overlays not generated (MediaPipe may not be available or hands detector not initialized)")
        
        # 5. Frame selection comparison
        comparison_path = self._create_selection_comparison(frames, viz_dir, video_name)
        if comparison_path:
            saved_paths['selection_comparison'] = comparison_path
        
        # 6. Statistical summary
        summary_path = self._create_statistical_summary(frames, viz_dir, video_name)
        if summary_path:
            saved_paths['statistical_summary'] = summary_path
        
        if self.logger:
            self.logger.info(f"Generated {len(saved_paths)} visualization files in {viz_dir}")
        
        return saved_paths
    
    def _get_all_frame_scores(self, video_path: str) -> Optional[List[Dict]]:
        """Get scores for all frames in video (for complete visualization)."""
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return None
            
            all_frames = []
            idx = 0
            prev_hand_positions = None
            prev_gray = None
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                score = 0.0
                
                if self.hands:
                    results = self.hands.process(frame_rgb)
                    if results.multi_hand_landmarks:
                        current_hand_positions = []
                        for hand_landmarks in results.multi_hand_landmarks:
                            h, w = frame.shape[:2]
                            x_coords = [lm.x * w for lm in hand_landmarks.landmark]
                            y_coords = [lm.y * h for lm in hand_landmarks.landmark]
                            center_x = np.mean(x_coords)
                            center_y = np.mean(y_coords)
                            current_hand_positions.append((center_x, center_y))
                        
                        if prev_hand_positions is not None:
                            velocity = 0.0
                            for i, pos in enumerate(current_hand_positions):
                                if i < len(prev_hand_positions):
                                    prev_pos = prev_hand_positions[i]
                                    dist = np.sqrt((pos[0] - prev_pos[0])**2 + (pos[1] - prev_pos[1])**2)
                                    velocity += dist
                            if len(current_hand_positions) > 0:
                                velocity /= len(current_hand_positions)
                            score = velocity
                        else:
                            score = 1.0
                        
                        prev_hand_positions = current_hand_positions
                    else:
                        if prev_gray is not None:
                            diff = cv2.absdiff(prev_gray, gray)
                            score = np.mean(diff)
                        else:
                            score = 0.0
                else:
                    if prev_gray is not None:
                        diff = cv2.absdiff(prev_gray, gray)
                        score = np.mean(diff)
                    else:
                        score = 0.0
                
                all_frames.append({'frame_idx': idx, 'score': score})
                prev_gray = gray
                idx += 1
            
            cap.release()
            return all_frames
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to get all frame scores: {e}")
            return None
    
    def _plot_motion_scores(self, frames: List[Dict], output_dir: Path, video_name: str, 
                           all_frames_data: Optional[List[Dict]] = None) -> Optional[str]:
        """Plot motion scores over frame indices."""
        try:
            frame_indices = [f['frame_idx'] for f in frames]
            scores = [f['score'] for f in frames]
            
            fig, ax = plt.subplots(figsize=(12, 6))
            
            # Plot all frame scores as background if available
            if all_frames_data:
                all_indices = [f['frame_idx'] for f in all_frames_data]
                all_score_values = [f['score'] for f in all_frames_data]
                ax.plot(all_indices, all_score_values, 'lightgray', linewidth=1, alpha=0.5, 
                       label='All Frames', zorder=1)
            else:
                # Fallback: use selected frames only
                all_scores = sorted(frames, key=lambda x: x['frame_idx'])
                all_indices = [f['frame_idx'] for f in all_scores]
                all_score_values = [f['score'] for f in all_scores]
                ax.plot(all_indices, all_score_values, 'lightgray', linewidth=1, alpha=0.5, 
                       label='Selected Frames', zorder=1)
            
            # Highlight selected frames
            ax.scatter(frame_indices, scores, c='red', s=100, zorder=5, 
                      label='Selected Key Frames', edgecolors='darkred', linewidths=2)
            ax.plot(frame_indices, scores, 'r--', linewidth=2, alpha=0.7, zorder=4)
            
            ax.set_xlabel('Frame Index', fontsize=12, fontweight='bold')
            ax.set_ylabel('Motion Score', fontsize=12, fontweight='bold')
            ax.set_title(f'Motion Score Analysis - {video_name}', fontsize=14, fontweight='bold')
            ax.legend(loc='best', fontsize=10)
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            output_path = output_dir / f"{video_name}_motion_scores.png"
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            return str(output_path)
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to plot motion scores: {e}")
            return None
    
    def _plot_hand_trajectory(self, frames: List[Dict], output_dir: Path, video_name: str) -> Optional[str]:
        """Plot hand trajectory across frames."""
        try:
            fig, ax = plt.subplots(figsize=(10, 8))
            
            colors = ['red', 'blue', 'green', 'orange']
            color_idx = 0
            
            for frame in frames:
                hand_features = frame.get('hand_features')
                if hand_features and hand_features.get('hand_positions'):
                    positions = hand_features['hand_positions']
                    frame_idx = frame['frame_idx']
                    
                    for i, pos in enumerate(positions):
                        if i < len(colors):
                            color = colors[i % len(colors)]
                        else:
                            color = 'gray'
                        
                        ax.scatter(pos[0], pos[1], c=color, s=50, alpha=0.6, 
                                  edgecolors='black', linewidths=1)
                        
                        # Add frame index annotation
                        ax.annotate(f'F{frame_idx}', (pos[0], pos[1]), 
                                   fontsize=8, alpha=0.7)
            
            # Draw trajectory lines if we have multiple frames
            if len(frames) > 1:
                for frame in frames:
                    hand_features = frame.get('hand_features')
                    if hand_features and hand_features.get('hand_positions'):
                        positions = hand_features['hand_positions']
                        if len(positions) > 0:
                            x_coords = [p[0] for p in positions]
                            y_coords = [p[1] for p in positions]
                            ax.plot(x_coords, y_coords, '--', alpha=0.3, linewidth=1)
            
            ax.set_xlabel('X Position (pixels)', fontsize=12, fontweight='bold')
            ax.set_ylabel('Y Position (pixels)', fontsize=12, fontweight='bold')
            ax.set_title(f'Hand Trajectory Visualization - {video_name}', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.invert_yaxis()  # Invert Y axis to match image coordinates
            
            plt.tight_layout()
            
            output_path = output_dir / f"{video_name}_hand_trajectory.png"
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            return str(output_path)
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to plot hand trajectory: {e}")
            return None
    
    def _plot_velocity_distribution(self, frames: List[Dict], output_dir: Path, video_name: str) -> Optional[str]:
        """Plot velocity distribution histogram."""
        try:
            velocities = []
            for frame in frames:
                hand_features = frame.get('hand_features')
                if hand_features and hand_features.get('velocity', 0) > 0:
                    velocities.append(hand_features['velocity'])
            
            if not velocities:
                return None
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
            
            # Histogram
            ax1.hist(velocities, bins=20, color='steelblue', edgecolor='black', alpha=0.7)
            ax1.set_xlabel('Velocity (pixels/frame)', fontsize=12, fontweight='bold')
            ax1.set_ylabel('Frequency', fontsize=12, fontweight='bold')
            ax1.set_title('Velocity Distribution', fontsize=13, fontweight='bold')
            ax1.grid(True, alpha=0.3, axis='y')
            
            # Box plot
            bp = ax2.boxplot(velocities, vert=True, patch_artist=True)
            bp['boxes'][0].set_facecolor('lightblue')
            bp['boxes'][0].set_alpha(0.7)
            ax2.set_ylabel('Velocity (pixels/frame)', fontsize=12, fontweight='bold')
            ax2.set_title('Velocity Statistics', fontsize=13, fontweight='bold')
            ax2.grid(True, alpha=0.3, axis='y')
            
            # Add statistics text
            mean_vel = np.mean(velocities)
            std_vel = np.std(velocities)
            median_vel = np.median(velocities)
            stats_text = f'Mean: {mean_vel:.2f}\nStd: {std_vel:.2f}\nMedian: {median_vel:.2f}'
            ax2.text(0.02, 0.98, stats_text, transform=ax2.transAxes,
                    fontsize=10, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            
            plt.suptitle(f'Velocity Analysis - {video_name}', fontsize=14, fontweight='bold', y=1.02)
            plt.tight_layout()
            
            output_path = output_dir / f"{video_name}_velocity_distribution.png"
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            return str(output_path)
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to plot velocity distribution: {e}")
            return None
    
    def _create_detection_overlays(self, video_path: str, frames: List[Dict], 
                                   output_dir: Path, video_name: str) -> Optional[List[str]]:
        """Create frames with hand detection overlays."""
        if not MP_AVAILABLE:
            if self.logger:
                self.logger.warning("MediaPipe not available, cannot create detection overlays")
            print("  ⚠ MediaPipe not available, skipping detection overlays")
            return None
        
        if not self.hands:
            if self.logger:
                self.logger.warning("Hands detector not initialized, cannot create detection overlays")
            print("  ⚠ Hands detector not initialized, skipping detection overlays")
            return None
        
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return None
            
            overlay_dir = output_dir / "detection_overlays"
            overlay_dir.mkdir(exist_ok=True)
            
            saved_paths = []
            mp_drawing = mp.solutions.drawing_utils
            mp_hands = mp.solutions.hands
            
            for frame_info in frames:
                frame_idx = frame_info['frame_idx']
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                
                if not ret:
                    continue
                
                # Process frame with MediaPipe
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.hands.process(frame_rgb)
                
                # Draw hand landmarks
                annotated_frame = frame.copy()
                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        mp_drawing.draw_landmarks(
                            annotated_frame,
                            hand_landmarks,
                            mp_hands.HAND_CONNECTIONS,
                            mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                            mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2)
                        )
                
                # Add text annotations
                score = frame_info.get('score', 0.0)
                hand_features = frame_info.get('hand_features', {})
                num_hands = hand_features.get('num_hands', 0)
                velocity = hand_features.get('velocity', 0.0)
                
                cv2.putText(annotated_frame, f"Frame: {frame_idx}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(annotated_frame, f"Score: {score:.2f}", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(annotated_frame, f"Hands: {num_hands}", (10, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(annotated_frame, f"Velocity: {velocity:.2f}", (10, 120),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                
                output_path = overlay_dir / f"frame_{frame_idx:04d}_overlay.jpg"
                cv2.imwrite(str(output_path), annotated_frame)
                saved_paths.append(str(output_path))
            
            cap.release()
            
            if saved_paths:
                print(f"  ✓ Saved {len(saved_paths)} detection overlay images to: {overlay_dir}")
                return saved_paths
            else:
                print("  ⚠ No detection overlay images were created")
                return None
        except Exception as e:
            error_msg = f"Failed to create detection overlays: {e}"
            if self.logger:
                self.logger.error(error_msg)
            print(f"  ✗ {error_msg}")
            import traceback
            traceback.print_exc()
            return None
    
    def _create_selection_comparison(self, frames: List[Dict], output_dir: Path, video_name: str) -> Optional[str]:
        """Create a comparison plot showing frame selection criteria."""
        try:
            fig, axes = plt.subplots(2, 1, figsize=(12, 10))
            
            # Top plot: Score distribution
            scores = [f['score'] for f in frames]
            frame_indices = [f['frame_idx'] for f in frames]
            
            axes[0].bar(range(len(scores)), scores, color='steelblue', alpha=0.7, edgecolor='black')
            axes[0].set_xlabel('Selected Frame Index (in selection order)', fontsize=11, fontweight='bold')
            axes[0].set_ylabel('Motion Score', fontsize=11, fontweight='bold')
            axes[0].set_title('Motion Scores of Selected Key Frames', fontsize=12, fontweight='bold')
            axes[0].grid(True, alpha=0.3, axis='y')
            
            # Add frame index labels
            for i, (idx, score) in enumerate(zip(frame_indices, scores)):
                axes[0].text(i, score, f'F{idx}', ha='center', va='bottom', fontsize=8)
            
            # Bottom plot: Temporal distribution
            axes[1].scatter(frame_indices, [1] * len(frame_indices), 
                          s=200, c='red', marker='|', linewidths=3, zorder=5)
            axes[1].set_xlabel('Frame Index in Video', fontsize=11, fontweight='bold')
            axes[1].set_ylabel('Selection', fontsize=11, fontweight='bold')
            axes[1].set_title('Temporal Distribution of Selected Frames', fontsize=12, fontweight='bold')
            axes[1].set_ylim(0.5, 1.5)
            axes[1].set_yticks([1])
            axes[1].set_yticklabels(['Selected'])
            axes[1].grid(True, alpha=0.3, axis='x')
            
            plt.suptitle(f'Frame Selection Analysis - {video_name}', fontsize=14, fontweight='bold')
            plt.tight_layout()
            
            output_path = output_dir / f"{video_name}_selection_comparison.png"
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            return str(output_path)
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to create selection comparison: {e}")
            return None
    
    def _create_statistical_summary(self, frames: List[Dict], output_dir: Path, video_name: str) -> Optional[str]:
        """Create a comprehensive statistical summary plot."""
        try:
            # Collect statistics
            scores = [f['score'] for f in frames]
            num_hands_list = []
            velocities = []
            
            for frame in frames:
                hand_features = frame.get('hand_features', {})
                num_hands_list.append(hand_features.get('num_hands', 0))
                if hand_features.get('velocity', 0) > 0:
                    velocities.append(hand_features['velocity'])
            
            fig = plt.figure(figsize=(16, 10))
            gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
            
            # 1. Score statistics
            ax1 = fig.add_subplot(gs[0, 0])
            ax1.boxplot(scores, vert=True, patch_artist=True)
            ax1.get_children()[0].set_facecolor('lightcoral')
            ax1.set_ylabel('Motion Score', fontsize=10, fontweight='bold')
            ax1.set_title('Score Distribution', fontsize=11, fontweight='bold')
            ax1.grid(True, alpha=0.3, axis='y')
            
            # 2. Number of hands
            ax2 = fig.add_subplot(gs[0, 1])
            if num_hands_list:
                unique_hands, counts = np.unique(num_hands_list, return_counts=True)
                ax2.bar(unique_hands, counts, color='lightblue', edgecolor='black', alpha=0.7)
                ax2.set_xlabel('Number of Hands', fontsize=10, fontweight='bold')
                ax2.set_ylabel('Frequency', fontsize=10, fontweight='bold')
                ax2.set_title('Hand Detection Frequency', fontsize=11, fontweight='bold')
                ax2.grid(True, alpha=0.3, axis='y')
            
            # 3. Velocity over time
            ax3 = fig.add_subplot(gs[0, 2])
            if velocities:
                frame_indices_with_velocity = [f['frame_idx'] for f in frames 
                                              if f.get('hand_features', {}).get('velocity', 0) > 0]
                velocities_ordered = [f.get('hand_features', {}).get('velocity', 0) 
                                     for f in frames if f.get('hand_features', {}).get('velocity', 0) > 0]
                ax3.plot(frame_indices_with_velocity, velocities_ordered, 'o-', 
                        color='green', linewidth=2, markersize=6)
                ax3.set_xlabel('Frame Index', fontsize=10, fontweight='bold')
                ax3.set_ylabel('Velocity', fontsize=10, fontweight='bold')
                ax3.set_title('Velocity Over Time', fontsize=11, fontweight='bold')
                ax3.grid(True, alpha=0.3)
            
            # 4. Score histogram
            ax4 = fig.add_subplot(gs[1, 0])
            ax4.hist(scores, bins=15, color='steelblue', edgecolor='black', alpha=0.7)
            ax4.set_xlabel('Motion Score', fontsize=10, fontweight='bold')
            ax4.set_ylabel('Frequency', fontsize=10, fontweight='bold')
            ax4.set_title('Score Histogram', fontsize=11, fontweight='bold')
            ax4.grid(True, alpha=0.3, axis='y')
            
            # 5. Velocity histogram
            ax5 = fig.add_subplot(gs[1, 1])
            if velocities:
                ax5.hist(velocities, bins=15, color='lightgreen', edgecolor='black', alpha=0.7)
                ax5.set_xlabel('Velocity', fontsize=10, fontweight='bold')
                ax5.set_ylabel('Frequency', fontsize=10, fontweight='bold')
                ax5.set_title('Velocity Histogram', fontsize=11, fontweight='bold')
                ax5.grid(True, alpha=0.3, axis='y')
            
            # 6. Summary statistics text
            ax6 = fig.add_subplot(gs[1, 2])
            ax6.axis('off')
            
            stats_text = f"""
            Statistical Summary
            
            Total Frames Selected: {len(frames)}
            
            Motion Scores:
              Mean: {np.mean(scores):.3f}
              Std: {np.std(scores):.3f}
              Min: {np.min(scores):.3f}
              Max: {np.max(scores):.3f}
              Median: {np.median(scores):.3f}
            """
            
            if velocities:
                stats_text += f"""
            
            Velocity:
              Mean: {np.mean(velocities):.3f}
              Std: {np.std(velocities):.3f}
              Min: {np.min(velocities):.3f}
              Max: {np.max(velocities):.3f}
              Median: {np.median(velocities):.3f}
            """
            
            if num_hands_list:
                stats_text += f"""
            
            Hand Detection:
              Avg Hands/Frame: {np.mean(num_hands_list):.2f}
              Max Hands: {int(np.max(num_hands_list))}
              Frames with Hands: {sum(1 for n in num_hands_list if n > 0)}/{len(num_hands_list)}
            """
            
            ax6.text(0.1, 0.9, stats_text, transform=ax6.transAxes,
                    fontsize=10, verticalalignment='top', family='monospace',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            
            # 7. Score vs Velocity scatter (if available)
            ax7 = fig.add_subplot(gs[2, :])
            if velocities:
                scores_with_velocity = [f['score'] for f in frames 
                                       if f.get('hand_features', {}).get('velocity', 0) > 0]
                ax7.scatter(scores_with_velocity, velocities, alpha=0.6, s=100, 
                           c='purple', edgecolors='black', linewidths=1)
                ax7.set_xlabel('Motion Score', fontsize=11, fontweight='bold')
                ax7.set_ylabel('Velocity (pixels/frame)', fontsize=11, fontweight='bold')
                ax7.set_title('Score vs Velocity Correlation', fontsize=12, fontweight='bold')
                ax7.grid(True, alpha=0.3)
                
                # Add correlation coefficient
                if len(scores_with_velocity) > 1:
                    corr = np.corrcoef(scores_with_velocity, velocities)[0, 1]
                    ax7.text(0.05, 0.95, f'Correlation: {corr:.3f}', 
                            transform=ax7.transAxes, fontsize=11,
                            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7),
                            verticalalignment='top')
            else:
                ax7.axis('off')
                ax7.text(0.5, 0.5, 'No velocity data available', 
                        transform=ax7.transAxes, ha='center', va='center', fontsize=12)
            
            plt.suptitle(f'Comprehensive Statistical Analysis - {video_name}', 
                        fontsize=16, fontweight='bold', y=0.995)
            
            output_path = output_dir / f"{video_name}_statistical_summary.png"
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            return str(output_path)
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to create statistical summary: {e}")
            return None
    
    def generate_stereo_visualizations(
        self,
        left_video_path: str,
        right_video_path: str,
        left_frames: List[Dict],
        right_frames: List[Dict],
        output_dir: Union[str, Path],
        video_name: str = "stereo_visualizations",
        add_timestamp: bool = True
    ) -> Dict[str, str]:
        """Generate comprehensive visualizations for stereo camera system.

        Visualization is currently disabled (focus on key frame extraction only).
        """
        if not MATPLOTLIB_AVAILABLE or not ENABLE_VISUALIZATION:
            if self.logger:
                self.logger.warning("Visualization disabled or Matplotlib not available, skipping generate_stereo_visualizations")
            return {}
        
        output_dir = Path(output_dir)
        
        # Generate folder name with timestamp if requested
        if add_timestamp:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            folder_name = f"{timestamp}_{video_name}_viz"
        else:
            folder_name = f"{video_name}_viz"
        
        viz_dir = output_dir / folder_name
        viz_dir.mkdir(parents=True, exist_ok=True)
        
        saved_paths = {}
        
        # 1. Generate individual visualizations for left camera
        if left_frames:
            print("\n4a. Generating visualizations for left camera...")
            left_viz = self.generate_visualizations(
                left_video_path, left_frames, viz_dir, "left_camera", 
                add_timestamp=False, include_all_frames=True
            )
            for key, path in left_viz.items():
                saved_paths[f"left_{key}"] = path
        
        # 2. Generate individual visualizations for right camera
        if right_frames:
            print("4b. Generating visualizations for right camera...")
            right_viz = self.generate_visualizations(
                right_video_path, right_frames, viz_dir, "right_camera",
                add_timestamp=False, include_all_frames=True
            )
            for key, path in right_viz.items():
                saved_paths[f"right_{key}"] = path
        
        # 3. Stereo motion score comparison - DISABLED
        # comparison_path = self._plot_stereo_motion_comparison(
        #     left_frames, right_frames, viz_dir, video_name
        # )
        # if comparison_path:
        #     saved_paths['stereo_motion_comparison'] = comparison_path
        
        # 4. Synchronized frame comparison - DISABLED
        # sync_path = self._create_synchronized_frame_comparison(
        #     left_video_path, right_video_path, left_frames, right_frames, viz_dir, video_name
        # )
        # if sync_path:
        #     saved_paths['synchronized_frames'] = sync_path
        
        # 5. Algorithm workflow diagram - DISABLED
        # workflow_path = self._create_algorithm_workflow_diagram(viz_dir, video_name)
        # if workflow_path:
        #     saved_paths['algorithm_workflow'] = workflow_path
        
        # 6. Processing pipeline visualization
        pipeline_path = self._create_processing_pipeline_viz(
            left_frames, right_frames, viz_dir, video_name
        )
        if pipeline_path:
            saved_paths['processing_pipeline'] = pipeline_path
        
        if self.logger:
            self.logger.info(f"Generated {len(saved_paths)} stereo visualization files in {viz_dir}")
        
        # Generate comprehensive report
        report_path = self._generate_visualization_report(
            left_video_path, right_video_path, left_frames, right_frames,
            saved_paths, viz_dir, video_name
        )
        if report_path:
            saved_paths['visualization_report'] = report_path
        
        return saved_paths
    
    def _plot_stereo_motion_comparison(
        self, left_frames: List[Dict], right_frames: List[Dict], 
        output_dir: Path, video_name: str
    ) -> Optional[str]:
        """Plot motion score comparison between left and right cameras."""
        try:
            fig, axes = plt.subplots(2, 1, figsize=(14, 10))
            
            # Top plot: Frame indices and scores
            left_indices = [f['frame_idx'] for f in left_frames]
            left_scores = [f['score'] for f in left_frames]
            right_indices = [f['frame_idx'] for f in right_frames]
            right_scores = [f['score'] for f in right_frames]
            
            axes[0].plot(left_indices, left_scores, 'o-', color='blue', 
                        linewidth=2, markersize=8, label='Left Camera', alpha=0.8)
            axes[0].plot(right_indices, right_scores, 's-', color='red', 
                        linewidth=2, markersize=8, label='Right Camera', alpha=0.8)
            axes[0].set_xlabel('Frame Index', fontsize=12, fontweight='bold')
            axes[0].set_ylabel('Motion Score', fontsize=12, fontweight='bold')
            axes[0].set_title('Motion Score Comparison: Left vs Right Camera', 
                            fontsize=14, fontweight='bold')
            axes[0].legend(loc='best', fontsize=11)
            axes[0].grid(True, alpha=0.3)
            
            # Bottom plot: Score distribution comparison
            axes[1].hist(left_scores, bins=15, alpha=0.6, color='blue', 
                        label='Left Camera', edgecolor='black')
            axes[1].hist(right_scores, bins=15, alpha=0.6, color='red', 
                        label='Right Camera', edgecolor='black')
            axes[1].set_xlabel('Motion Score', fontsize=12, fontweight='bold')
            axes[1].set_ylabel('Frequency', fontsize=12, fontweight='bold')
            axes[1].set_title('Motion Score Distribution Comparison', 
                            fontsize=14, fontweight='bold')
            axes[1].legend(loc='best', fontsize=11)
            axes[1].grid(True, alpha=0.3, axis='y')
            
            # Add statistics text
            left_mean = np.mean(left_scores)
            right_mean = np.mean(right_scores)
            stats_text = f'Left Camera: Mean={left_mean:.3f}, Std={np.std(left_scores):.3f}\n'
            stats_text += f'Right Camera: Mean={right_mean:.3f}, Std={np.std(right_scores):.3f}'
            axes[1].text(0.02, 0.98, stats_text, transform=axes[1].transAxes,
                        fontsize=10, verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
            
            plt.tight_layout()
            
            output_path = output_dir / f"{video_name}_stereo_motion_comparison.png"
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            return str(output_path)
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to plot stereo motion comparison: {e}")
            return None
    
    def _create_synchronized_frame_comparison(
        self, left_video_path: str, right_video_path: str,
        left_frames: List[Dict], right_frames: List[Dict],
        output_dir: Path, video_name: str
    ) -> Optional[str]:
        """Create side-by-side comparison of synchronized frames."""
        try:
            # Find common frame indices or closest matches
            left_indices = {f['frame_idx']: f for f in left_frames}
            right_indices = {f['frame_idx']: f for f in right_frames}
            
            # Get all unique frame indices
            all_indices = sorted(set(list(left_indices.keys()) + list(right_indices.keys())))
            
            if not all_indices:
                return None
            
            # Create a grid of comparisons
            n_frames = min(len(all_indices), 5)  # Show up to 5 comparisons
            fig, axes = plt.subplots(n_frames, 2, figsize=(12, 3 * n_frames))
            
            if n_frames == 1:
                axes = axes.reshape(1, -1)
            
            cap_left = cv2.VideoCapture(left_video_path)
            cap_right = cv2.VideoCapture(right_video_path)
            
            for i, frame_idx in enumerate(all_indices[:n_frames]):
                # Get left frame
                if frame_idx in left_indices:
                    cap_left.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                    ret, left_frame = cap_left.read()
                    if ret:
                        left_frame_rgb = cv2.cvtColor(left_frame, cv2.COLOR_BGR2RGB)
                        axes[i, 0].imshow(left_frame_rgb)
                        axes[i, 0].set_title(f'Left Camera - Frame {frame_idx}\nScore: {left_indices[frame_idx]["score"]:.3f}', 
                                           fontsize=10, fontweight='bold')
                    else:
                        axes[i, 0].text(0.5, 0.5, 'Frame not available', 
                                       ha='center', va='center', transform=axes[i, 0].transAxes)
                        axes[i, 0].set_title(f'Left Camera - Frame {frame_idx}', fontsize=10)
                else:
                    axes[i, 0].text(0.5, 0.5, 'Frame not extracted', 
                                   ha='center', va='center', transform=axes[i, 0].transAxes)
                    axes[i, 0].set_title(f'Left Camera - Frame {frame_idx}', fontsize=10)
                
                axes[i, 0].axis('off')
                
                # Get right frame
                if frame_idx in right_indices:
                    cap_right.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                    ret, right_frame = cap_right.read()
                    if ret:
                        right_frame_rgb = cv2.cvtColor(right_frame, cv2.COLOR_BGR2RGB)
                        axes[i, 1].imshow(right_frame_rgb)
                        axes[i, 1].set_title(f'Right Camera - Frame {frame_idx}\nScore: {right_indices[frame_idx]["score"]:.3f}', 
                                           fontsize=10, fontweight='bold')
                    else:
                        axes[i, 1].text(0.5, 0.5, 'Frame not available', 
                                       ha='center', va='center', transform=axes[i, 1].transAxes)
                        axes[i, 1].set_title(f'Right Camera - Frame {frame_idx}', fontsize=10)
                else:
                    axes[i, 1].text(0.5, 0.5, 'Frame not extracted', 
                                   ha='center', va='center', transform=axes[i, 1].transAxes)
                    axes[i, 1].set_title(f'Right Camera - Frame {frame_idx}', fontsize=10)
                
                axes[i, 1].axis('off')
            
            cap_left.release()
            cap_right.release()
            
            plt.suptitle('Synchronized Frame Comparison: Left vs Right Camera', 
                        fontsize=14, fontweight='bold', y=0.995)
            plt.tight_layout()
            
            output_path = output_dir / f"{video_name}_synchronized_frames.png"
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            return str(output_path)
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to create synchronized frame comparison: {e}")
            return None
    
    def _create_algorithm_workflow_diagram(self, output_dir: Path, video_name: str) -> Optional[str]:
        """Create a flowchart diagram of the algorithm workflow."""
        try:
            fig, ax = plt.subplots(figsize=(14, 10))
            ax.axis('off')
            
            # Define boxes and their positions
            boxes = [
                ("Stereo Video\nInput", 0.5, 0.9, 'lightblue'),
                ("Frame Reading\n& Preprocessing", 0.5, 0.75, 'lightgreen'),
                ("MediaPipe\nHand Detection", 0.3, 0.6, 'lightyellow'),
                ("MediaPipe\nHand Detection", 0.7, 0.6, 'lightyellow'),
                ("Motion Score\nCalculation", 0.3, 0.45, 'lightcoral'),
                ("Motion Score\nCalculation", 0.7, 0.45, 'lightcoral'),
                ("Frame Selection\n(Top N)", 0.3, 0.3, 'lightpink'),
                ("Frame Selection\n(Top N)", 0.7, 0.3, 'lightpink'),
                ("Frame Extraction\n& Encoding", 0.5, 0.15, 'lightsteelblue'),
                ("Output:\nKey Frames", 0.5, 0.02, 'wheat'),
            ]
            
            # Draw boxes
            for text, x, y, color in boxes:
                box = patches.FancyBboxPatch(
                    (x-0.08, y-0.04), 0.16, 0.08,
                    boxstyle="round,pad=0.01",
                    facecolor=color,
                    edgecolor='black',
                    linewidth=2
                )
                ax.add_patch(box)
                ax.text(x, y, text, ha='center', va='center', 
                       fontsize=9, fontweight='bold', wrap=True)
            
            # Draw arrows
            arrows = [
                (0.5, 0.86, 0.5, 0.79),  # Input -> Preprocessing
                (0.5, 0.71, 0.3, 0.64),  # Preprocessing -> Left Detection
                (0.5, 0.71, 0.7, 0.64),  # Preprocessing -> Right Detection
                (0.3, 0.56, 0.3, 0.49),  # Left Detection -> Left Score
                (0.7, 0.56, 0.7, 0.49),  # Right Detection -> Right Score
                (0.3, 0.41, 0.3, 0.34),  # Left Score -> Left Selection
                (0.7, 0.41, 0.7, 0.34),  # Right Score -> Right Selection
                (0.3, 0.26, 0.5, 0.19),   # Left Selection -> Extraction
                (0.7, 0.26, 0.5, 0.19),   # Right Selection -> Extraction
                (0.5, 0.11, 0.5, 0.06),   # Extraction -> Output
            ]
            
            for x1, y1, x2, y2 in arrows:
                ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                           arrowprops=dict(arrowstyle='->', lw=2, color='black'))
            
            # Add labels
            ax.text(0.15, 0.6, 'Left\nCamera', ha='center', va='center',
                   fontsize=10, fontweight='bold', bbox=dict(boxstyle='round', 
                   facecolor='lightblue', alpha=0.5))
            ax.text(0.85, 0.6, 'Right\nCamera', ha='center', va='center',
                   fontsize=10, fontweight='bold', bbox=dict(boxstyle='round', 
                   facecolor='lightcoral', alpha=0.5))
            
            ax.set_title('Stereo Camera Frame Extraction Algorithm Workflow', 
                        fontsize=16, fontweight='bold', pad=20)
            
            plt.tight_layout()
            
            output_path = output_dir / f"{video_name}_algorithm_workflow.png"
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            return str(output_path)
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to create algorithm workflow diagram: {e}")
            return None
    
    def _create_processing_pipeline_viz(
        self, left_frames: List[Dict], right_frames: List[Dict],
        output_dir: Path, video_name: str
    ) -> Optional[str]:
        """Create a visualization showing the processing pipeline with statistics."""
        try:
            fig = plt.figure(figsize=(16, 10))
            gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
            
            # 1. Processing steps timeline
            ax1 = fig.add_subplot(gs[0, :])
            steps = ['Video Input', 'Frame Reading', 'Hand Detection', 
                    'Motion Scoring', 'Frame Selection', 'Frame Extraction']
            left_counts = [len(left_frames)] * 6
            right_counts = [len(right_frames)] * 6
            
            x = np.arange(len(steps))
            width = 0.35
            
            ax1.bar(x - width/2, left_counts, width, label='Left Camera', 
                   color='blue', alpha=0.7, edgecolor='black')
            ax1.bar(x + width/2, right_counts, width, label='Right Camera', 
                   color='red', alpha=0.7, edgecolor='black')
            
            ax1.set_xlabel('Processing Steps', fontsize=12, fontweight='bold')
            ax1.set_ylabel('Number of Frames', fontsize=12, fontweight='bold')
            ax1.set_title('Frame Processing Pipeline - Frame Count at Each Stage', 
                         fontsize=13, fontweight='bold')
            ax1.set_xticks(x)
            ax1.set_xticklabels(steps, rotation=45, ha='right')
            ax1.legend(loc='upper right')
            ax1.grid(True, alpha=0.3, axis='y')
            
            # 2. Score statistics comparison
            ax2 = fig.add_subplot(gs[1, 0])
            if left_frames and right_frames:
                left_scores = [f['score'] for f in left_frames]
                right_scores = [f['score'] for f in right_frames]
                
                data = [left_scores, right_scores]
                bp = ax2.boxplot(data, labels=['Left', 'Right'], patch_artist=True)
                bp['boxes'][0].set_facecolor('lightblue')
                bp['boxes'][1].set_facecolor('lightcoral')
                
                ax2.set_ylabel('Motion Score', fontsize=11, fontweight='bold')
                ax2.set_title('Score Distribution', fontsize=12, fontweight='bold')
                ax2.grid(True, alpha=0.3, axis='y')
            
            # 3. Frame index distribution
            ax3 = fig.add_subplot(gs[1, 1])
            if left_frames and right_frames:
                left_indices = [f['frame_idx'] for f in left_frames]
                right_indices = [f['frame_idx'] for f in right_frames]
                
                ax3.scatter(left_indices, [1]*len(left_indices), 
                           s=100, c='blue', alpha=0.6, label='Left', marker='o')
                ax3.scatter(right_indices, [2]*len(right_indices), 
                           s=100, c='red', alpha=0.6, label='Right', marker='s')
                
                ax3.set_xlabel('Frame Index', fontsize=11, fontweight='bold')
                ax3.set_ylabel('Camera', fontsize=11, fontweight='bold')
                ax3.set_yticks([1, 2])
                ax3.set_yticklabels(['Left', 'Right'])
                ax3.set_title('Selected Frame Distribution', fontsize=12, fontweight='bold')
                ax3.legend()
                ax3.grid(True, alpha=0.3, axis='x')
            
            # 4. Processing summary statistics
            ax4 = fig.add_subplot(gs[1, 2])
            ax4.axis('off')
            
            summary_text = "Processing Summary\n\n"
            summary_text += f"Left Camera:\n"
            if left_frames:
                summary_text += f"  • Frames extracted: {len(left_frames)}\n"
                summary_text += f"  • Avg score: {np.mean([f['score'] for f in left_frames]):.3f}\n"
                summary_text += f"  • Score std: {np.std([f['score'] for f in left_frames]):.3f}\n"
                left_hands = [f.get('hand_features', {}).get('num_hands', 0) for f in left_frames]
                if left_hands:
                    summary_text += f"  • Avg hands: {np.mean(left_hands):.1f}\n"
            
            summary_text += f"\nRight Camera:\n"
            if right_frames:
                summary_text += f"  • Frames extracted: {len(right_frames)}\n"
                summary_text += f"  • Avg score: {np.mean([f['score'] for f in right_frames]):.3f}\n"
                summary_text += f"  • Score std: {np.std([f['score'] for f in right_frames]):.3f}\n"
                right_hands = [f.get('hand_features', {}).get('num_hands', 0) for f in right_frames]
                if right_hands:
                    summary_text += f"  • Avg hands: {np.mean(right_hands):.1f}\n"
            
            ax4.text(0.1, 0.9, summary_text, transform=ax4.transAxes,
                    fontsize=10, verticalalignment='top', family='monospace',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
            
            # 5. Velocity comparison (if available)
            ax5 = fig.add_subplot(gs[2, :])
            if left_frames and right_frames:
                left_velocities = [f.get('hand_features', {}).get('velocity', 0) 
                                 for f in left_frames if f.get('hand_features', {}).get('velocity', 0) > 0]
                right_velocities = [f.get('hand_features', {}).get('velocity', 0) 
                                   for f in right_frames if f.get('hand_features', {}).get('velocity', 0) > 0]
                
                if left_velocities and right_velocities:
                    ax5.plot(range(len(left_velocities)), left_velocities, 
                            'o-', color='blue', linewidth=2, markersize=6, label='Left Camera')
                    ax5.plot(range(len(right_velocities)), right_velocities, 
                            's-', color='red', linewidth=2, markersize=6, label='Right Camera')
                    ax5.set_xlabel('Frame Sequence', fontsize=11, fontweight='bold')
                    ax5.set_ylabel('Hand Velocity', fontsize=11, fontweight='bold')
                    ax5.set_title('Hand Velocity Comparison Across Selected Frames', 
                                fontsize=12, fontweight='bold')
                    ax5.legend()
                    ax5.grid(True, alpha=0.3)
                else:
                    ax5.text(0.5, 0.5, 'No velocity data available', 
                           transform=ax5.transAxes, ha='center', va='center', fontsize=12)
                    ax5.axis('off')
            else:
                ax5.axis('off')
            
            plt.suptitle('Stereo Camera Frame Extraction - Processing Pipeline Analysis', 
                        fontsize=16, fontweight='bold', y=0.995)
            
            output_path = output_dir / f"{video_name}_processing_pipeline.png"
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            return str(output_path)
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to create processing pipeline visualization: {e}")
            return None
    
    def extract_frame_from_video(self, video_path: str, frame_idx: int) -> Optional[np.ndarray]:
        """Extract a specific frame from video by frame index."""
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                if self.logger:
                    self.logger.error(f"Failed to open video: {video_path}")
                return None
            
            # Set frame position
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            cap.release()
            
            if ret:
                return frame
            else:
                if self.logger:
                    self.logger.warning(f"Failed to extract frame {frame_idx} from {video_path}")
                return None
        except Exception as e:
            if self.logger:
                self.logger.error(f"Error extracting frame {frame_idx} from {video_path}: {e}")
            return None
    
    def save_stereo_pair_frames(
        self,
        left_frames: List[Dict],
        right_frames: List[Dict],
        left_video_path: Optional[str] = None,
        right_video_path: Optional[str] = None,
        output_dir: Optional[Union[str, Path]] = None,
        video_name: str = "stereo_pair_frames",
        add_timestamp: bool = True
    ) -> str:
        """Save stereo pair frames."""
        current_dir = Path(__file__).resolve().parent
        project_root = current_dir.parent.parent  # .../code
        if output_dir is None:
            output_dir = project_root / "data" / "Layer3SVA" / "stereo_XYZ_Results" / "selected_pair_frame"
        else:
            output_dir = Path(output_dir)
        
        # Generate folder name with timestamp if requested
        if add_timestamp:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            folder_name = f"{timestamp}_{video_name}"
        else:
            folder_name = video_name
        
        pair_dir = output_dir / folder_name
        pair_dir.mkdir(parents=True, exist_ok=True)
        
        saved_pairs = 0
        
        # Create dictionaries for quick lookup
        left_frame_dict = {f['frame_idx']: f for f in left_frames}
        right_frame_dict = {f['frame_idx']: f for f in right_frames}
        
        # Get all unique frame indices
        all_indices = sorted(set(list(left_frame_dict.keys()) + list(right_frame_dict.keys())))
        
        # Save pairs for each frame index
        for frame_idx in all_indices:
            left_frame_data = None
            right_frame_data = None
            
            # Get left frame (from extracted frames or video)
            if frame_idx in left_frame_dict:
                left_frame_data = left_frame_dict[frame_idx]
            elif left_video_path:
                # Extract from video
                frame = self.extract_frame_from_video(left_video_path, frame_idx)
                if frame is not None:
                    # Encode to base64
                    b64 = self._encode(frame)
                    if b64:
                        left_frame_data = {
                            'frame_idx': frame_idx,
                            'image_base64': b64
                        }
            
            # Get right frame (from extracted frames or video)
            if frame_idx in right_frame_dict:
                right_frame_data = right_frame_dict[frame_idx]
            elif right_video_path:
                # Extract from video
                frame = self.extract_frame_from_video(right_video_path, frame_idx)
                if frame is not None:
                    # Encode to base64
                    b64 = self._encode(frame)
                    if b64:
                        right_frame_data = {
                            'frame_idx': frame_idx,
                            'image_base64': b64
                        }
            
            # Save left frame if available
            if left_frame_data:
                try:
                    image_data = base64.b64decode(left_frame_data['image_base64'])
                    left_path = pair_dir / f"frame_{frame_idx:04d}_left.jpg"
                    with open(left_path, 'wb') as f:
                        f.write(image_data)
                except Exception as e:
                    if self.logger:
                        self.logger.error(f"Failed to save left pair frame {frame_idx}: {e}")
            
            # Save right frame if available
            if right_frame_data:
                try:
                    image_data = base64.b64decode(right_frame_data['image_base64'])
                    right_path = pair_dir / f"frame_{frame_idx:04d}_right.jpg"
                    with open(right_path, 'wb') as f:
                        f.write(image_data)
                except Exception as e:
                    if self.logger:
                        self.logger.error(f"Failed to save right pair frame {frame_idx}: {e}")
            
            # If both frames saved, increment counter
            if left_frame_data and right_frame_data:
                saved_pairs += 1
        
        if self.logger:
            self.logger.info(f"Saved {saved_pairs} stereo pair frames to {pair_dir}")
        
        return str(pair_dir)
    
    def _generate_visualization_report(
        self,
        left_video_path: str,
        right_video_path: str,
        left_frames: List[Dict],
        right_frames: List[Dict],
        saved_paths: Dict[str, str],
        output_dir: Path,
        video_name: str
    ) -> Optional[str]:
        """Generate a comprehensive report explaining all visualizations."""
        try:
            report_path = output_dir / f"{video_name}_visualization_report.md"
            
            with open(report_path, 'w', encoding='utf-8') as f:
                # Header
                f.write("# Stereo Camera Frame Extraction - Visualization Report\n\n")
                f.write(f"**Generated on:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                f.write("---\n\n")
                
                # Overview
                f.write("## 1. Overview\n\n")
                f.write("This report provides detailed explanations of all visualizations generated ")
                f.write("during the stereo camera frame extraction process. The system uses ")
                f.write("MediaPipe hand detection and motion analysis to identify key action ")
                f.write("moments in dual-camera video streams.\n\n")
                
                f.write("### Input Videos\n")
                f.write(f"- **Left Camera:** `{Path(left_video_path).name}`\n")
                f.write(f"- **Right Camera:** `{Path(right_video_path).name}`\n\n")
                
                f.write("### Extracted Frames Summary\n")
                if left_frames:
                    f.write(f"- **Left Camera:** {len(left_frames)} key frames extracted\n")
                    left_indices = [f['frame_idx'] for f in left_frames]
                    f.write(f"  - Frame indices: {left_indices}\n")
                    left_scores = [f['score'] for f in left_frames]
                    f.write(f"  - Average motion score: {np.mean(left_scores):.3f} ± {np.std(left_scores):.3f}\n")
                if right_frames:
                    f.write(f"- **Right Camera:** {len(right_frames)} key frames extracted\n")
                    right_indices = [f['frame_idx'] for f in right_frames]
                    f.write(f"  - Frame indices: {right_indices}\n")
                    right_scores = [f['score'] for f in right_frames]
                    f.write(f"  - Average motion score: {np.mean(right_scores):.3f} ± {np.std(right_scores):.3f}\n")
                f.write("\n---\n\n")
                
                # Left Camera Visualizations
                if left_frames:
                    f.write("## 2. Left Camera Visualizations\n\n")
                    
                    # Motion scores
                    if 'left_motion_scores' in saved_paths:
                        f.write("### 2.1 Motion Score Curve (`left_camera_motion_scores.png`)\n\n")
                        f.write("**Purpose:** Shows the motion scores calculated for all frames in the video, ")
                        f.write("with highlighted key frames selected by the algorithm.\n\n")
                        f.write("**Data Explanation:**\n")
                        f.write("- The gray line represents motion scores for all frames in the video\n")
                        f.write("- Red markers indicate the selected key frames with highest motion scores\n")
                        f.write("- Motion score is calculated based on hand movement velocity and trajectory changes\n")
                        f.write("- Higher scores indicate more significant motion/action moments\n\n")
                        left_scores = [f['score'] for f in left_frames]
                        f.write(f"**Statistics:**\n")
                        f.write(f"- Selected frames: {len(left_frames)}\n")
                        f.write(f"- Score range: {min(left_scores):.3f} - {max(left_scores):.3f}\n")
                        f.write(f"- Mean score: {np.mean(left_scores):.3f}\n")
                        f.write(f"- Standard deviation: {np.std(left_scores):.3f}\n\n")
                    
                    # Hand trajectory
                    if 'left_hand_trajectory' in saved_paths:
                        f.write("### 2.2 Hand Trajectory Visualization (`left_camera_hand_trajectory.png`)\n\n")
                        f.write("**Purpose:** Visualizes the spatial trajectory of detected hands across selected key frames.\n\n")
                        f.write("**Data Explanation:**\n")
                        f.write("- Each point represents the center position of a detected hand in a key frame\n")
                        f.write("- Different colors may represent different hands or different frames\n")
                        f.write("- Frame indices are annotated near each point\n")
                        f.write("- The trajectory shows the movement pattern of hands during the operation\n\n")
                        left_hands = [f.get('hand_features', {}).get('num_hands', 0) for f in left_frames]
                        total_hands = sum(left_hands)
                        f.write(f"**Statistics:**\n")
                        f.write(f"- Total hand detections: {total_hands}\n")
                        f.write(f"- Average hands per frame: {np.mean(left_hands):.2f}\n")
                        f.write(f"- Frames with hands detected: {sum(1 for h in left_hands if h > 0)}/{len(left_hands)}\n\n")
                    
                    # Velocity distribution
                    if 'left_velocity_distribution' in saved_paths:
                        f.write("### 2.3 Velocity Distribution (`left_camera_velocity_distribution.png`)\n\n")
                        f.write("**Purpose:** Shows the distribution of hand movement velocities across selected frames.\n\n")
                        f.write("**Data Explanation:**\n")
                        f.write("- Histogram shows the frequency distribution of velocity values\n")
                        f.write("- Box plot displays statistical measures (median, quartiles, outliers)\n")
                        f.write("- Velocity is measured in pixels per frame\n")
                        f.write("- Higher velocities indicate faster hand movements\n\n")
                        left_velocities = [f.get('hand_features', {}).get('velocity', 0) 
                                         for f in left_frames if f.get('hand_features', {}).get('velocity', 0) > 0]
                        if left_velocities:
                            f.write(f"**Statistics:**\n")
                            f.write(f"- Mean velocity: {np.mean(left_velocities):.3f} pixels/frame\n")
                            f.write(f"- Standard deviation: {np.std(left_velocities):.3f}\n")
                            f.write(f"- Median velocity: {np.median(left_velocities):.3f} pixels/frame\n")
                            f.write(f"- Velocity range: {min(left_velocities):.3f} - {max(left_velocities):.3f}\n\n")
                    
                    # Detection overlays
                    if 'left_detection_overlays' in saved_paths:
                        f.write("### 2.4 Hand Detection Overlays (`left_camera_detection_overlays/`)\n\n")
                        f.write("**Purpose:** Shows the original key frames with MediaPipe hand detection landmarks overlaid.\n\n")
                        f.write("**Data Explanation:**\n")
                        f.write("- Green lines and points represent detected hand landmarks\n")
                        f.write("- Each frame shows the hand pose at that moment\n")
                        f.write("- Text annotations display frame index, motion score, number of hands, and velocity\n")
                        f.write("- These overlays demonstrate the hand detection accuracy and pose estimation\n\n")
                    
                    # Selection comparison
                    if 'left_selection_comparison' in saved_paths:
                        f.write("### 2.5 Frame Selection Comparison (`left_camera_selection_comparison.png`)\n\n")
                        f.write("**Purpose:** Analyzes the frame selection process and temporal distribution.\n\n")
                        f.write("**Data Explanation:**\n")
                        f.write("- Top plot: Bar chart showing motion scores of selected frames\n")
                        f.write("- Bottom plot: Temporal distribution showing when frames were selected\n")
                        f.write("- Demonstrates that frames are selected based on motion intensity, not uniformly distributed\n\n")
                    
                    # Statistical summary
                    if 'left_statistical_summary' in saved_paths:
                        f.write("### 2.6 Statistical Summary (`left_camera_statistical_summary.png`)\n\n")
                        f.write("**Purpose:** Comprehensive statistical analysis of all extracted data.\n\n")
                        f.write("**Data Explanation:**\n")
                        f.write("- Multiple subplots showing score distribution, hand detection frequency, velocity trends\n")
                        f.write("- Correlation analysis between motion scores and velocities\n")
                        f.write("- Summary statistics panel with key metrics\n")
                        f.write("- Provides a complete overview of the extraction process results\n\n")
                    
                    f.write("---\n\n")
                
                # Right Camera Visualizations
                if right_frames:
                    f.write("## 3. Right Camera Visualizations\n\n")
                    f.write("The right camera visualizations follow the same structure as the left camera. ")
                    f.write("Refer to Section 2 for detailed explanations of each visualization type.\n\n")
                    
                    right_scores = [f['score'] for f in right_frames]
                    right_hands = [f.get('hand_features', {}).get('num_hands', 0) for f in right_frames]
                    right_velocities = [f.get('hand_features', {}).get('velocity', 0) 
                                      for f in right_frames if f.get('hand_features', {}).get('velocity', 0) > 0]
                    
                    f.write("**Right Camera Statistics:**\n")
                    f.write(f"- Extracted frames: {len(right_frames)}\n")
                    f.write(f"- Average motion score: {np.mean(right_scores):.3f} ± {np.std(right_scores):.3f}\n")
                    f.write(f"- Total hand detections: {sum(right_hands)}\n")
                    if right_velocities:
                        f.write(f"- Average velocity: {np.mean(right_velocities):.3f} pixels/frame\n")
                    f.write("\n---\n\n")
                
                # Stereo Comparison Visualizations
                f.write("## 4. Stereo Camera Comparison Visualizations\n\n")
                
                # Motion comparison - DISABLED
                # if 'stereo_motion_comparison' in saved_paths:
                #     f.write("### 4.1 Stereo Motion Score Comparison (`*_stereo_motion_comparison.png`)\n\n")
                #     f.write("**Purpose:** Directly compares motion scores between left and right cameras.\n\n")
                #     f.write("**Data Explanation:**\n")
                #     f.write("- Top plot: Overlaid motion score curves for both cameras\n")
                #     f.write("- Blue line/circles: Left camera scores\n")
                #     f.write("- Red line/squares: Right camera scores\n")
                #     f.write("- Bottom plot: Histogram comparison showing score distributions\n")
                #     f.write("- Helps identify synchronization and consistency between cameras\n\n")
                #     if left_frames and right_frames:
                #         left_scores = [f['score'] for f in left_frames]
                #         right_scores = [f['score'] for f in right_frames]
                #         f.write("**Comparison Statistics:**\n")
                #         f.write(f"- Left camera mean score: {np.mean(left_scores):.3f}\n")
                #         f.write(f"- Right camera mean score: {np.mean(right_scores):.3f}\n")
                #         f.write(f"- Score difference: {abs(np.mean(left_scores) - np.mean(right_scores)):.3f}\n")
                #         if len(left_scores) > 1 and len(right_scores) > 1:
                #             correlation = np.corrcoef(left_scores[:min(len(left_scores), len(right_scores))], 
                #                                      right_scores[:min(len(left_scores), len(right_scores))])[0,1]
                #             f.write(f"- Score correlation: {correlation:.3f}\n")
                #         f.write("\n")
                
                # Synchronized frames - DISABLED
                # if 'synchronized_frames' in saved_paths:
                #     f.write("### 4.2 Synchronized Frame Comparison (`*_synchronized_frames.png`)\n\n")
                #     f.write("**Purpose:** Side-by-side comparison of key frames from both cameras at the same moments.\n\n")
                #     f.write("**Data Explanation:**\n")
                #     f.write("- Left column: Frames from left camera\n")
                #     f.write("- Right column: Frames from right camera\n")
                #     f.write("- Each row shows frames at the same or similar frame indices\n")
                #     f.write("- Motion scores are displayed for each frame\n")
                #     f.write("- Demonstrates the stereo view of the same action from different angles\n\n")
                
                # Algorithm workflow - DISABLED
                # if 'algorithm_workflow' in saved_paths:
                #     f.write("### 4.3 Algorithm Workflow Diagram (`*_algorithm_workflow.png`)\n\n")
                #     f.write("**Purpose:** Visual flowchart showing the complete frame extraction algorithm.\n\n")
                #     f.write("**Process Steps:**\n")
                #     f.write("1. **Stereo Video Input:** Two synchronized video streams from left and right cameras\n")
                #     f.write("2. **Frame Reading & Preprocessing:** Extract frames and convert color spaces\n")
                #     f.write("3. **MediaPipe Hand Detection:** Detect and track hands in each frame\n")
                #     f.write("4. **Motion Score Calculation:** Compute motion scores based on hand velocity and trajectory\n")
                #     f.write("5. **Frame Selection:** Select top N frames with highest motion scores\n")
                #     f.write("6. **Frame Extraction & Encoding:** Extract selected frames and encode to base64\n")
                #     f.write("7. **Output:** Key frames saved with left/right identifiers\n\n")
                #     f.write("**Algorithm Characteristics:**\n")
                #     f.write("- Uses MediaPipe for robust hand detection\n")
                #     f.write("- Motion-based selection ensures action moments are captured\n")
                #     f.write("- Parallel processing of both camera streams\n")
                #     f.write("- Maintains temporal synchronization between cameras\n\n")
                
                # Processing pipeline
                if 'processing_pipeline' in saved_paths:
                    f.write("### 4.4 Processing Pipeline Analysis (`*_processing_pipeline.png`)\n\n")
                    f.write("**Purpose:** Comprehensive analysis of the processing pipeline with statistics.\n\n")
                    f.write("**Data Explanation:**\n")
                    f.write("- **Top plot:** Frame count at each processing stage for both cameras\n")
                    f.write("- **Score distribution:** Box plots comparing motion score distributions\n")
                    f.write("- **Frame distribution:** Scatter plot showing temporal distribution of selected frames\n")
                    f.write("- **Summary statistics:** Key metrics for both cameras\n")
                    f.write("- **Velocity comparison:** Hand velocity trends across selected frames\n\n")
                    f.write("**Key Insights:**\n")
                    if left_frames and right_frames:
                        left_indices = [f['frame_idx'] for f in left_frames]
                        right_indices = [f['frame_idx'] for f in right_frames]
                        common_indices = set(left_indices) & set(right_indices)
                        f.write(f"- Common frame indices selected: {len(common_indices)}/{len(left_frames)}\n")
                        f.write(f"- Frame index overlap: {len(common_indices)/len(left_frames)*100:.1f}%\n")
                    f.write("- Shows how the algorithm processes both camera streams\n")
                    f.write("- Demonstrates consistency and differences between camera views\n\n")
                
                f.write("---\n\n")
                
                # Algorithm Details
                f.write("## 5. Algorithm Details\n\n")
                f.write("### 5.1 Motion Score Calculation\n\n")
                f.write("The motion score is calculated using the following method:\n\n")
                f.write("1. **Hand Detection:** MediaPipe detects hand landmarks in each frame\n")
                f.write("2. **Position Tracking:** Calculate hand center position from landmarks\n")
                f.write("3. **Velocity Calculation:** Compute displacement between consecutive frames\n")
                f.write("4. **Score Assignment:** Use velocity as the motion score\n")
                f.write("5. **Fallback:** If no hands detected, use frame difference as motion indicator\n\n")
                f.write("**Formula:**\n")
                f.write("```\n")
                f.write("velocity = sqrt((x_curr - x_prev)² + (y_curr - y_prev)²)\n")
                f.write("motion_score = velocity\n")
                f.write("```\n\n")
                
                f.write("### 5.2 Frame Selection Criteria\n\n")
                f.write("Frames are selected based on:\n\n")
                f.write("- **Motion Score:** Higher scores indicate more significant motion\n")
                f.write("- **Top N Selection:** Select frames with highest motion scores\n")
                f.write("- **Temporal Ordering:** Selected frames are sorted by original frame index\n")
                f.write(f"- **Target Count:** {self.key_frames_count} frames per camera\n\n")
                
                f.write("### 5.3 Hand Detection Parameters\n\n")
                if self.hands:
                    f.write("- **Maximum hands:** 2 (can detect both hands)\n")
                    f.write("- **Detection confidence:** 0.5 (default)\n")
                    f.write("- **Tracking confidence:** 0.5 (default)\n")
                    f.write("- **Model:** MediaPipe Hands solution\n\n")
                
                f.write("---\n\n")
                
                # File List
                f.write("## 6. Generated Files\n\n")
                f.write("The following visualization files have been generated:\n\n")
                for viz_type, path in sorted(saved_paths.items()):
                    if isinstance(path, list):
                        f.write(f"- **{viz_type}:** {len(path)} files\n")
                        for p in path[:5]:  # Show first 5
                            f.write(f"  - `{Path(p).name}`\n")
                        if len(path) > 5:
                            f.write(f"  - ... and {len(path) - 5} more files\n")
                    else:
                        f.write(f"- **{viz_type}:** `{Path(path).name}`\n")
                f.write("\n")
                
                # Conclusion
                f.write("---\n\n")
                f.write("## 7. Conclusion\n\n")
                f.write("This visualization report provides comprehensive documentation of the stereo camera ")
                f.write("frame extraction process. The visualizations demonstrate:\n\n")
                f.write("1. **Algorithm Performance:** How effectively the system identifies key action moments\n")
                f.write("2. **Data Quality:** The reliability of hand detection and motion scoring\n")
                f.write("3. **Stereo Synchronization:** Consistency between left and right camera views\n")
                f.write("4. **Processing Pipeline:** Complete workflow from video input to frame extraction\n\n")
                f.write("These visualizations can be used for:\n")
                f.write("- Algorithm validation and debugging\n")
                f.write("- Research paper presentations\n")
                f.write("- System performance analysis\n")
                f.write("- Understanding operator behavior patterns\n\n")
            
            return str(report_path)
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to generate visualization report: {e}")
            return None


def main():
    """Test function for FrameExtractor module - stereo camera version."""
    print("=" * 60)
    print("Testing FrameExtractor Module - Stereo Camera System")
    print("=" * 60)
    
    # Initialize
    extractor = FrameExtractor()
    print(f"\n✓ FrameExtractor initialized")
    print(f"  MediaPipe available: {MP_AVAILABLE}")
    print(f"  Key frames count: {extractor.key_frames_count}")
    
    # Define paths for stereo camera videos
    current_dir = Path(__file__).resolve().parent
    project_root = current_dir.parent.parent  # .../code
    base_data_dir = project_root / "data" / "Layer1MMP" / "raw_videos"
    
    left_video_dir = base_data_dir / "workstation1_camera_leftfront"
    right_video_dir = base_data_dir / "workstation1_camera_rightfront"
    
    # Find video files in both directories
    left_video = None
    right_video = None
    
    if left_video_dir.exists():
        video_files = list(left_video_dir.glob("*.mp4")) + list(left_video_dir.glob("*.avi")) + \
                     list(left_video_dir.glob("*.mov")) + list(left_video_dir.glob("*.mkv"))
        if video_files:
            left_video = str(video_files[0])  # Take the first video found
            print(f"\n✓ Found left camera video: {Path(left_video).name}")
    
    if right_video_dir.exists():
        video_files = list(right_video_dir.glob("*.mp4")) + list(right_video_dir.glob("*.avi")) + \
                     list(right_video_dir.glob("*.mov")) + list(right_video_dir.glob("*.mkv"))
        if video_files:
            right_video = str(video_files[0])  # Take the first video found
            print(f"✓ Found right camera video: {Path(right_video).name}")
    
    if not left_video or not right_video:
        print(f"\n⚠ Missing video files:")
        if not left_video:
            print(f"  - Left camera video not found in: {left_video_dir}")
        if not right_video:
            print(f"  - Right camera video not found in: {right_video_dir}")
        print("\n" + "=" * 60)
        print("Test completed!")
        print("=" * 60)
        return
    
    # Generate a single timestamp for both videos to save in the same folder
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_name = "stereo_frames"
    
    # Extract frames from left camera
    print(f"\n1. Extracting frames from left camera: {Path(left_video).name}")
    left_frames = extractor.extract(left_video, n_frames=extractor.key_frames_count)
    
    if left_frames:
        print(f"  ✓ Extracted {len(left_frames)} frames from left camera")
        left_frame_indices = [f['frame_idx'] for f in left_frames]
        print(f"  Left frame indices: {left_frame_indices}")
    else:
        print(f"  ✗ Failed to extract frames from left camera")
        left_frames = []
    
    # Extract frames from right camera
    print(f"\n2. Extracting frames from right camera: {Path(right_video).name}")
    right_frames = extractor.extract(right_video, n_frames=extractor.key_frames_count)
    
    if right_frames:
        print(f"  ✓ Extracted {len(right_frames)} frames from right camera")
        right_frame_indices = [f['frame_idx'] for f in right_frames]
        print(f"  Right frame indices: {right_frame_indices}")
    else:
        print(f"  ✗ Failed to extract frames from right camera")
        right_frames = []
    
    # Save frames to the same directory with left/right identifiers
    if left_frames or right_frames:
        print("\n3. Saving extracted frames...")
        # Try to get output directory from config, fallback to default path
        try:
            if extractor.config:
                output_dir = extractor.config.get_path("paths.perception.extracted_frames")
            else:
                output_dir = project_root / "data" / "Layer1MMP" / "extracted_frames"
        except (ValueError, AttributeError, Exception):
            # Fallback to default path if config path not found
            output_dir = project_root / "data" / "Layer1MMP" / "extracted_frames"
        
        # Create folder name with timestamp
        folder_name = f"{timestamp}_{video_name}"
        video_dir = Path(output_dir) / folder_name
        video_dir.mkdir(parents=True, exist_ok=True)
        
        # Save left camera frames
        if left_frames:
            saved_count = 0
            for frame in left_frames:
                frame_idx = frame['frame_idx']
                image_data = base64.b64decode(frame['image_base64'])
                frame_path = video_dir / f"frame_{frame_idx:04d}_left.jpg"
                
                try:
                    with open(frame_path, 'wb') as f:
                        f.write(image_data)
                    saved_count += 1
                except Exception as e:
                    if extractor.logger:
                        extractor.logger.error(f"Failed to save left frame {frame_idx}: {e}")
            
            print(f"  ✓ Saved {saved_count} left camera frames")
        
        # Save right camera frames
        if right_frames:
            saved_count = 0
            for frame in right_frames:
                frame_idx = frame['frame_idx']
                image_data = base64.b64decode(frame['image_base64'])
                frame_path = video_dir / f"frame_{frame_idx:04d}_right.jpg"
                
                try:
                    with open(frame_path, 'wb') as f:
                        f.write(image_data)
                    saved_count += 1
                except Exception as e:
                    if extractor.logger:
                        extractor.logger.error(f"Failed to save right frame {frame_idx}: {e}")
            
            print(f"  ✓ Saved {saved_count} right camera frames")
        
        print(f"  ✓ All frames saved to: {video_dir}")
        
        # Save stereo pair frames for disparity matching
        print("\n3a. Saving stereo pair frames for disparity matching...")
        try:
            pair_dir = extractor.save_stereo_pair_frames(
                left_frames, right_frames,
                left_video_path=left_video,
                right_video_path=right_video,
                video_name=video_name,
                add_timestamp=True
            )
            print(f"  ✓ Saved stereo pair frames to: {pair_dir}")
        except Exception as e:
            print(f"  ⚠ Error saving stereo pair frames: {e}")
            if extractor.logger:
                extractor.logger.error(f"Failed to save stereo pair frames: {e}")
        
        # Generate comprehensive visualizations for paper
        if left_frames or right_frames:
            print("\n4. Generating comprehensive visualizations for paper...")
            if MATPLOTLIB_AVAILABLE:
                try:
                    stereo_viz_paths = extractor.generate_stereo_visualizations(
                        left_video, right_video, left_frames, right_frames,
                        output_dir, video_name, add_timestamp=True
                    )
                    if stereo_viz_paths:
                        print(f"  ✓ Generated {len(stereo_viz_paths)} visualization sets:")
                        for viz_type, path in stereo_viz_paths.items():
                            if isinstance(path, list):
                                print(f"    - {viz_type}: {len(path)} files")
                            else:
                                print(f"    - {viz_type}: {Path(path).name}")
                        
                        # Report generation status
                        if 'visualization_report' in stereo_viz_paths:
                            report_path = stereo_viz_paths['visualization_report']
                            print(f"\n  ✓ Visualization report generated:")
                            print(f"    - Report file: {Path(report_path).name}")
                            print(f"    - Full path: {report_path}")
                            print(f"    - The report contains detailed explanations of all visualizations")
                    else:
                        print(f"  ⚠ No visualizations generated")
                except Exception as e:
                    print(f"  ⚠ Error generating visualizations: {e}")
                    if extractor.logger:
                        extractor.logger.error(f"Visualization error: {e}")
            else:
                print(f"  ⚠ Matplotlib not available, skipping visualizations")
    else:
        print("\n⚠ No frames extracted from either camera")
    
    print("\n" + "=" * 60)
    print("Test completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()

