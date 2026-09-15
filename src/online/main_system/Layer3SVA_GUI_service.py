"""
Layer3SVA GUI Service: Connects Layer3SVA core with Vision Panel GUI, handles coordinate calculation and image display.
"""

import sys
import importlib
import traceback
from pathlib import Path
from typing import Optional, Dict, Any

# Check PyQt5 availability
try:
    from PyQt5.QtGui import QPixmap
    from PyQt5.QtCore import Qt
    PYQT5_AVAILABLE = True
except ImportError:
    PYQT5_AVAILABLE = False
    QPixmap = None
    Qt = None

# Setup import paths
_current_dir = Path(__file__).resolve().parent
_parent_dir = _current_dir.parent
if str(_current_dir) not in sys.path:
    sys.path.insert(0, str(_current_dir))
if str(_parent_dir) not in sys.path:
    sys.path.insert(0, str(_parent_dir))

# Import optional modules
try:
    Logger = importlib.import_module('infra_log').Logger
except ImportError:
    Logger = None

# Import Layer3SVA core
Layer3SVACore = None
try:
    Layer3SVACore = importlib.import_module('Layer3SVA_core').Layer3SVACore
    print("[Layer3SVA Service] Layer3SVACore imported successfully")
except Exception as e:
    Layer3SVACore = None
    print(f"[Layer3SVA Service] Warning: Failed to import Layer3SVACore: {e}")
    traceback.print_exc()

# Import Layer2STD GUI service
Layer2STDGUIService = None
try:
    Layer2STDGUIService = importlib.import_module('Layer2STD_GUI_service').Layer2STDGUIService
except ImportError:
    Layer2STDGUIService = None
    print("[Layer3SVA Service] Warning: Layer2STDGUIService not available")


class Layer3SVAGUIService:
    """Service to connect Layer3SVA core with Vision Panel in GUI."""
    
    def __init__(self, vision_panel, layer2std_service: Optional[Any] = None):
        self.vision_panel = vision_panel
        self.layer2std_service = layer2std_service
        self.logger = Logger(__name__) if Logger else None
        
        # Initialize Layer3SVA core
        self.core = None
        if Layer3SVACore:
            try:
                self.core = Layer3SVACore()
                print("[Layer3SVA Service] Layer3SVACore initialized successfully")
            except Exception as e:
                print(f"[Layer3SVA Service] Error initializing Layer3SVACore: {e}")
                traceback.print_exc()
        
        self._connect_signals()
        self.latest_results = None
        self.latest_image_info = None
    
    def _connect_signals(self):
        """Connect GUI button signals to service methods."""
        if self.vision_panel and hasattr(self.vision_panel, 'calculate_coords_btn'):
            self.vision_panel.calculate_coords_btn.clicked.connect(self._on_calculate_coords_clicked)
            print("[Layer3SVA Service] Calculate Coordinates button connected")
    
    def _on_calculate_coords_clicked(self):
        """Handle Calculate Coordinates button click."""
        if not self.core:
            error_msg = "Layer3SVACore not initialized"
            print(f"[Layer3SVA Service] ERROR: {error_msg}")
            self._update_calc_results_text(error_msg)
            if self.logger:
                self.logger.error(error_msg)
            return
        
        # Get task_data from Layer2STD service if available
        task_data = None
        if self.layer2std_service:
            try:
                task_data = self.layer2std_service.get_current_task_data()
                if task_data:
                    print("[Layer3SVA Service] Task data retrieved from Layer2STD service")
            except Exception as e:
                print(f"[Layer3SVA Service] Warning: Failed to get task_data: {e}")
        
        self._update_calc_results_text("Processing... Please wait...")
        self.vision_panel.calculate_coords_btn.setEnabled(False)
        
        try:
            print("[Layer3SVA Service] Starting complete workflow...")
            results = self.core.process_complete_workflow(task_data=task_data)
            
            if results:
                self.latest_results = results
                self.latest_image_info = results.get('image_info')
                self._update_gui_with_results(results)
                self._calculate_spatial_coordinates(results)
                print("[Layer3SVA Service] Workflow completed successfully")
            else:
                error_msg = "Workflow failed: No results returned"
                print(f"[Layer3SVA Service] ERROR: {error_msg}")
                self._update_calc_results_text(error_msg)
                if self.logger:
                    self.logger.error(error_msg)
        
        except Exception as e:
            error_msg = f"Error during workflow execution: {e}"
            print(f"[Layer3SVA Service] ERROR: {error_msg}")
            traceback.print_exc()
            self._update_calc_results_text(error_msg)
            if self.logger:
                self.logger.error(error_msg)
        
        finally:
            self.vision_panel.calculate_coords_btn.setEnabled(True)
    
    def _update_gui_with_results(self, results: Dict[str, Any]):
        """Update GUI components with workflow results."""
        try:
            localization_system = self.core.localization_system
            if not localization_system:
                print("[Layer3SVA Service] Warning: Localization system not available")
                return
            
            debug_output_dir = Path(localization_system.debug_output_dir)
            timestamp = localization_system.timestamp
            localization_results = results.get('localization_results', [])
            coordinates_3d = results.get('coordinates_3d', [])
            image_info = results.get('image_info', {})
            
            # Update calculation results text
            result_text = f"Image: {image_info.get('frame_name', 'Unknown')}\n"
            result_text += f"Camera: {image_info.get('camera_side', 'Unknown')}\n"
            result_text += f"Localization points: {len(localization_results)}\n"
            if localization_results:
                avg_confidence = sum(r.get('confidence', 0) for r in localization_results) / len(localization_results)
                result_text += f"Average confidence: {avg_confidence:.2f}\n"
            result_text += f"3D coordinates: {len(coordinates_3d)}"
            self._update_calc_results_text(result_text)
            
            # Load images
            round1_image_path = debug_output_dir / f'{timestamp}_round1_large_grid_image.jpg'
            if round1_image_path.exists():
                self._load_image_to_label(round1_image_path, self.vision_panel.round1_image_label)
            
            if localization_system.subgrid_metadata:
                round2_image_path = Path(localization_system.subgrid_metadata.get('subgrid_image_path', ''))
                if round2_image_path.exists():
                    self._load_image_to_label(round2_image_path, self.vision_panel.round2_image_label)
            
            final_image_path = debug_output_dir / f'{timestamp}_result_visualization.jpg'
            if final_image_path.exists():
                self._load_image_to_label(final_image_path, self.vision_panel.final_location_image_label)
            
            # Update pixel coordinate text
            if localization_results:
                best_result = max(localization_results, key=lambda r: r.get('confidence', 0))
                pixel_x, pixel_y = best_result.get('pixel_x'), best_result.get('pixel_y')
                confidence = best_result.get('confidence', 0)
                
                pixel_coord_text = f"Pixel X: {pixel_x}\nPixel Y: {pixel_y}\nConfidence: {confidence:.3f}"
                if len(localization_results) > 1:
                    pixel_coord_text += f"\n\nTotal points: {len(localization_results)}"
                    for i, result in enumerate(localization_results[:5], 1):
                        px, py = result.get('pixel_x'), result.get('pixel_y')
                        conf = result.get('confidence', 0)
                        pixel_coord_text += f"\nPoint {i}: ({px}, {py}), conf={conf:.3f}"
                
                self.vision_panel.pixel_coord_text.setText(pixel_coord_text)
            else:
                self.vision_panel.pixel_coord_text.setText("No pixel coordinates found")
        
        except Exception as e:
            error_msg = f"Error updating GUI: {e}"
            print(f"[Layer3SVA Service] ERROR: {error_msg}")
            traceback.print_exc()
            if self.logger:
                self.logger.error(error_msg)
    
    def _calculate_spatial_coordinates(self, results: Dict[str, Any]):
        """Calculate spatial coordinates using pixel_to_3d_coordinate method."""
        try:
            localization_results = results.get('localization_results', [])
            if not localization_results:
                self.vision_panel.lookedup_pixel_coord_text.setText("No localization results")
                self.vision_panel.spatial_coord_text.setText("No spatial coordinates")
                return
            
            best_result = max(localization_results, key=lambda r: r.get('confidence', 0))
            pixel_x, pixel_y = best_result.get('pixel_x'), best_result.get('pixel_y')
            
            if pixel_x is None or pixel_y is None:
                self.vision_panel.lookedup_pixel_coord_text.setText("Invalid pixel coordinates")
                self.vision_panel.spatial_coord_text.setText("Invalid spatial coordinates")
                return
            
            image_info = results.get('image_info', {})
            image_path = image_info.get('image_path')
            camera_side = image_info.get('camera_side', 'left')
            frame_index = image_info.get('frame_index')
            
            if not image_path:
                self.vision_panel.lookedup_pixel_coord_text.setText("Image path not available")
                self.vision_panel.spatial_coord_text.setText("Image path not available")
                return
            
            # Convert pixel to 3D coordinates
            coord_3d = self.core.pixel_to_3d_coordinate(pixel_x, pixel_y, image_path, camera_side=camera_side, frame_index=frame_index)
            
            if coord_3d:
                matched_pixel_x = coord_3d.get('matched_pixel_x', pixel_x)
                matched_pixel_y = coord_3d.get('matched_pixel_y', pixel_y)
                distance = coord_3d.get('distance', 0)
                point_name = coord_3d.get('point_name', 'unknown')
                
                lookedup_text = f"Matched Pixel: ({matched_pixel_x}, {matched_pixel_y})\n"
                lookedup_text += f"Original Pixel: ({pixel_x}, {pixel_y})\nDistance: {distance:.2f} px"
                self.vision_panel.lookedup_pixel_coord_text.setText(lookedup_text)
                
                x_3d, y_3d, z_3d = coord_3d.get('x_3d', 0), coord_3d.get('y_3d', 0), coord_3d.get('z_3d', 0)
                rx, ry, rz = coord_3d.get('rx', 0), coord_3d.get('ry', 0), coord_3d.get('rz', 0)
                
                spatial_text = f"X: {x_3d:.2f} mm\nY: {y_3d:.2f} mm\nZ: {z_3d:.2f} mm\n"
                spatial_text += f"RX: {rx:.2f} rad\nRY: {ry:.2f} rad\nRZ: {rz:.2f} rad"
                self.vision_panel.spatial_coord_text.setText(spatial_text)
                
                print(f"[Layer3SVA Service] Spatial coordinates: ({x_3d:.2f}, {y_3d:.2f}, {z_3d:.2f}) mm from '{point_name}'")
            else:
                self.vision_panel.lookedup_pixel_coord_text.setText("No matching point found")
                self.vision_panel.spatial_coord_text.setText("No spatial coordinates available")
        
        except Exception as e:
            error_msg = f"Error calculating spatial coordinates: {e}"
            print(f"[Layer3SVA Service] ERROR: {error_msg}")
            traceback.print_exc()
            if self.logger:
                self.logger.error(error_msg)
            self.vision_panel.lookedup_pixel_coord_text.setText(f"Error: {str(e)}")
            self.vision_panel.spatial_coord_text.setText(f"Error: {str(e)}")
    
    def _load_image_to_label(self, image_path: Path, label):
        """Load image and display it in a QLabel."""
        try:
            if not PYQT5_AVAILABLE:
                print("[Layer3SVA Service] Warning: PyQt5 not available, cannot load image")
                return
            
            pixmap = QPixmap(str(image_path))
            if not pixmap.isNull():
                scaled_pixmap = pixmap.scaled(label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
                label.setPixmap(scaled_pixmap)
            else:
                print(f"[Layer3SVA Service] Warning: Failed to load image: {image_path}")
        except Exception as e:
            print(f"[Layer3SVA Service] Error loading image to label: {e}")
            traceback.print_exc()
    
    def _update_calc_results_text(self, text: str):
        """Update calculation results text box."""
        if self.vision_panel and hasattr(self.vision_panel, 'calc_results_text'):
            self.vision_panel.calc_results_text.setText(text)


def main():
    """
    Main function for testing Layer3SVA GUI Service.
    
    Flow:
    1. Check PyQt5 availability
    2. Create mock vision panel (if PyQt5 available)
    3. Initialize Layer3SVAGUIService
    4. Test service initialization and core connection
    """
    print("=" * 80)
    print("Layer3SVA GUI Service Test")
    print("=" * 80)
    
    if not PYQT5_AVAILABLE:
        print("⚠ PyQt5 not available - GUI functionality will be limited")
        print("Install with: pip install PyQt5")
    
    # Test service initialization without GUI (core functionality)
    print("\n[Test 1] Testing Layer3SVACore import...")
    if Layer3SVACore:
        print("✓ Layer3SVACore imported successfully")
        try:
            core = Layer3SVACore()
            print("✓ Layer3SVACore initialized successfully")
        except Exception as e:
            print(f"✗ Failed to initialize Layer3SVACore: {e}")
            traceback.print_exc()
    else:
        print("✗ Layer3SVACore not available")
    
    # Test service initialization with mock panel
    print("\n[Test 2] Testing Layer3SVAGUIService initialization...")
    try:
        # Create a simple mock vision panel
        class MockVisionPanel:
            def __init__(self):
                class MockSignal:
                    def connect(self, func): pass
                class MockLabel:
                    def size(self): return type('Size', (), {'width': lambda: 400, 'height': lambda: 300})()
                    def setPixmap(self, pixmap): pass
                class MockText:
                    def setText(self, text): pass
                
                self.calculate_coords_btn = type('Button', (), {'clicked': MockSignal(), 'setEnabled': lambda x: None})()
                self.calc_results_text = MockText()
                self.round1_image_label = MockLabel()
                self.round2_image_label = MockLabel()
                self.final_location_image_label = MockLabel()
                self.pixel_coord_text = MockText()
                self.lookedup_pixel_coord_text = MockText()
                self.spatial_coord_text = MockText()
        
        mock_panel = MockVisionPanel()
        service = Layer3SVAGUIService(mock_panel)
        
        if service.core:
            print("✓ Layer3SVAGUIService initialized successfully")
            print("✓ Core connection established")
        else:
            print("⚠ Layer3SVAGUIService initialized but core not available")
    except Exception as e:
        print(f"✗ Failed to initialize Layer3SVAGUIService: {e}")
        traceback.print_exc()
    
    print("\n" + "=" * 80)
    print("Test completed")
    print("=" * 80)


if __name__ == "__main__":
    main()

