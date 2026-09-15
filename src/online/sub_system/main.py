"""
Main entry point for Sub System.

Launches the camera display GUI and automatically initializes connected cameras.
"""

import sys
import os
from pathlib import Path

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import GUI module
try:
    from infra_sub_gui import SubSystemGUI, PYQT5_AVAILABLE
    from PyQt5.QtWidgets import QApplication
except ImportError as e:
    print(f"Error: Failed to import required modules - {e}")
    print("Please install required packages: pip install PyQt5 opencv-python")
    sys.exit(1)


def main():
    """Main function to launch sub system GUI."""
    if not PYQT5_AVAILABLE:
        print("Error: PyQt5 is required for GUI. Install with: pip install PyQt5")
        return
    
    # Create QApplication
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    
    # Try to load config if available
    config = None
    try:
        import importlib
        config_module = importlib.import_module('infra_config')
        if hasattr(config_module, 'get_config'):
            config = config_module.get_config()
    except Exception:
        print("Warning: Failed to load configuration, using defaults")
    
    # Create and show GUI
    print("Initializing Sub System GUI...")
    gui = SubSystemGUI(config)
    gui.show()
    
    print("Sub System GUI started. Cameras will be auto-detected and initialized.")
    
    # Run application
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()

