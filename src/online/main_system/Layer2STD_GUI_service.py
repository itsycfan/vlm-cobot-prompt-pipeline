"""Layer2STD GUI Service: Connects backend data with Decision Layer GUI, loads task instructions from Excel files."""

import sys
import os
import importlib
import json
from pathlib import Path
from typing import Optional, Dict, Any, Tuple

_current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _current_dir)
_parent_dir = os.path.dirname(_current_dir)
if _parent_dir not in sys.path:
    sys.path.insert(0, _parent_dir)

try:
    _log_module = importlib.import_module('infra_log')
    Logger = _log_module.Logger
except ImportError:
    Logger = None

try:
    import openpyxl
    EXCEL_AVAILABLE = True
except ImportError:
    EXCEL_AVAILABLE = False

DecisionPrompt = None
try:
    _prompt_decision_module = importlib.import_module('Layer2STD_prompt_decision')
    DecisionPrompt = _prompt_decision_module.DecisionPrompt
except Exception:
    try:
        _prompt_decision_module = importlib.import_module('main_system.Layer2STD_prompt_decision')
        DecisionPrompt = _prompt_decision_module.DecisionPrompt
    except Exception:
        DecisionPrompt = None

DecisionCore = None
try:
    _core_module = importlib.import_module('Layer2STD_core')
    DecisionCore = _core_module.DecisionCore
except Exception:
    try:
        _core_module = importlib.import_module('main_system.Layer2STD_core')
        DecisionCore = _core_module.DecisionCore
    except Exception:
        DecisionCore = None


class Layer2STDGUIService:
    """Service connecting Layer2STD backend with GUI Decision Panel."""
    
    def __init__(self, decision_panel, task_specs_path: Optional[str] = None):
        self.decision_panel = decision_panel
        self.task_specs_path = task_specs_path or (
            "/Users/fanyuchen/Library/CloudStorage/OneDrive-PolitecnicodiTorino/"
            "Yuchen 2023-2026/11 VLM+Prompt+Cobot+Cams/code/data/Layer2STD/task_specs"
        )
        
        self.logger = None
        if Logger:
            try:
                self.logger = Logger(__name__)
            except Exception:
                pass
        
        self.current_task_data: Optional[Dict[str, Any]] = None
        
        self.prompt_manager = None
        if DecisionPrompt:
            try:
                self.prompt_manager = DecisionPrompt()
            except Exception:
                pass
        
        self.decision_core = None
        if DecisionCore:
            try:
                self.decision_core = DecisionCore()
            except Exception:
                pass
        
        self._connect_signals()
    
    def _connect_signals(self):
        """Connect GUI button signals to service methods."""
        if hasattr(self.decision_panel, 'pump_btn'):
            self.decision_panel.pump_btn.clicked.connect(self._on_case_button_changed)
        if hasattr(self.decision_panel, 'engine_btn'):
            self.decision_panel.engine_btn.clicked.connect(self._on_case_button_changed)
        if hasattr(self.decision_panel, 'task_buttons'):
            for i, task_btn in enumerate(self.decision_panel.task_buttons):
                task_num = i + 1
                task_btn.clicked.connect(lambda checked, num=task_num: self._on_task_button_changed(num))
        if hasattr(self.decision_panel, 'score_btn'):
            self.decision_panel.score_btn.clicked.connect(self._on_score_button_clicked)
    
    def _on_case_button_changed(self):
        """Handle case button state change."""
        self._update_instruction_if_ready()
    
    def _on_task_button_changed(self, task_num: int):
        """Handle task button state change."""
        self._update_instruction_if_ready()
    
    def _update_instruction_if_ready(self):
        """Update instruction text when both case and task are selected."""
        case = self.decision_panel.get_selected_case()
        task = self.decision_panel.get_selected_task()
        
        if case is None or task is None:
            if case is None and task is None:
                self.decision_panel.set_instruction_text("")
            return
        
        instruction_text, task_data = self._load_task_instruction(case, task)
        
        if instruction_text:
            self.decision_panel.set_instruction_text(instruction_text)
            self.current_task_data = task_data
            if self.logger:
                self.logger.info(f"Loaded instruction for {case} task {task}")
        else:
            error_msg = f"Failed to load instruction for {case} task {task}"
            self.decision_panel.set_instruction_text(f"Error: {error_msg}")
            if self.logger:
                self.logger.error(error_msg)
    
    def _load_task_instruction(self, case: str, task_num: int) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        """Load task instruction from Excel file. Returns (instruction_text, full_row_data_dict)."""
        if not EXCEL_AVAILABLE:
            if self.logger:
                self.logger.error("openpyxl not available, cannot load Excel file")
            return None, None
        
        excel_path = os.path.join(self.task_specs_path, f"{case}.xlsx")
        if not os.path.exists(excel_path):
            if self.logger:
                self.logger.error(f"Excel file not found: {excel_path}")
            return None, None
        
        try:
            wb = openpyxl.load_workbook(excel_path, data_only=True)
            ws = wb.active
            row_index = task_num + 1
            
            if row_index > ws.max_row:
                wb.close()
                if self.logger:
                    self.logger.error(f"Task {task_num} not found in {case}.xlsx")
                return None, None
            
            headers = [cell.value if cell.value else "" for cell in ws[1]]
            instruction_text = ""
            if len(headers) >= 2:
                cell_value = ws.cell(row=row_index, column=2).value
                if cell_value is not None:
                    instruction_text = str(cell_value)
            
            row_data = {}
            for col_idx, header in enumerate(headers, 1):
                if header:
                    cell_value = ws.cell(row=row_index, column=col_idx).value
                    row_data[header] = str(cell_value) if cell_value is not None else ""
            
            raw_row_data = {}
            for col_idx in range(1, ws.max_column + 1):
                cell_value = ws.cell(row=row_index, column=col_idx).value
                raw_row_data[f"Column_{col_idx}"] = str(cell_value) if cell_value is not None else ""
            
            full_task_data = {
                'case': case,
                'task_num': task_num,
                'row_index': row_index,
                'instruction_text': instruction_text,
                'data_by_header': row_data,
                'data_by_column': raw_row_data
            }
            
            wb.close()
            if self.logger:
                self.logger.info(f"Loaded task {task_num} from {case}.xlsx")
            
            return instruction_text, full_task_data
            
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to load Excel file {excel_path}: {e}")
            return None, None
    
    def get_current_task_data(self) -> Optional[Dict[str, Any]]:
        """Get currently selected task data."""
        return self.current_task_data
    
    def _on_score_button_clicked(self):
        """Handle Assistance Priority Scoring button click: build prompt, execute diagnosis, select best frame."""
        task_data = self.get_current_task_data()
        if not task_data:
            if self.logger:
                self.logger.error("No task data available. Please select a case and task first.")
            return
        
        if not self.prompt_manager:
            if self.logger:
                self.logger.error("DecisionPrompt not available. Cannot build prompt.")
            return
        
        try:
            prompt = self.prompt_manager.build_prompt(task_data)
            if self.logger:
                self.logger.info("Prompt built successfully")
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to build prompt: {e}")
            return
        
        if not self.decision_core:
            if self.logger:
                self.logger.error("DecisionCore not available. Cannot execute diagnosis.")
            return
        
        try:
            result = self.decision_core.diagnose(
                task_data=task_data,
                current_frames_folder=None,
                video_name="current_operation"
            )
            
            if result:
                try:
                    self.decision_panel.update_diagnosis(result)
                except Exception as gui_error:
                    if self.logger:
                        self.logger.error(f"Failed to update GUI: {gui_error}")
                
                if self.logger:
                    self.logger.info(f"Diagnosis completed: {result.decision}")
                
                try:
                    self._load_diagnosis_report_to_dialog()
                except Exception as report_error:
                    if self.logger:
                        self.logger.warning(f"Failed to load diagnosis report: {report_error}")
                
                try:
                    frame_selection_result = self.decision_core.select_best_frame(task_data=task_data)
                    if frame_selection_result:
                        try:
                            self.decision_panel.update_key_frame(
                                frame_path=frame_selection_result.selected_frame_path,
                                selected_camera_side=frame_selection_result.camera_side
                            )
                            if self.logger:
                                self.logger.info(f"Frame selection completed: {frame_selection_result.selected_frame_name}")
                        except Exception as gui_error:
                            if self.logger:
                                self.logger.warning(f"Failed to update key frame: {gui_error}")
                    else:
                        if self.logger:
                            self.logger.warning("Frame selection failed: No result returned")
                except Exception as frame_selection_error:
                    if self.logger:
                        self.logger.warning(f"Frame selection failed: {frame_selection_error}")
            else:
                if self.logger:
                    self.logger.error("Diagnosis failed: No result returned")
                    
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to execute diagnosis: {e}")
    
    def _load_diagnosis_report_to_dialog(self):
        """Load latest diagnosis report JSON and display in report details dialog."""
        if not self.decision_core or not hasattr(self.decision_core, 'diagnosis_results_path'):
            return
        
        results_path = Path(self.decision_core.diagnosis_results_path)
        if not results_path.exists():
            if self.logger:
                self.logger.warning(f"Diagnosis results directory does not exist: {results_path}")
            return
        
        json_files = list(results_path.glob("*.json"))
        if not json_files:
            if self.logger:
                self.logger.warning(f"No JSON files found in diagnosis results directory: {results_path}")
            return
        
        json_files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
        latest_json_file = json_files[0]
        
        try:
            with open(latest_json_file, 'r', encoding='utf-8') as f:
                report_data = json.load(f)
            
            report_text = self._format_diagnosis_report(report_data, latest_json_file)
            
            if hasattr(self.decision_panel, 'problem_widget'):
                if hasattr(self.decision_panel.problem_widget, 'set_report_details'):
                    self.decision_panel.problem_widget.set_report_details(report_text)
                    if self.logger:
                        self.logger.info(f"Loaded diagnosis report from {latest_json_file.name}")
                
        except json.JSONDecodeError as e:
            if self.logger:
                self.logger.error(f"Failed to parse JSON file {latest_json_file}: {e}")
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to load diagnosis report: {e}")
    
    def _format_diagnosis_report(self, report_data: Dict[str, Any], filepath: Path) -> str:
        """Format diagnosis report data into readable text format."""
        lines = []
        lines.append("=" * 80)
        lines.append("DETAILED DIAGNOSIS REPORT")
        lines.append("=" * 80)
        lines.append(f"Report File: {filepath.name}\n")
        
        if 'video_name' in report_data:
            lines.append(f"Video Name: {report_data['video_name']}")
        if 'timestamp' in report_data:
            lines.append(f"Timestamp: {report_data['timestamp']}")
        lines.append("")
        
        if 'scores' in report_data:
            lines.append("SCORES:")
            lines.append("-" * 80)
            scores = report_data['scores']
            lines.append(f"  Safety Score:    {scores.get('safety', 0):.1f}%")
            lines.append(f"  Spatial Score:   {scores.get('spatial', 0):.1f}%")
            lines.append(f"  Operation Score: {scores.get('operation', 0):.1f}%")
            lines.append(f"  Overall Score:   {scores.get('overall', 0):.1f}%\n")
        
        if 'decision' in report_data:
            decision = report_data['decision']
            lines.append("DECISION:")
            lines.append("-" * 80)
            if isinstance(decision, dict):
                lines.append(f"  Result: {decision.get('result', 'N/A')}")
                lines.append(f"  Reason: {decision.get('reason', 'N/A')}")
            else:
                lines.append(f"  Result: {decision}")
            lines.append("")
        
        if 'differences' in report_data:
            differences = report_data['differences']
            lines.append("DIFFERENCES:")
            lines.append("-" * 80)
            
            for severity in ['critical', 'major', 'minor', 'negligible']:
                if severity in differences and differences[severity]:
                    lines.append(f"  {severity.upper()}:")
                    for i, diff in enumerate(differences[severity], 1):
                        desc = diff.get('description', 'N/A')
                        category = diff.get('category', 'N/A')
                        lines.append(f"    {i}. [{category}] {desc}")
                    lines.append("")
        
        if 'summary' in report_data and report_data['summary']:
            lines.append("SUMMARY:")
            lines.append("-" * 80)
            lines.append(f"  {report_data['summary']}\n")
        
        lines.append("=" * 80)
        lines.append("FULL JSON DATA:")
        lines.append("=" * 80)
        lines.append(json.dumps(report_data, indent=2, ensure_ascii=False))
        
        return "\n".join(lines)
    
    def get_current_selection(self) -> Tuple[Optional[str], Optional[int]]:
        """Get current case and task selection."""
        return self.decision_panel.get_selected_case(), self.decision_panel.get_selected_task()


class MockDecisionPanel:
    """Mock decision panel for testing without GUI."""
    
    def __init__(self):
        self._selected_case = None
        self._selected_task = None
        self._instruction_text = ""
        self.pump_btn = MockButton()
        self.engine_btn = MockButton()
        self.task_buttons = [MockButton() for _ in range(7)]
        self.score_btn = MockButton()
        self.problem_widget = MockProblemWidget()
    
    def get_selected_case(self) -> Optional[str]:
        return self._selected_case
    
    def get_selected_task(self) -> Optional[int]:
        return self._selected_task
    
    def set_instruction_text(self, text: str):
        self._instruction_text = text
        print(f"[Mock Panel] Instruction updated: {text[:100]}..." if len(text) > 100 else f"[Mock Panel] Instruction updated: {text}")
    
    def update_diagnosis(self, result):
        print(f"[Mock Panel] Diagnosis updated: {result.decision if hasattr(result, 'decision') else 'N/A'}")
    
    def update_key_frame(self, frame_path: str, selected_camera_side: str):
        print(f"[Mock Panel] Key frame updated: {frame_path}, camera: {selected_camera_side}")
    
    def select_case(self, case: str):
        """Helper method to simulate case selection."""
        self._selected_case = case
        print(f"[Mock Panel] Case selected: {case}")
    
    def select_task(self, task_num: int):
        """Helper method to simulate task selection."""
        self._selected_task = task_num
        print(f"[Mock Panel] Task selected: {task_num}")


class MockSignal:
    """Mock signal object for button connections."""
    
    def __init__(self):
        self._callbacks = []
    
    def connect(self, callback):
        self._callbacks.append(callback)
    
    def emit(self, *args, **kwargs):
        """Emit signal to all connected callbacks with optional arguments."""
        for callback in self._callbacks:
            try:
                callback(*args, **kwargs)
            except TypeError:
                # Try without arguments if callback doesn't accept them
                callback()


class MockButton:
    """Mock button for signal connection."""
    
    def __init__(self):
        self._signal = MockSignal()
        # Make clicked a property that returns the signal
        self.clicked = self._signal
    
    def emit(self, checked=False):
        """Simulate button click with optional checked state."""
        self._signal.emit(checked)


class MockProblemWidget:
    """Mock problem widget for report display."""
    
    def __init__(self):
        self._report_details = ""
    
    def set_report_details(self, text: str):
        self._report_details = text
        print(f"[Mock Widget] Report details set ({len(text)} chars)")


def main():
    """Main flow for testing Layer2STD GUI Service."""
    print("=" * 80)
    print("Layer2STD GUI Service - Test Flow")
    print("=" * 80)
    
    # Step 1: Create mock decision panel
    print("\n[Step 1] Creating mock decision panel...")
    mock_panel = MockDecisionPanel()
    print("✓ Mock panel created")
    
    # Step 2: Initialize service
    print("\n[Step 2] Initializing Layer2STD GUI Service...")
    try:
        service = Layer2STDGUIService(mock_panel)
        print("✓ Service initialized")
        print(f"  - Excel available: {EXCEL_AVAILABLE}")
        print(f"  - DecisionPrompt available: {service.prompt_manager is not None}")
        print(f"  - DecisionCore available: {service.decision_core is not None}")
        print(f"  - Task specs path: {service.task_specs_path}")
    except Exception as e:
        print(f"✗ Failed to initialize service: {e}")
        return
    
    # Step 3: Test Excel file loading
    print("\n[Step 3] Testing Excel file loading...")
    test_cases = ["Pump", "Engine"]
    test_task = 1
    
    for case in test_cases:
        excel_path = os.path.join(service.task_specs_path, f"{case}.xlsx")
        if os.path.exists(excel_path):
            print(f"  Testing {case}.xlsx...")
            mock_panel.select_case(case)
            mock_panel.select_task(test_task)
            mock_panel.pump_btn.emit() if case == "Pump" else mock_panel.engine_btn.emit()
            mock_panel.task_buttons[test_task - 1].emit()
            
            task_data = service.get_current_task_data()
            if task_data:
                print(f"  ✓ Successfully loaded {case} task {test_task}")
                print(f"    Instruction: {task_data.get('instruction_text', 'N/A')[:80]}...")
            else:
                print(f"  ✗ Failed to load {case} task {test_task}")
        else:
            print(f"  ⚠ {case}.xlsx not found at {excel_path}")
    
    # Step 4: Test selection methods
    print("\n[Step 4] Testing selection methods...")
    case, task = service.get_current_selection()
    print(f"  Current selection: case={case}, task={task}")
    
    # Step 5: Test task data retrieval
    print("\n[Step 5] Testing task data retrieval...")
    task_data = service.get_current_task_data()
    if task_data:
        print(f"  ✓ Task data available")
        print(f"    Case: {task_data.get('case')}")
        print(f"    Task: {task_data.get('task_num')}")
        print(f"    Columns: {len(task_data.get('data_by_header', {}))}")
    else:
        print("  ⚠ No task data available (select a case and task first)")
    
    print("\n" + "=" * 80)
    print("Test flow completed!")
    print("=" * 80)
    print("\nNote: To test full diagnosis flow, ensure:")
    print("  1. Excel files exist in task_specs directory")
    print("  2. DecisionPrompt and DecisionCore modules are available")
    print("  3. Required data files and frames are available")


if __name__ == "__main__":
    main()

