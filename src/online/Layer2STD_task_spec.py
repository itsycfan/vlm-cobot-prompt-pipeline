"""
Semantic Diagnosis Layer - Task Specification Database Management.

This module manages the Excel-based task specification database.
Each row corresponds to an assembly task with metadata:
- Task Description
- Safety Requirements
- Spatial Requirements
- Success Criteria
- Failure Indicators

The module provides CRUD operations and metadata injection into Decision Prompt.
"""

import os
from pathlib import Path
from typing import Dict, Optional, List, Any
import json

try:
    import openpyxl
    EXCEL_AVAILABLE = True
except ImportError:
    EXCEL_AVAILABLE = False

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


class TaskSpecManager:
    """
    Task specification database manager.
    
    Manages Excel-based task specification database with CRUD operations
    and provides metadata injection for Decision Prompt.
    """
    
    def __init__(self, config=None):
        """
        Initialize task specification manager.
        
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
        
        # Get task specs path
        if self.config:
            self.task_specs_path = self.config.get_path("paths.decision.task_specs")
        else:
            # Fallback path
            current_dir = Path(__file__).parent
            self.task_specs_path = str(current_dir / "data" / "Layer2STD" / "task_specs")
        
        # Ensure directory exists
        os.makedirs(self.task_specs_path, exist_ok=True)
        
        # Default Excel file name
        self.default_excel_name = "AssemblyInstructions.xlsx"
    
    def find_excel_file(self, excel_name: Optional[str] = None) -> Optional[str]:
        """
        Find Excel task specification file.
        
        Args:
            excel_name: Excel file name. If None, uses default.
            
        Returns:
            Full path to Excel file, or None if not found.
        """
        if excel_name is None:
            excel_name = self.default_excel_name
        
        excel_path = os.path.join(self.task_specs_path, excel_name)
        
        if os.path.exists(excel_path):
            return excel_path
        
        # Try to find any Excel file in the directory
        if os.path.exists(self.task_specs_path):
            for file in os.listdir(self.task_specs_path):
                if file.lower().endswith(('.xlsx', '.xls')):
                    found_path = os.path.join(self.task_specs_path, file)
                    if self.logger:
                        self.logger.info(f"Found Excel file: {found_path}")
                    return found_path
        
        if self.logger:
            self.logger.warning(f"Excel file not found: {excel_name} in {self.task_specs_path}")
        return None
    
    def load_task_data(
        self,
        excel_path: Optional[str] = None,
        row_index: int = 2
    ) -> Optional[Dict[str, Any]]:
        """
        Load task data from Excel file.
        
        Args:
            excel_path: Path to Excel file. If None, searches for default file.
            row_index: Row index to read (1-based, default: 2 for first data row)
            
        Returns:
            Dictionary with task metadata:
            - task_description
            - safety_requirements
            - spatial_requirements
            - success_criteria
            - failure_indicators
            Or None if failed.
        """
        if not EXCEL_AVAILABLE:
            if self.logger:
                self.logger.error("openpyxl not available, cannot load Excel file")
            return None
        
        if excel_path is None:
            excel_path = self.find_excel_file()
            if excel_path is None:
                return None
        
        if not os.path.exists(excel_path):
            if self.logger:
                self.logger.error(f"Excel file not found: {excel_path}")
            return None
        
        try:
            wb = openpyxl.load_workbook(excel_path)
            ws = wb.active
            
            # Get headers from row 1
            headers = []
            for cell in ws[1]:
                headers.append(cell.value if cell.value else "")
            
            # Get data from specified row
            data = {}
            for idx, header in enumerate(headers, 1):
                if header:
                    cell_value = ws.cell(row=row_index, column=idx).value
                    if cell_value:
                        data[header] = str(cell_value)
            
            wb.close()
            
            # Map to standard format
            task_data = {
                'task_description': data.get('TaskDescription', ''),
                'safety_requirements': data.get('SafetyRequirements', ''),
                'spatial_requirements': data.get('SpatialRequirements', ''),
                'success_criteria': data.get('SuccessCriteria', ''),
                'failure_indicators': data.get('FailureIndicators', '')
            }
            
            if self.logger:
                self.logger.info(f"Loaded task data from row {row_index} of {excel_path}")
            
            return task_data
            
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to load Excel file: {e}")
            return None
    
    def load_all_tasks(self, excel_path: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Load all tasks from Excel file.
        
        Args:
            excel_path: Path to Excel file. If None, searches for default file.
            
        Returns:
            List of task dictionaries, one per row.
        """
        if not EXCEL_AVAILABLE:
            return []
        
        if excel_path is None:
            excel_path = self.find_excel_file()
            if excel_path is None:
                return []
        
        if not os.path.exists(excel_path):
            return []
        
        try:
            wb = openpyxl.load_workbook(excel_path)
            ws = wb.active
            
            # Get headers from row 1
            headers = []
            for cell in ws[1]:
                headers.append(cell.value if cell.value else "")
            
            # Read all data rows
            tasks = []
            row_idx = 2  # Start from row 2 (after header)
            
            while True:
                # Check if row has any data
                row_data = {}
                has_data = False
                
                for col_idx, header in enumerate(headers, 1):
                    if header:
                        cell_value = ws.cell(row=row_idx, column=col_idx).value
                        if cell_value:
                            row_data[header] = str(cell_value)
                            has_data = True
                
                if not has_data:
                    break
                
                # Map to standard format
                task_data = {
                    'task_description': row_data.get('TaskDescription', ''),
                    'safety_requirements': row_data.get('SafetyRequirements', ''),
                    'spatial_requirements': row_data.get('SpatialRequirements', ''),
                    'success_criteria': row_data.get('SuccessCriteria', ''),
                    'failure_indicators': row_data.get('FailureIndicators', ''),
                    'row_index': row_idx
                }
                
                tasks.append(task_data)
                row_idx += 1
            
            wb.close()
            
            if self.logger:
                self.logger.info(f"Loaded {len(tasks)} tasks from {excel_path}")
            
            return tasks
            
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to load all tasks: {e}")
            return []
    
    def inject_into_prompt(self, task_data: Dict[str, Any]) -> str:
        """
        Inject task metadata into Decision Prompt format.
        
        Args:
            task_data: Task data dictionary
            
        Returns:
            Formatted prompt string with task information.
        """
        prompt_section = f"""TASK INFORMATION:
- Description: {task_data.get('task_description', 'N/A')}
- Success Criteria: {task_data.get('success_criteria', 'N/A')}
- Failure Indicators: {task_data.get('failure_indicators', 'N/A')}
- Safety Requirements: {task_data.get('safety_requirements', 'N/A')}
- Spatial Requirements: {task_data.get('spatial_requirements', 'N/A')}
"""
        return prompt_section
    
    def save_task_data(
        self,
        task_data: Dict[str, Any],
        excel_path: Optional[str] = None,
        row_index: Optional[int] = None
    ) -> bool:
        """
        Save task data to Excel file.
        
        Args:
            task_data: Task data dictionary
            excel_path: Path to Excel file. If None, uses default file.
            row_index: Row index to write (1-based). If None, appends to end.
            
        Returns:
            True if successful, False otherwise.
        """
        if not EXCEL_AVAILABLE:
            if self.logger:
                self.logger.error("openpyxl not available, cannot save Excel file")
            return False
        
        if excel_path is None:
            excel_path = self.find_excel_file()
            if excel_path is None:
                # Create new file
                excel_path = os.path.join(self.task_specs_path, self.default_excel_name)
        
        try:
            # Load or create workbook
            if os.path.exists(excel_path):
                wb = openpyxl.load_workbook(excel_path)
            else:
                wb = openpyxl.Workbook()
            
            ws = wb.active
            
            # Define headers
            headers = [
                'TaskDescription',
                'SafetyRequirements',
                'SpatialRequirements',
                'SuccessCriteria',
                'FailureIndicators'
            ]
            
            # Write headers if file is new
            if ws.max_row == 0 or ws.cell(row=1, column=1).value is None:
                for col_idx, header in enumerate(headers, 1):
                    ws.cell(row=1, column=col_idx, value=header)
            
            # Determine row index
            if row_index is None:
                row_index = ws.max_row + 1
            
            # Map task data to headers
            data_mapping = {
                'TaskDescription': task_data.get('task_description', ''),
                'SafetyRequirements': task_data.get('safety_requirements', ''),
                'SpatialRequirements': task_data.get('spatial_requirements', ''),
                'SuccessCriteria': task_data.get('success_criteria', ''),
                'FailureIndicators': task_data.get('failure_indicators', '')
            }
            
            # Write data
            for col_idx, header in enumerate(headers, 1):
                ws.cell(row=row_index, column=col_idx, value=data_mapping[header])
            
            wb.save(excel_path)
            wb.close()
            
            if self.logger:
                self.logger.info(f"Saved task data to row {row_index} of {excel_path}")
            
            return True
            
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to save Excel file: {e}")
            return False


def main():
    """Test function for TaskSpecManager module."""
    print("=" * 60)
    print("Testing TaskSpecManager Module")
    print("=" * 60)
    
    # Initialize
    manager = TaskSpecManager()
    print(f"\n✓ TaskSpecManager initialized")
    print(f"  Task specs path: {manager.task_specs_path}")
    print(f"  Excel available: {EXCEL_AVAILABLE}")
    
    if not EXCEL_AVAILABLE:
        print("\n⚠ openpyxl not available, skipping Excel tests")
        return
    
    # Test finding Excel file
    print("\n1. Testing Excel file search...")
    excel_path = manager.find_excel_file()
    if excel_path:
        print(f"  ✓ Found Excel file: {excel_path}")
        
        # Test loading task data
        print("\n2. Testing task data loading...")
        task_data = manager.load_task_data(excel_path, row_index=2)
        if task_data:
            print(f"  ✓ Loaded task data:")
            for key, value in task_data.items():
                print(f"    {key}: {value[:50] if len(str(value)) > 50 else value}...")
            
            # Test prompt injection
            print("\n3. Testing prompt injection...")
            prompt_section = manager.inject_into_prompt(task_data)
            print(f"  ✓ Prompt section generated:")
            print(f"    {prompt_section[:200]}...")
        else:
            print(f"  ✗ Failed to load task data")
        
        # Test loading all tasks
        print("\n4. Testing load all tasks...")
        all_tasks = manager.load_all_tasks(excel_path)
        print(f"  ✓ Loaded {len(all_tasks)} tasks")
    else:
        print(f"  ⚠ No Excel file found (this is OK if no Excel file in folder)")
    
    print("\n" + "=" * 60)
    print("Test completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()

