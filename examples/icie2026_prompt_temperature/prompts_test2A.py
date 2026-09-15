"""
Experiment 2A: Prompt Template Comparison (Phase 2A)
Objective: Evaluate four distinct prompt engineering strategies (P1, P2, P3, P4) 
           at temperature T = 0.0
Test Cases: 4 cases (Case 1: Correct, Case 2: Misalignment, Case 3: Wrong Action, Case 4: Positioning Error)
Evaluation Metrics: Detection accuracy by prompt template
Note: Number of runs per condition is configurable via NUM_RUNS_PER_CONDITION parameter
"""

import sys
import time
import base64
import json
import os
import hashlib
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional, Tuple
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache

# Import lightweight libraries first
# Add immediate feedback to confirm script is starting
print("Script starting...", flush=True)
print("Loading core libraries...", end="", flush=True)
import numpy as np
print(" ✓ numpy", flush=True)

# Delay heavy imports (matplotlib/seaborn) until visualization is needed
# This avoids slow imports when running on OneDrive
_matplotlib_loaded = False
_seaborn_loaded = False

def _ensure_matplotlib():
    """Lazy load matplotlib only when needed"""
    global _matplotlib_loaded
    if not _matplotlib_loaded:
        print("Loading matplotlib (this may take a moment on OneDrive)...", end="", flush=True)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        _matplotlib_loaded = True
        print(" ✓", flush=True)
    return plt

def _ensure_seaborn():
    """Lazy load seaborn only when needed"""
    global _seaborn_loaded
    if not _seaborn_loaded:
        print("Loading seaborn...", end="", flush=True)
        import seaborn as sns
        _seaborn_loaded = True
        print(" ✓", flush=True)
    return sns

try:
    print("Loading OpenAI library...", end="", flush=True)
    from openai import OpenAI
    print(" ✓ openai", flush=True)
except ImportError:
    print("\nERROR: openai package not installed. Please run: pip install openai")
    sys.exit(1)

print("All imports completed. Ready to start experiment.\n", flush=True)


# ============================================================================
# CONFIGURATION
# ============================================================================

# API configuration - prefer environment variable for security
API_KEY = os.getenv("OPENAI_API_KEY", "YOUR_API_KEY_HERE")
MODEL = "gpt-4o"
TEMPERATURE = 0.0  # Fixed temperature for Phase 2A
NUM_RUNS_PER_CONDITION = 1  # Configurable: number of runs per prompt-case combination
API_TIMEOUT = 300.0  # 5 minutes

# Image encoding cache to avoid re-encoding the same images
_IMAGE_ENCODING_CACHE = {}

# Test cases configuration
TEST_CASES = [
    {
        "folder": "frames_test/test2_10frames/case1_correct1",
        "reference": "frames_reference/case1",
        "case_id": "Case1",
        "task": "A",  # Shaft Seal Installation
        "label": "CORRECT",
        "defect_type": "N/A",
        "description": "Correct Assembly (Task A: Shaft Seal Installation)"
    },
    {
        "folder": "frames_test/test2_10frames/case2_wrong1",
        "reference": "frames_reference/case2",
        "case_id": "Case2",
        "task": "B",  # Bolt Installation
        "label": "DEFECT",
        "defect_type": "MISALIGNMENT",
        "description": "Misalignment Error (Task B: Bolt Installation)"
    },
    {
        "folder": "frames_test/test2_10frames/case2_wrong2",
        "reference": "frames_reference/case2",
        "case_id": "Case3",
        "task": "B",  # Bolt Installation
        "label": "DEFECT",
        "defect_type": "WRONG_ACTION",
        "description": "Wrong Action / Safety Issue (Task B: Bolt Installation)"
    },
    {
        "folder": "frames_test/test2_10frames/case1_wrong1",
        "reference": "frames_reference/case1",
        "case_id": "Case4",
        "task": "A",  # Shaft Seal Installation
        "label": "DEFECT",
        "defect_type": "POSITIONING_ERROR",
        "description": "Positioning Error (Task A: Shaft Seal Installation)"
    },
]

# Assembly instructions for each task
ASSEMBLY_INSTRUCTIONS = {
    "A": "Install the orange plastic shaft seal onto one end of the center shaft, ensuring it is fully seated.",
    "B": "Install and fasten one long bolt into the hole located on one end surface of the stator housing."
}


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def encode_image(image_path: Path, use_cache: bool = True) -> str:
    """Encode image to base64 string with optional caching"""
    # Check cache first
    if use_cache:
        cache_key = str(image_path.resolve())
        if cache_key in _IMAGE_ENCODING_CACHE:
            return _IMAGE_ENCODING_CACHE[cache_key]
    
    try:
        # Verify file exists and is readable before encoding
        if not image_path.exists():
            raise FileNotFoundError(f"Image file not found: {image_path}")
        if not image_path.is_file():
            raise ValueError(f"Path is not a file: {image_path}")
        
        with open(image_path, "rb") as f:
            encoded = base64.b64encode(f.read()).decode('utf-8')
            
            # Store in cache
            if use_cache:
                _IMAGE_ENCODING_CACHE[cache_key] = encoded
            
            return encoded
    except Exception as e:
        print(f"ERROR: Failed to encode image {image_path}: {e}")
        raise


def encode_images_parallel(image_paths: List[Path], description: str = "images", use_cache: bool = True) -> List[str]:
    """Encode multiple images in parallel using thread pool with caching"""
    start_time = time.time()
    total = len(image_paths)
    
    if total == 0:
        return []
    
    # Check cache first to see how many we can skip
    cache_hits = 0
    if use_cache:
        for path in image_paths:
            cache_key = str(path.resolve())
            if cache_key in _IMAGE_ENCODING_CACHE:
                cache_hits += 1
    
    cache_info = f" ({cache_hits} cached)" if cache_hits > 0 else ""
    print(f"    Encoding {total} {description} (parallel processing{cache_info})...", end="", flush=True)
    
    # Use thread pool to encode images in parallel
    with ThreadPoolExecutor(max_workers=8) as executor:
        # Submit all encoding tasks and map futures to their original indices
        future_to_idx = {executor.submit(encode_image, path, use_cache): idx 
                         for idx, path in enumerate(image_paths)}
        
        # Collect results maintaining original order
        results = [None] * total
        completed = 0
        errors = []
        
        for future in as_completed(future_to_idx):
            completed += 1
            try:
                encoded = future.result()
                original_idx = future_to_idx[future]
                results[original_idx] = encoded
                
                # Show progress every 10 images or at completion
                if completed % 10 == 0 or completed == total:
                    elapsed = time.time() - start_time
                    rate = completed / elapsed if elapsed > 0 else 0
                    print(f" {completed}/{total} ({rate:.1f} img/s)", end="", flush=True)
            except Exception as e:
                original_idx = future_to_idx[future]
                errors.append((original_idx, str(e)))
                # Don't raise immediately, collect all errors first
        
        if errors:
            print(f"\n    ⚠️  {len(errors)} images failed to encode:")
            for idx, error in errors[:5]:  # Show first 5 errors
                print(f"      [{idx}] {error}")
            if len(errors) > 5:
                print(f"      ... and {len(errors) - 5} more")
            raise RuntimeError(f"Failed to encode {len(errors)} images")
    
    elapsed = time.time() - start_time
    print(f" ✓ ({elapsed:.1f}s, {total/elapsed:.1f} img/s)")
    
    return results


def load_keyframes(folder_path: Path) -> List[Path]:
    """Load all keyframes from a folder, sorted by filename"""
    if not folder_path.exists():
        return []
    # Use list() to materialize the generator immediately for better performance
    image_files = sorted(list(folder_path.glob("*.jpg")))
    # Verify files are readable
    readable_files = [f for f in image_files if f.is_file() and f.stat().st_size > 0]
    if len(readable_files) < len(image_files):
        print(f"  ⚠️  Warning: {len(image_files) - len(readable_files)} files skipped (unreadable or empty)")
    return readable_files


def calculate_cost(input_tokens: int, output_tokens: int) -> float:
    """Calculate API cost for GPT-4o
    Pricing: Input $5.00/1M tokens, Output $15.00/1M tokens
    """
    input_cost = (input_tokens / 1_000_000) * 5.00
    output_cost = (output_tokens / 1_000_000) * 15.00
    return input_cost + output_cost


# ============================================================================
# PROMPT TEMPLATES (P1, P2, P3, P4)
# ============================================================================

def create_prompt_p1(
    reference_paths: List[Path], 
    test_paths: List[Path], 
    num_reference: int, 
    num_test: int,
    task: str
) -> List[Dict]:
    """
    P1: Minimal/Basic Prompt
    Simple, straightforward instructions without extensive structure
    """
    instruction = ASSEMBLY_INSTRUCTIONS[task]
    
    content = []
    
    content.append({
        "type": "text",
        "text": f"""You are inspecting an assembly operation. 

Reference: {num_reference} keyframes showing the correct procedure for: {instruction}
Test: {num_test} keyframes showing the operation to evaluate.

Compare the test operation with the reference and determine if it was performed correctly.

--- REFERENCE IMAGES ({num_reference} keyframes) ---"""
    })
    
    # Add reference images
    encoded_ref_images = encode_images_parallel(reference_paths, "reference images")
    for base64_image in encoded_ref_images:
        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{base64_image}",
                "detail": "high"
            }
        })
    
    content.append({
        "type": "text",
        "text": f"\n--- TEST IMAGES ({num_test} keyframes) ---"""
    })
    
    # Add test images
    encoded_test_images = encode_images_parallel(test_paths, "test images")
    for base64_image in encoded_test_images:
        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{base64_image}",
                "detail": "high"
            }
        })
    
    content.append({
        "type": "text",
        "text": """\nProvide your assessment:
- Assembly Status: CORRECT or INCORRECT
- Confidence: High, Medium, or Low
- Key Observations: [your observations]
- Issues Found: [defects found or "None"]
- Reasoning: [your reasoning]"""
    })
    
    return content


def create_prompt_p2(
    reference_paths: List[Path], 
    test_paths: List[Path], 
    num_reference: int, 
    num_test: int,
    task: str
) -> List[Dict]:
    """
    P2: Detailed Descriptive Prompt
    Comprehensive instructions with detailed explanations
    """
    instruction = ASSEMBLY_INSTRUCTIONS[task]
    
    content = []
    
    content.append({
        "type": "text",
        "text": f"""You are an expert assembly quality inspector for industrial manufacturing operations. Your task is to evaluate whether an observed assembly operation matches the reference standard.

CONTEXT:
The REFERENCE images ({num_reference} keyframes) demonstrate the CORRECT procedure for the following assembly task:
"{instruction}"

These reference keyframes were extracted from a video showing a properly executed assembly operation. They capture the essential stages of the process, including initial positioning, alignment, installation, and final verification.

The TEST images ({num_test} keyframes) represent an observed assembly operation that needs to be evaluated. These keyframes were extracted from a video of an actual assembly attempt, which may or may not have been performed correctly.

YOUR TASK:
Carefully examine both the REFERENCE and TEST image sequences. Understand the complete assembly process shown in each sequence. Compare the TEST operation against the REFERENCE standard to determine if the assembly was completed correctly.

EVALUATION METHODOLOGY:
1. Study the REFERENCE sequence to understand what a correct assembly looks like
2. Analyze the TEST sequence to identify what actually happened
3. Compare key aspects: component positioning, alignment, installation steps, and final result
4. Determine if the TEST operation matches the REFERENCE standard

--- REFERENCE IMAGES (Correct Assembly Process): {num_reference} keyframes ---"""
    })
    
    # Add reference images
    encoded_ref_images = encode_images_parallel(reference_paths, "reference images")
    for base64_image in encoded_ref_images:
        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{base64_image}",
                "detail": "high"
            }
        })
    
    content.append({
        "type": "text",
        "text": f"\n--- TEST IMAGES (Assembly Process To Evaluate): {num_test} keyframes ---\nAnalyze this sequence carefully and compare it with the reference standard above."
    })
    
    # Add test images
    encoded_test_images = encode_images_parallel(test_paths, "test images")
    for base64_image in encoded_test_images:
        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{base64_image}",
                "detail": "high"
            }
        })
    
    content.append({
        "type": "text",
        "text": """\n--- YOUR DETAILED ASSESSMENT ---

Please provide a comprehensive evaluation:

1. Assembly Status: CORRECT or INCORRECT
   - CORRECT: The test operation matches the reference standard and was completed properly
   - INCORRECT: The test operation deviates from the reference standard or was not completed properly

2. Confidence Level: High, Medium, or Low
   - High: Clear evidence supports your assessment
   - Medium: Some uncertainty exists but assessment is reasonable
   - Low: Limited evidence or ambiguous situation

3. Key Observations: 
   Describe in detail what you observe in the TEST sequence. Identify the key stages of the assembly process and note any significant actions or states.

4. Issues Found:
   If the assembly is INCORRECT, list all defects, errors, or deviations from the reference standard. If the assembly is CORRECT, write "None".

5. Reasoning:
   Explain your assessment by describing how the TEST sequence compares to the REFERENCE sequence. Highlight specific similarities or differences that led to your conclusion."""
    })
    
    return content


def create_prompt_p3(
    reference_paths: List[Path], 
    test_paths: List[Path], 
    num_reference: int, 
    num_test: int,
    task: str
) -> List[Dict]:
    """
    P3: Structured Prompt (Baseline from Experiment 1)
    Well-organized with clear sections and structured evaluation criteria
    """
    instruction = ASSEMBLY_INSTRUCTIONS[task]
    
    content = []
    
    content.append({
        "type": "text",
        "text": f"""You are an assembly quality inspector for a robotic assembly task.

CRITICAL UNDERSTANDING:
- The REFERENCE and TEST images are KEYFRAMES extracted from assembly process videos
- Each set of keyframes represents a COMPLETE, COHERENT assembly sequence from start to finish
- These are NOT independent frames to be matched one-by-one, but a CONTINUOUS PROCESS sequence

IMPORTANT:
- REFERENCE ({num_reference} keyframes): Shows a CORRECT assembly process with key actions
- TEST ({num_test} keyframes): Shows the assembly process to evaluate
- DO NOT compare frame-by-frame or expect frame numbers to match
- FOCUS on: Understanding the COMPLETE ASSEMBLY PROCESS and whether it was executed correctly

ASSEMBLY TASK: {instruction}

TASK: Evaluate if the TEST assembly process was completed correctly by understanding the COHERENT SEQUENCE of actions and comparing the overall process quality with REFERENCE.

--- REFERENCE IMAGES (Correct Assembly Process): {num_reference} keyframes ---"""
    })
    
    # Add reference images
    encoded_ref_images = encode_images_parallel(reference_paths, "reference images")
    for base64_image in encoded_ref_images:
        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{base64_image}",
                "detail": "high"
            }
        })
    
    content.append({
        "type": "text",
        "text": f"\n--- TEST IMAGES (Assembly Process To Evaluate): {num_test} keyframes ---\nRemember: These keyframes form a COHERENT SEQUENCE representing one complete assembly task."
    })
    
    # Add test images
    encoded_test_images = encode_images_parallel(test_paths, "test images")
    for base64_image in encoded_test_images:
        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{base64_image}",
                "detail": "high"
            }
        })
    
    content.append({
        "type": "text",
        "text": """\n--- YOUR ASSESSMENT ---

EVALUATION APPROACH:
1. Understand the TEST sequence as a COHERENT ASSEMBLY PROCESS from beginning to end
2. Identify the key assembly stages in the TEST sequence (e.g., initial positioning, alignment, installation, final state)
3. Compare the OVERALL PROCESS QUALITY and FINAL RESULT with the REFERENCE standard
4. DO NOT attempt frame-by-frame matching or expect frame count correspondence

EVALUATION CRITERIA (in order of importance):
1. FINAL RESULT: Is the component properly installed and correctly positioned in the final keyframes of the TEST sequence?
2. PROCESS COMPLETENESS: Does the TEST sequence show all critical assembly steps were performed (positioning, alignment, installation)?
3. PROCESS COHERENCE: Does the TEST sequence show a logical, complete assembly progression?
4. QUALITY: Are parts correctly oriented and securely attached in the final state?

CRITICAL REMINDERS:
- The TEST keyframes represent ONE COMPLETE ASSEMBLY TASK, not separate unrelated frames
- Focus on PROCESS UNDERSTANDING and FINAL OUTCOME, not frame-by-frame comparison
- If the TEST sequence shows a complete, correct assembly process ending in proper installation, it should be evaluated as CORRECT

Provide your answer in this format:
- Assembly Status: CORRECT or INCORRECT
- Confidence: High, Medium, or Low
- Key Observations: Describe what you observe in the TEST sequence as a whole, especially the final assembly state
- Issues Found: List actual defects/errors in the final result or process, or "None" if the assembly is correct
- Reasoning: Explain your evaluation based on understanding the complete assembly process, not frame matching"""
    })
    
    return content


def create_prompt_p4(
    reference_paths: List[Path], 
    test_paths: List[Path], 
    num_reference: int, 
    num_test: int,
    task: str
) -> List[Dict]:
    """
    P4: Structured Constraint-Based Prompt with Predefined Defect Categories
    Most structured approach with explicit defect type classification
    """
    instruction = ASSEMBLY_INSTRUCTIONS[task]
    
    content = []
    
    content.append({
        "type": "text",
        "text": f"""You are an assembly quality inspector for industrial manufacturing. Your task is to evaluate assembly operations against a reference standard.

ASSEMBLY TASK SPECIFICATION:
Task Description: {instruction}

REFERENCE INFORMATION:
- REFERENCE keyframes ({num_reference} frames): Demonstrates the CORRECT assembly procedure
- These frames show the proper sequence: component location, positioning, alignment, installation, and verification

TEST INFORMATION:
- TEST keyframes ({num_test} frames): The assembly operation to be evaluated
- Compare this sequence against the reference to identify any defects

--- REFERENCE IMAGES (Correct Assembly Process): {num_reference} keyframes ---"""
    })
    
    # Add reference images
    encoded_ref_images = encode_images_parallel(reference_paths, "reference images")
    for base64_image in encoded_ref_images:
        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{base64_image}",
                "detail": "high"
            }
        })
    
    content.append({
        "type": "text",
        "text": f"\n--- TEST IMAGES (Assembly Process To Evaluate): {num_test} keyframes ---"""
    })
    
    # Add test images
    encoded_test_images = encode_images_parallel(test_paths, "test images")
    for base64_image in encoded_test_images:
        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{base64_image}",
                "detail": "high"
            }
        })
    
    content.append({
        "type": "text",
        "text": """\n--- SYSTEMATIC EVALUATION ---

STEP 1: PROCESS ANALYSIS
Analyze the TEST sequence as a complete assembly process. Identify:
- Initial component location and positioning
- Alignment attempts and success
- Installation actions
- Final assembly state

STEP 2: COMPARISON WITH REFERENCE
Compare each stage of the TEST process with the corresponding stage in the REFERENCE:
- Does positioning match the reference?
- Is alignment performed correctly?
- Is installation completed properly?
- Does the final state match the reference?

STEP 3: DEFECT CLASSIFICATION
If the assembly is INCORRECT, classify the defect type into one of these categories:
- MISALIGNMENT: Component is not properly aligned before or during installation
- POSITIONING_ERROR: Operator cannot locate or reach the correct installation position
- WRONG_ACTION: Operator performs completely irrelevant or dangerous actions instead of the correct operation
- INCOMPLETE: Assembly process is started but not completed
- OTHER: Any other type of defect not covered above

If the assembly is CORRECT, no defect classification is needed.

STEP 4: FINAL ASSESSMENT
Provide your evaluation in the following structured format:

- Assembly Status: CORRECT or INCORRECT
- Confidence: High, Medium, or Low
- Defect Type: [MISALIGNMENT / POSITIONING_ERROR / WRONG_ACTION / INCOMPLETE / OTHER / N/A]
- Key Observations: [Describe the assembly process stages observed in TEST sequence]
- Issues Found: [List specific defects with their types, or "None" if correct]
- Reasoning: [Systematic explanation: (1) What was observed, (2) How it compares to reference, (3) Why it is correct/incorrect]"""
    })
    
    return content


# Prompt template mapping
PROMPT_TEMPLATES = {
    "P1": create_prompt_p1,
    "P2": create_prompt_p2,
    "P3": create_prompt_p3,
    "P4": create_prompt_p4
}


# ============================================================================
# API CALL
# ============================================================================

def run_inference(
    client: OpenAI,
    reference_paths: List[Path], 
    test_paths: List[Path], 
    prompt_template: str,
    temperature: float,
    task: str
) -> Optional[Dict]:
    """Run GPT-4 Vision inference and collect metrics"""
    try:
        overall_start = time.time()
        total_images = len(reference_paths) + len(test_paths)
        
        print(f"  📸 Preparing {total_images} images ({len(reference_paths)} ref + {len(test_paths)} test)...")
        print(f"      Using parallel encoding (8 threads) for faster processing...")
        
        encoding_start = time.time()
        create_prompt_func = PROMPT_TEMPLATES[prompt_template]
        content = create_prompt_func(
            reference_paths, 
            test_paths, 
            len(reference_paths),
            len(test_paths),
            task
        )
        encoding_time = time.time() - encoding_start
        
        print(f"  ✅ Image encoding completed in {encoding_time:.1f}s")
        print(f"  📤 Sending request to GPT-4o (content items: {len(content)}, temp={temperature})...")
        print(f"      Waiting for API response (this may take 30-120 seconds for large image sets)...")
        
        api_start = time.time()
        
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": content}],
            temperature=temperature,
            max_tokens=1000
        )
        
        api_time = time.time() - api_start
        total_time = time.time() - overall_start
        
        print(f"  ✅ API response received in {api_time:.1f}s")
        print(f"  ⏱️  Total time: {total_time:.1f}s (encoding: {encoding_time:.1f}s, API: {api_time:.1f}s)")
        
        return {
            "response": response.choices[0].message.content,
            "latency": total_time,
            "encoding_time": encoding_time,
            "api_time": api_time,
            "input_tokens": response.usage.prompt_tokens,
            "output_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
            "finish_reason": response.choices[0].finish_reason
        }
    
    except Exception as e:
        print(f"  ❌ Error during inference: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


# ============================================================================
# QUALITY EVALUATION
# ============================================================================

def evaluate_detection_quality(response_text: str, expected_label: str) -> Dict:
    """Evaluate detection quality based on response"""
    response_lower = response_text.lower()
    
    # Check if GPT couldn't analyze images
    unable_phrases = [
        "i'm unable to", "i cannot", "i can't view",
        "i can guide you", "i don't have the ability"
    ]
    
    if any(phrase in response_lower for phrase in unable_phrases):
        return {
            "predicted": "UNABLE_TO_ANALYZE",
            "expected": expected_label,
            "accuracy": 0.0,
            "response_preview": response_text[:300]
        }
    
    # Extract Assembly Status
    status_line = None
    for line in response_text.split('\n'):
        if 'assembly status' in line.lower():
            status_line = line
            break
    
    if status_line:
        if 'incorrect' in status_line.lower():
            predicted = "INCORRECT"
        elif 'correct' in status_line.lower():
            predicted = "CORRECT"
        else:
            predicted = "UNCERTAIN"
    else:
        # Fallback: check overall text
        has_incorrect = "incorrect" in response_lower
        has_correct = "correct" in response_lower
        
        if has_incorrect and not has_correct:
            predicted = "INCORRECT"
        elif has_correct and not has_incorrect:
            predicted = "CORRECT"
        else:
            predicted = "UNCERTAIN"
    
    # Map DEFECT to INCORRECT for comparison
    if expected_label == "DEFECT":
        expected_for_comparison = "INCORRECT"
    else:
        expected_for_comparison = expected_label
    
    accuracy = 1.0 if predicted == expected_for_comparison else 0.0
    
    return {
        "predicted": predicted,
        "expected": expected_label,
        "expected_for_comparison": expected_for_comparison,
        "accuracy": accuracy,
        "response_preview": response_text[:300]
    }


# ============================================================================
# STABILITY METRICS
# ============================================================================

def calculate_ocs(predictions: List[str]) -> float:
    """
    Output Consistency Score (OCS)
    Fraction of runs that produced the most frequent output
    """
    if not predictions:
        return 0.0
    
    counter = Counter(predictions)
    most_common_count = counter.most_common(1)[0][1]
    return most_common_count / len(predictions)


def calculate_mar(predictions: List[str]) -> float:
    """
    Majority Agreement Rate (MAR)
    Whether the most frequent output appears in more than 50% of runs
    """
    if not predictions:
        return 0.0
    
    counter = Counter(predictions)
    most_common_count = counter.most_common(1)[0][1]
    return 1.0 if most_common_count > len(predictions) / 2 else 0.0


# ============================================================================
# EXPERIMENT EXECUTION
# ============================================================================

def run_experiment() -> List[Dict]:
    """Main experiment function"""
    print("\n" + "=" * 80)
    print("🚀 Experiment 2A: Prompt Template Comparison (Phase 2A)")
    print("=" * 80)
    print(f"Model: {MODEL}")
    print(f"Temperature: {TEMPERATURE} (fixed)")
    print(f"Prompt Templates: P1, P2, P3, P4")
    print(f"Test Cases: {len(TEST_CASES)}")
    print(f"Runs per condition: {NUM_RUNS_PER_CONDITION}")
    total_calls = len(TEST_CASES) * len(PROMPT_TEMPLATES) * NUM_RUNS_PER_CONDITION
    print(f"Total API calls: {total_calls}")
    print("=" * 80)
    print()
    
    # Initialize OpenAI client
    try:
        client = OpenAI(api_key=API_KEY, timeout=API_TIMEOUT)
        print("✓ OpenAI client initialized")
    except Exception as e:
        print(f"❌ Failed to initialize OpenAI client: {e}")
        return []
    
    # Get base directory
    base_dir = Path(__file__).parent
    print(f"✓ Working directory: {base_dir}")
    
    # Pre-validate all image paths before starting experiments
    print("\n🔍 Pre-validating image paths...")
    validated_cases = []
    for test_case in TEST_CASES:
        reference_path = base_dir / test_case["reference"]
        test_path = base_dir / test_case["folder"]
        
        if not reference_path.exists():
            print(f"  ❌ Skipping {test_case['case_id']}: Reference path not found: {reference_path}")
            continue
        if not test_path.exists():
            print(f"  ❌ Skipping {test_case['case_id']}: Test path not found: {test_path}")
            continue
        
        reference_images = load_keyframes(reference_path)
        test_images = load_keyframes(test_path)
        
        if len(reference_images) == 0:
            print(f"  ❌ Skipping {test_case['case_id']}: No reference images found")
            continue
        if len(test_images) == 0:
            print(f"  ❌ Skipping {test_case['case_id']}: No test images found")
            continue
        
        validated_cases.append({
            **test_case,
            "reference_images": reference_images,
            "test_images": test_images
        })
        print(f"  ✓ {test_case['case_id']}: {len(reference_images)} ref + {len(test_images)} test images")
    
    if not validated_cases:
        print("\n❌ No valid test cases found. Exiting.")
        return []
    
    print(f"✓ Validated {len(validated_cases)}/{len(TEST_CASES)} test cases\n")
    
    # Clear encoding cache at start of experiment (optional - remove if you want persistent cache)
    _IMAGE_ENCODING_CACHE.clear()
    
    # Store results
    results = []
    run_counter = 0
    total_runs = len(validated_cases) * len(PROMPT_TEMPLATES) * NUM_RUNS_PER_CONDITION
    
    # Run experiments: for each case, prompt, temperature, and run
    for case_idx, test_case in enumerate(validated_cases):
        print(f"\n{'='*80}")
        print(f"[Case {case_idx+1}/{len(validated_cases)}] {test_case['case_id']}: {test_case['description']}")
        print('='*80)
        
        # Use pre-loaded images
        reference_images = test_case["reference_images"]
        test_images = test_case["test_images"]
        print(f"  ✓ Using {len(reference_images)} reference frames + {len(test_images)} test frames")
        
        # Test all prompt templates
        for prompt_name in ["P1", "P2", "P3", "P4"]:
            print(f"\n  --- Prompt Template: {prompt_name} ---")
            
            # Run multiple times (configurable)
            for run_idx in range(NUM_RUNS_PER_CONDITION):
                run_counter += 1
                print(f"\n    --- Run {run_idx+1}/{NUM_RUNS_PER_CONDITION} (Overall: {run_counter}/{total_runs}) ---")
                
                # Run inference
                inference_result = run_inference(
                    client, 
                    reference_images, 
                    test_images, 
                    prompt_name,
                    TEMPERATURE,
                    test_case["task"]
                )
                
                if inference_result:
                    # Calculate metrics
                    cost = calculate_cost(
                        inference_result["input_tokens"],
                        inference_result["output_tokens"]
                    )
                    
                    quality = evaluate_detection_quality(
                        inference_result["response"],
                        test_case["label"]
                    )
                    
                    # Store result
                    result = {
                        "case_id": test_case["case_id"],
                        "case_description": test_case["description"],
                        "task": test_case["task"],
                        "defect_type": test_case["defect_type"],
                        "prompt_template": prompt_name,
                        "temperature": TEMPERATURE,
                        "run_number": run_idx + 1,
                        "num_reference_frames": len(reference_images),
                        "num_test_frames": len(test_images),
                        "expected_label": test_case["label"],
                        "latency": inference_result["latency"],
                        "encoding_time": inference_result["encoding_time"],
                        "api_time": inference_result["api_time"],
                        "input_tokens": inference_result["input_tokens"],
                        "output_tokens": inference_result["output_tokens"],
                        "total_tokens": inference_result["total_tokens"],
                        "cost": cost,
                        "predicted": quality["predicted"],
                        "accuracy": quality["accuracy"],
                        "response": inference_result["response"]
                    }
                    
                    results.append(result)
                    
                    # Print summary
                    status_icon = "✅" if quality['accuracy'] == 1.0 else "❌"
                    print(f"\n      📊 Results:")
                    print(f"         {status_icon} Predicted: {quality['predicted']} | Expected: {test_case['label']}")
                    print(f"         Latency: {result['latency']:.2f}s | Cost: ${cost:.6f}")
                else:
                    print("      ⚠️  Inference failed for this run")
                
                # Delay to avoid rate limiting
                if run_counter < total_runs:
                    time.sleep(2)
    
    # Save results
    if results:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = base_dir / f"experiment2A_results_{timestamp}.json"
        
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ Results saved to: {results_file}")
        
        # Show cache statistics
        cache_size = len(_IMAGE_ENCODING_CACHE)
        if cache_size > 0:
            print(f"✓ Image encoding cache: {cache_size} images cached (reused across prompt templates)")
        
        # Generate analysis
        analyze_results(results, base_dir, timestamp)
    else:
        print("\n⚠️  No results to save")
    
    return results


# ============================================================================
# ANALYSIS AND VISUALIZATION
# ============================================================================

def analyze_results(results: List[Dict], base_dir: Path, timestamp: str):
    """Analyze and visualize experiment results"""
    print("\n" + "=" * 80)
    print("EXPERIMENT ANALYSIS")
    print("=" * 80)
    
    # Group results by condition
    prompt_names = ["P1", "P2", "P3", "P4"]
    
    # Calculate metrics for each prompt (at T=0.0)
    summary_data = []
    
    for prompt in prompt_names:
        # Filter results for this prompt (all at T=0.0)
        condition_results = [
            r for r in results 
            if r["prompt_template"] == prompt and r["temperature"] == TEMPERATURE
        ]
        
        if not condition_results:
            continue
        
        # Calculate accuracy (across all cases and runs)
        accuracies = [r["accuracy"] for r in condition_results]
        avg_accuracy = float(np.mean(accuracies))
        
        # Group predictions by case for stability metrics (if multiple runs)
        predictions_by_case = {}
        for case_id in ["Case1", "Case2", "Case3", "Case4"]:
            case_predictions = [
                r["predicted"] for r in condition_results 
                if r["case_id"] == case_id
            ]
            if case_predictions:
                predictions_by_case[case_id] = case_predictions
        
        # Calculate OCS and MAR (average across cases) - only meaningful if multiple runs
        ocs_values = [calculate_ocs(preds) for preds in predictions_by_case.values()]
        mar_values = [calculate_mar(preds) for preds in predictions_by_case.values()]
        
        avg_ocs = float(np.mean(ocs_values)) if ocs_values else 0.0
        avg_mar = float(np.mean(mar_values)) if mar_values else 0.0
        
        # Calculate efficiency metrics
        latencies = [r["latency"] for r in condition_results]
        costs = [r["cost"] for r in condition_results]
        input_tokens = [r["input_tokens"] for r in condition_results]
        
        summary_data.append({
            "prompt": prompt,
            "temperature": TEMPERATURE,
            "num_runs": len(condition_results),
            "accuracy": avg_accuracy,
            "ocs": avg_ocs,
            "mar": avg_mar,
            "avg_latency": float(np.mean(latencies)),
            "std_latency": float(np.std(latencies)),
            "avg_cost": float(np.mean(costs)),
            "std_cost": float(np.std(costs)),
            "avg_input_tokens": float(np.mean(input_tokens))
        })
    
    # Print summary table
    print("\n" + "=" * 80)
    print(f"SUMMARY: Accuracy by Prompt Template (T={TEMPERATURE})")
    print("=" * 80)
    print(f"{'Prompt':<6} {'Accuracy':<10} {'OCS':<8} {'MAR':<6} {'Latency(s)':<12} {'Cost($)':<10}")
    print("-" * 80)
    
    for data in summary_data:
        print(f"{data['prompt']:<6} "
              f"{data['accuracy']*100:<10.1f}% {data['ocs']:<8.3f} {data['mar']:<6.1f} "
              f"{data['avg_latency']:<12.2f} ${data['avg_cost']:<9.6f}")
    
    # Per-case analysis
    print("\n" + "=" * 80)
    print("PER-CASE DETECTION ANALYSIS (T=0.0)")
    print("=" * 80)
    
    case_analysis = {}
    for case_id in ["Case1", "Case2", "Case3", "Case4"]:
        case_analysis[case_id] = {}
        for prompt in prompt_names:
            case_results = [
                r for r in results 
                if r["case_id"] == case_id 
                and r["prompt_template"] == prompt 
                and r["temperature"] == TEMPERATURE
            ]
            if case_results:
                accuracies = [r["accuracy"] for r in case_results]
                case_analysis[case_id][prompt] = float(np.mean(accuracies))
    
    print(f"{'Case':<8} {'P1':<8} {'P2':<8} {'P3':<8} {'P4':<8}")
    print("-" * 50)
    for case_id, prompt_accs in case_analysis.items():
        acc_str = " ".join([f"{prompt_accs.get(p, 0.0)*100:>6.1f}%" for p in prompt_names])
        print(f"{case_id:<8} {acc_str}")
    
    # Create visualizations
    if summary_data:
        create_visualizations(summary_data, results, base_dir, timestamp)
        
        # Save summary
        summary_file = base_dir / f"experiment2A_summary_{timestamp}.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ Summary saved to: {summary_file}")


def create_visualizations(summary_data: List[Dict], all_results: List[Dict], base_dir: Path, timestamp: str):
    """Create visualization plots for Phase 2A"""
    if not summary_data:
        print("No data to visualize")
        return
    
    # Lazy load visualization libraries only when needed
    plt = _ensure_matplotlib()
    sns = _ensure_seaborn()
    
    prompt_names = ["P1", "P2", "P3", "P4"]
    
    # Create figure with subplots
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f'Experiment 2A: Prompt Template Comparison (T={TEMPERATURE})', 
                 fontsize=16, fontweight='bold')
    
    # 1. Overall accuracy by prompt (bar chart)
    ax1 = axes[0]
    accuracies = [d["accuracy"] for d in summary_data]
    bars = ax1.bar(prompt_names, accuracies, color=['steelblue', 'green', 'orange', 'red'], alpha=0.7)
    ax1.set_ylabel('Accuracy', fontsize=11)
    ax1.set_xlabel('Prompt Template', fontsize=11)
    ax1.set_title('Overall Accuracy by Prompt Template', fontsize=12, fontweight='bold')
    ax1.set_ylim([0, 1.05])
    ax1.grid(axis='y', alpha=0.3)
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{acc*100:.1f}%', ha='center', va='bottom', fontsize=10)
    
    # 2. Per-case accuracy heatmap
    ax2 = axes[1]
    case_ids = ["Case1", "Case2", "Case3", "Case4"]
    case_labels = ["Correct", "Misalignment", "Wrong Action", "Positioning"]
    case_acc_matrix = np.zeros((len(case_ids), len(prompt_names)))
    
    for i, case_id in enumerate(case_ids):
        for j, prompt in enumerate(prompt_names):
            case_results = [
                r for r in all_results 
                if r["case_id"] == case_id 
                and r["prompt_template"] == prompt 
                and r["temperature"] == TEMPERATURE
            ]
            if case_results:
                accs = [r["accuracy"] for r in case_results]
                case_acc_matrix[i, j] = np.mean(accs)
    
    sns.heatmap(case_acc_matrix, annot=True, fmt='.2f', cmap='RdYlGn',
                xticklabels=prompt_names, yticklabels=case_labels,
                cbar_kws={'label': 'Accuracy'}, ax=ax2, vmin=0, vmax=1)
    ax2.set_title('Detection Accuracy by Case and Prompt', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Prompt Template', fontsize=11)
    ax2.set_ylabel('Test Case', fontsize=11)
    
    # 3. Efficiency metrics (latency and cost)
    ax3 = axes[2]
    latencies = [d["avg_latency"] for d in summary_data]
    costs = [d["avg_cost"] for d in summary_data]
    
    x = np.arange(len(prompt_names))
    width = 0.35
    
    bars1 = ax3.bar(x - width/2, latencies, width, label='Latency (s)', color='steelblue', alpha=0.7)
    ax3_twin = ax3.twinx()
    bars2 = ax3_twin.bar(x + width/2, [c*1000 for c in costs], width, label='Cost (×1000 $)', color='orange', alpha=0.7)
    
    ax3.set_xlabel('Prompt Template', fontsize=11)
    ax3.set_ylabel('Latency (seconds)', fontsize=11, color='steelblue')
    ax3_twin.set_ylabel('Cost (×1000 USD)', fontsize=11, color='orange')
    ax3.set_title('Efficiency Metrics by Prompt', fontsize=12, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(prompt_names)
    ax3.tick_params(axis='y', labelcolor='steelblue')
    ax3_twin.tick_params(axis='y', labelcolor='orange')
    ax3.grid(axis='y', alpha=0.3)
    
    # Add legends
    lines1, labels1 = ax3.get_legend_handles_labels()
    lines2, labels2 = ax3_twin.get_legend_handles_labels()
    ax3.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    
    plt.tight_layout()
    
    # Save figure
    plot_file = base_dir / f"experiment2A_visualization_{timestamp}.png"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"\n✓ Visualization saved to: {plot_file}")
    
    plt.close()


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    try:
        # Print startup message immediately to confirm script is running
        print("\n" + "=" * 80, flush=True)
        print("Starting Experiment 2A...", flush=True)
        print("=" * 80, flush=True)
        
        results = run_experiment()
        
        print("\n" + "=" * 80)
        print("✓ EXPERIMENT 2A COMPLETED SUCCESSFULLY")
        print("=" * 80)
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Experiment interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Experiment failed with error: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
