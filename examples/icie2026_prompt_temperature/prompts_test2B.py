"""
Experiment 2B: Temperature Sensitivity Analysis (Phase 2B)
Objective: Assess output stability under varying temperature settings using Prompt P4
Test Cases: 4 cases (Case 1: Correct, Case 2: Misalignment, Case 3: Wrong Action, Case 4: Positioning Error)
Temperatures: T ∈ {0.0, 0.5, 1.0}
Runs per condition: 3
Evaluation Metrics: Detection accuracy, Output Consistency Score (OCS), Majority Agreement Rate (MAR)
"""

import sys
import time
import base64
import json
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

# Set matplotlib backend before importing pyplot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

try:
    from openai import OpenAI
except ImportError:
    print("ERROR: openai package not installed. Please run: pip install openai")
    sys.exit(1)


# ============================================================================
# CONFIGURATION
# ============================================================================

API_KEY = "YOUR_API_KEY_HERE"
MODEL = "gpt-4o"
PROMPT_TEMPLATE = "P4"  # Fixed prompt for Phase 2B
TEMPERATURES = [0.0, 0.5, 1.0]
NUM_RUNS_PER_CONDITION = 3  # Fixed: 3 runs per temperature-case combination
API_TIMEOUT = 300.0  # 5 minutes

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

def encode_image(image_path: Path) -> str:
    """Encode image to base64 string"""
    try:
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode('utf-8')
    except Exception as e:
        print(f"ERROR: Failed to encode image {image_path}: {e}")
        raise


def encode_images_parallel(image_paths: List[Path], description: str = "images") -> List[str]:
    """Encode multiple images in parallel using thread pool"""
    start_time = time.time()
    total = len(image_paths)
    
    if total == 0:
        return []
    
    print(f"    Encoding {total} {description} (parallel processing)...", end="", flush=True)
    
    # Use thread pool to encode images in parallel
    with ThreadPoolExecutor(max_workers=8) as executor:
        # Submit all encoding tasks and map futures to their original indices
        future_to_idx = {executor.submit(encode_image, path): idx 
                         for idx, path in enumerate(image_paths)}
        
        # Collect results maintaining original order
        results = [None] * total
        completed = 0
        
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
                print(f"\n    ERROR encoding image: {e}")
                raise
    
    elapsed = time.time() - start_time
    print(f" ✓ ({elapsed:.1f}s, {total/elapsed:.1f} img/s)")
    
    return results


def load_keyframes(folder_path: Path) -> List[Path]:
    """Load all keyframes from a folder, sorted by filename"""
    if not folder_path.exists():
        return []
    image_files = sorted(folder_path.glob("*.jpg"))
    return image_files


def calculate_cost(input_tokens: int, output_tokens: int) -> float:
    """Calculate API cost for GPT-4o
    Pricing: Input $5.00/1M tokens, Output $15.00/1M tokens
    """
    input_cost = (input_tokens / 1_000_000) * 5.00
    output_cost = (output_tokens / 1_000_000) * 15.00
    return input_cost + output_cost


# ============================================================================
# PROMPT TEMPLATE P4
# ============================================================================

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


# ============================================================================
# API CALL
# ============================================================================

def run_inference(
    client: OpenAI,
    reference_paths: List[Path], 
    test_paths: List[Path], 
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
        content = create_prompt_p4(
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
    print("🚀 Experiment 2B: Temperature Sensitivity Analysis (Phase 2B)")
    print("=" * 80)
    print(f"Model: {MODEL}")
    print(f"Prompt Template: {PROMPT_TEMPLATE} (fixed)")
    print(f"Temperatures: {TEMPERATURES}")
    print(f"Test Cases: {len(TEST_CASES)}")
    print(f"Runs per condition: {NUM_RUNS_PER_CONDITION}")
    total_calls = len(TEST_CASES) * len(TEMPERATURES) * NUM_RUNS_PER_CONDITION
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
    print()
    
    # Store results
    results = []
    run_counter = 0
    total_runs = total_calls
    
    # Run experiments: for each case, temperature, and run
    for case_idx, test_case in enumerate(TEST_CASES):
        print(f"\n{'='*80}")
        print(f"[Case {case_idx+1}/{len(TEST_CASES)}] {test_case['case_id']}: {test_case['description']}")
        print('='*80)
        
        # Load reference frames
        reference_path = base_dir / test_case["reference"]
        if not reference_path.exists():
            print(f"  ❌ ERROR: Reference path does not exist: {reference_path}")
            continue
        
        reference_images = load_keyframes(reference_path)
        print(f"  ✓ Loaded {len(reference_images)} reference frames from {test_case['reference']}")
        
        if len(reference_images) == 0:
            print(f"  ⚠️  WARNING: No reference images found!")
            continue
        
        # Load test frames
        test_path = base_dir / test_case["folder"]
        if not test_path.exists():
            print(f"  ❌ ERROR: Test path does not exist: {test_path}")
            continue
        
        test_images = load_keyframes(test_path)
        print(f"  ✓ Loaded {len(test_images)} test frames from {test_case['folder']}")
        
        if len(test_images) == 0:
            print(f"  ⚠️  WARNING: No test images found!")
            continue
        
        # Test all temperatures
        for temp in TEMPERATURES:
            print(f"\n  --- Temperature: {temp} ---")
            
            # Run multiple times for stability analysis
            for run_idx in range(NUM_RUNS_PER_CONDITION):
                run_counter += 1
                print(f"\n    --- Run {run_idx+1}/{NUM_RUNS_PER_CONDITION} (Overall: {run_counter}/{total_runs}) ---")
                
                # Run inference
                inference_result = run_inference(
                    client, 
                    reference_images, 
                    test_images, 
                    temp,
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
                        "prompt_template": PROMPT_TEMPLATE,
                        "temperature": temp,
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
        results_file = base_dir / f"experiment2B_results_{timestamp}.json"
        
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ Results saved to: {results_file}")
        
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
    
    # Calculate metrics for each temperature
    summary_data = []
    
    for temp in TEMPERATURES:
        # Filter results for this temperature
        condition_results = [
            r for r in results 
            if r["temperature"] == temp
        ]
        
        if not condition_results:
            continue
        
        # Calculate accuracy (across all cases and runs)
        accuracies = [r["accuracy"] for r in condition_results]
        avg_accuracy = float(np.mean(accuracies))
        
        # Group predictions by case for stability metrics
        predictions_by_case = {}
        for case_id in ["Case1", "Case2", "Case3", "Case4"]:
            case_predictions = [
                r["predicted"] for r in condition_results 
                if r["case_id"] == case_id
            ]
            if case_predictions:
                predictions_by_case[case_id] = case_predictions
        
        # Calculate OCS and MAR (average across cases)
        ocs_values = [calculate_ocs(preds) for preds in predictions_by_case.values()]
        mar_values = [calculate_mar(preds) for preds in predictions_by_case.values()]
        
        avg_ocs = float(np.mean(ocs_values)) if ocs_values else 0.0
        avg_mar = float(np.mean(mar_values)) if mar_values else 0.0
        
        # Calculate efficiency metrics
        latencies = [r["latency"] for r in condition_results]
        costs = [r["cost"] for r in condition_results]
        input_tokens = [r["input_tokens"] for r in condition_results]
        
        summary_data.append({
            "temperature": temp,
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
    print("SUMMARY: Accuracy, OCS, and MAR by Temperature (Prompt P4)")
    print("=" * 80)
    print(f"{'Temperature':<12} {'Accuracy':<10} {'OCS':<8} {'MAR':<6} {'Latency(s)':<12} {'Cost($)':<10}")
    print("-" * 80)
    
    for data in summary_data:
        print(f"{data['temperature']:<12.1f} "
              f"{data['accuracy']*100:<10.1f}% {data['ocs']:<8.3f} {data['mar']:<6.1f} "
              f"{data['avg_latency']:<12.2f} ${data['avg_cost']:<9.6f}")
    
    # Per-case stability analysis
    print("\n" + "=" * 80)
    print("PER-CASE STABILITY ANALYSIS")
    print("=" * 80)
    print("Values indicate: [correct classifications / total runs]")
    print()
    
    case_ids = ["Case1", "Case2", "Case3", "Case4"]
    case_labels = ["Correct", "Misalignment", "Wrong Action", "Positioning"]
    
    print(f"{'Case':<12} {'Defect Type':<20} {'T=0.0':<10} {'T=0.5':<10} {'T=1.0':<10}")
    print("-" * 80)
    
    for case_id, case_label in zip(case_ids, case_labels):
        case_info = next((tc for tc in TEST_CASES if tc["case_id"] == case_id), None)
        defect_type = case_info["defect_type"] if case_info else "N/A"
        
        row = f"{case_id:<12} {defect_type:<20}"
        for temp in TEMPERATURES:
            case_results = [
                r for r in results 
                if r["case_id"] == case_id and r["temperature"] == temp
            ]
            if case_results:
                correct_count = sum(1 for r in case_results if r["accuracy"] == 1.0)
                total_count = len(case_results)
                row += f" {correct_count}/{total_count:<9}"
            else:
                row += f" {'N/A':<10}"
        print(row)
    
    # Create visualizations
    if summary_data:
        create_visualizations(summary_data, results, base_dir, timestamp)
        
        # Save summary
        summary_file = base_dir / f"experiment2B_summary_{timestamp}.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ Summary saved to: {summary_file}")


def create_visualizations(summary_data: List[Dict], all_results: List[Dict], base_dir: Path, timestamp: str):
    """Create visualization plots for Phase 2B"""
    if not summary_data:
        print("No data to visualize")
        return
    
    temperatures = TEMPERATURES
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Experiment 2B: Temperature Sensitivity Analysis (Prompt P4)', 
                 fontsize=16, fontweight='bold')
    
    # Extract data
    temps = [d["temperature"] for d in summary_data]
    accuracies = [d["accuracy"] for d in summary_data]
    ocs_values = [d["ocs"] for d in summary_data]
    mar_values = [d["mar"] for d in summary_data]
    
    # 1. OCS vs Temperature (line plot)
    ax1 = axes[0, 0]
    ax1.plot(temps, ocs_values, marker='o', linewidth=2, markersize=10, color='steelblue')
    ax1.set_xlabel('Temperature', fontsize=11)
    ax1.set_ylabel('Output Consistency Score (OCS)', fontsize=11)
    ax1.set_title('OCS vs Temperature', fontsize=12, fontweight='bold')
    ax1.grid(alpha=0.3)
    ax1.set_ylim([0, 1.05])
    for t, ocs in zip(temps, ocs_values):
        ax1.text(t, ocs + 0.05, f'{ocs:.3f}', ha='center', va='bottom', fontsize=10)
    
    # 2. Accuracy vs Temperature
    ax2 = axes[0, 1]
    ax2.plot(temps, accuracies, marker='s', linewidth=2, markersize=10, color='green')
    ax2.set_xlabel('Temperature', fontsize=11)
    ax2.set_ylabel('Accuracy', fontsize=11)
    ax2.set_title('Accuracy vs Temperature', fontsize=12, fontweight='bold')
    ax2.grid(alpha=0.3)
    ax2.set_ylim([0, 1.05])
    for t, acc in zip(temps, accuracies):
        ax2.text(t, acc + 0.05, f'{acc*100:.1f}%', ha='center', va='bottom', fontsize=10)
    
    # 3. Per-case accuracy by temperature (heatmap)
    ax3 = axes[1, 0]
    case_ids = ["Case1", "Case2", "Case3", "Case4"]
    case_labels = ["Correct", "Misalignment", "Wrong Action", "Positioning"]
    case_acc_matrix = np.zeros((len(case_ids), len(temperatures)))
    
    for i, case_id in enumerate(case_ids):
        for j, temp in enumerate(temperatures):
            case_results = [
                r for r in all_results 
                if r["case_id"] == case_id and r["temperature"] == temp
            ]
            if case_results:
                accs = [r["accuracy"] for r in case_results]
                case_acc_matrix[i, j] = np.mean(accs)
    
    sns.heatmap(case_acc_matrix, annot=True, fmt='.2f', cmap='RdYlGn',
                xticklabels=[f'T={t}' for t in temperatures], yticklabels=case_labels,
                cbar_kws={'label': 'Accuracy'}, ax=ax3, vmin=0, vmax=1)
    ax3.set_title('Detection Accuracy by Case and Temperature', fontsize=12, fontweight='bold')
    ax3.set_xlabel('Temperature', fontsize=11)
    ax3.set_ylabel('Test Case', fontsize=11)
    
    # 4. MAR vs Temperature
    ax4 = axes[1, 1]
    ax4.plot(temps, mar_values, marker='^', linewidth=2, markersize=10, color='orange')
    ax4.set_xlabel('Temperature', fontsize=11)
    ax4.set_ylabel('Majority Agreement Rate (MAR)', fontsize=11)
    ax4.set_title('MAR vs Temperature', fontsize=12, fontweight='bold')
    ax4.grid(alpha=0.3)
    ax4.set_ylim([-0.1, 1.1])
    ax4.set_yticks([0, 1])
    ax4.set_yticklabels(['No', 'Yes'])
    for t, mar in zip(temps, mar_values):
        ax4.text(t, mar + 0.1 if mar == 0 else mar - 0.1, f'{int(mar)}', 
                ha='center', va='bottom' if mar == 0 else 'top', fontsize=10)
    
    plt.tight_layout()
    
    # Save figure
    plot_file = base_dir / f"experiment2B_visualization_{timestamp}.png"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"\n✓ Visualization saved to: {plot_file}")
    
    plt.close()


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    try:
        print("\n" + "=" * 80)
        print("Starting Experiment 2B...")
        print("=" * 80)
        
        results = run_experiment()
        
        print("\n" + "=" * 80)
        print("✓ EXPERIMENT 2B COMPLETED SUCCESSFULLY")
        print("=" * 80)
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Experiment interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Experiment failed with error: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
