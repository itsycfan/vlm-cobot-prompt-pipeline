"""
Experiment 1: Keyframe Quantity Optimization
Objective: Determine the optimal number of observed keyframes
Test K ∈ {10, 30, 60} using Task A with fixed baseline prompt (P3) and temperature T = 0.0
Evaluation Metrics: Inference latency, input/output token cost, API cost, and detection quality
"""

import sys
import time
import base64
import json
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

# Set matplotlib backend before importing pyplot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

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
TEMPERATURE = 0.0
NUM_RUNS_PER_CONFIG = 5
API_TIMEOUT = 300.0  # 5 minutes

# Test cases configuration
TEST_CASES = [
    {"folder": "frames_test/10frames_correct1", "reference": "frames_reference/case1", "K": 10, "label": "CORRECT", "case": "10frames_correct1"},
    {"folder": "frames_test/30frames_correct1", "reference": "frames_reference/case1", "K": 30, "label": "CORRECT", "case": "30frames_correct1"},
    {"folder": "frames_test/60frames", "reference": "frames_reference/case1", "K": 60, "label": "CORRECT", "case": "60frames"},
]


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
# MESSAGE CREATION
# ============================================================================

def create_vision_message(
    reference_paths: List[Path], 
    test_paths: List[Path], 
    num_reference: int, 
    num_test: int
) -> List[Dict]:
    """Create message content for GPT-4 Vision API"""
    content = []
    
    # Initial instruction
    content.append({
        "type": "text",
        "text": f"""You are an assembly quality inspector for a robotic draft seal installation task.

CRITICAL UNDERSTANDING:
- The REFERENCE and TEST images are KEYFRAMES extracted from assembly process videos
- Each set of keyframes represents a COMPLETE, COHERENT assembly sequence from start to finish
- The number of keyframes (K) varies only because of different sampling densities - they all represent the SAME assembly task
- These are NOT independent frames to be matched one-by-one, but a CONTINUOUS PROCESS sequence

IMPORTANT:
- REFERENCE ({num_reference} keyframes): Shows a CORRECT assembly process with key actions
- TEST ({num_test} keyframes): Shows the assembly process to evaluate (may have different sampling density)
- DO NOT compare frame-by-frame or expect frame numbers to match
- DO NOT look for exact frame correspondence between REFERENCE and TEST
- FOCUS on: Understanding the COMPLETE ASSEMBLY PROCESS and whether it was executed correctly

TASK: Evaluate if the TEST assembly process was completed correctly by understanding the COHERENT SEQUENCE of actions and comparing the overall process quality with REFERENCE.

--- REFERENCE IMAGES (Correct Assembly Process): {num_reference} keyframes ---"""
    })
    
    # Add reference images with parallel encoding
    encoded_ref_images = encode_images_parallel(reference_paths, "reference images")
    for base64_image in encoded_ref_images:
        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{base64_image}",
                "detail": "high"
            }
        })
    
    # Separator
    content.append({
        "type": "text",
        "text": f"\n--- TEST IMAGES (Assembly Process To Evaluate): {num_test} keyframes ---\nRemember: These keyframes form a COHERENT SEQUENCE representing one complete assembly task. The different number of frames compared to REFERENCE is due to sampling density, NOT different processes."
    })
    
    # Add test images with parallel encoding
    encoded_test_images = encode_images_parallel(test_paths, "test images")
    for base64_image in encoded_test_images:
        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{base64_image}",
                "detail": "high"
            }
        })
    
    # Final instruction
    content.append({
        "type": "text",
        "text": """
--- YOUR ASSESSMENT ---

EVALUATION APPROACH:
1. Understand the TEST sequence as a COHERENT ASSEMBLY PROCESS from beginning to end
2. Identify the key assembly stages in the TEST sequence (e.g., initial positioning, alignment, installation, final state)
3. Compare the OVERALL PROCESS QUALITY and FINAL RESULT with the REFERENCE standard
4. DO NOT attempt frame-by-frame matching or expect frame count correspondence

EVALUATION CRITERIA (in order of importance):
1. FINAL RESULT: Is the draft seal properly installed and correctly positioned in the final keyframes of the TEST sequence?
2. PROCESS COMPLETENESS: Does the TEST sequence show all critical assembly steps were performed (positioning, alignment, installation)?
3. PROCESS COHERENCE: Does the TEST sequence show a logical, complete assembly progression?
4. QUALITY: Are parts correctly oriented and securely attached in the final state?

CRITICAL REMINDERS:
- The TEST keyframes represent ONE COMPLETE ASSEMBLY TASK, not separate unrelated frames
- Different numbers of keyframes (K=10, 30, 60) only reflect different sampling densities of the SAME process
- Focus on PROCESS UNDERSTANDING and FINAL OUTCOME, not frame-by-frame comparison
- If the TEST sequence shows a complete, correct assembly process ending in proper installation, it should be evaluated as CORRECT

Provide your answer in this format:
- Assembly Status: CORRECT or INCORRECT
- Confidence: High, Medium, or Low
- Key Observations: Describe what you observe in the TEST sequence as a whole, especially the final assembly state
- Issues Found: List actual defects/errors in the final result or process, or "None" if the assembly is correct
- Reasoning: Explain your evaluation based on understanding the complete assembly process, not frame matching
"""
    })
    
    return content


# ============================================================================
# API CALL
# ============================================================================

def run_inference(
    client: OpenAI,
    reference_paths: List[Path], 
    test_paths: List[Path], 
    temperature: float = 0.0
) -> Optional[Dict]:
    """Run GPT-4 Vision inference and collect metrics"""
    try:
        overall_start = time.time()
        total_images = len(reference_paths) + len(test_paths)
        
        print(f"  📸 Preparing {total_images} images ({len(reference_paths)} ref + {len(test_paths)} test)...")
        print(f"      Using parallel encoding (8 threads) for faster processing...")
        
        encoding_start = time.time()
        content = create_vision_message(
            reference_paths, 
            test_paths, 
            len(reference_paths),
            len(test_paths)
        )
        encoding_time = time.time() - encoding_start
        
        print(f"  ✅ Image encoding completed in {encoding_time:.1f}s")
        print(f"  📤 Sending request to GPT-4o (content items: {len(content)})...")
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
            "latency": total_time,  # Total time including encoding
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
    
    accuracy = 1.0 if predicted == expected_label else 0.0
    
    return {
        "predicted": predicted,
        "expected": expected_label,
        "accuracy": accuracy,
        "response_preview": response_text[:300]
    }


# ============================================================================
# EXPERIMENT EXECUTION
# ============================================================================

def run_experiment() -> List[Dict]:
    """Main experiment function"""
    print("\n" + "=" * 80)
    print("🚀 Experiment 1: Keyframe Quantity Optimization")
    print("=" * 80)
    print(f"Model: {MODEL}")
    print(f"Temperature: {TEMPERATURE}")
    print(f"Test conditions: K ∈ {{10, 30, 60}} frames")
    print(f"Runs per configuration: {NUM_RUNS_PER_CONFIG}")
    print(f"Total API calls: {len(TEST_CASES) * NUM_RUNS_PER_CONFIG}")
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
    
    # Run experiments
    for idx, test_case in enumerate(TEST_CASES):
        print(f"\n{'='*80}")
        print(f"[Config {idx+1}/{len(TEST_CASES)}] {test_case['case']} (K={test_case['K']})")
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
        
        # Run this configuration multiple times
        for run_idx in range(NUM_RUNS_PER_CONFIG):
            run_counter += 1
            print(f"\n--- Run {run_idx+1}/{NUM_RUNS_PER_CONFIG} (Overall: {run_counter}/{len(TEST_CASES)*NUM_RUNS_PER_CONFIG}) ---")
            
            # Run inference
            inference_result = run_inference(client, reference_images, test_images, TEMPERATURE)
            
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
                    "case": test_case["case"],
                    "K": test_case["K"],
                    "run_number": run_idx + 1,
                    "num_reference_frames": len(reference_images),
                    "num_test_frames": len(test_images),
                    "expected_label": test_case["label"],
                    "latency": inference_result["latency"],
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
                print(f"\n  📊 Results:")
                print(f"     Latency: {result['latency']:.2f}s")
                print(f"     Tokens: {result['input_tokens']} input, {result['output_tokens']} output")
                print(f"     Cost: ${cost:.6f}")
                
                # Status
                if quality['predicted'] == "UNABLE_TO_ANALYZE":
                    print(f"     ⚠️  GPT-4 COULD NOT ANALYZE IMAGES")
                elif quality['accuracy'] == 1.0:
                    print(f"     ✅ Predicted: {quality['predicted']} | Expected: {test_case['label']}")
                else:
                    print(f"     ❌ Predicted: {quality['predicted']} | Expected: {test_case['label']}")
                
                if run_idx == 0:
                    print(f"\n  📝 Response Preview:\n     {quality['response_preview'][:200]}...")
            else:
                print("  ⚠️  Inference failed for this run")
            
            # Delay to avoid rate limiting
            if run_idx < NUM_RUNS_PER_CONFIG - 1:
                time.sleep(2)
    
    # Save results
    if results:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = base_dir / f"experiment1_results_{timestamp}.json"
        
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
    
    # Group by K value
    K_values = [10, 30, 60]
    metrics_by_K = {K: [] for K in K_values}
    
    for result in results:
        K = result["K"]
        metrics_by_K[K].append(result)
    
    # Calculate statistics
    summary = []
    for K in K_values:
        data = metrics_by_K[K]
        if not data:
            continue
        
        latencies = [r["latency"] for r in data]
        input_tokens = [r["input_tokens"] for r in data]
        output_tokens = [r["output_tokens"] for r in data]
        total_tokens = [r["total_tokens"] for r in data]
        costs = [r["cost"] for r in data]
        accuracies = [r["accuracy"] for r in data]
        
        summary.append({
            "K": K,
            "num_runs": len(data),
            "avg_latency": float(np.mean(latencies)),
            "std_latency": float(np.std(latencies)),
            "avg_input_tokens": float(np.mean(input_tokens)),
            "std_input_tokens": float(np.std(input_tokens)),
            "avg_output_tokens": float(np.mean(output_tokens)),
            "std_output_tokens": float(np.std(output_tokens)),
            "avg_total_tokens": float(np.mean(total_tokens)),
            "std_total_tokens": float(np.std(total_tokens)),
            "avg_cost": float(np.mean(costs)),
            "std_cost": float(np.std(costs)),
            "accuracy": float(np.mean(accuracies)),
            "raw_latencies": latencies,
            "raw_costs": costs,
            "raw_input_tokens": input_tokens
        })
        
        print(f"\n{'='*60}")
        print(f"K = {K} frames ({len(data)} runs):")
        print(f"{'='*60}")
        print(f"  Latency:       {np.mean(latencies):7.2f}s ± {np.std(latencies):.2f}s")
        print(f"  Input Tokens:  {np.mean(input_tokens):7.0f} ± {np.std(input_tokens):.0f}")
        print(f"  Output Tokens: {np.mean(output_tokens):7.0f} ± {np.std(output_tokens):.0f}")
        print(f"  Total Tokens:  {np.mean(total_tokens):7.0f} ± {np.std(total_tokens):.0f}")
        print(f"  Cost:          ${np.mean(costs):7.5f} ± ${np.std(costs):.5f}")
        print(f"  Accuracy:      {np.mean(accuracies)*100:7.1f}%")
        print(f"  Min/Max Latency: {min(latencies):.2f}s / {max(latencies):.2f}s")
    
    # Create visualizations
    if summary:
        create_visualizations(summary, base_dir, timestamp)
        
        # Save summary
        summary_file = base_dir / f"experiment1_summary_{timestamp}.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ Summary saved to: {summary_file}")


def create_visualizations(summary: List[Dict], base_dir: Path, timestamp: str):
    """Create visualization plots"""
    if not summary:
        print("No data to visualize")
        return
    
    K_values = [s["K"] for s in summary]
    latencies_mean = [s["avg_latency"] for s in summary]
    latencies_std = [s["std_latency"] for s in summary]
    input_tokens_mean = [s["avg_input_tokens"] for s in summary]
    input_tokens_std = [s["std_input_tokens"] for s in summary]
    output_tokens_mean = [s["avg_output_tokens"] for s in summary]
    output_tokens_std = [s["std_output_tokens"] for s in summary]
    costs_mean = [s["avg_cost"] for s in summary]
    costs_std = [s["std_cost"] for s in summary]
    accuracies = [s["accuracy"] * 100 for s in summary]
    
    # Create figure
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle(
        f'Experiment 1: Keyframe Quantity Optimization Results\n({summary[0]["num_runs"]} runs per configuration)', 
        fontsize=16, fontweight='bold'
    )
    
    # 1. Latency
    axes[0, 0].bar(K_values, latencies_mean, color='steelblue', alpha=0.7, 
                   yerr=latencies_std, capsize=5, error_kw={'elinewidth': 2, 'alpha': 0.7})
    axes[0, 0].set_xlabel('Number of Keyframes (K)', fontsize=11)
    axes[0, 0].set_ylabel('Average Latency (seconds)', fontsize=11)
    axes[0, 0].set_title('Inference Latency vs Keyframe Count', fontsize=12, fontweight='bold')
    axes[0, 0].grid(axis='y', alpha=0.3)
    for k, lat, std in zip(K_values, latencies_mean, latencies_std):
        axes[0, 0].text(k, lat + std, f'{lat:.2f}±{std:.2f}s', ha='center', va='bottom', fontsize=9)
    
    # 2. Input Tokens
    axes[0, 1].bar(K_values, input_tokens_mean, color='green', alpha=0.7, 
                   yerr=input_tokens_std, capsize=5, error_kw={'elinewidth': 2, 'alpha': 0.7})
    axes[0, 1].set_xlabel('Number of Keyframes (K)', fontsize=11)
    axes[0, 1].set_ylabel('Average Input Tokens', fontsize=11)
    axes[0, 1].set_title('Input Tokens vs Keyframe Count', fontsize=12, fontweight='bold')
    axes[0, 1].grid(axis='y', alpha=0.3)
    for k, tok, std in zip(K_values, input_tokens_mean, input_tokens_std):
        axes[0, 1].text(k, tok + std, f'{tok:.0f}±{std:.0f}', ha='center', va='bottom', fontsize=9)
    
    # 3. Output Tokens
    axes[0, 2].bar(K_values, output_tokens_mean, color='orange', alpha=0.7, 
                   yerr=output_tokens_std, capsize=5, error_kw={'elinewidth': 2, 'alpha': 0.7})
    axes[0, 2].set_xlabel('Number of Keyframes (K)', fontsize=11)
    axes[0, 2].set_ylabel('Average Output Tokens', fontsize=11)
    axes[0, 2].set_title('Output Tokens vs Keyframe Count', fontsize=12, fontweight='bold')
    axes[0, 2].grid(axis='y', alpha=0.3)
    for k, tok, std in zip(K_values, output_tokens_mean, output_tokens_std):
        axes[0, 2].text(k, tok + std, f'{tok:.0f}±{std:.0f}', ha='center', va='bottom', fontsize=9)
    
    # 4. API Cost
    axes[1, 0].bar(K_values, costs_mean, color='red', alpha=0.7, 
                   yerr=costs_std, capsize=5, error_kw={'elinewidth': 2, 'alpha': 0.7})
    axes[1, 0].set_xlabel('Number of Keyframes (K)', fontsize=11)
    axes[1, 0].set_ylabel('Average Cost (USD)', fontsize=11)
    axes[1, 0].set_title('API Cost vs Keyframe Count', fontsize=12, fontweight='bold')
    axes[1, 0].grid(axis='y', alpha=0.3)
    for k, cost, std in zip(K_values, costs_mean, costs_std):
        axes[1, 0].text(k, cost + std, f'${cost:.4f}\n±${std:.4f}', ha='center', va='bottom', fontsize=8)
    
    # 5. Detection Accuracy
    axes[1, 1].bar(K_values, accuracies, color='purple', alpha=0.7)
    axes[1, 1].set_xlabel('Number of Keyframes (K)', fontsize=11)
    axes[1, 1].set_ylabel('Detection Accuracy (%)', fontsize=11)
    axes[1, 1].set_title('Detection Quality vs Keyframe Count', fontsize=12, fontweight='bold')
    axes[1, 1].set_ylim([0, 105])
    axes[1, 1].grid(axis='y', alpha=0.3)
    for k, acc in zip(K_values, accuracies):
        axes[1, 1].text(k, acc + 2, f'{acc:.1f}%', ha='center', va='bottom', fontsize=10)
    
    # 6. Latency distribution
    latency_data = [s["raw_latencies"] for s in summary]
    axes[1, 2].boxplot(latency_data, labels=K_values, patch_artist=True,
                       boxprops=dict(facecolor='lightblue', alpha=0.7),
                       medianprops=dict(color='red', linewidth=2))
    axes[1, 2].set_xlabel('Number of Keyframes (K)', fontsize=11)
    axes[1, 2].set_ylabel('Latency (seconds)', fontsize=11)
    axes[1, 2].set_title('Latency Distribution (Box Plot)', fontsize=12, fontweight='bold')
    axes[1, 2].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    # Save figure
    plot_file = base_dir / f"experiment1_visualization_{timestamp}.png"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"\n✓ Visualization saved to: {plot_file}")
    
    plt.close()


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    try:
        print("\n" + "=" * 80)
        print("Starting Experiment...")
        print("=" * 80)
        
        results = run_experiment()
        
        print("\n" + "=" * 80)
        print("✓ EXPERIMENT COMPLETED SUCCESSFULLY")
        print("=" * 80)
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Experiment interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Experiment failed with error: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
