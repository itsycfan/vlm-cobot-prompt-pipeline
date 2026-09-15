"""
Layer3SVA Prompt Localization: Build VLM prompts for grid-based assembly point localization.
"""


def build_round1_localization_prompt(instruction: str, large_grid_metadata: dict) -> str:
    """Build prompt for Round 1 large grid localization."""
    cols = large_grid_metadata['cols']
    rows = large_grid_metadata['rows']
    grid_w = large_grid_metadata['grid_width']
    grid_h = large_grid_metadata['grid_height']
    img_w = large_grid_metadata['image_width']
    img_h = large_grid_metadata['image_height']
    
    return f"""You are an assembly point localization expert using a grid-based reference system.

The image is divided into a {cols}×{rows} grid.
Each grid cell is approximately {grid_w:.0f}×{grid_h:.0f} pixels (based on image dimensions {img_w}×{img_h}).
Each grid cell has a number label (starting from 0, from top-left, going left to right, top to bottom).

ASSEMBLY INSTRUCTION:
{instruction}

TASK:
Identify which large grid cell(s) contain the assembly operation point(s).
Look at the numbered labels on each grid cell.
For each point, provide:
1. Grid row (0-{rows-1})
2. Grid col (0-{cols-1})
3. Confidence (0.0-1.0)

Return ONLY valid JSON, no other text:
{{
    "points": [
        {{"grid_row": <int>, "grid_col": <int>, "confidence": <float>}},
        ...
    ]
}}"""


def build_round2_localization_prompt(instruction: str, subgrid_size: int) -> str:
    """Build prompt for Round 2 subgrid localization."""
    return f"""You are an assembly point localization expert using a grid-based reference system.

The image shows a cropped region divided into a {subgrid_size}×{subgrid_size} subgrid (9 cells).
Each subgrid cell has a number label (0-8, from top-left, going left to right, top to bottom).

ASSEMBLY INSTRUCTION:
{instruction}

TASK:
Identify which subgrid cell(s) contain the assembly operation point(s).
Look at the numbered labels on each subgrid cell (0-8).
For each point, provide:
1. Subgrid row (0-{subgrid_size-1})
2. Subgrid col (0-{subgrid_size-1})
3. Confidence (0.0-1.0)

Return ONLY valid JSON, no other text:
{{
    "points": [
        {{"subgrid_row": <int>, "subgrid_col": <int>, "confidence": <float>}},
        ...
    ]
}}"""


def main():
    """
    Main function for testing prompt building functions.
    
    Flow:
    1. Test Round 1 prompt with sample metadata
    2. Test Round 2 prompt with sample subgrid size
    3. Display generated prompts
    """
    print("=" * 80)
    print("Layer3SVA Prompt Localization Test")
    print("=" * 80)
    
    # Test Round 1 prompt
    print("\n[Test 1] Testing build_round1_localization_prompt...")
    sample_metadata = {
        'cols': 6,
        'rows': 4,
        'grid_width': 320.0,
        'grid_height': 240.0,
        'image_width': 1920,
        'image_height': 960
    }
    instruction1 = "Install the fan on the marked position"
    prompt1 = build_round1_localization_prompt(instruction1, sample_metadata)
    print("✓ Round 1 prompt generated")
    print(f"\nSample Round 1 Prompt (first 200 chars):\n{prompt1[:200]}...")
    
    # Test Round 2 prompt
    print("\n[Test 2] Testing build_round2_localization_prompt...")
    subgrid_size = 3
    instruction2 = "Locate the exact mounting point"
    prompt2 = build_round2_localization_prompt(instruction2, subgrid_size)
    print("✓ Round 2 prompt generated")
    print(f"\nSample Round 2 Prompt (first 200 chars):\n{prompt2[:200]}...")
    
    # Verify prompts contain key elements
    print("\n[Test 3] Verifying prompt structure...")
    assert "ASSEMBLY INSTRUCTION" in prompt1, "Round 1 prompt missing instruction section"
    assert "grid_row" in prompt1, "Round 1 prompt missing grid_row field"
    assert "grid_col" in prompt1, "Round 1 prompt missing grid_col field"
    assert "ASSEMBLY INSTRUCTION" in prompt2, "Round 2 prompt missing instruction section"
    assert "subgrid_row" in prompt2, "Round 2 prompt missing subgrid_row field"
    assert "subgrid_col" in prompt2, "Round 2 prompt missing subgrid_col field"
    print("✓ All prompt structure checks passed")
    
    print("\n" + "=" * 80)
    print("✓ All tests completed successfully")
    print("=" * 80)


if __name__ == "__main__":
    main()

