"""
Frame Selection Prompt Module: Builds VLM prompts for selecting optimal frames that expose assembly positions.
"""


def build_frame_selection_prompt(assembly_instructions: str) -> str:
    """Build prompt for VLM-based frame selection."""
    return f"""# TASK
Select the best frame from current operation frames that fully exposes the assembly position for spatial localization.

# ASSEMBLY INSTRUCTIONS
{assembly_instructions}

# CRITICAL REQUIREMENTS

## Step 1: Understand Assembly Target
- Identify WHAT is being assembled (target component/part)
- Understand WHERE the assembly position should be (location on base component)
- Understand installation ANGLE and DIRECTION from instructions
- FOCUS ONLY on target assembly object - ignore other features, tools, hands, or background

## Step 2: Analyze Reference Standard
- Review reference standard frames to understand CORRECT assembly position, angle, and direction
- Identify key visual characteristics of correct assembly state
- Note which camera angle (left/right) best shows the assembly position

## Step 3: Select Best Current Frame
- Compare each current operation frame against correct assembly position
- Select frame where assembly position is FULLY EXPOSED and CLEARLY VISIBLE
- Selected frame must show target assembly object at correct position with minimal occlusion
- Prioritize frames where assembly position is completely visible

# SELECTION CRITERIA (Priority Order)
1. **Assembly Position Fully Exposed**: Target position completely visible, not blocked by hands/tools/objects
2. **Target Object Clear**: Component being assembled clearly identifiable and visible
3. **Correct Angle**: Frame shows assembly from angle matching reference standard
4. **Camera Perspective**: Choose left or right camera based on which better shows assembly position

# OUTPUT FORMAT
Return valid JSON:
{{
    "selected_frame_name": "<exact filename>",
    "camera_side": "<'left' or 'right'>",
    "frame_index": <integer>,
    "confidence_score": <0.0-1.0>,
    "reasoning": "<brief explanation focusing on why this frame best shows the assembly position>",
    "alternative_frames": [
        {{
            "frame_name": "<filename>",
            "camera_side": "<'left' or 'right'>",
            "frame_index": <integer>,
            "score": <0.0-1.0>,
            "reason": "<why not selected>"
        }}
    ]
}}

# IMPORTANT
- Select exactly ONE frame
- Frame name must exactly match provided filenames
- Focus on assembly target object, not other image features
- Frame must fully expose assembly position for accurate spatial measurement
"""


def main():
    """Main test flow for frame selection prompt module."""
    print("=" * 60)
    print("Frame Selection Prompt Module Test")
    print("=" * 60)
    
    # Test data
    test_instructions = """Install the impeller onto the pump shaft.
Align the impeller keyway with the shaft key.
Press the impeller until it seats fully against the shaft shoulder.
Verify the impeller rotates freely without binding."""
    
    print("\n[1] Building frame selection prompt...")
    prompt = build_frame_selection_prompt(test_instructions)
    print(f"    ✓ Built ({len(prompt)} chars)")
    
    print("\n[2] Prompt preview (first 300 chars):")
    print("-" * 60)
    print(prompt[:300] + "...")
    print("-" * 60)
    
    print("\n[3] Verifying prompt structure...")
    checks = [
        ("Contains assembly instructions", test_instructions in prompt),
        ("Contains JSON output format", '"selected_frame_name"' in prompt),
        ("Contains selection criteria", "SELECTION CRITERIA" in prompt),
        ("Contains step-by-step requirements", "Step 1:" in prompt and "Step 2:" in prompt),
    ]
    
    all_passed = True
    for check_name, check_result in checks:
        status = "✓" if check_result else "✗"
        print(f"    {status} {check_name}")
        if not check_result:
            all_passed = False
    
    print("\n" + "=" * 60)
    if all_passed:
        print("Test completed successfully!")
    else:
        print("Test completed with warnings!")
    print("=" * 60)


if __name__ == "__main__":
    main()

