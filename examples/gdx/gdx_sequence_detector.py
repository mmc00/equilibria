"""
Improved implementation: Automatic detection of arithmetic vs geometric progression.

From the analysis of the GDX format, we know that:
1. GDX does NOT explicitly mark the progression type
2. Marker 0x09 only means "value omitted"
3. We need to detect the pattern heuristically

Strategy:
- If we have 3+ explicit values, we can detect the pattern
- We check whether the differences are constant (arithmetic)
- We check whether the ratios are constant (geometric)
- For 2 values, we try both and pick the one with less error
"""

def detect_sequence_type(values: list[tuple[int, float]]) -> tuple[str, float]:
    """
    Detect whether a sequence is arithmetic or geometric.
    
    Args:
        values: List of (index, value) pairs.
        
    Returns:
        ("arithmetic"|"geometric", parameter) where parameter is:
        - delta for arithmetic
        - ratio for geometric
    """
    if len(values) < 2:
        return ("arithmetic", 0.0)

    if len(values) == 2:
        # Only 2 values: the hardest case to detect
        idx1, val1 = values[0]
        idx2, val2 = values[1]
        gap = idx2 - idx1

        if gap == 0 or val1 == 0:
            return ("arithmetic", 0.0)

        # Compute both parameters
        delta = (val2 - val1) / gap
        ratio = (val2 / val1) ** (1.0 / gap) if abs(val1) > 1e-10 else 1.0

        # RULE 1: Exact powers of 2 → geometric
        # Example: 10→160 in 4 steps = ratio 2.0
        if abs(ratio - round(ratio)) < 0.01 and round(ratio) >= 2:
            return ("geometric", ratio)

        # RULE 2: Check whether val2 = val1 * 2^n (exact power)
        if val1 > 0 and val2 > 0:
            try:
                log_ratio = math.log2(val2 / val1)
                if abs(log_ratio - round(log_ratio)) < 0.01:
                    # It is an exact power of 2
                    return ("geometric", ratio)
            except:
                pass

        # RULE 3: For large values (>50), if delta is large, it is arithmetic
        # Example: 100→500 in 4 steps = delta 100 per step
        if abs(val1) >= 50:
            avg_val = (abs(val1) + abs(val2)) / 2
            if abs(delta) >= avg_val * 0.5:  # Delta > 50% of the average
                return ("arithmetic", delta)

        # RULE 4: Ratio close to 1 (<15% change/step) → arithmetic
        if 0.85 < ratio < 1.15:
            return ("arithmetic", delta)

        # RULE 5: For small values (<50), significant ratio → geometric
        if abs(val1) < 50 and (ratio > 1.3 or ratio < 0.77):
            return ("geometric", ratio)

        # DEFAULT: use the relative change as criterion
        rel_change_ratio = abs((val2 - val1) / val1)  # Total relative change

        # Total change > 100% but moderate ratio/step: probably arithmetic
        if rel_change_ratio > 1.0 and ratio < 1.6:
            return ("arithmetic", delta)

        # When in doubt, prefer geometric for ratios > 1.2
        if ratio > 1.2:
            return ("geometric", ratio)

        return ("arithmetic", delta)

    # 3+ values: we can check directly
    # Try arithmetic
    diffs = []
    for i in range(1, len(values)):
        idx1, val1 = values[i - 1]
        idx2, val2 = values[i]
        gap = idx2 - idx1
        if gap > 0:
            diff_per_step = (val2 - val1) / gap
            diffs.append(diff_per_step)

    # Try geometric
    ratios = []
    for i in range(1, len(values)):
        idx1, val1 = values[i - 1]
        idx2, val2 = values[i]
        gap = idx2 - idx1
        if gap > 0 and val1 != 0 and abs(val1) > 1e-10:
            ratio_per_step = (val2 / val1) ** (1.0 / gap)
            ratios.append(ratio_per_step)

    # Compute the variation of diffs and ratios
    if diffs:
        avg_diff = sum(diffs) / len(diffs)
        var_diff = sum((d - avg_diff) ** 2 for d in diffs) / len(diffs)
        rel_var_diff = var_diff / (avg_diff ** 2) if avg_diff != 0 else float('inf')
    else:
        rel_var_diff = float('inf')
        avg_diff = 0.0

    if ratios:
        avg_ratio = sum(ratios) / len(ratios)
        var_ratio = sum((r - avg_ratio) ** 2 for r in ratios) / len(ratios)
        rel_var_ratio = var_ratio / (avg_ratio ** 2) if avg_ratio != 0 else float('inf')
    else:
        rel_var_ratio = float('inf')
        avg_ratio = 1.0

    # Decide from the relative variation
    if rel_var_diff < rel_var_ratio * 0.5:  # Arithmetic is more consistent
        return ("arithmetic", avg_diff)
    elif rel_var_ratio < rel_var_diff * 0.5:  # Geometric is more consistent
        return ("geometric", avg_ratio)
    else:
        # Both are similar, use an extra heuristic
        if abs(avg_ratio - 1.0) < 0.01:
            return ("arithmetic", avg_diff)
        else:
            return ("geometric", avg_ratio)


def interpolate_arithmetic(idx: int, values: list[tuple[int, float]], delta: float) -> float:
    """Arithmetic interpolation."""
    # Find the values before and after
    before = [v for v in values if v[0] < idx]
    after = [v for v in values if v[0] > idx]

    if before and after:
        # Interpolate between two values
        idx1, val1 = before[-1]
        idx2, val2 = after[0]
        gap = idx2 - idx1
        step = (idx - idx1)
        return val1 + (val2 - val1) * step / gap
    elif before:
        # Extrapolate forwards
        idx1, val1 = before[-1]
        return val1 + (idx - idx1) * delta
    elif after:
        # Extrapolate backwards
        idx1, val1 = after[0]
        return val1 - (idx1 - idx) * delta
    else:
        return 0.0


def interpolate_geometric(idx: int, values: list[tuple[int, float]], ratio: float) -> float:
    """Geometric interpolation."""
    # Find the values before and after
    before = [v for v in values if v[0] < idx]
    after = [v for v in values if v[0] > idx]

    if before and after:
        # Interpolate geometrically between two values
        idx1, val1 = before[-1]
        idx2, val2 = after[0]
        gap = idx2 - idx1
        step = idx - idx1
        if val1 != 0:
            local_ratio = (val2 / val1) ** (1.0 / gap)
            return val1 * (local_ratio ** step)
        else:
            # Fall back to arithmetic if val1 is 0
            return val1 + (val2 - val1) * step / gap
    elif before:
        # Extrapolate forwards geometrically
        idx1, val1 = before[-1]
        steps = idx - idx1
        return val1 * (ratio ** steps)
    elif after:
        # Extrapolate backwards geometrically
        idx1, val1 = after[0]
        steps = idx1 - idx
        return val1 / (ratio ** steps)
    else:
        return 0.0


def reconstruct_sequence(
    stored_values: list[tuple[int, float]],
    expected_length: int
) -> dict[int, float]:
    """
    Rebuild a whole sequence with automatic type detection.
    
    Args:
        stored_values: List of (index, value) for explicitly stored values.
        expected_length: Expected length of the sequence.
        
    Returns:
        Dictionary {index: value} with all the reconstructed values.
    """
    if not stored_values:
        return {}

    # Detect the sequence type
    seq_type, parameter = detect_sequence_type(stored_values)

    print(f"  Detected type: {seq_type}")
    print(f"  Parameter: {parameter:.6f}")

    # Rebuild the values
    result = {}

    # Add the explicit values
    for idx, val in stored_values:
        result[idx] = val

    # Interpolate the missing values
    for idx in range(expected_length):
        if idx not in result:
            if seq_type == "arithmetic":
                result[idx] = interpolate_arithmetic(idx, stored_values, parameter)
            else:  # geometric
                result[idx] = interpolate_geometric(idx, stored_values, parameter)

    return result


# Detector test
def test_detection():
    """Test the detector on known cases."""
    print("=" * 80)
    print("TEST: Sequence type detection")
    print("=" * 80)

    test_cases = [
        # (name, [(idx, val), ...], expected_type)
        ("Simple arithmetic", [(0, 10), (1, 20), (2, 30), (3, 40)], "arithmetic"),
        ("Simple geometric", [(0, 2), (1, 4), (2, 8), (3, 16)], "geometric"),
        ("Arithmetic 2 values", [(0, 100), (4, 500)], "arithmetic"),
        ("Geometric 2 values", [(0, 10), (4, 160)], "geometric"),  # 10 * 2^4
        ("Growth 5%", [(0, 1.0), (1, 1.05), (2, 1.1025)], "geometric"),
        ("Linear growth", [(0, 100), (5, 125), (10, 150)], "arithmetic"),
    ]

    for name, values, expected in test_cases:
        print(f"\n{name}:")
        print(f"  Values: {values}")
        seq_type, param = detect_sequence_type(values)
        status = "✓" if seq_type == expected else "✗"
        print(f"  {status} Detected: {seq_type} (parameter: {param:.6f})")
        print(f"    Expected: {expected}")

        # Rebuild the whole sequence
        if len(values) >= 2:
            max_idx = max(v[0] for v in values)
            reconstructed = reconstruct_sequence(values, max_idx + 1)
            print("  Reconstructed sequence:")
            for i in sorted(reconstructed.keys()):
                marker = "*" if any(v[0] == i for v in values) else " "
                print(f"    [{i}] {marker} {reconstructed[i]:10.4f}")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    test_detection()
