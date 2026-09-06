"""Source-retention audit helpers for attributed GrASP adaptations."""

from difflib import SequenceMatcher, unified_diff


def retention(original: str, adapted: str) -> dict:
    """Measure order-preserving retention of operative source lines."""
    clean = lambda s: [
        line.strip()
        for line in s.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    a, b = clean(original), clean(adapted)
    kept = sum(
        block.size
        for block in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()
    )
    return {
        "original_lines": len(a),
        "retained_lines": kept,
        "ratio": kept / len(a),
        "diff": "".join(
            unified_diff(original.splitlines(True), adapted.splitlines(True))
        ),
    }
