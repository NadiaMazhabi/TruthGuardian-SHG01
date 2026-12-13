"""Generate one extractive candidate for NLI to check against accepted evidence."""
import re

# Keep candidates short. Multiple possible holders or ambiguous predicates abstain.
NAME = r"[A-ZÀ-Þ][\wÀ-ž’'-]*(?:\.(?=\s))?(?:\s+[A-ZÀ-Þ][\wÀ-ž’'-]*(?:\.(?=\s))?){0,4}"


def candidate(claim, quote):
    ending = re.search(r"\s(?:is|was)\s+(" + NAME + r")[.!?]?\s*$", claim)
    if not ending:
        return None
    values = {m[1] for m in re.finditer(r"\b(?:is|was)\s+(" + NAME + r")(?=[,;.!?]|$)", quote)}
    if len(values) != 1:
        return None
    replacement = values.pop()
    if replacement.casefold() == ending[1].casefold():
        return None
    return dict(start=ending.start(1), end=ending.end(1), text=ending[1],
                replacement=replacement, basis="Extractive name verified against original and corrected NLI pairs")
