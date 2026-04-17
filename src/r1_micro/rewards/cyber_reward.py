"""
Cyber threat triage reward — ATT&CK technique classification scoring.

This is the novel extension beyond the original R1 paper. Instead of math,
we test whether GRPO-induced reasoning generalizes to structured threat
classification using MITRE ATT&CK technique IDs as verifiable ground truth.

The reward is verifiable because ATT&CK technique IDs are a closed set
(~200 techniques, ~600 sub-techniques) and incidents have ground-truth
labels. This avoids the learned-reward-model trap.

Example incident → expected output:
    Input: "Attacker sent PDF with embedded macro via email to CFO"
    Expected: T1566.001 (Phishing: Spearphishing Attachment)
    Model output: <think>Email-based attack with malicious attachment
                   targeting a specific individual...</think>
                   <answer>T1566.001</answer>
"""

from __future__ import annotations

import re

# Top-level ATT&CK techniques (Enterprise) — subset for initial training
# Full list: https://attack.mitre.org/techniques/enterprise/
VALID_TECHNIQUE_PATTERN = re.compile(r"T\d{4}(?:\.\d{3})?")

# Technique family mapping for partial credit
TECHNIQUE_FAMILIES: dict[str, str] = {
    "T1566": "Phishing",
    "T1059": "Command and Scripting Interpreter",
    "T1053": "Scheduled Task/Job",
    "T1078": "Valid Accounts",
    "T1098": "Account Manipulation",
    "T1136": "Create Account",
    "T1547": "Boot or Logon Autostart Execution",
    "T1548": "Abuse Elevation Control Mechanism",
    "T1027": "Obfuscated Files or Information",
    "T1071": "Application Layer Protocol",
    "T1105": "Ingress Tool Transfer",
    "T1204": "User Execution",
    "T1218": "System Binary Proxy Execution",
    "T1486": "Data Encrypted for Impact",
    "T1490": "Inhibit System Recovery",
    "T1562": "Impair Defenses",
    "T1573": "Encrypted Channel",
    "T1588": "Obtain Capabilities",
}


def extract_technique_ids(response: str) -> list[str]:
    """
    Extract ATT&CK technique IDs from a model response.

    Looks for patterns like T1566, T1566.001, etc.

    Args:
        response: The full model response string.

    Returns:
        List of extracted technique ID strings, deduplicated and ordered.

    Examples:
        >>> extract_technique_ids("<answer>T1566.001</answer>")
        ['T1566.001']
        >>> extract_technique_ids("Could be T1059.001 or T1204.002")
        ['T1059.001', 'T1204.002']
    """
    matches = VALID_TECHNIQUE_PATTERN.findall(response)
    # Deduplicate while preserving order
    seen: set[str] = set()
    result: list[str] = []
    for m in matches:
        if m not in seen:
            seen.add(m)
            result.append(m)
    return result


def get_technique_family(technique_id: str) -> str:
    """Extract the parent technique family (e.g., T1566 from T1566.001)."""
    return technique_id.split(".")[0]


def compute_cyber_reward(
    response: str,
    ground_truth_techniques: list[str],
    top_k: int = 3,
) -> float:
    """
    Compute the cyber triage reward for a single response.

    Scoring:
        1.0 — Exact match: at least one predicted technique is in ground truth
        0.5 — Family match: predicted technique is in the same family
              (e.g., predicted T1566.002 when truth is T1566.001)
        0.2 — Valid technique extracted but wrong family
        0.0 — No valid technique extracted

    Only considers the first `top_k` predictions to avoid reward hacking
    by listing every possible technique.

    Args:
        response: The full model response string.
        ground_truth_techniques: List of correct ATT&CK technique IDs.
        top_k: Maximum number of predictions to consider.

    Returns:
        Float reward between 0.0 and 1.0.
    """
    predicted = extract_technique_ids(response)[:top_k]

    if not predicted:
        return 0.0

    gt_set = set(ground_truth_techniques)
    gt_families = {get_technique_family(t) for t in ground_truth_techniques}

    # Check for exact match
    for pred in predicted:
        if pred in gt_set:
            return 1.0

    # Check for family match
    for pred in predicted:
        if get_technique_family(pred) in gt_families:
            return 0.5

    # Valid technique but wrong — still better than garbage
    return 0.2
