"""Shared test fixtures for R1-Micro test suite."""

from __future__ import annotations

import pytest
import torch


@pytest.fixture
def sample_rewards() -> torch.Tensor:
    """Sample reward tensor for GRPO tests. Shape (2, 4) = 2 prompts, 4 responses each."""
    return torch.tensor(
        [
            [1.0, 0.5, 0.0, 0.8],
            [0.3, 0.3, 0.7, 0.9],
        ]
    )


@pytest.fixture
def perfect_response() -> str:
    """A response with perfect format and reasoning patterns."""
    return (
        "<think>\n"
        "Step 1: Let me analyze this problem carefully.\n"
        "We need to find 2 + 2.\n"
        "Step 2: Adding the numbers: 2 + 2 = 4.\n"
        "Let me verify: 4 - 2 = 2. Correct.\n"
        "</think>\n"
        "<answer>4</answer>"
    )


@pytest.fixture
def minimal_response() -> str:
    """A response with correct answer but no reasoning."""
    return "<answer>4</answer>"


@pytest.fixture
def cyber_response() -> str:
    """A cyber triage response with reasoning."""
    return (
        "<think>\n"
        "The incident describes an email with a malicious attachment sent to a "
        "specific individual (the CFO). This is a targeted phishing attack using "
        "an attachment vector. In the MITRE ATT&CK framework, this maps to the "
        "Initial Access tactic, specifically the Phishing technique.\n"
        "The attachment (PDF with embedded macro) is the delivery mechanism.\n"
        "</think>\n"
        "<answer>T1566.001</answer>"
    )
