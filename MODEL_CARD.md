# Model Card: R1-Micro

## Model Details

### Overview
R1-Micro is a 1.5B parameter language model fine-tuned via Group Relative Policy
Optimization (GRPO) to develop chain-of-thought reasoning capabilities. It is a
reproduction of the DeepSeek-R1-Zero approach at small scale, extended to cyber
threat triage.

### Model Type
Causal language model fine-tuned with reinforcement learning (GRPO).

### Base Model
Qwen/Qwen2.5-1.5B

### Training Procedure
- **Algorithm**: GRPO with Dr. GRPO variance correction
- **Reward signals**: Verifiable correctness (SymPy for math, ATT&CK IDs for cyber),
  format compliance, language consistency
- **No supervised fine-tuning data** was used — reasoning emerges purely from RL
- **Hardware**: 1× NVIDIA A100 80GB
- **Training time**: ~48 hours (math), ~36 hours (cyber)
- **Effective batch size**: 1024 (128 prompts × 8 responses per prompt)

### Intended Use
Research artifact demonstrating reasoning emergence at small scale.
**Not intended for production deployment.**

### Limitations
1. 1.5B parameters is likely below the threshold for robust reasoning
2. May exhibit reward hacking (superficial patterns over genuine reasoning)
3. Cyber variant evaluated on synthetic incidents, not real-world reports
4. Non-deterministic generation due to sampling

### Ethical Considerations
- Cyber variant classifies attack techniques — could theoretically aid
  offensive research, but provides no offensive capabilities beyond
  what ATT&CK documentation already contains publicly
- No personally identifiable information in training data
- Training data sources: GSM8K (CC-BY-4.0), MATH (MIT), synthetic incident
  reports generated from public MITRE ATT&CK STIX data (Apache 2.0)

### Evaluation Results
*To be filled after training completion.*

| Benchmark | Metric | Score |
|-----------|--------|-------|
| GSM8K | pass@1 | — |
| AIME 2024 | pass@1 | — |
| ATT&CK Bench | Top-3 Accuracy | — |

## Citation

```bibtex
@software{r1_micro_2026,
  author = {YOUR NAME},
  title = {R1-Micro: Reproducing Reasoning Emergence via GRPO at Small Scale},
  year = {2026},
  url = {https://github.com/YOUR_USERNAME/r1-micro}
}
```
