# CV Face Verification & Liveness Detection

Local CPU inference benchmark, evaluation summary, and documentation workspace for Project 4.

## Key Highlights
- Local CPU Pipeline FPS: 19.58 FPS (target: >= 10.0 FPS)
- LFW 10-Fold Accuracy (Aligned): 99.85% (TAR@FAR=1%: 99.83%)
- Open-Set DIR@1%FAR: 99.69% (threshold 0.3151)
- CelebA-Spoof Bottleneck: 07_pc shows 67.24% APCER (33.83% ACER) at 0.697 threshold
- LCC-FASD Cross-Dataset: Overall 21.31% ACER across 18,827 samples

## Run Local Benchmark
Run: python .\src\infer_cpu.py

Detailed metrics and error analysis are in docs\results_summary.md.
