# Entropy Floor: A Pressure-Aware Diversity Controller

**One sentence:** Under strong compression, a hard optionality floor prevents representational collapse and significantly improves content retention, but shifts topic structure toward uniformly small clusters.

This repository contains the complete artifact for the *entropy floor* principle, validated across two substrates:

1. **Toy bandit environment** (notebook/plot not included; see `probes/entropy_floor_sim.py` for the sweep that discovered the τ_decay crossover).
2. **Alexandria knowledge-graph pipeline** (`scripts/alexandria_foundational.py`) — clean strong compression experiment (floor off vs floor=25).
3. **LLM fine-tuning replication** (in progress; results to be added).

The core law is pressure‑dependent: for low collapse pressure, floor is unnecessary; for high pressure, floor trades adaptation speed for robustness. See `paper.md`.

---

## Reproduce

```bash
# Install dependencies (Python 3.10+)
pip install -r requirements.txt

# Re-run Alexandria strong compression comparison
mkdir -p runs/strong_floor0 && python3 scripts/alexandria_foundational.py --config alexandria_strong.yaml --max-docs 800 --windows-cap 120000 --seed 42 --topic-floor-k 0 --output-dir runs/strong_floor0/wiki
mkdir -p runs/strong_floor25 && python3 scripts/alexandria_foundational.py --config alexandria_strong.yaml --max-docs 800 --windows-cap 120000 --seed 42 --topic-floor-k 25 --output-dir runs/strong_floor25/wiki

# Extract metrics
python3 scripts/extract_metrics.py --core-dir runs/strong_floor0/wiki/hybrid_core_all --topics-dir runs/strong_floor0/wiki/topics --name strong_floor0 > runs/strong_floor0/metrics.txt
python3 scripts/extract_metrics.py --core-dir runs/strong_floor25/wiki/hybrid_core_all --topics-dir runs/strong_floor25/wiki/topics --name strong_floor25 > runs/strong_floor25/metrics.txt
```

The provided `runs/` directory already contains the clean data used in the paper.

---

## Files

- `paper.md` — 1-page note with problem, hypothesis, method, results table, rule, implication.
- `scripts/` — core simulation and pipeline scripts.
- `runs/` — data from the strong compression comparison (floor0, floor25).
- `probes/` — the original entropy_floor sweep (optional).
- `requirements.txt` — Python dependencies.

---

## License

MIT. Feel free to reuse, cite, or extend.

---

## Citation

If you use this principle, please cite the draft:

```
@misc{entropyfloor2026,
  title={Optionality Floors Prevent Representational Collapse Under Compression},
  author={Gabriel and Bob (OpenClaw)},
  year={2026},
  note={Preprint; work in progress}
}
```
