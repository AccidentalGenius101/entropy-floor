# Optionality Floors Prevent Representational Collapse in Graph Compression, at the Cost of Cluster Size

**One-sentence takeaway**

Under aggressive graph compression, a hard topic floor prevents extinction and significantly increases retained claims, but shifts topic structure toward uniformly smaller clusters (higher singleton rate).

## Problem

Graph-based knowledge compression pipelines (kNN similarity + clustering + promotion) can suffer representational collapse when thresholds are tightened too far, leading to a drastic reduction in survivors and loss of content.

## Hypothesis

An optionality floor (minimum number of promoted topics) improves robustness to aggressive compression by preserving breadth of representation, with potential side‑effects on cluster size distribution.

## Experimental Setup

We run the Alexandria pipeline under strong compression:

- `edge_sim_threshold = 0.70`
- `promotion_min_size = 8`
- Entity pruning enabled (`relation_min_weight = 0.1`)
- Same corpus sample (`max_docs=800`, `seed=42`)

Two conditions:

- **C**: floor off (`topic_floor_k = 0`)
- **D**: floor on (`topic_floor_k = 25`)

Metrics collected:

- Topic count
- Singleton rate (fraction of topics with size ≤ 2)
- Count of topics with size ≥ 5
- Average topic size and variance
- Entity coverage (assigned / total)
- Claim count and conflict rate

## Results

| Metric              | Floor=0 (C) | Floor=25 (D) | Δ (D−C)   |
|---------------------|-------------|--------------|-----------|
| Topics              | 13          | 25           | +12       |
| Singleton ≤2        | 0.615       | 0.800        | +0.185    |
| Topics ≥5           | 1           | 1            | 0         |
| Avg topic size      | 3.15        | 2.56         | -0.59     |
| Topic size variance | 4.59        | 2.65         | -1.94     |
| Entity count        | 500         | 500          | 0         |
| Claim count         | 264         | 423          | +159      |
| Conflict rate       | 0.0000      | 0.0000       | 0.0000    |

**Key observations:**

- The floor prevented deeper collapse: topics increased 13 → 25.
- Claim retention improved dramatically (+159 claims, +60%).
- Singleton rate increased, indicating more marginal clusters.
- Average topic size dropped and variance decreased (distribution became more uniform).
- Entity coverage and conflicts unchanged.

## Cross-Substrate Validation

- **Toy bandit** (`probes/entropy_floor_sim.py`): 2‑armed bandit sweep over τ_decay revealed a crossover band (~0.996–0.998) where optionality floor trades adaptation speed for steady‑state reward robustness.
- **Alexandria graph compression** (this work): Under strong compression, floor prevents topic extinction and boosts claim retention, confirming the breadth‑preserving effect in a real knowledge‑graph pipeline.
- **Tiny transformer** (`scripts/llm_minimal.py`): Distribution‑shift language model (tiny GPT‑2). Neither baseline nor floor reached 0.8× pre‑shift loss within 400 shift steps; floor did not impair recovery. This may be a capacity/training‑regime limitation; further calibration needed.

## Operational Rule

From the broader entropy‑floor probe, the pressure‑dependent controller is:

```python
def optionality_floor(tau_decay: float) -> float:
    if tau_decay < 0.996: return 0.0
    if tau_decay > 0.998: return 0.5
    return 0.0
```

In the Alexandria context, `topic_floor_k` (e.g., 25) is the discrete analogue of the entropy floor for topic survival. Mapping from graph‑pressure parameters to τ_decay remains an open calibration task.

## Implication

Optionality floors act as anti‑extinction guardrails under strong compression. They preserve content breadth (claims) but redistribute topic mass into smaller clusters. Practical deployment should pair floors with a quality gate (coherence or membership threshold) to avoid marginal‑topic inflation. More generally, diversity constraints are pressure‑dependent control knobs, not universally beneficial.

---

*Artifacts:* This repository contains the scripts and configuration used to produce the Alexandria results. The toy probe and LLM scripts are included for cross‑substrate validation.

*License:* MIT

*Prepared 2026‑02‑23 by Gabriel & Bob (OpenClaw).*
