---
marp: true
theme: default
paginate: true
size: 16:9
style: |
  section { font-size: 26px; padding: 40px 60px; }
  h1 { font-size: 44px; margin-bottom: 0.2em; }
  h2 { font-size: 36px; margin: 0 0 0.3em 0; }
  pre { font-size: 20px; line-height: 1.25; }
  .small { font-size: 18px; color: #555; }
  .big { font-size: 34px; }
  section.lead h1 { font-size: 52px; }
---

<!-- _class: lead -->

# Parallel Multi-Agent GridWorld Search with MPI

Julia Chun · Vaidehi — CSCI 596

![w:900](figures/exploration_no_sharing_vs_k1.png)

![w:1100](figures/exploration_legend.png)

<span class="small">Same 64×64 world, 8 agents, 200 rounds. Left: no sharing (goal not found, 21.7% redundant). Right: share every round (goal at round 124, 8.5% redundant).</span>

---

## What we built

```text
  Rank 0: agents 0–1 ─┐
  Rank 1: agents 2–3 ─┼──► MPI_Allgatherv (every K rounds) ──► every rank knows
  Rank 2: agents 4–5 ─┘          only NEW cells                 all explored cells
        ▲                                                            │
        └────────────── next moves avoid explored cells ◄────────────┘
```

- Agents search for a hidden goal and remember where they've been
- Share every **K** rounds: never, K = 20, 5, 1
- **Delta sync** with `Allgatherv`: ranks send different amounts
- **Deterministic**: identical results on 1 or 64 ranks (regression tests)

---

## How MPI Allgatherv works

![w:1000](figures/mpi_allgatherv.png)

*Every K rounds, ranks exchange newly explored cells
using variable-sized messages. Each rank receives
and merges the combined exploration updates.*

---

## Decentralized Agent Policy

![w:790](visualization/replay/journal/media/policy_fast.gif)

<span class="small">Each agent independently searches for nearby unexplored cells using private memory and periodically shared information. Conceptual illustration of the exploration policy.</span>

---

## Animated multi-agent exploration

![w:790](visualization/replay/journal/media/exploration.gif)

<span class="small">24×24 visualization run · 8 agents · 4 MPI ranks · ring policy · K = 5. Numbered agents follow fading trails colored by MPI rank. Map colors distinguish first observations and repeats. The heatmap counts cumulative observations per cell.</span>

---

## Sharing helps the search

![w:560](figures/redundancy_vs_sharing_10seeds.png) ![w:560](figures/goal_round_vs_sharing_10seeds.png)

<div class="big">

Duplicate exploration **27.8% → 4.2%** · Mean rounds to goal **492 → 276**

</div>

<span class="small">10 seeds, 64×64 grid, 8 agents.</span>

---

## Animated communication comparison

![w:790](visualization/replay/journal/media/sharing-comparison.gif)

<span class="small">24×24 visualization runs · 8 agents · 4 MPI ranks · ring policy. Matched starts and goal across no sharing and K = 1, 5, 10, and 20. Solid curves show coverage and dashed curves show redundancy. Moving dots indicate logical MPI deliveries. The 64×64 behavioral results are on the preceding slide.</span>

---

## Two ways to find the nearest unexplored cell

```text
 Full grid scan                        Expanding search
 checks every cell, every round        checks distance 1, 2, 3 … stops at first unexplored

 . . . . . . . . .                             3
 . . . . . . . . .                           3 2 3
 . . . . R . . . .                         3 2 1 2 3
 . . . . . . . . .                       3 2 1 R 1 2 3
 . . . . . . . . .                         3 2 1 2 3
                                             3 2 3
 cost grows with grid size                     3
                                       cost stays flat: ~340× cheaper
```

**Same moves, exactly**: checked in 100 runs and under MPI.

---

## Strong scaling on 64 cores (USC Discovery)

![w:560](figures/strong_efficiency.png) ![w:560](figures/ring/strong_efficiency.png)

**Full scan:** 48–49× on 64 ranks, any sharing setting
**Expanding search:** 59× without sharing, only **22–26×** with sharing

<span class="small">Each method uses a problem sized for ~1.5–2 min on one rank: full scan 256×256 / 128 agents; expanding search 4096×4096 / 32,768 agents.</span>

---

## Why sharing stops scaling

![w:470](figures/strong_comm_fraction.png) ![w:470](figures/ring/strong_comm_fraction.png)

<div class="big">

**time = compute ÷ P + merge every agent's updates**

</div>

Compute shrinks with more ranks; the merge does not (every rank merges everything).
Full scan: communication ≤ 1.5% · Expanding search: **55–58%** at 64 ranks

---

## Takeaway

![bg right:45% fit](figures/ring/weak_efficiency.png)

**Weak scaling** (512 agents per rank, grid grows with ranks), 64 ranks:

- No sharing: **89%** efficiency
- Any sharing: **34–38%**

**Sharing everything with everyone doesn't scale** once computation is cheap.

**Next:** share locally, using a spatial decomposition like the parallel MD code from class

```text
 now:  every rank ⇄ every rank
 next: region 1 ⇄ region 2 ⇄ region 3 ⇄ region 4
```
