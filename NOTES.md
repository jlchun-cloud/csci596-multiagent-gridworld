# Speaker Notes: 2-Minute Presentation

Goes with the slides in [`PRESENTATION.md`](PRESENTATION.md). About 290 spoken words, which is roughly 2 minutes at a normal pace. Times are cumulative. Read it aloud once and cut lines marked *(optional)* if you run long.

**Suggested split:** Julia presents slides 1–3 (the problem and the search behavior), and Vaidehi presents slides 4–7 (MPI and scaling). Change this if you prefer.

---

## Slide 1: Title and why (0:00–0:20)

> Imagine a team of robots searching a collapsed building for a survivor. If they don't share what they've already searched, they keep re-checking each other's areas, like on the left. If they share everything, the communication itself starts to cost time. We built a simulator to measure both sides of that tradeoff, and to see how it scales on a supercomputer.

*Point at:* the scattered overlap on the left versus the cleaner coverage on the right.

## Slide 2: What we built (0:20–0:45)

> Agents search a grid for a hidden goal and remember where they've been. Every K rounds they share only the cells they've newly explored. We split the agents across MPI ranks and exchange those updates with Allgatherv, because each rank sends a different amount. The simulation is deterministic, so it gives exactly the same answer on 1 rank or 64, and our regression tests check that.

## Slide 3: Sharing helps (0:45–1:00)

> Sharing works. When agents share every round, duplicate exploration drops from 28% to 4%, and on average the team finds the goal in 276 rounds instead of 492.

*(optional)* > Goal time varies a lot from seed to seed, but the drop in duplicates is consistent.

## Slide 4: Two search methods (1:00–1:15)

> To choose a move, each agent finds its nearest unexplored cell. Our first version scanned the entire grid every round. We replaced it with an expanding search that checks distance 1, then 2, and stops at the first unexplored cell. It makes exactly the same moves but is about 340 times cheaper.

## Slide 5: Strong scaling (1:15–1:35)

> With the full scan, we got about a 48-times speedup on 64 cores, whether or not agents shared. With the expanding search and no sharing, it's 59 times, almost perfect. But as soon as agents share, speedup falls to about 25.

*(optional)* > Each method runs a problem sized to take about two minutes on one core, so we're comparing the shape of the curves, not raw times.

## Slide 6: Why sharing stops scaling (1:35–1:50)

> The reason is that every rank has to merge every agent's updates. Computing moves gets divided across ranks, but the merge doesn't, so it acts like a serial fraction. With the full scan, compute was so expensive that this was hidden, under 2% of runtime. With the cheap search, it's more than half. And sharing less often doesn't help: it's the same data in bigger batches.

## Slide 7: Takeaway (1:50–2:05)

> Weak scaling shows the same thing: about 90% efficiency without sharing, about a third with sharing. So global sharing becomes the bottleneck once computation is efficient. The fix is to share locally, with nearby robots on nearby ranks, using the same spatial decomposition idea as the molecular dynamics code from class. Thank you.

---

## Likely questions

**Why not compare both methods on the same grid?**
On the small grid, the expanding search takes about 0.36 s on one core, which is too short to time across 64 ranks. On the large grid, the full scan would take about 93 days on one core. So each method gets a problem that takes about 1.5–2 minutes on one rank, and we compare efficiency curves.

**Why Allgatherv and not Allgather?**
Each rank discovers a different number of new cells per sync, so the message sizes differ.

**Why does the result have to be deterministic?**
So that a change in timing can only come from parallelism, not from the simulation behaving differently. It also lets us test correctness by checking for identical output across rank counts.

**Why doesn't sharing less often (K = 20) help scaling?**
The total number of new cells is the same. K only groups them into fewer, larger messages, and every rank still merges all of them.

**What limits the full scan at about 76% efficiency?**
Compute doesn't split perfectly. Even the fastest rank at 64 is about 7% above ideal, and in some repeats one rank runs 14–19% slower than the rest. We haven't found the cause.

**Is this realistic for real robots?**
Not fully. Real robots don't broadcast to everyone. Radius-limited sharing with a spatial decomposition is both more realistic and should scale better, and it's our next step.

**What hardware?**
USC Discovery, epyc-64 partition, up to 64 cores on one node, Open MPI 5.0.5, mpi4py.

---

## Showing the slides

`PRESENTATION.md` is a [Marp](https://marp.app) slide deck.

1. In VS Code, install the **Marp for VS Code** extension (marp-team.marp-vscode).
2. Open `PRESENTATION.md` and click the preview icon in the top right to see the slides.
3. To present, export to PDF or PowerPoint: Command Palette → **Marp: Export Slide Deck…**. Images load from `figures/`, so export from the repository folder.
