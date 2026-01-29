# Califrais Optimization Challenge 

*Operations Research Project 2025/2026*

This repository contains the source code, data, and solution files for the **Califrais Heterogeneous Fleet VRP** challenge. We developed a custom solver to minimize delivery costs under time windows, time-dependent travel times, and radius penalties.

---

## The Results

| Instance | Fleet Size | Best Cost (€) | 
| :--- | :--- | :--- | 
| **Instance 10** | 21 Trucks | **8,374** | 
| **Instance 09** | 18 Trucks | **6,920** | 
| **Instance 08** | 15 Trucks | **5,694** | 
| **Instance 07** | 12 Trucks | **4,163** | 

> *Note: The iterative nature of our approach needed time to give decent solutions in terms of computation cost.*

---

## The Algorithm

We moved away from standard MILP approaches (which choked on $N > 50$) and built a **Two-Phase Hybrid Metaheuristic**.

### Phase 1: Fleet Selection
Instead of letting the solver struggle with fleet size dynamically, we treat fleet composition as a combinatorial enumeration problem.
1.  **Generate:** Create valid fleet combinations ($C_n^k$) satisfying total capacity constraints.
2.  **Filter:** Sort by fixed rental cost.
3.  **Parallelize:** Spawn independent optimization threads for the top 20 promising fleet mixes.

### Phase 2: Routing Optimization
Each thread runs a **Simulated Annealing** framework:
* **Initialization:** 25% "Cold Starts" (Regret-2 Heuristic) vs. 75% "Warm Starts" (Previous Best).
* **Physics Engine:** Custom **Numba-JIT** compiled kernel to calculate Fourier-series travel times ($\int \gamma(t) dt$) in nanoseconds instead of microseconds.
* **Operators:** Swap, Relocate, and 2-Opt.
* **Deep Freeze:** A geometric cooling schedule ($\alpha = 0.9997$) allowing for 1M+ iterations per run.

---

## Project Structure

The use of AI generated code caused a very fast change of the solvers and the approachs.
