# AGENTS.md

## What This Is

A pure-Julia self-organizing spiking neural network (SORN) combining five biologically plausible plasticity rules. Use cases:
- Computational neuroscience research (cortical microcircuit modeling)
- Neuromorphic computing prototypes
- Studying emergent memory/sequence learning in recurrent networks
- Educational tool for spiking neural network dynamics
- Baseline for comparing plasticity rule combinations

## Run

```
julia --project=. examples/demo.jl
```

If `julia` is not in PATH, use the full path to your Julia installation.

## Verify

No test suite. Run `examples/demo.jl` to verify everything works. Expected output:
- E rate: ~5-6%, I rate: ~1%, E/I ratio: ~6
- Weight change: ~28% over 1000ms
- "All demos completed successfully!" at the end

## Weight Matrix Naming

All weight matrices are `SparseMatrixCSC{Float64,Int}` (15% connectivity). Column = source neuron. Row = target neuron. This is counterintuitive:
- `W_EE[i,j]` = weight from E neuron j → E neuron i
- `W_EI[i,j]` = weight from I neuron j → E neuron i (inhibition, subtracted)
- `W_IE[i,j]` = weight from E neuron j → I neuron i (excitation, added)
- `W_in[i,j]` = weight from input neuron j → E neuron i

`W_EI` and `W_IE` are easy to swap. Check `compute_currents!` in `network.jl`.

### Sparse Matrix Iteration

All loops iterate over CSC columns using `nzrange(W, j)`, `rowvals(W)`, and `nonzeros(W)`. Never use `W[i,j]` in hot loops — it's O(log nnz) per access. Never use `sparse_findidx` — it was removed. Structural plasticity rebuilds the matrix from IJV triplets to avoid O(nnz) per-insertion cost.

## Plasticity Rules

All 5 run simultaneously. They modify different matrices at different timescales:

| Rule | Matrix | Timescale | Effect |
|---|---|---|---|
| Pair STDP | `W_EE` | Every timestep | Hebbian: strengthens co-active E→E |
| Inhibitory STDP | `W_EI` | Every timestep | Anti-Hebbian: weakens I→E |
| Synaptic Scaling | `W_EE` | Every 200 timesteps | Homeostatic: normalizes to 5% target rate |
| Intrinsic Plasticity | `v_thresh` (in ExcitatoryPool) | Every timestep | Fatigue: raises threshold after spikes |
| Structural Plasticity | `W_EE` | Every 500 timesteps | Random rewiring: forms/eliminates synapses |

Intrinsic plasticity is embedded in `step_pool!` (`neurons.jl:65-70`), not a separate call.

## Julia 1.12 Caveat

On Windows, Julia 1.12 LLVM JIT crashes with `EXCEPTION_ACCESS_VIOLATION` if `@threads` is used on complex loops. This project uses `@simd` on all inner loops (neuron updates, current computation, synaptic scaling, recording). Do not add `@threads` to inner loops.

## Module Loading

`SNN.jl` uses `include()` to load submodules, then `using .SubModule`. Not a registered package. Import from examples:
```julia
include(joinpath(@__DIR__, "..", "src", "SNN.jl"))
using .SNN
using .SNN.Network: create_sorn
```

## Snapshot

A working snapshot exists at `../SORN_snapshot/` if you need to revert.

## Benchmark (Celeron N4020, sparse matrices)

| Neurons | Time (500ms sim) | Notes |
|---------|-----------------|-------|
| 100 | ~50ms | |
| 200 | ~60ms | |
| 400 | ~480ms | |
| 800 | ~2s | |
| 1600 | ~10s | |
