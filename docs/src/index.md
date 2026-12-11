# BlockOptStructures.jl

BlockOptStructures derives the **time-stage structure** of a nonlinear program from
two sparsity patterns: the Hessian of the Lagrangian and the constraint
Jacobian. Optional hints, such as known continuity rows, the parameter tree,
Jacobian values or physical times, make the result exact. Without them the
structure is detected.

The result is an [`NLPLayout`](@ref): block trees over the variables and the
constraints (systems, stages, dependent and free variables, matching rows, global
blocks, collections). Structure-exploiting algorithms (condensing SQP such as
BlockSQP2, Riccati and tree QP solvers, Schur-complement interior-point methods)
consume this one representation, and may refine it with blocks of their own.

Typical inputs are lifted multiple-shooting problems: optimal control, multistage
and multi-experiment problems, and optimal experimental design. The package
knows nothing about ODEs, about Corleone, or about any particular solver.

```julia
using BlockOptStructures
s = analyze(H, J; continuity_rows = 11:40, parameters = ps)   # an NLPLayout
V = variable_layout(s)            # block tree over the variables, stage-major
blocks_of_kind(V, :stage)         # one Hessian block each
nstages(s), nsystems(s)
dependent_columns(s, 3), free_columns(s, 3), continuity_rows(s, 3)
row_kind(s, 1)                    # :continuity, :stage, :multistage, :coupling or :global
P = stage_permutation(s)          # stage-major order
```

What the analysis finds:

- **stages**: groups of columns that the Hessian couples (by default its connected
  components, after removing global columns);
- **continuity rows**: equality rows that fix one column of a child stage
  (the *dependent* column) from columns of its parent stage;
- **causality**: at most one parent per stage. Stages form a forest, and the depth
  of a stage is its discrete time;
- **systems**: stages joined by continuity rows. A *system link* (such as
  Corleone's `StageLinkage`) starts a new system;
- **row kinds**, **global columns and rows**, and **collections** (named groups of
  columns taken from the parameter tree).

The result is consumed by **exporters**:

- generic: stage-major permutations, Hessian blocks, a stage-wise OCP view, a
  condensing description, scaling groups, and permuted problems and callbacks;
- solver-specific: these live in the solver packages, as extensions on
  BlockOptStructures (BlockSQP2: `to_nlplayout`).

The analysis runs once at setup. The per-iteration helpers do not allocate.

## Dependencies

The core depends only on `SparseArrays` and `SciMLBase`. Extensions:

| extension | trigger | adds |
|---|---|---|
| ComponentArrays | `using ComponentArrays` | `parameter_leaves(::ComponentVector)` |
| SparseConnectivityTracer | `using SparseConnectivityTracer` | `trace_patterns(prob)` |
| Metis | `using Metis` | the `MetisPartition` clustering strategy |
