# Generic consumers

The exporters in the core are solver-independent.

- [`stage_permutation`](@ref): stage-major order. Per stage it lists the dependent
  columns, then the free columns. The continuity rows come before the other rows.
  Global columns and rows come last. The allocation-free helpers are
  `permute_columns!`, `unpermute_columns!`, `permute_rows!` and `unpermute_rows!`.
- [`hessian_blocks`](@ref): column ranges of the Hessian blocks in the permuted order.
- [`ocp_view`](@ref): a stage-wise OCP. Per stage it gives the parent, `x` (dependent),
  `u` (free), dynamics rows, path constraints, and multistage and coupling rows.
- [`condensing_description`](@ref): chains of stages whose dependent columns can be
  eliminated, with the rows that remain.
- [`scaling_groups`](@ref): column groups for scaling (one per collection, or per stage
  and role).
- [`permuted_problem`](@ref) and [`permuted_callbacks`](@ref): an `OptimizationProblem` in
  the permuted order. Sparse matrices are gathered through a precomputed nonzero map.

## Example: an LQ solver

The test suite includes a small consumer. For an equality-constrained QP, it
eliminates the dependent columns stage by stage, using only `ocp_view`, and
compares the result with a dense KKT solve:

```julia
v = ocp_view(s)
for st in v.stages
    st.x          # dependent columns (fixed by st.dynamics rows)
    st.u          # free columns
    st.parent     # 0 for roots
end
```

Any stage-wise method only needs the accessors in [Representation](@ref):
Riccati recursions, partial condensing, block preconditioners, and parallel
shooting.
