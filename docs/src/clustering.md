# Clustering

Stages come from a pluggable strategy, a subtype of [`AbstractClustering`](@ref).
The contract is spelled out in the docstring of `AbstractClustering`.
The test suite checks it with a toy strategy that merges pairs of components,
and it rejects strategies that violate it.

Provided strategies:

- [`HessianComponents`](@ref) (default): the connected components of the Hessian
  after removing global columns. This is exact.
- [`GivenStages`](@ref): a user-supplied assignment. It also fixes global columns
  (label `0`).
- `MetisPartition(; max_stage_size)` in the Metis extension: splits large components
  by graph partitioning. Use this when the Hessian is dense across stages. The result
  is approximate: `is_hessian_block_diagonal(s) == false`.

```julia
using Metis
MetisPartition = Base.get_extension(BlockOptStructures, :BlockOptStructuresMetisExt).MetisPartition
s = analyze(H, J; detect = false, clustering = MetisPartition(; max_stage_size = 64))
```

## Writing a strategy

```julia
struct EveryColumnAlone <: AbstractClustering end
BlockOptStructures.cluster(::EveryColumnAlone, A, isglobal) = [g ? 0 : j for (j, g) in enumerate(isglobal)]
```

## Global columns

With `global_columns = :auto`, a column is a candidate global column if its Hessian
degree is at least `global_threshold * (n - 1)`. With a parameter tree, every scalar
leaf that is not a state is a candidate too: a shared parameter that enters linearly
has a sparse Hessian row. A candidate that touches fewer than two components is put
back. Global columns are kept only if at least two stages result. See
[`detect_global_columns`](@ref).

## Columns without Hessian coupling

A state that enters linearly, such as a Lagrange cost state ``\dot x = \ell(x, u)``,
has no Hessian entries. Each of its columns is therefore a singleton component, and
its continuity rows would touch three stages. Such a column can sit in any stage
without breaking block diagonality. With hinted continuity rows, [`analyze`](@ref)
places it before analysis:

- in a row whose only stage with several columns is the parent, the latest free column
  (by `times`, otherwise by column order, reported as a `:column_order` diagnostic) is
  the child's dependent, and the other free columns join the parent;
- in a row touching a parent and a one-column child, all free columns join the parent;
- a dependent not placed so far joins the parent's child stage if there is exactly one;
  if the parent has no child stage, its dependents form a new one (a final shooting
  interval without curvature); with several children it stays a stage of its own;
- a column in no constraint row at all (a control of the final interval, which nothing
  follows) follows its parameter leaf, whose columns are in time order: it joins the
  unique child of its predecessor's stage if that child holds no column of the leaf
  yet, otherwise the predecessor's stage.

The `:free_columns` diagnostic reports how many columns were placed. Without hints
the columns stay singleton stages.
