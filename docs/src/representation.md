# Representation

[`analyze`](@ref) returns an [`NLPLayout`](@ref): the structure of the NLP as three
trees of blocks ([`BlockLayout`](@ref)), each over one ordering.

| layout | order | blocks produced by `analyze` |
|---|---|---|
| `variable_layout(s)` | stage-major | `:problem` → `:system` → `:stage` → `:dependent`, `:free`; `:global` |
| `collection_layout(s)` | collection-major | `:problem` → `:collection` (states, controls, parameters); `:uncollected` |
| `constraint_layout(s)` | stage-major | `:problem` → `:system` → `:stage` → `:matching`, `:path`, `:multistage`, `:coupling`; `:global` |

Every block is a contiguous range of positions in its layout's order
([`block_range`](@ref)); [`block_indices`](@ref) gives the original columns or rows.
Blocks carry typed attributes ([`block_attribute`](@ref)) and refer to each other
with [`BlockRef`](@ref)s:

| block | attribute | value |
|---|---|---|
| variable `:stage` | `:parent` | the parent stage (absent for roots) |
| | `:link` | `true` if the stage starts a linked system |
| | `:timespan` | `(tmin, tmax)` if `times` were given |
| | `:rows` | the constraint `:stage` block |
| constraint `:stage` | `:columns` | the variable `:stage` block |
| `:matching` | `:copies` | parameter copy rows |
| `:collection` | `:name`, `:path`, `:kind` | the parameter-tree leaf and its kind |

A variable `:stage` block is one block of the block-diagonal Hessian. Its `:dependent`
block lists the dependent columns in the order of the `:matching` rows, so the
Jacobian block (matching rows × dependent columns) is the identity for rows written
as `x⁺ - φ(parent) = 0`. The `:free` block is always present, possibly empty.

```julia
s = analyze(H, J; continuity_rows, parameters = ps)
V = variable_layout(s)
for b in blocks_of_kind(V, :stage)
    dep, free = block_children(V, b)
    rows = block_attribute(V, b, :rows, BlockRef)
    @show block_indices(V, dep) block_indices(V, free)
end
```

## Extending the layout

The block kinds are open. An algorithm attaches the structure it needs with
[`add_blocks`](@ref) and validates it with a [`check_block`](@ref) method for its own
kind; existing blocks and references stay valid:

```julia
BlockOptStructures.check_block(::Val{:control_part}, nlp, side, b) =
    block_kind(block_layout(nlp, side), block_parent(block_layout(nlp, side), b)) === :free ||
    throw(ArgumentError("a :control_part block lies in a :free block"))

s2 = add_blocks(s, :variables, [BlockSpec(:control_part, :u1, :stage_1_free, 3:4; index = 1)])
```

## Stage queries

The stage-level questions are answered by functions on the layout (from tables
derived from the trees when the layout is built), with original column and row
indices: [`nstages`](@ref), [`stage_columns`](@ref), [`dependent_columns`](@ref),
[`continuity_rows`](@ref), [`free_columns`](@ref), [`stage_rows`](@ref),
[`stage_parent`](@ref), [`stage_children`](@ref), [`stage_system`](@ref),
[`column_stage`](@ref), [`column_role`](@ref), [`row_kind`](@ref) and so on.

## Columns

Every column is either **global** (`column_stage(s, j) == 0`) or belongs to one stage.
Inside a stage, a column is

- `:dependent`: fixed by exactly one continuity row from the parent stage. The
  dependent columns of a stage are ordered like their continuity rows, so the
  Jacobian block (continuity rows × dependent columns) is the identity when the
  rows are written as `x⁺ - φ(parent) = 0`;
- `:free`: everything else (controls, parameters, free initial states).

`column_role(s, j)` returns `:dependent`, `:free` or `:global`.

## Rows

| kind | meaning |
|---|---|
| `:continuity` | fixes one dependent column of a child stage from its parent |
| `:stage` | touches one stage, possibly with global columns |
| `:multistage` | touches several stages that are all related by ancestry in the forest |
| `:coupling` | touches unrelated stages (other branches or systems) |
| `:global` | touches global columns only |

`row_stage(s, r)` is the child stage for continuity rows and the deepest stage
for the other row kinds. `is_copy_row(s, r)` marks the rows of a parameter copy:
a dependent column and its single source column in the same non-state collection.

## Causality and systems

The stages form a forest (`stage_parent`, `stage_children`, `stage_depth`). Stages are
numbered system by system in depth-first order. `stage_system(s, k)` and
`is_system_link(s, k)` give the systems. A system link is a continuity edge found by
detection when hints were given (`link_detected = true`), such as Corleone's
`StageLinkage`.

## Orientation

A continuity row between two stages has to be oriented: which side is the
child? `analyze` applies these rules in order and stops at the first one
that decides:

1. structural counts (one column on one side, several on the other);
2. linearity: with two Jacobian samples, the dependent column has a constant
   coefficient; with one sample, the unit-coefficient rule applies;
3. initial columns (`initial_columns`), which cannot be dependent;
4. a repeated column;
5. collection kinds: the side whose column is tagged as a state is dependent;
6. physical time (`times`);
7. known parents: a stage has at most one parent (applied with propagation);
8. column order. This is the last resort, and it is reported in `diagnostics(s)`.

Detected pairs are accepted in Kruskal order (descending minimum dependent column),
so a periodicity cycle drops the edge into the earliest columns.

## Invariants

Every `NLPLayout` satisfies the following, which the test suite checks on
permuted patterns:

- every dependent column has exactly one continuity row, and that row
  touches only the dependent column, the parent stage and global columns;
- the parent relation is acyclic and has at most one parent per stage;
- the Hessian is block diagonal with respect to the stages, unless
  `is_hessian_block_diagonal(s)` is `false` (approximate clustering);
- `stage_permutation(s)` is a permutation of columns and rows and equals the orders
  of the variable and constraint layouts;
- every block lies inside its parent, siblings do not overlap, and every
  [`check_block`](@ref) method accepts its blocks.

## Hints

| keyword | effect |
|---|---|
| `continuity_rows` | rows known to be continuity rows; contradictions throw with a suggested fix |
| `detect`, `link_detected` | also detect continuity rows; whether detected ones start a new system |
| `equality_rows` or `lcons`/`ucons` | equality rows (candidates for detection) |
| `parameters` | the parameter tree, used for collections (NamedTuple, or ComponentArray with the extension) |
| `collection_kind` | override the kind per collection |
| `initial_columns`, `times` | orientation evidence |
| `jacobian_values` | one matrix or a 2-tuple of samples (see [`jacobian_samples`](@ref)) |
| `global_columns` | `:auto` (heuristic, threshold `global_threshold = 0.9`), `:none`, or indices |
| `clustering` | see [Clustering](@ref) |
