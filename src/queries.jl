# Stage-level queries on an NLPLayout, answered from the tables derived from its trees.

@inline _range(ptr::Vector{Int}, k::Integer) = ptr[k]:(ptr[k + 1] - 1)
@inline _view(v::Vector{Int}, ptr::Vector{Int}, k::Integer) = view(v, _range(ptr, k))

"""
    nstages(s::NLPLayout) -> Int

Number of stages.
"""
nstages(s::NLPLayout) = length(s.tables.parent)

"""
    ncolumns(s::NLPLayout) -> Int

Number of columns (optimization variables).
"""
ncolumns(s::NLPLayout) = s.tables.ncols

"""
    nconstraints(s::NLPLayout) -> Int

Number of constraint rows.
"""
nconstraints(s::NLPLayout) = s.tables.nrows

"""
    nsystems(s::NLPLayout) -> Int

Number of systems. A system is a set of stages connected by continuity rows that
are not system links (see [`is_system_link`](@ref)).
"""
nsystems(s::NLPLayout) = s.tables.nsystems

"""
    stage_columns(s, k)

Columns of stage `k`: its dependent columns followed by its free columns.
"""
stage_columns(s::NLPLayout, k::Integer) = _view(s.tables.cols, s.tables.colptr, k)

"""
    dependent_columns(s, k)

Dependent columns of stage `k`, ordered like [`continuity_rows`](@ref)`(s, k)`:
row `continuity_rows(s, k)[i]` fixes column `dependent_columns(s, k)[i]`.
"""
dependent_columns(s::NLPLayout, k::Integer) = _view(s.tables.deps, s.tables.depptr, k)

"""
    continuity_rows(s, k)

Continuity rows that fix the dependent columns of stage `k` from its parent.
"""
continuity_rows(s::NLPLayout, k::Integer) = _view(s.tables.deprows, s.tables.depptr, k)

"""
    free_columns(s, k)

Free columns of stage `k` in increasing column order.
"""
free_columns(s::NLPLayout, k::Integer) = _view(s.tables.free, s.tables.freeptr, k)

"""
    stage_rows(s, k)

Rows other than continuity rows that belong to stage `k`, in layout order: rows of
kind `:stage`, then `:multistage`, then `:coupling`, each in increasing row order.
"""
stage_rows(s::NLPLayout, k::Integer) = _view(s.tables.rows, s.tables.rowptr, k)

"""
    stage_parent(s, k) -> Int

Parent stage of stage `k`, or `0` for a root.
"""
stage_parent(s::NLPLayout, k::Integer) = s.tables.parent[k]

"""
    stage_children(s, k)

Child stages of stage `k` in causal order.
"""
stage_children(s::NLPLayout, k::Integer) = _view(s.tables.children, s.tables.childptr, k)

"""
    stage_system(s, k) -> Int

System of stage `k`.
"""
stage_system(s::NLPLayout, k::Integer) = s.tables.system[k]

"""
    stage_depth(s, k) -> Int

Depth of stage `k` in its tree (`0` for roots). The depth is the discrete time.
"""
stage_depth(s::NLPLayout, k::Integer) = s.tables.depth[k]

"""
    is_system_link(s, k) -> Bool

Whether the continuity rows into stage `k` start a new system (for example a
`StageLinkage` in Corleone).
"""
is_system_link(s::NLPLayout, k::Integer) = s.tables.link[k]

"""
    stage_timespan(s, k) -> Union{Nothing, NTuple{2, Float64}}

Physical time span `(tmin, tmax)` of the columns of stage `k`, or `nothing` if no
times were given.
"""
function stage_timespan(s::NLPLayout, k::Integer)
    ts = s.tables.timespan
    return ts === nothing ? nothing : ts[k]
end

"""
    column_stage(s, j) -> Int

Stage of column `j`, or `0` for a global column.
"""
column_stage(s::NLPLayout, j::Integer) = s.tables.column_stage[j]

"""
    column_role(s, j) -> Symbol

`:dependent`, `:free` or `:global`.
"""
column_role(s::NLPLayout, j::Integer) = s.tables.column_role[j]

"""
    column_collection(s, j) -> Int

Index into [`collections`](@ref)`(s)` of the collection containing column `j`,
or `0`.
"""
column_collection(s::NLPLayout, j::Integer) = s.tables.column_collection[j]

"""
    row_stage(s, i) -> Int

Stage that row `i` belongs to: the child stage for a continuity row, the latest
stage touched otherwise, and `0` for a global row.
"""
row_stage(s::NLPLayout, i::Integer) = s.tables.row_stage[i]

"""
    row_kind(s, i) -> Symbol

One of `:continuity`, `:stage`, `:multistage`, `:coupling` or `:global`.
"""
row_kind(s::NLPLayout, i::Integer) = s.tables.row_kind[i]

"""
    row_dependent(s, i) -> Int

Column fixed by continuity row `i`, or `0` if `i` is not a continuity row.
"""
row_dependent(s::NLPLayout, i::Integer) = s.tables.row_dependent[i]

"""
    is_copy_row(s, i) -> Bool

Whether continuity row `i` copies a parameter: its dependent column and its only
parent-side column lie in the same non-state collection (for example a segment
created by Corleone's `add_parameter_segments!`).
"""
is_copy_row(s::NLPLayout, i::Integer) = s.tables.copy_rows[i]

"""
    global_columns(s)

Columns that belong to no stage, in increasing order.
"""
global_columns(s::NLPLayout) = s.tables.global_cols

"""
    global_rows(s)

Rows that touch only global columns (or no column at all), in increasing order.
"""
global_rows(s::NLPLayout) = s.tables.global_rowlist

"""
    collections(s) -> Vector{Collection}

All collections. Empty if no parameter tree was given.
"""
collections(s::NLPLayout) = s.tables.collections

"""
    diagnostics(s) -> Vector{Diagnostic}

Every heuristic decision and noteworthy observation of the analysis.
"""
diagnostics(s::NLPLayout) = s.diagnostics

"""
    is_hessian_block_diagonal(s) -> Bool

Whether the Hessian pattern has no entries between columns of different stages.
Entries involving global columns are ignored. Always `true` for the default
clustering; alternative strategies may cut Hessian entries.
"""
is_hessian_block_diagonal(s::NLPLayout) = s.hessian_block_diagonal

function Base.show(io::IO, ::MIME"text/plain", s::NLPLayout)
    print(io, "NLPLayout: ", ncolumns(s), " columns, ", nconstraints(s), " rows, ")
    print(io, nstages(s), " stages in ", nsystems(s), " systems, ")
    print(io, length(global_columns(s)), " global columns, ", count(==(:continuity), s.tables.row_kind), " continuity rows, ")
    print(io, length(collections(s)), " collections")
    nd = length(diagnostics(s))
    nd > 0 && print(io, ", ", nd, " diagnostics")
    return nothing
end
Base.show(io::IO, s::NLPLayout) = show(io, MIME"text/plain"(), s)
