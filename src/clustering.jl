"""
    AbstractClustering

Supertype of stage-detection strategies. A strategy groups the columns of the
Hessian of the Lagrangian into stages.

# Contract

A strategy `S <: AbstractClustering` implements

    cluster(strategy::S, A::SparseMatrixCSC{Bool, Int}, isglobal::BitVector) -> Vector{Int}

  - `A` is the symmetric adjacency of the Hessian pattern without diagonal: `A[i, j]`
    is `true` iff the Hessian may couple columns `i ≠ j`.
  - `isglobal[j]` marks global columns, which belong to no stage.
  - The result has one label per column. Every global column gets label `0`. Every
    other column gets a positive label; columns with equal labels form one stage.
    A strategy may label further columns `0` to declare them global.
  - Labels need not be contiguous; [`analyze`](@ref) renumbers them.
  - The result must be deterministic.

A strategy may cut Hessian entries between stages (for example graph partitioning of a
dense stage). Everything after clustering then still works, but the block-diagonal
Hessian partition is an approximation; [`is_hessian_block_diagonal`](@ref) reports this.

Optionally implement `detects_globals(strategy)::Bool` (default `true`) to tell
[`analyze`](@ref) whether `global_columns = :auto` should run the global-column
heuristic before clustering.
"""
abstract type AbstractClustering end

"""
    cluster(strategy::AbstractClustering, A, isglobal) -> Vector{Int}

Assign each column to a stage label. See [`AbstractClustering`](@ref) for the contract.
"""
function cluster end

"""
    detects_globals(strategy::AbstractClustering) -> Bool

Whether `global_columns = :auto` runs the global-column heuristic for `strategy`.
"""
detects_globals(::AbstractClustering) = true

"""
    HessianComponents()

Default strategy: the connected components of the Hessian graph after removing
global columns. Exact: the Hessian is block diagonal with respect to the result.
"""
struct HessianComponents <: AbstractClustering end

cluster(::HessianComponents, A::SparseMatrixCSC{Bool, Int}, isglobal::BitVector) =
    first(connected_components(A, isglobal))

"""
    GivenStages(assignment::AbstractVector{<:Integer})

User-supplied stages: `assignment[j]` is the stage label of column `j`, `0` marks a
global column. Does not run the global-column heuristic.
"""
struct GivenStages <: AbstractClustering
    assignment::Vector{Int}
end
GivenStages(a::AbstractVector{<:Integer}) = GivenStages(Vector{Int}(a))

detects_globals(::GivenStages) = false

function cluster(g::GivenStages, A::SparseMatrixCSC{Bool, Int}, isglobal::BitVector)
    length(g.assignment) == size(A, 2) ||
        throw(DimensionMismatch("GivenStages has $(length(g.assignment)) labels for $(size(A, 2)) columns."))
    labels = copy(g.assignment)
    @inbounds for j in eachindex(labels)
        isglobal[j] && (labels[j] = 0)
    end
    return labels
end

"""
    detect_global_columns(A::SparseMatrixCSC{Bool, Int}; threshold = 0.9, candidates = nothing) -> BitVector

Heuristic for global columns (variables coupled to all stages, such as parameters
that are not segmented per interval):

 1. Candidates are columns with Hessian degree `≥ threshold * (n - 1)`, plus the
    columns marked in `candidates` ([`analyze`](@ref) passes the scalar non-state
    leaves of the parameter tree: a shared parameter entering linearly has a sparse
    Hessian row).
 2. Remove the candidates and compute the connected components of the rest.
 3. Put back every candidate that touches fewer than two components.
 4. Keep the removal only if at least two components (stages) remain.

Single-stage problems are therefore never changed.
"""
function detect_global_columns(
        A::SparseMatrixCSC{Bool, Int}; threshold::Real = 0.9,
        candidates::Union{Nothing, BitVector} = nothing
    )
    n = size(A, 2)
    isglobal = falses(n)
    n <= 2 && return isglobal
    cp, rv = getcolptr(A), rowvals(A)
    limit = threshold * (n - 1)
    @inbounds for j in 1:n
        isglobal[j] = (cp[j + 1] - cp[j]) >= limit || (candidates !== nothing && candidates[j])
    end
    any(isglobal) || return isglobal
    labels, _ = connected_components(A, isglobal)
    stamp = zeros(Int, n)
    putback = false
    @inbounds for j in 1:n
        isglobal[j] || continue
        touched = 0
        for p in cp[j]:(cp[j + 1] - 1)
            l = labels[rv[p]]
            if l != 0 && stamp[l] != j
                stamp[l] = j
                touched += 1
                touched >= 2 && break
            end
        end
        if touched < 2
            isglobal[j] = false
            putback = true
        end
    end
    any(isglobal) || return isglobal
    _, nc = putback ? connected_components(A, isglobal) : (labels, maximum(labels))
    nc >= 2 || fill!(isglobal, false)
    return isglobal
end
