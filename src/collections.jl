# Parameter trees -> collections.

"""
    ParameterLeaf

One numeric leaf of a parameter tree: its path and its packed columns.
"""
struct ParameterLeaf
    path::Vector{Symbol}
    columns::UnitRange{Int}
end

"""
    parameter_leaves(ps) -> Vector{ParameterLeaf}

Walk a parameter tree and return its non-empty numeric leaves with the columns they
occupy in the packed optimization vector. The packing matches
`getdata(ComponentArray(ps))`: fields are visited in order, a number takes one column
and an array of numbers takes `length` columns. Empty leaves are skipped but keep the
packing intact.

The core supports nested `NamedTuple`s; the ComponentArrays extension adds
`ComponentArray`s.
"""
function parameter_leaves(ps)
    leaves = ParameterLeaf[]
    _walk!(leaves, ps, Symbol[], Ref(1))
    return leaves
end

function _walk!(leaves, x::NamedTuple, path::Vector{Symbol}, next::Base.RefValue{Int})
    for k in keys(x)
        _walk!(leaves, getfield(x, k), push!(copy(path), k), next)
    end
    return nothing
end

function _walk!(leaves, x::Number, path::Vector{Symbol}, next::Base.RefValue{Int})
    push!(leaves, ParameterLeaf(path, next[]:next[]))
    next[] += 1
    return nothing
end

function _walk!(leaves, x::AbstractArray{<:Number}, path::Vector{Symbol}, next::Base.RefValue{Int})
    len = length(x)
    len == 0 && return nothing
    push!(leaves, ParameterLeaf(path, next[]:(next[] + len - 1)))
    next[] += len
    return nothing
end

_walk!(leaves, x::AbstractArray, path::Vector{Symbol}, next::Base.RefValue{Int}) =
    isempty(x) ? nothing : throw(ArgumentError("Unsupported parameter leaf at $(join(path, '.')): arrays must hold numbers."))

_walk!(leaves, x, path::Vector{Symbol}, next::Base.RefValue{Int}) =
    throw(ArgumentError("Unsupported parameter leaf of type $(typeof(x)) at $(join(path, '.')). Use nested NamedTuples of numbers and numeric arrays, or load ComponentArrays for a ComponentArray."))

"""
    collection_name(path::AbstractVector{Symbol}) -> String

Name of a collection: the leaf path joined by `.`, with a trailing `:ps` dropped.
"""
function collection_name(path::AbstractVector{Symbol})
    stop = !isempty(path) && last(path) === :ps ? length(path) - 1 : length(path)
    return join(view(path, 1:stop), '.')
end

"""
    default_collection_tag(path) -> Symbol

Tree-based kind of a collection: `:state` if the path passes through a field named
`initialcondition` or `initialconditions` (Corleone's convention) or the leaf is named
`u0` (SciML's name for an initial state, used by Corleone's `StageLinkage`), `:unknown`
otherwise. Unknown kinds are resolved structurally by [`analyze`](@ref).
"""
function default_collection_tag(path::AbstractVector{Symbol})
    for p in path
        (p === :initialcondition || p === :initialconditions) && return :state
    end
    stop = !isempty(path) && last(path) === :ps ? length(path) - 1 : length(path)
    stop >= 1 && path[stop] === :u0 && return :state
    return :unknown
end

"""
    merge_collections(s::NLPLayout, source::AbstractString, targets::AbstractVector{<:AbstractString}; kind = nothing) -> NLPLayout

Distribute the columns of collection `source` element-wise over the collections
`targets`: element `i` of the `source` leaf (its `i`-th column in packed order) is
prepended to collection `targets[i]`. A target that does not exist is created with
kind `kind` (default: the kind of `source`). `source` is removed.

Use it for Corleone's `StageLinkage`: the linkage `u0` holds the initial state of the
next phase, and `merge_collections(s, "stage_2.u0", ["stage_3.initialcondition...u₁", ...]; kind = :state)`
reproduces the collections of Corleone PR #216. The state order of the next phase is
not part of the parameter tree, so the caller must supply `targets`.

The collection layout is rebuilt; blocks added to it with [`add_blocks`](@ref) are
dropped. The variable and constraint layouts are kept.
"""
function merge_collections(
        s::NLPLayout, source::AbstractString, targets::AbstractVector{<:AbstractString};
        kind::Union{Nothing, Symbol} = nothing
    )
    colls = copy(collections(s))
    isrc = findfirst(c -> c.name == source, colls)
    isrc === nothing && throw(ArgumentError("No collection named $source."))
    src = colls[isrc]
    length(targets) == length(src.columns) ||
        throw(DimensionMismatch("Collection $source has $(length(src.columns)) columns but $(length(targets)) targets were given."))
    # element order of the source leaf (leaves are ascending column ranges; the
    # collection itself lists its columns in time order)
    elements = sort(src.columns)
    for (i, t) in enumerate(targets)
        it = findfirst(c -> c.name == t, colls)
        if it === nothing
            push!(colls, Collection(String(t), Symbol.(split(t, '.')), something(kind, src.kind), [elements[i]]))
        else
            c = colls[it]
            colls[it] = Collection(c.name, c.path, c.kind, vcat(elements[i], c.columns))
        end
    end
    deleteat!(colls, isrc)
    return NLPLayout(
        s.variables, _collection_layout(ncolumns(s), colls), s.constraints;
        hessian_block_diagonal = s.hessian_block_diagonal, diagnostics = copy(s.diagnostics)
    )
end
