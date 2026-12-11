"""
    Collection

A group of columns that represent one quantity, for example one control over all
intervals or one state over all shooting nodes. Collections partition columns by
quantity, orthogonal to the partition into stages.

# Fields

  - `name::String`: the leaf path joined by `.`, with a trailing `ps` dropped.
  - `path::Vector{Symbol}`: the leaf path in the parameter tree.
  - `kind::Symbol`: `:state`, `:control`, `:parameter` or `:unknown`.
  - `columns::Vector{Int}`: the columns in time order (stage depth, then column index).
"""
struct Collection
    name::String
    path::Vector{Symbol}
    kind::Symbol
    columns::Vector{Int}
end

Base.:(==)(a::Collection, b::Collection) =
    a.name == b.name && a.path == b.path && a.kind == b.kind && a.columns == b.columns

"""
    Diagnostic

A record of one heuristic or noteworthy decision made by [`analyze`](@ref).
`rule` names the rule (for example `:column_order` or `:fallback`), `message`
explains the decision in words.
"""
struct Diagnostic
    rule::Symbol
    message::String
end
