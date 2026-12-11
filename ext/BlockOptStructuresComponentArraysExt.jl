module BlockOptStructuresComponentArraysExt

using BlockOptStructures: BlockOptStructures, ParameterLeaf
using ComponentArrays: ComponentArrays, ComponentVector, Axis, ViewAxis, getaxes, indexmap, viewindex

"""
    parameter_leaves(ca::ComponentVector)

Collections from the axes of a `ComponentVector`: every non-empty leaf of the axis tree
with its columns in `getdata(ca)`.
"""
function BlockOptStructures.parameter_leaves(ca::ComponentVector)
    leaves = ParameterLeaf[]
    walk!(leaves, only(getaxes(ca)), Symbol[], 0)
    return leaves
end

function walk!(leaves, ax::Axis, path::Vector{Symbol}, offset::Int)
    for (k, v) in pairs(indexmap(ax))
        leaf!(leaves, v, push!(copy(path), k), offset)
    end
    return nothing
end

leaf!(leaves, i::Integer, path, offset) = (push!(leaves, ParameterLeaf(path, (offset + i):(offset + i))); nothing)
function leaf!(leaves, r::AbstractUnitRange, path, offset)
    isempty(r) || push!(leaves, ParameterLeaf(path, (offset + first(r)):(offset + last(r))))
    return nothing
end
function leaf!(leaves, v::ViewAxis, path, offset)
    r = viewindex(v)
    inner = v.ax
    if inner isa Axis
        walk!(leaves, inner, path, offset + first(r) - 1)
    else
        leaf!(leaves, r, path, offset)
    end
    return nothing
end

end
