module BlockOptStructuresMetisExt

using BlockOptStructures: BlockOptStructures, AbstractClustering, HessianComponents
using SparseArrays: SparseMatrixCSC
using Metis: Metis

"""
    MetisPartition(; max_stage_size, alg = :KWAY)

Clustering strategy provided by the Metis extension: start from the connected
components of the Hessian and split every component larger than `max_stage_size`
columns with METIS graph partitioning into `cld(size, max_stage_size)` parts. Useful for
dense coupling or very large stages. The result cuts Hessian entries, so the
block-diagonal partition becomes an approximation
(`is_hessian_block_diagonal(s) == false`).

Get the type with `Base.get_extension(BlockOptStructures, :BlockOptStructuresMetisExt).MetisPartition`.
"""
struct MetisPartition <: AbstractClustering
    max_stage_size::Int
    alg::Symbol
end
MetisPartition(; max_stage_size::Integer, alg::Symbol = :KWAY) = MetisPartition(Int(max_stage_size), alg)

function BlockOptStructures.cluster(m::MetisPartition, A::SparseMatrixCSC{Bool, Int}, isglobal::BitVector)
    labels = BlockOptStructures.cluster(HessianComponents(), A, isglobal)
    nc = maximum(labels; init = 0)
    nc == 0 && return labels
    members = [Int[] for _ in 1:nc]
    for j in eachindex(labels)
        labels[j] == 0 || push!(members[labels[j]], j)
    end
    out = zeros(Int, length(labels))
    next = 0
    for cols in members
        nparts = cld(length(cols), m.max_stage_size)
        if nparts <= 1
            next += 1
            out[cols] .= next
            continue
        end
        parts = Metis.partition(A[cols, cols], nparts; alg = m.alg)
        for (j, part) in zip(cols, parts)
            out[j] = next + Int(part)
        end
        next += nparts
    end
    return out
end

end
