"""
    StagePermutation

Stage-major ordering of columns and rows.

  - `colperm[i]` is the original column at position `i`; `invcolperm` is its inverse.
  - `rowperm[i]` is the original row at position `i`; `invrowperm` is its inverse.
  - `colblocks[k]`, `rowblocks[k]`: sizes of the column and row blocks. Block `k ≤
    nstages` is stage `k`: its dependent columns, then its free columns; its continuity
    rows (`ncontinuity[k]` of them, row `i` fixing dependent column `i`), then its other
    rows. If `has_global_block`, a last block holds the global columns and global rows.
"""
struct StagePermutation
    colperm::Vector{Int}
    invcolperm::Vector{Int}
    rowperm::Vector{Int}
    invrowperm::Vector{Int}
    colblocks::Vector{Int}
    rowblocks::Vector{Int}
    ndependent::Vector{Int}
    ncontinuity::Vector{Int}
    has_global_block::Bool
end

"""
    stage_permutation(s::NLPLayout) -> StagePermutation

The stage-major permutation of columns and rows with block sizes. See
[`StagePermutation`](@ref).
"""
function stage_permutation(s::NLPLayout)
    S = nstages(s)
    gc, gr = global_columns(s), global_rows(s)
    hasg = !isempty(gc) || !isempty(gr)
    nb = S + hasg
    colperm = Vector{Int}(undef, ncolumns(s))
    rowperm = Vector{Int}(undef, nconstraints(s))
    colblocks = zeros(Int, nb)
    rowblocks = zeros(Int, nb)
    ndep = zeros(Int, nb)
    ncont = zeros(Int, nb)
    c = r = 0
    for k in 1:S
        for j in stage_columns(s, k)
            colperm[c += 1] = j
        end
        for i in continuity_rows(s, k)
            rowperm[r += 1] = i
        end
        for i in stage_rows(s, k)
            rowperm[r += 1] = i
        end
        colblocks[k] = length(stage_columns(s, k))
        ndep[k] = ncont[k] = length(continuity_rows(s, k))
        rowblocks[k] = ncont[k] + length(stage_rows(s, k))
    end
    if hasg
        for j in gc
            colperm[c += 1] = j
        end
        for i in gr
            rowperm[r += 1] = i
        end
        colblocks[nb] = length(gc)
        rowblocks[nb] = length(gr)
    end
    return StagePermutation(colperm, invperm(colperm), rowperm, invperm(rowperm), colblocks, rowblocks, ndep, ncont, hasg)
end

"""
    hessian_blocks(s::NLPLayout) -> Vector{Int}

Block boundaries of the block-diagonal Hessian partition in stage-major order
([`stage_permutation`](@ref)): block `k` covers positions `b[k]:b[k+1]-1`. Global
columns form a last block. Use it for block quasi-Newton updates.
"""
hessian_blocks(s::NLPLayout) = hessian_blocks(stage_permutation(s))
function hessian_blocks(P::StagePermutation)
    b = Vector{Int}(undef, length(P.colblocks) + 1)
    b[1] = 1
    for k in eachindex(P.colblocks)
        b[k + 1] = b[k] + P.colblocks[k]
    end
    return b
end

"""
    permute_columns!(y, x, P::StagePermutation)

`y .= x[P.colperm]`: a vector in original column order to stage-major order.
"""
function permute_columns!(y::AbstractVector, x::AbstractVector, P::StagePermutation)
    p = P.colperm
    @inbounds for i in eachindex(p)
        y[i] = x[p[i]]
    end
    return y
end

"""
    unpermute_columns!(x, y, P::StagePermutation)

`x[P.colperm] .= y`: a vector in stage-major order back to original column order.
"""
function unpermute_columns!(x::AbstractVector, y::AbstractVector, P::StagePermutation)
    p = P.colperm
    @inbounds for i in eachindex(p)
        x[p[i]] = y[i]
    end
    return x
end

"""
    permute_rows!(y, x, P::StagePermutation)

`y .= x[P.rowperm]` for constraint values, bounds and multipliers.
"""
function permute_rows!(y::AbstractVector, x::AbstractVector, P::StagePermutation)
    p = P.rowperm
    @inbounds for i in eachindex(p)
        y[i] = x[p[i]]
    end
    return y
end

"""
    unpermute_rows!(x, y, P::StagePermutation)

`x[P.rowperm] .= y`: constraint values or multipliers back to original row order.
"""
function unpermute_rows!(x::AbstractVector, y::AbstractVector, P::StagePermutation)
    p = P.rowperm
    @inbounds for i in eachindex(p)
        x[p[i]] = y[i]
    end
    return x
end

"""
    permute_columns(x, P) -> Vector

Allocating version of [`permute_columns!`](@ref).
"""
permute_columns(x::AbstractVector, P::StagePermutation) = permute_columns!(similar(x, length(P.colperm)), x, P)

"""
    unpermute_columns(y, P) -> Vector

Allocating version of [`unpermute_columns!`](@ref). Maps solver solutions back.
"""
unpermute_columns(y::AbstractVector, P::StagePermutation) = unpermute_columns!(similar(y, length(P.colperm)), y, P)

"""
    permute_rows(x, P) -> Vector

Allocating version of [`permute_rows!`](@ref).
"""
permute_rows(x::AbstractVector, P::StagePermutation) = permute_rows!(similar(x, length(P.rowperm)), x, P)

"""
    unpermute_rows(y, P) -> Vector

Allocating version of [`unpermute_rows!`](@ref). Maps solver multipliers back.
"""
unpermute_rows(y::AbstractVector, P::StagePermutation) = unpermute_rows!(similar(y, length(P.rowperm)), y, P)
