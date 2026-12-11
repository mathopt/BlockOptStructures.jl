# Ground-truth comparison and structural invariants on permuted patterns.

using BlockOptStructures, SparseArrays, Test

"""
    truth_mismatches(s, g) -> Vector{String}

Compare a `NLPLayout` with the ground truth of `lifted_nlp`. Empty if equal.
"""
function truth_mismatches(s::NLPLayout, g)
    errs = String[]
    n = g.n
    ours2truth = Dict{Int, Int}()
    truth2ours = Dict{Int, Int}()
    for c in 1:n
        ts, os = g.stage[c], column_stage(s, c)
        if ts == 0
            os == 0 || push!(errs, "column $c should be global")
            continue
        end
        os == 0 && (push!(errs, "column $c should be in a stage"); continue)
        if get!(ours2truth, os, ts) != ts || get!(truth2ours, ts, os) != os
            push!(errs, "column $c: stage partition differs")
        end
    end
    isempty(errs) || return errs
    for (os, ts) in ours2truth
        tp = g.parents[ts]
        op = stage_parent(s, os)
        expect = tp == 0 ? 0 : get(truth2ours, tp, -1)
        op == expect || push!(errs, "stage $os (truth $ts): parent $op, expected $expect")
        stage_depth(s, os) == g.depth[ts] || push!(errs, "stage $os: depth $(stage_depth(s, os)), expected $(g.depth[ts])")
    end
    for r in 1:g.m
        row_dependent(s, r) == g.dep[r] || push!(errs, "row $r: dependent $(row_dependent(s, r)), expected $(g.dep[r])")
        row_kind(s, r) == g.kind[r] || push!(errs, "row $r: kind $(row_kind(s, r)), expected $(g.kind[r])")
        exp_stage = g.rowstage[r] == 0 ? 0 : truth2ours[g.rowstage[r]]
        row_stage(s, r) == exp_stage || push!(errs, "row $r: stage $(row_stage(s, r)), expected $exp_stage")
    end
    return errs
end

"""
    invariant_mismatches(s, H, J; values = nothing) -> Vector{String}

Check the structure directly on the permuted patterns:

  - the Hessian is block diagonal with the reported blocks (ignoring global columns);
  - each continuity block touches only the parent stage, global columns and the child's
    dependent block, and row `t` of the block touches dependent column `t` and no other
    dependent column (with values: an identity block up to a nonzero diagonal);
  - the permutation helpers round-trip exactly.
"""
function invariant_mismatches(s::NLPLayout, H, J; values = nothing)
    errs = String[]
    P = stage_permutation(s)
    n, m = ncolumns(s), nconstraints(s)
    S = nstages(s)
    b = hessian_blocks(P)
    blockof = zeros(Int, n)
    for k in eachindex(P.colblocks), i in b[k]:(b[k + 1] - 1)
        blockof[i] = k
    end
    gblock = P.has_global_block ? length(P.colblocks) : 0
    Hp = sparse(H)[P.colperm, P.colperm]
    if is_hessian_block_diagonal(s)
        rv = rowvals(Hp)
        for j in 1:n, p in nzrange(Hp, j)
            i = rv[p]
            bi, bj = blockof[i], blockof[j]
            (bi == gblock || bj == gblock) && continue
            bi == bj || (push!(errs, "Hessian entry ($i, $j) crosses blocks $bi and $bj"); break)
        end
    end
    Jp = permutedims(sparse(J)[P.rowperm, P.colperm])   # column t = permuted row t
    Vp = values === nothing ? nothing : permutedims(sparse(values)[P.rowperm, P.colperm])
    rowstart = 1
    for k in 1:S
        nd = P.ndependent[k]
        par = stage_parent(s, k)
        for t in 1:P.ncontinuity[k]
            r = rowstart + t - 1
            sawdep = false
            for p in nzrange(Jp, r)
                c = rowvals(Jp)[p]
                bc = blockof[c]
                if bc == k
                    local_pos = c - b[k] + 1
                    if local_pos == t
                        sawdep = true
                        Vp === nothing || abs(Vp[c, r]) > 0 || push!(errs, "stage $k: zero diagonal in continuity block")
                    else
                        push!(errs, "stage $k: continuity row $t touches column $local_pos of its own stage")
                    end
                elseif bc != par && bc != gblock
                    push!(errs, "stage $k: continuity row $t touches block $bc, parent is $par")
                end
            end
            sawdep || push!(errs, "stage $k: continuity row $t misses its dependent column")
        end
        rowstart += P.rowblocks[k]
    end
    x = randn(n)
    y = randn(m)
    unpermute_columns(permute_columns(x, P), P) == x || push!(errs, "column round trip failed")
    unpermute_rows(permute_rows(y, P), P) == y || push!(errs, "row round trip failed")
    permute_columns(unpermute_columns(x, P), P) == x || push!(errs, "column inverse round trip failed")
    P.colperm[P.invcolperm] == 1:n || push!(errs, "invcolperm is not the inverse")
    P.rowperm[P.invrowperm] == 1:m || push!(errs, "invrowperm is not the inverse")
    return errs
end
