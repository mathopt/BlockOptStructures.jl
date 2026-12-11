# The structure analysis: clustering -> orientation -> causality -> classification.

# ---------------------------------------------------------------------------
# Input normalization

function _rowmask(rows, m::Int, what::String)
    mask = falses(m)
    rows === nothing && return mask
    if rows isa AbstractVector{Bool}
        length(rows) == m || throw(DimensionMismatch("$what has length $(length(rows)), expected $m."))
        mask .= rows
        return mask
    end
    for r in rows
        1 <= r <= m || throw(ArgumentError("$what contains index $r outside 1:$m."))
        mask[r] = true
    end
    return mask
end

function _equality_mask(equality_rows, lcons, ucons, m::Int)
    equality_rows === nothing || return _rowmask(equality_rows, m, "equality_rows")
    if lcons !== nothing && ucons !== nothing
        length(lcons) == length(ucons) == m ||
            throw(DimensionMismatch("lcons and ucons must have one entry per row ($m)."))
        mask = falses(m)
        for (i, (l, u)) in enumerate(zip(lcons, ucons))
            mask[i] = l == u
        end
        return mask
    end
    return trues(m)
end

function _times(times, n::Int)::Union{Nothing, Vector{Float64}}
    times === nothing && return nothing
    length(times) == n || throw(DimensionMismatch("times has length $(length(times)), expected $n."))
    return Vector{Float64}(times)
end

# Jacobian values stored row-major (column r of each matrix lists the values of row r).
function _samples(values, m::Int, n::Int)::Vector{SparseMatrixCSC{Float64, Int}}
    values === nothing && return SparseMatrixCSC{Float64, Int}[]
    list = values isa AbstractMatrix ? (values,) : values
    out = SparseMatrixCSC{Float64, Int}[]
    for V in list
        size(V) == (m, n) || throw(DimensionMismatch("Jacobian values have size $(size(V)), expected $((m, n))."))
        push!(out, SparseMatrixCSC{Float64, Int}(permutedims(sparse(Float64.(V)))))
    end
    length(out) <= 2 || throw(ArgumentError("Pass one or two Jacobian samples."))
    return out
end

@inline function _value(V::SparseMatrixCSC{Float64, Int}, r::Int, c::Int)
    rv = rowvals(V)
    lo, hi = getcolptr(V)[r], getcolptr(V)[r + 1] - 1
    @inbounds while lo <= hi
        mid = (lo + hi) >>> 1
        x = rv[mid]
        x == c && return nonzeros(V)[mid]
        x < c ? (lo = mid + 1) : (hi = mid - 1)
    end
    return 0.0
end

function _globals(global_columns, A, clustering, threshold, leaves, tags)::BitVector
    n = size(A, 2)
    if global_columns === :auto || global_columns === :detect
        global_columns === :auto && !detects_globals(clustering) && return falses(n)
        # scalar leaves of the parameter tree that are not states: shared parameters
        scalars = falses(n)
        for (leaf, tag) in zip(leaves, tags)
            length(leaf.columns) == 1 && tag !== :state && (scalars[first(leaf.columns)] = true)
        end
        return detect_global_columns(A; threshold, candidates = scalars)
    elseif global_columns === :none || global_columns === nothing
        return falses(n)
    elseif global_columns isa AbstractVector
        return _rowmask(global_columns, n, "global_columns")
    end
    throw(ArgumentError("global_columns must be :auto, :detect, :none or a vector of columns."))
end

# ---------------------------------------------------------------------------
# Candidate continuity rows and stage pairs

struct _Candidates
    row::Vector{Int}
    a::Vector{Int}        # smaller stage id
    b::Vector{Int}        # larger stage id
    na::Vector{Int}       # number of columns of the row in stage a
    nb::Vector{Int}
    sa::Vector{Int}       # the single column in stage a (0 if na != 1)
    sb::Vector{Int}
    pair::Vector{Int}
end
_Candidates() = _Candidates(Int[], Int[], Int[], Int[], Int[], Int[], Int[], Int[])

struct _Pairs
    a::Vector{Int}
    b::Vector{Int}
    hinted::BitVector
    ptr::Vector{Int}       # CSR into candidate indices
    list::Vector{Int}
    dir::Vector{Int}       # +1: a is the parent, -1: b is the parent, 0: undecided
    rule::Vector{Symbol}
    state::Vector{Int}     # 0 pending, 1 accepted, 2 dropped
end

struct _Context
    ncols::Int
    nrows::Int
    nstages::Int
    colstage::Vector{Int}
    initial::BitVector
    has_initial::BitVector
    statecol::BitVector
    stmin::Vector{Float64}
    samples::Vector{SparseMatrixCSC{Float64, Int}}
    tol::Float64
    # mutable state
    parent::Vector{Int}
    uf::UnionFind
    isdep::BitVector
    rowdep::Vector{Int}
    rowsrc::Vector{Int}
    link::BitVector
    sptr::Vector{Int}
    scol::Vector{Int}
    diags::Vector{Diagnostic}
end

function _stage_desc(ctx::_Context, s::Int)
    cols = view(ctx.scol, _range(ctx.sptr, s))
    shown = join(first(cols, 4), ", ")
    return length(cols) > 4 ? "the stage with columns [$shown, …]" : "the stage with columns [$shown]"
end

function _islinear(ctx::_Context, r::Int, c::Int)
    S = ctx.samples
    v0 = _value(S[1], r, c)
    if length(S) >= 2
        v1 = _value(S[2], r, c)
        return v0 != 0 && abs(v0 - v1) <= ctx.tol * (1 + abs(v0))
    end
    return abs(abs(v0) - 1) <= ctx.tol
end

# Try to accept the continuity rows of pair `p` with orientation `dir`.
# Returns `nothing` on success or an explanation of the failure.
function _try_accept!(ctx::_Context, cand::_Candidates, pairs::_Pairs, p::Int, dir::Int, hinted::Bool, islink::Bool)
    a, b = pairs.a[p], pairs.b[p]
    par, child = dir > 0 ? (a, b) : (b, a)
    rows = view(pairs.list, _range(pairs.ptr, p))
    rowlist() = join((cand.row[k] for k in rows), ", ")
    if ctx.parent[child] != 0
        return "Continuity rows [$(rowlist())] would give $(_stage_desc(ctx, child)) a second parent ($(_stage_desc(ctx, par))). " *
            "A stage has at most one parent." *
            (hinted ? " If a variable is shared by several stages (for example an unsegmented parameter), segment it per interval (Corleone: add_parameter_segments!) or declare it global via global_columns." : "")
    end
    if ctx.has_initial[child]
        return "Continuity rows [$(rowlist())] would make $(_stage_desc(ctx, child)) a child, but it contains initial-value columns and is therefore a root. " *
            (hinted ? "Remove those columns from initial_columns or the rows from continuity_rows." : "")
    end
    if find_root!(ctx.uf, par) == find_root!(ctx.uf, child)
        return "Continuity rows [$(rowlist())] from $(_stage_desc(ctx, par)) to $(_stage_desc(ctx, child)) would create a cycle in the stage tree. " *
            (hinted ? "Rows that close a loop (for example periodicity x(T) = x(0)) are ordinary constraints; remove them from continuity_rows." : "")
    end
    good = 0
    first_err = ""
    for k in rows
        r = cand.row[k]
        dep = child == b ? cand.sb[k] : cand.sa[k]
        src = child == b ? cand.sa[k] : cand.sb[k]
        err = ""
        if dep == 0
            err = "Row $r has several columns in the child stage; a continuity row fixes exactly one column."
        elseif ctx.isdep[dep]
            err = "Column $dep is fixed by two continuity rows (row $r and row $(findfirst(==(dep), ctx.rowdep))). Keep one of them as a continuity row."
        elseif ctx.initial[dep]
            err = "Row $r would fix initial-value column $dep. Initial columns are never dependent."
        elseif !isempty(ctx.samples)
            v0 = _value(ctx.samples[1], r, dep)
            if abs(v0) <= ctx.tol
                err = "Dependent column $dep enters continuity row $r with a zero coefficient; it cannot be eliminated."
            elseif length(ctx.samples) >= 2 && !_islinear(ctx, r, dep)
                err = "Dependent column $dep enters continuity row $r nonlinearly; condensing requires a linear dependent variable."
            end
        end
        if isempty(err)
            ctx.isdep[dep] = true
            ctx.rowdep[r] = dep
            ctx.rowsrc[r] = src
            good += 1
        else
            hinted && (_rollback!(ctx, cand, rows); return err)
            isempty(first_err) && (first_err = err)
            push!(ctx.diags, Diagnostic(:fallback, "Detected continuity row $r falls back to an ordinary constraint: " * err))
        end
    end
    good == 0 && return isempty(first_err) ? "No valid continuity row." : first_err
    ctx.parent[child] = par
    unite!(ctx.uf, par, child)
    ctx.link[child] = islink
    pairs.dir[p] = dir
    pairs.state[p] = 1
    return nothing
end

function _rollback!(ctx::_Context, cand::_Candidates, rows)
    for k in rows
        r = cand.row[k]
        dep = ctx.rowdep[r]
        dep == 0 && continue
        ctx.isdep[dep] = false
        ctx.rowdep[r] = 0
        ctx.rowsrc[r] = 0
    end
    return nothing
end

function _fail!(ctx::_Context, pairs::_Pairs, p::Int, err::String, hinted::Bool)
    hinted && throw(ArgumentError(err))
    pairs.state[p] = 2
    push!(ctx.diags, Diagnostic(:fallback, "Detected rows between two stages fall back to ordinary constraints: " * err))
    return nothing
end

# Local evidence for a pair whose rows each have one column per side.
function _evidence(ctx::_Context, cand::_Candidates, pairs::_Pairs, p::Int, counts::Vector{Int})
    rows = view(pairs.list, _range(pairs.ptr, p))
    a, b = pairs.a[p], pairs.b[p]
    # 1. linearity
    if !isempty(ctx.samples)
        vote = 0
        conflict = false
        for k in rows
            r = cand.row[k]
            la, lb = _islinear(ctx, r, cand.sa[k]), _islinear(ctx, r, cand.sb[k])
            d = lb && !la ? 1 : (la && !lb ? -1 : 0)
            d == 0 && continue
            vote == 0 ? (vote = d) : (vote != d && (conflict = true))
        end
        !conflict && vote != 0 && return vote, :linearity
    end
    # 2. initial columns: stages with initial columns are roots
    ia = ctx.has_initial[a]
    ib = ctx.has_initial[b]
    for k in rows
        ia |= ctx.initial[cand.sa[k]]
        ib |= ctx.initial[cand.sb[k]]
    end
    ia != ib && return (ia ? 1 : -1), :initial_columns
    # 3. a column repeated in several rows cannot be dependent
    ra = rb = false
    for k in rows
        counts[cand.sa[k]] += 1
        counts[cand.sb[k]] += 1
    end
    for k in rows
        ra |= counts[cand.sa[k]] >= 2
        rb |= counts[cand.sb[k]] >= 2
    end
    for k in rows
        counts[cand.sa[k]] = 0
        counts[cand.sb[k]] = 0
    end
    ra != rb && return (ra ? 1 : -1), :repeated_column
    # 4. state collections hold the dependent side
    sa = sb = false
    for k in rows
        sa |= ctx.statecol[cand.sa[k]]
        sb |= ctx.statecol[cand.sb[k]]
    end
    sa != sb && return (sb ? 1 : -1), :collection_kind
    # 5. physical time
    ta, tb = ctx.stmin[a], ctx.stmin[b]
    if isfinite(ta) && isfinite(tb) && ta != tb
        return (ta < tb ? 1 : -1), :time
    end
    return 0, :none
end

function _column_order(cand::_Candidates, pairs::_Pairs, p::Int)
    vote = 0
    for k in view(pairs.list, _range(pairs.ptr, p))
        vote += cand.sb[k] > cand.sa[k] ? 1 : -1
    end
    return vote >= 0 ? 1 : -1
end

# Orientation of undecided pairs by propagation of known parents, then column order.
function _resolve_ambiguous!(ctx::_Context, cand::_Candidates, pairs::_Pairs, pids::Vector{Int}, hinted::Bool, islink::Bool)
    isempty(pids) && return nothing
    S = ctx.nstages
    # incidence stage -> pairs
    deg = zeros(Int, S + 1)
    for p in pids
        deg[pairs.a[p] + 1] += 1
        deg[pairs.b[p] + 1] += 1
    end
    deg[1] = 1
    for s in 1:S
        deg[s + 1] += deg[s]
    end
    inc = Vector{Int}(undef, deg[S + 1] - 1)
    fillp = copy(deg)
    for p in pids
        inc[fillp[pairs.a[p]]] = p
        fillp[pairs.a[p]] += 1
        inc[fillp[pairs.b[p]]] = p
        fillp[pairs.b[p]] += 1
    end
    queue = Int[]
    for s in 1:S
        (ctx.parent[s] != 0 || ctx.has_initial[s]) && deg[s + 1] > deg[s] && push!(queue, s)
    end
    nknown = 0
    ncolorder = 0
    next = 1
    while true
        while !isempty(queue)
            s = popfirst!(queue)
            for q in view(inc, deg[s]:(deg[s + 1] - 1))
                pairs.state[q] == 0 || continue
                other = pairs.a[q] == s ? pairs.b[q] : pairs.a[q]
                if ctx.parent[s] != 0 || ctx.has_initial[s]
                    dir = pairs.a[q] == s ? 1 : -1
                    err = _try_accept!(ctx, cand, pairs, q, dir, hinted, islink)
                    if err === nothing
                        pairs.rule[q] = :known_parents
                        nknown += 1
                        push!(queue, other)
                    else
                        _fail!(ctx, pairs, q, err, hinted)
                    end
                end
            end
        end
        while next <= length(pids) && pairs.state[pids[next]] != 0
            next += 1
        end
        next > length(pids) && break
        q = pids[next]
        dir = _column_order(cand, pairs, q)
        err = _try_accept!(ctx, cand, pairs, q, dir, hinted, islink)
        if err === nothing
            pairs.rule[q] = :column_order
            ncolorder += 1
            child = dir > 0 ? pairs.b[q] : pairs.a[q]
            push!(ctx.diags, Diagnostic(:column_order, "Stage pair with rows [$(join((cand.row[k] for k in view(pairs.list, _range(pairs.ptr, q))), ", "))] oriented by column order only; $(_stage_desc(ctx, child)) is the child. Supply Jacobian values, initial columns or times to make this exact."))
            push!(queue, child)
        else
            _fail!(ctx, pairs, q, err, hinted)
        end
    end
    nknown > 0 && push!(ctx.diags, Diagnostic(:known_parents, "$nknown stage pairs oriented because one stage already had a parent or is a root."))
    return nothing
end

# ---------------------------------------------------------------------------
# Main entry

"""
    analyze(H, J; kwargs...) -> NLPLayout

Derive the time-stage structure of an NLP from the sparsity patterns of the Hessian of
the Lagrangian `H` (n × n, structural and conservative, either triangle or both) and the
constraint Jacobian `J` (m × n).

# Keyword arguments

  - `continuity_rows = nothing`: rows known to be continuity rows (indices or a mask).
    Hinted rows that cross two stages are continuity rows and contradictions throw an
    `ArgumentError`; hinted rows inside one stage stay ordinary constraints (for example
    partial resets).
  - `detect = (continuity_rows === nothing)`: detect further continuity rows among the
    equality rows that are not hinted. Detected rows that contradict causality fall back
    to ordinary constraints, see [`diagnostics`](@ref).
  - `link_detected = (continuity_rows !== nothing)`: whether continuity rows found by
    detection start a new system (Corleone's `StageLinkage` rows lie outside the
    shooting rows).
  - `equality_rows`, or `lcons` and `ucons`: which rows are equalities. Default: all rows.
  - `parameters = nothing`: a parameter tree (`NamedTuple`, or `ComponentArray` with the
    extension) whose packing equals the column order. Each non-empty numeric leaf
    becomes a [`Collection`](@ref).
  - `collection_kind = nothing`: function `path -> Symbol` returning `:state`,
    `:control`, `:parameter` or `:unknown` (resolved structurally). Default:
    [`default_collection_tag`](@ref).
  - `initial_columns = nothing`: initial-value columns. They are never dependent and
    their stages are roots.
  - `global_columns = :auto`: a vector of global columns, `:none`, `:detect` or `:auto`
    (detect if the clustering strategy allows it, see [`detect_global_columns`](@ref)).
    With `parameters`, scalar leaves that are not states are candidates too: a shared
    parameter need not have a dense Hessian row (it may enter linearly).
  - `global_threshold = 0.9`: degree threshold of the global-column heuristic.
  - `times = nothing`: physical time per column (`NaN` if unknown). Orients ambiguous
    rows and gives time spans.
  - `jacobian_values = nothing`: Jacobian values at a point (a matrix) or at two points
    (a tuple of two matrices, see [`jacobian_samples`](@ref)). Verifies that dependent
    variables enter linearly with a nonzero coefficient and orients ambiguous rows.
  - `value_tol = 1e-8`: tolerance for the value checks.
  - `clustering = HessianComponents()`: the stage detection strategy, see
    [`AbstractClustering`](@ref).
"""
function analyze(
        H::AbstractMatrix, J::AbstractMatrix;
        continuity_rows = nothing, detect::Union{Nothing, Bool} = nothing,
        link_detected::Union{Nothing, Bool} = nothing,
        equality_rows = nothing, lcons = nothing, ucons = nothing,
        parameters = nothing, collection_kind = nothing,
        initial_columns = nothing, global_columns = :auto, global_threshold::Real = 0.9,
        times = nothing, jacobian_values = nothing, value_tol::Real = 1.0e-8,
        clustering::AbstractClustering = HessianComponents()
    )
    n = size(H, 1)
    size(H, 2) == n || throw(DimensionMismatch("The Hessian pattern must be square, got $(size(H))."))
    size(J, 2) == n || throw(DimensionMismatch("The Jacobian has $(size(J, 2)) columns, the Hessian $n."))
    m = size(J, 1)
    A = adjacency(H)
    Jr = rowmajor(pattern(J))
    has_hint = continuity_rows !== nothing
    hinted = _rowmask(continuity_rows, m, "continuity_rows")
    det = detect === nothing ? !has_hint : detect
    lnk = link_detected === nothing ? has_hint : link_detected
    eq = _equality_mask(equality_rows, lcons, ucons, m)
    initial = _rowmask(initial_columns, n, "initial_columns")
    tvec = _times(times, n)
    samples = _samples(jacobian_values, m, n)
    leaves = parameters === nothing ? ParameterLeaf[] : parameter_leaves(parameters)
    tags = _leaf_tags(leaves, collection_kind)
    isglobal = _globals(global_columns, A, clustering, global_threshold, leaves, tags)
    labels = cluster(clustering, A, isglobal)
    pre = Diagnostic[]
    has_hint && _place_free_columns!(labels, A, Jr, hinted, tvec, leaves, pre)
    s = _analyze(A, Jr, m, labels, isglobal, hinted, det, lnk, eq, initial, tvec, samples, Float64(value_tol), leaves, tags)
    isempty(pre) || prepend!(s.diagnostics, pre)
    return s
end

# Columns without off-diagonal Hessian entries (states that enter linearly, such as a
# Lagrange cost state, or a whole final shooting interval) form singleton Hessian
# components, yet may sit in any stage without breaking block diagonality. Place them by
# the hinted continuity rows, where a row fixes one column of the child and everything
# else belongs to the parent `X` (the only stage with several columns in the row):
#
#  1. in a row touching only `X` and free columns, the latest free column (by `times`,
#     else by column order) is the child's dependent; the other free columns join `X`;
#     in a row touching `X` and a one-column child, all free columns join `X`;
#  2. a dependent not placed by step 1 joins the unique child stage of `X`; if `X` has
#     no child stage, the dependents of `X` form a new one;
#  3. a column in no row at all follows its parameter leaf (in time order): it joins
#     the unique child of its predecessor's stage if that child holds no column of the
#     leaf yet, else the predecessor's stage.
function _place_free_columns!(
        labels::Vector{Int}, A::SparseMatrixCSC{Bool, Int}, Jr::SparseMatrixCSC{Bool, Int},
        hinted::BitVector, tvec::Union{Nothing, Vector{Float64}}, leaves::Vector{ParameterLeaf},
        diags::Vector{Diagnostic}
    )
    n = length(labels)
    size_of = Dict{Int, Int}()
    for l in labels
        l == 0 || (size_of[l] = get(size_of, l, 0) + 1)
    end
    cpA, rvA = getcolptr(A), rowvals(A)
    isfree = falses(n)
    freecol = Dict{Int, Int}()            # label of a free singleton -> its column
    for j in 1:n
        l = labels[j]
        (l == 0 || size_of[l] != 1) && continue
        isfree[j] = all(p -> rvA[p] == j, cpA[j]:(cpA[j + 1] - 1))
        isfree[j] && (freecol[labels[j]] = j)
    end
    any(isfree) || return labels
    cpJ, rvJ = getcolptr(Jr), rowvals(Jr)
    mrows = size(Jr, 2)
    later(a, b) = tvec !== nothing && isfinite(tvec[a]) && isfinite(tvec[b]) && tvec[a] != tvec[b] ?
        tvec[a] > tvec[b] : a > b
    isfreelabel(l) = haskey(freecol, l) && isfree[freecol[l]]
    # stage members and the column-major Jacobian keep unique_child local to the stage
    members = Dict{Int, Vector{Int}}()
    for j in 1:n
        labels[j] == 0 || push!(get!(Vector{Int}, members, labels[j]), j)
    end
    Jc = rowmajor(Jr)                     # columns -> rows
    cpC, rvC = getcolptr(Jc), rowvals(Jc)
    seen = zeros(Int, mrows)
    stamp = Ref(0)
    # the unique child stage of X (0 if none or several): a stage, not a free singleton,
    # with exactly one column in a hinted row whose other columns all lie in X
    function unique_child(X)
        child = 0
        st = (stamp[] += 1)
        for c in get(members, X, Int[]), q in cpC[c]:(cpC[c + 1] - 1)
            r = rvC[q]
            (hinted[r] && seen[r] != st) || continue
            seen[r] = st
            Y, ny, other = 0, 0, false
            for p in cpJ[r]:(cpJ[r + 1] - 1)
                l = labels[rvJ[p]]
                (l == 0 || l == X) && continue
                if Y == 0 || l == Y
                    Y = l
                    ny += 1
                else
                    other = true
                end
            end
            (other || ny != 1 || isfreelabel(Y)) && continue
            if child == 0
                child = Y
            elseif child != Y
                return 0
            end
        end
        return child
    end
    function place!(c, l)
        old = labels[c]
        if old != 0 && haskey(members, old)
            v = members[old]
            deleteat!(v, findfirst(==(c), v)::Int)
        end
        labels[c] = l
        push!(get!(Vector{Int}, members, l), c)
        isfree[c] = false
        return nothing
    end

    F, labs, cnts = Int[], Int[], Int[]
    pending = Tuple{Int, Int}[]          # (free dependent, parent label)
    placed = by_order = 0
    for r in 1:mrows
        hinted[r] || continue
        empty!(F), empty!(labs), empty!(cnts)
        for p in cpJ[r]:(cpJ[r + 1] - 1)
            c = rvJ[p]
            l = labels[c]
            l == 0 && continue
            if isfree[c]
                push!(F, c)
                continue
            end
            i = findfirst(==(l), labs)
            i === nothing ? (push!(labs, l); push!(cnts, 1)) : (cnts[i] += 1)
        end
        isempty(F) && continue
        count(>=(2), cnts) == 1 || continue
        X = labs[something(findfirst(>=(2), cnts))]
        if length(labs) == 1
            d = F[1]
            for c in F
                later(c, d) && (d = c)
            end
            length(F) >= 2 && (tvec === nothing || !all(c -> isfinite(tvec[c]), F)) && (by_order += 1)
            for c in F
                c == d && continue
                place!(c, X)
                placed += 1
            end
            push!(pending, (d, X))
        elseif length(labs) == 2
            for c in F
                place!(c, X)
                placed += 1
            end
        end
    end
    for (d, X) in pending
        isfree[d] || continue
        Y = unique_child(X)
        if Y != 0
            place!(d, Y)
        else
            # no child stage yet: d starts one, later dependents of X join it
            isfree[d] = false
        end
        placed += 1
    end
    if !isempty(leaves)
        inrows = falses(n)
        for p in eachindex(rvJ)
            inrows[rvJ[p]] = true
        end
        for leaf in leaves
            cols = leaf.columns
            for t in 2:length(cols)
                j = cols[t]
                (isfree[j] && !inrows[j]) || continue
                X = labels[cols[t - 1]]
                X == 0 && continue
                Y = unique_child(X)
                place!(j, Y != 0 && !any(c -> c != j && c in cols, members[Y]) ? Y : X)
                placed += 1
            end
        end
    end
    placed > 0 && push!(diags, Diagnostic(:free_columns, "$placed columns without Hessian coupling were placed in stages by the continuity rows."))
    by_order > 0 && push!(diags, Diagnostic(:column_order, "In $by_order continuity rows the dependent among several columns without Hessian coupling was chosen by column order. Supply times to make this exact."))
    return labels
end

function _leaf_tags(leaves::Vector{ParameterLeaf}, kind)
    tags = Vector{Symbol}(undef, length(leaves))
    for (i, l) in enumerate(leaves)
        t = kind === nothing ? default_collection_tag(l.path) : kind(l.path)
        t isa Symbol || throw(ArgumentError("collection_kind must return a Symbol."))
        t in (:state, :control, :parameter, :unknown) ||
            throw(ArgumentError("collection_kind returned $t; expected :state, :control, :parameter or :unknown."))
        tags[i] = t
    end
    return tags
end

function _analyze(
        A::SparseMatrixCSC{Bool, Int}, Jr::SparseMatrixCSC{Bool, Int}, m::Int, labels::Vector{Int},
        isglobal_in::BitVector, hinted::BitVector, det::Bool, lnk::Bool, eq::BitVector,
        initial::BitVector, tvec::Union{Nothing, Vector{Float64}},
        samples::Vector{SparseMatrixCSC{Float64, Int}}, tol::Float64,
        leaves::Vector{ParameterLeaf}, tags::Vector{Symbol}
    )
    n = size(A, 2)
    diags = Diagnostic[]
    length(labels) == n || throw(ArgumentError("The clustering returned $(length(labels)) labels for $n columns."))

    # --- stages from labels (numbered by first column)
    colstage = zeros(Int, n)
    labmap = Dict{Int, Int}()
    S = 0
    for j in 1:n
        l = labels[j]
        l < 0 && throw(ArgumentError("The clustering returned a negative label for column $j."))
        if l == 0
            continue
        end
        isglobal_in[j] && throw(ArgumentError("The clustering assigned global column $j to a stage; global columns must get label 0."))
        id = get(labmap, l, 0)
        if id == 0
            S += 1
            id = S
            labmap[l] = id
        end
        colstage[j] = id
    end
    ndeclared = count(j -> colstage[j] == 0 && !isglobal_in[j], 1:n)
    ndeclared > 0 && push!(diags, Diagnostic(:clustering, "The clustering declared $ndeclared further columns global."))
    nglobal = count(iszero, colstage)
    nglobal > 0 && push!(diags, Diagnostic(:global_columns, "$nglobal global columns: $(join(first(findall(iszero, colstage), 8), ", "))$(nglobal > 8 ? ", …" : "")."))

    # Hessian block diagonality (ignoring global columns)
    blockdiag = true
    cpA, rvA = getcolptr(A), rowvals(A)
    @inbounds for j in 1:n
        sj = colstage[j]
        sj == 0 && continue
        for p in cpA[j]:(cpA[j + 1] - 1)
            si = colstage[rvA[p]]
            if si != 0 && si != sj
                blockdiag = false
                break
            end
        end
        blockdiag || break
    end
    blockdiag || push!(diags, Diagnostic(:clustering, "The Hessian couples different stages; the block-diagonal partition is an approximation."))

    sptr, scol = bucket(colstage, S)
    has_initial = falses(S)
    for j in 1:n
        initial[j] && colstage[j] != 0 && (has_initial[colstage[j]] = true)
    end
    stmin = fill(NaN, S)
    if tvec !== nothing
        for j in 1:n
            s = colstage[j]
            t = tvec[j]
            (s == 0 || !isfinite(t)) && continue
            stmin[s] = isnan(stmin[s]) ? t : min(stmin[s], t)
        end
    end

    # collections: per column tag
    colleaf = zeros(Int, n)
    total = 0
    for (i, l) in enumerate(leaves)
        last(l.columns) <= n || throw(DimensionMismatch("The parameter tree packs more than the $n columns of the problem."))
        for j in l.columns
            colleaf[j] = i
        end
        total = max(total, last(l.columns))
    end
    statecol = falses(n)
    for j in 1:n
        colleaf[j] != 0 && tags[colleaf[j]] === :state && (statecol[j] = true)
    end

    ctx = _Context(
        n, m, S, colstage, initial, has_initial, statecol, stmin, samples, tol,
        zeros(Int, S), UnionFind(S), falses(n), zeros(Int, m), zeros(Int, m), falses(S),
        sptr, scol, diags
    )

    # --- candidate rows
    cand = _Candidates()
    cpJ, rvJ = getcolptr(Jr), rowvals(Jr)
    stamp = zeros(Int, S)
    cnt = zeros(Int, S)
    single = zeros(Int, S)
    ninside = 0
    for r in 1:m
        (hinted[r] || (det && eq[r])) || continue
        ns = 0
        s1 = s2 = 0
        for p in cpJ[r]:(cpJ[r + 1] - 1)
            c = rvJ[p]
            s = colstage[c]
            s == 0 && continue
            if stamp[s] != r
                stamp[s] = r
                cnt[s] = 0
                ns += 1
                ns == 1 ? (s1 = s) : (ns == 2 && (s2 = s))
            end
            cnt[s] += 1
            single[s] = c
        end
        if ns <= 1
            hinted[r] && (ninside += 1)
            continue
        end
        if ns >= 3
            hinted[r] && throw(ArgumentError("Continuity row $r touches $ns stages; a continuity row touches exactly two stages (the parent and the child). Remove it from continuity_rows or check the Hessian pattern."))
            continue
        end
        a, b = minmax(s1, s2)
        na, nb = cnt[a], cnt[b]
        if na >= 2 && nb >= 2
            hinted[r] && throw(ArgumentError("Continuity row $r has several columns in both stages it touches ($(_stage_desc(ctx, a)) and $(_stage_desc(ctx, b))). A continuity row fixes exactly one column of the child stage. Remove it from continuity_rows."))
            continue
        end
        push!(cand.row, r)
        push!(cand.a, a)
        push!(cand.b, b)
        push!(cand.na, na)
        push!(cand.nb, nb)
        push!(cand.sa, na == 1 ? single[a] : 0)
        push!(cand.sb, nb == 1 ? single[b] : 0)
        push!(cand.pair, 0)
    end
    ninside > 0 && push!(diags, Diagnostic(:inside_stage, "$ninside hinted continuity rows lie inside one stage and stay ordinary constraints."))

    # --- group into stage pairs
    pairmap = Dict{Int, Int}()
    pa, pb = Int[], Int[]
    phint = BitVector()
    for k in eachindex(cand.row)
        key = (cand.a[k] - 1) * S + cand.b[k]
        p = get(pairmap, key, 0)
        if p == 0
            push!(pa, cand.a[k])
            push!(pb, cand.b[k])
            push!(phint, false)
            p = length(pa)
            pairmap[key] = p
        end
        cand.pair[k] = p
        hinted[cand.row[k]] && (phint[p] = true)
    end
    np = length(pa)
    # non-hinted rows in a hinted pair stay ordinary
    keep = [phint[cand.pair[k]] == hinted[cand.row[k]] for k in eachindex(cand.row)]
    pptr, plist = bucket(cand.pair, np, findall(keep))
    pairs = _Pairs(pa, pb, phint, pptr, plist, zeros(Int, np), fill(:none, np), zeros(Int, np))

    # --- orientation evidence
    counts = zeros(Int, n)
    rulecount = Dict{Symbol, Int}()
    for p in 1:np
        rows = view(plist, _range(pptr, p))
        if isempty(rows)
            pairs.state[p] = 2
            continue
        end
        plus = minus = false
        for k in rows
            if cand.na[k] >= 2 && cand.nb[k] == 1
                plus = true
            elseif cand.na[k] == 1 && cand.nb[k] >= 2
                minus = true
            end
        end
        if plus && minus
            err = "Rows [$(join((cand.row[k] for k in rows), ", "))] between $(_stage_desc(ctx, pa[p])) and $(_stage_desc(ctx, pb[p])) point in opposite directions; each stage has at most one parent."
            if phint[p]
                throw(ArgumentError(err * " Remove the rows that are not continuity rows from continuity_rows."))
            end
            pairs.state[p] = 2
            push!(diags, Diagnostic(:fallback, "Detected " * err * " They stay ordinary constraints."))
            continue
        end
        if plus || minus
            pairs.dir[p] = plus ? 1 : -1
            pairs.rule[p] = :structure
            continue
        end
        d, rule = _evidence(ctx, cand, pairs, p, counts)
        if d != 0
            pairs.dir[p] = d
            pairs.rule[p] = rule
            rulecount[rule] = get(rulecount, rule, 0) + 1
        end
    end
    for (rule, c) in sort!(collect(rulecount); by = first)
        push!(diags, Diagnostic(rule, "$c stage pairs with one column per side oriented by $(rule)."))
    end

    # --- acceptance: hinted pairs (exact), then detected pairs
    hdec = [p for p in 1:np if phint[p] && pairs.state[p] == 0 && pairs.dir[p] != 0]
    for p in hdec
        err = _try_accept!(ctx, cand, pairs, p, pairs.dir[p], true, false)
        err === nothing || throw(ArgumentError(err))
    end
    hamb = [p for p in 1:np if phint[p] && pairs.state[p] == 0]
    _resolve_ambiguous!(ctx, cand, pairs, hamb, true, false)

    ddec = [p for p in 1:np if !phint[p] && pairs.state[p] == 0 && pairs.dir[p] != 0]
    # Accept edges into later columns first: when a loop must be broken (periodicity),
    # the edge into the earliest columns falls back to an ordinary constraint.
    depkey = map(ddec) do p
        mn = typemax(Int)
        for k in view(plist, _range(pptr, p))
            d = pairs.dir[p] > 0 ? cand.sb[k] : cand.sa[k]
            d != 0 && (mn = min(mn, d))
        end
        mn
    end
    for p in ddec[sortperm(depkey; rev = true)]
        err = _try_accept!(ctx, cand, pairs, p, pairs.dir[p], false, lnk)
        err === nothing || _fail!(ctx, pairs, p, err, false)
    end
    damb = [p for p in 1:np if !phint[p] && pairs.state[p] == 0]
    _resolve_ambiguous!(ctx, cand, pairs, damb, false, lnk)

    return _assemble(ctx, A, Jr, blockdiag, tvec, leaves, tags, colleaf)
end

# ---------------------------------------------------------------------------
# Ordering, row classification, collections

function _assemble(
        ctx::_Context, A::SparseMatrixCSC{Bool, Int}, Jr::SparseMatrixCSC{Bool, Int}, blockdiag::Bool,
        tvec::Union{Nothing, Vector{Float64}}, leaves::Vector{ParameterLeaf}, tags::Vector{Symbol},
        colleaf::Vector{Int}
    )
    n, m, S = ctx.ncols, ctx.nrows, ctx.nstages
    parent = ctx.parent
    diags = ctx.diags
    mincol = [ctx.scol[ctx.sptr[s]] for s in 1:S]
    # children (old ids), sorted by smallest column
    cptr, clist = bucket(parent, S)
    for s in 1:S
        sort!(view(clist, _range(cptr, s)); by = c -> mincol[c])
    end
    roots = sort!([s for s in 1:S if parent[s] == 0]; by = s -> mincol[s])

    # system-major DFS: stages of one system contiguous, parents before children
    order = Int[]
    sizehint!(order, S)
    system_old = zeros(Int, S)
    sysstack = reverse(roots)
    inner = Int[]
    linked = Int[]
    nsys = 0
    while !isempty(sysstack)
        r = pop!(sysstack)
        nsys += 1
        empty!(linked)
        push!(inner, r)
        while !isempty(inner)
            v = pop!(inner)
            push!(order, v)
            system_old[v] = nsys
            kids = view(clist, _range(cptr, v))
            for i in length(kids):-1:1
                c = kids[i]
                ctx.link[c] || push!(inner, c)
            end
            for c in kids
                ctx.link[c] && push!(linked, c)
            end
        end
        for i in length(linked):-1:1
            push!(sysstack, linked[i])
        end
    end
    newid = zeros(Int, S)
    for (i, s) in enumerate(order)
        newid[s] = i
    end

    parent_new = zeros(Int, S)
    system = zeros(Int, S)
    link = falses(S)
    depth = zeros(Int, S)
    for (i, s) in enumerate(order)
        ps = parent[s]
        parent_new[i] = ps == 0 ? 0 : newid[ps]
        system[i] = system_old[s]
        link[i] = ctx.link[s]
        depth[i] = ps == 0 ? 0 : depth[newid[ps]] + 1
    end
    childptr, children = bucket(parent_new, S)   # children in increasing (causal) id

    column_stage = [s == 0 ? 0 : newid[s] for s in ctx.colstage]

    # Euler tour for ancestor queries
    tin = zeros(Int, S)
    tout = zeros(Int, S)
    timer = 0
    stack = Int[]
    iter = zeros(Int, S)
    for r in 1:S
        parent_new[r] == 0 || continue
        push!(stack, r)
        timer += 1
        tin[r] = timer
        while !isempty(stack)
            v = stack[end]
            kids = _range(childptr, v)
            if iter[v] < length(kids)
                iter[v] += 1
                c = children[kids[iter[v]]]
                timer += 1
                tin[c] = timer
                push!(stack, c)
            else
                tout[v] = timer
                pop!(stack)
            end
        end
    end
    isancestor(u, v) = tin[u] <= tin[v] && tout[v] <= tout[u]

    # rows
    row_stage = zeros(Int, m)
    row_kind = fill(:global, m)
    row_dependent = copy(ctx.rowdep)
    cpJ, rvJ = getcolptr(Jr), rowvals(Jr)
    stamp = zeros(Int, S)
    for r in 1:m
        dep = row_dependent[r]
        if dep != 0
            row_kind[r] = :continuity
            row_stage[r] = column_stage[dep]
            continue
        end
        latest = 0
        ns = 0
        for p in cpJ[r]:(cpJ[r + 1] - 1)
            s = column_stage[rvJ[p]]
            (s == 0 || stamp[s] == r) && continue
            stamp[s] = r
            ns += 1
            if latest == 0 || depth[s] > depth[latest] || (depth[s] == depth[latest] && s > latest)
                latest = s
            end
        end
        if ns == 0
            row_kind[r] = :global
        elseif ns == 1
            row_kind[r] = :stage
            row_stage[r] = latest
        else
            chain = true
            for p in cpJ[r]:(cpJ[r + 1] - 1)
                s = column_stage[rvJ[p]]
                s == 0 && continue
                if !(isancestor(s, latest) && system[s] == system[latest])
                    chain = false
                    break
                end
            end
            row_kind[r] = chain ? :multistage : :coupling
            row_stage[r] = latest
        end
    end

    # per-stage data
    controws = [r for r in 1:m if row_dependent[r] != 0]
    contstage = zeros(Int, m)
    for r in controws
        contstage[r] = row_stage[r]
    end
    depptr, deprows = bucket(contstage, S, controws)
    deps = [row_dependent[r] for r in deprows]
    column_role = Vector{Symbol}(undef, n)
    for j in 1:n
        column_role[j] = column_stage[j] == 0 ? :global : (ctx.isdep[j] ? :dependent : :free)
    end
    freekey = [column_role[j] === :free ? column_stage[j] : 0 for j in 1:n]
    freeptr, free = bucket(freekey, S)
    otherkey = [row_kind[r] === :continuity ? 0 : row_stage[r] for r in 1:m]
    rowptr, rows = bucket(otherkey, S)
    global_cols = findall(iszero, column_stage)
    global_rowlist = findall(==(:global), row_kind)

    # time spans and consistency with causality
    timespan = if tvec === nothing
        nothing
    else
        spans = fill((NaN, NaN), S)
        for j in 1:n
            s = column_stage[j]
            t = tvec[j]
            (s == 0 || !isfinite(t)) && continue
            lo, hi = spans[s]
            spans[s] = isnan(lo) ? (t, t) : (min(lo, t), max(hi, t))
        end
        bad = 0
        for s in 1:S
            p = parent_new[s]
            p == 0 && continue
            first(spans[p]) > first(spans[s]) && (bad += 1)
        end
        bad > 0 && push!(diags, Diagnostic(:time, "$bad stages start before their parent in physical time; times are inconsistent with causality."))
        spans
    end

    # collections
    colls = Collection[]
    colcoll = zeros(Int, n)
    for (i, l) in enumerate(leaves)
        c = collect(l.columns)
        sort!(c; by = j -> (column_stage[j] == 0 ? -1 : depth[column_stage[j]], j))
        push!(colls, Collection(collection_name(l.path), copy(l.path), tags[i], c))
        for j in c
            colcoll[j] = i
        end
    end
    copy_rows = falses(m)
    fixedby = zeros(Int, n)
    for r in controws
        fixedby[row_dependent[r]] = r
    end
    for (i, c) in enumerate(colls)
        c.kind === :unknown || continue
        stages = unique(column_stage[j] for j in c.columns)
        kind = if length(stages) <= 1 || all(iszero, stages)
            :parameter
        else
            linked = true
            for t in 2:length(c.columns)
                j = c.columns[t]
                if !ctx.isdep[j]
                    linked = false
                    break
                end
                r = fixedby[j]
                if r == 0 || ctx.rowsrc[r] != c.columns[t - 1]
                    linked = false
                    break
                end
            end
            linked ? :parameter : :control
        end
        colls[i] = Collection(c.name, c.path, kind, c.columns)
    end
    for r in controws
        src = ctx.rowsrc[r]
        dep = row_dependent[r]
        src == 0 && continue
        cc = colcoll[dep]
        cc != 0 && colcoll[src] == cc && colls[cc].kind !== :state && (copy_rows[r] = true)
    end

    stage_deps = [deps[_range(depptr, s)] for s in 1:S]
    stage_deprows = [deprows[_range(depptr, s)] for s in 1:S]
    stage_copies = [Int[r for r in stage_deprows[s] if copy_rows[r]] for s in 1:S]
    stage_free = [free[_range(freeptr, s)] for s in 1:S]
    rowgroups = [
        (
            Int[r for r in view(rows, _range(rowptr, s)) if row_kind[r] === :stage],
            Int[r for r in view(rows, _range(rowptr, s)) if row_kind[r] === :multistage],
            Int[r for r in view(rows, _range(rowptr, s)) if row_kind[r] === :coupling],
        ) for s in 1:S
    ]
    return _build_layout(
        n, m, system, parent_new, link, timespan, stage_deps, stage_deprows, stage_copies,
        stage_free, rowgroups, global_cols, global_rowlist, colls;
        hessian_block_diagonal = blockdiag, diagnostics = diags
    )
end
