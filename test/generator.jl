# Synthetic lifted NLPs laid out like Corleone: every collection in time order, states
# first, then controls, then parameters. Ground truth is returned alongside.

using SparseArrays, Random

"""
    lifted_nlp(; kwargs...)

Keyword arguments:

  - `parents`: parent of each stage (`0` for roots); default a chain of `N` stages.
  - `N = 4`, `nx = 2`, `nu = 1`: stages, states, controls.
  - `fixed_x0 = false`: roots have no state columns.
  - `nseg = 0`: segmented parameters (one copy per stage, linked by matching rows).
  - `nglob = 0`: global parameters (one column each, coupled to every stage).
  - `sparse_dynamics = false`: a continuity row sees only its own state of the parent.
  - `resets = false`: a partial reset of state 1 inside every stage.
  - `user_equality = false`: an equality constraint inside one stage.
  - `linear_state = false`: the last state enters linearly (a Lagrange cost state):
    its columns have no Hessian entries and appear only in its own continuity rows.
  - `periodic = false`: `x(T) = x(0)` rows for the first leaf (needs a free x0).
  - `shuffle = false`: randomly permute the columns.
  - `seed = 1`.
"""
function lifted_nlp(;
        N = 4, parents = [k == 1 ? 0 : k - 1 for k in 1:N], nx = 2, nu = 1,
        fixed_x0 = false, nseg = 0, nglob = 0, sparse_dynamics = false, resets = false,
        user_equality = false, periodic = false, linear_state = false, shuffle = false, seed = 1
    )
    rng = Xoshiro(seed)
    N = length(parents)
    depth = zeros(Int, N)
    for k in 1:N
        depth[k] = parents[k] == 0 ? 0 : depth[parents[k]] + 1
    end
    children = [Int[] for _ in 1:N]
    for k in 1:N
        parents[k] == 0 || push!(children[parents[k]], k)
    end
    hasx(k) = !(fixed_x0 && parents[k] == 0)

    # ---- columns, collection by collection
    col = 0
    S = zeros(Int, N, nx)       # state columns
    R = zeros(Int, N)           # reset columns (in state-1 collection)
    Q = zeros(Int, N, nu)
    Pseg = zeros(Int, N, nseg)
    G = zeros(Int, nglob)
    statecols = [Int[] for _ in 1:nx]
    for i in 1:nx, k in 1:N
        if hasx(k)
            S[k, i] = (col += 1)
            push!(statecols[i], col)
        end
        if i == 1 && resets
            R[k] = (col += 1)
            push!(statecols[i], col)
        end
    end
    for j in 1:nu, k in 1:N
        Q[k, j] = (col += 1)
    end
    for l in 1:nseg, k in 1:N
        Pseg[k, l] = (col += 1)
    end
    for l in 1:nglob
        G[l] = (col += 1)
    end
    n = col
    stage = zeros(Int, n)
    times = fill(NaN, n)
    for k in 1:N
        for c in (S[k, :]..., R[k], Q[k, :]..., Pseg[k, :]...)
            c == 0 && continue
            stage[c] = k
            times[c] = depth[k] + (c == R[k] ? 0.5 : 0.0)
        end
    end
    stagecols(k) = [c for c in 1:n if stage[c] == k]

    ps = (;
        initialcondition = (; initialconditions = NamedTuple{Tuple(Symbol(:u, i) for i in 1:nx)}(Tuple((; parameter = (; ps = zeros(length(statecols[i])))) for i in 1:nx))),
        parameter = (;
            parameters = merge(
                NamedTuple{Tuple(Symbol(:q, j) for j in 1:nu)}(Tuple((; parameter = (; ps = zeros(N))) for _ in 1:nu)),
                NamedTuple{Tuple(Symbol(:p, l) for l in 1:nseg)}(Tuple((; parameter = (; ps = zeros(N))) for _ in 1:nseg)),
                NamedTuple{Tuple(Symbol(:g, l) for l in 1:nglob)}(Tuple((; parameter = (; ps = zeros(1))) for _ in 1:nglob)),
            ),
        ),
    )

    # ---- rows
    rows = Vector{Vector{Int}}()
    lcons = Float64[]
    ucons = Float64[]
    dep = Int[]          # dependent column per row (0 = not continuity)
    kind = Symbol[]
    rowstage = Int[]
    function addrow!(cols, d, k, st; eq = true)
        push!(rows, unique(filter(!iszero, cols)))
        push!(lcons, eq ? 0.0 : -Inf)
        push!(ucons, 0.0)
        push!(dep, d)
        push!(kind, k)
        push!(rowstage, st)
        return length(rows)
    end
    leaves = [k for k in 1:N if isempty(children[k])]
    last_leaf = maximum(leaves)
    # user rows
    addrow!(vcat(S[last_leaf, :], Q[last_leaf, :]), 0, :stage, last_leaf; eq = false)
    if user_equality
        k = cld(N, 2)
        addrow!(vcat(S[k, 1], Q[k, :]), 0, :stage, k)
    end
    if periodic
        @assert !fixed_x0
        root = 1
        while parents[root] != 0
            root = parents[root]
        end
        for i in 1:nx
            addrow!(vcat(S[root, i], S[last_leaf, :], Q[last_leaf, :]), 0, :multistage, last_leaf)
        end
    end
    nuser = length(rows)
    # shooting rows, Corleone style: interior resets and boundary matches in time order
    for k in sortperm(depth)
        if resets
            addrow!(vcat(R[k], S[k, :], Q[k, :]), 0, :stage, k)
        end
        for c in children[k], i in 1:nx
            src = sparse_dynamics ? (hasx(k) ? [S[k, i]] : Q[k, :]) : vcat(S[k, :], Q[k, :])
            hasx(k) || (src = vcat(src, Q[k, :]))
            src = vcat(src, Pseg[k, :], G, i == 1 && resets ? [R[k]] : Int[])
            linear_state && i != nx && (src = filter(!=(S[k, nx]), src))
            addrow!(vcat(S[c, i], src), S[c, i], :continuity, c)
        end
    end
    for k in sortperm(depth), c in children[k], l in 1:nseg
        addrow!([Pseg[c, l], Pseg[k, l]], Pseg[c, l], :continuity, c)
    end
    m = length(rows)
    shooting = (nuser + 1):m

    # ---- patterns and values
    Hi, Hj = Int[], Int[]
    for k in 1:N
        cs = vcat(stagecols(k), G)
        linear_state && (cs = filter(c -> !(c in view(S, :, nx)), cs))
        for a in cs, b in cs
            push!(Hi, a)
            push!(Hj, b)
        end
    end
    for a in G, b in G
        push!(Hi, a)
        push!(Hj, b)
    end
    H = sparse(Hi, Hj, true, n, n)
    Ji, Jj = Int[], Int[]
    V0, V1 = Float64[], Float64[]
    for (r, cs) in enumerate(rows), c in cs
        push!(Ji, r)
        push!(Jj, c)
        if c == dep[r] || (kind[r] === :stage && resets && c == R[rowstage[r]] && cs[1] == c)
            push!(V0, 1.0)
            push!(V1, 1.0)
        elseif dep[r] != 0 && length(cs) == 2 && c != dep[r] && nseg > 0 && any(==(c), Pseg)
            push!(V0, -1.0)   # parameter copy: linear on both sides
            push!(V1, -1.0)
        elseif linear_state && dep[r] != 0 && c != 0 && c in view(S, :, nx)
            push!(V0, -1.0)   # the linear state's own previous value
            push!(V1, -1.0)
        else
            push!(V0, 0.5 + rand(rng))
            push!(V1, 2.0 + rand(rng))
        end
    end
    J = sparse(Ji, Jj, true, m, n)
    J0 = sparse(Ji, Jj, V0, m, n)
    J1 = sparse(Ji, Jj, V1, m, n)
    initial = [S[k, i] for k in 1:N, i in 1:nx if parents[k] == 0 && hasx(k)]
    copyrows = [r for r in 1:m if dep[r] != 0 && nseg > 0 && any(==(dep[r]), Pseg)]

    perm = shuffle ? randperm(rng, n) : collect(1:n)   # old column c -> new column perm[c]
    mapc(c) = c == 0 ? 0 : perm[c]
    if shuffle
        H = H[invperm(perm), invperm(perm)]
        J = J[:, invperm(perm)]
        J0 = J0[:, invperm(perm)]
        J1 = J1[:, invperm(perm)]
        stage = stage[invperm(perm)]
        times = times[invperm(perm)]
        dep = map(mapc, dep)
        initial = map(mapc, initial)
    end
    return (;
        H, J, J0, J1, lcons, ucons, n, m, nuser, shooting, ps = shuffle ? nothing : ps,
        initial, times, stage, parents, depth, dep, kind, rowstage, copyrows,
        globals = map(mapc, G), nstages = N,
    )
end
