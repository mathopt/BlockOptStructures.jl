using BlockOptStructures, SparseArrays, LinearAlgebra, Random, Test, SciMLBase
include(joinpath(@__DIR__, "..", "generator.jl"))
include(joinpath(@__DIR__, "..", "checks.jl"))

@testset "Stage permutation and Hessian blocks" begin
    g = lifted_nlp(; N = 5, nglob = 1, resets = true)
    s = analyze(g.H, g.J; continuity_rows = g.shooting)
    P = stage_permutation(s)
    @test isperm(P.colperm) && isperm(P.rowperm)
    @test P.has_global_block
    @test sum(P.colblocks) == g.n && sum(P.rowblocks) == g.m
    b = hessian_blocks(s)
    @test b[1] == 1 && b[end] == g.n + 1 && length(b) == nstages(s) + 2
    for k in 1:nstages(s)
        @test P.colperm[b[k]:(b[k] + P.ndependent[k] - 1)] == dependent_columns(s, k)
    end
end

@testset "Stage-wise OCP view" begin
    g = lifted_nlp(; N = 4, nx = 2, nu = 1, resets = true, periodic = true)
    s = analyze(g.H, g.J; continuity_rows = g.shooting)
    ocp = ocp_view(s)
    @test length(ocp.stages) == 4
    @test isempty(ocp.stages[1].x) && ocp.stages[1].parent == 0
    for k in 2:4
        st = ocp.stages[k]
        @test st.parent == k - 1
        @test length(st.x) == length(st.dynamics) == 2
        @test [row_dependent(s, r) for r in st.dynamics] == st.x
        @test length(st.constraints) == (k == 4 ? 2 : 1)   # reset row (+ user row at the end)
    end
    @test length(ocp.stages[4].multistage) == 2    # periodicity
end

@testset "Condensing description" begin
    g = lifted_nlp(; parents = [0, 1, 2, 2, 3, 4], nseg = 1)
    s = analyze(g.H, g.J; continuity_rows = g.shooting, parameters = g.ps)
    d = condensing_description(s)
    @test length(d.chains) == 2                       # branch point at stage 2
    @test sum(length(c.stages) for c in d.chains) == nstages(s)
    @test all(c -> stage_parent(s, c.stages[1]) == 0 || !isempty(c.stages), d.chains)
    eliminated = reduce(vcat, (c.eliminated for c in d.chains))
    @test sort(vcat(eliminated, d.kept_dependents)) == sort(findall(j -> column_role(s, j) === :dependent, 1:g.n))
    for c in d.chains, i in 2:length(c.stages)
        @test stage_parent(s, c.stages[i]) == c.stages[i - 1]
        @test all(r -> row_dependent(s, r) in c.eliminated, c.rows[c.ptr[i]:(c.ptr[i + 1] - 1)])
    end
    d2 = condensing_description(s; eliminate_copies = false)
    @test all(r -> !is_copy_row(s, r), reduce(vcat, (c.rows for c in d2.chains)))
    @test count(r -> is_copy_row(s, r), d2.kept_rows) == nstages(s) - 1
end

# A solver-free consumer that uses only the generic exporters: eliminate the dependent
# variables of a linear-quadratic problem stage by stage and compare with a dense solve.
function eliminate_and_solve(s::NLPLayout, A::SparseMatrixCSC, b, Q, q)
    n = ncolumns(s)
    ocp = ocp_view(s)
    # x = T z + t with z the free and global columns
    free = vcat(reduce(vcat, (st.u for st in ocp.stages)), ocp.global_columns)
    zidx = zeros(Int, n)
    zidx[free] = 1:length(free)
    T = zeros(n, length(free))
    t = zeros(n)
    for j in free
        T[j, zidx[j]] = 1.0
    end
    At = permutedims(A)
    for st in ocp.stages, (r, xj) in zip(st.dynamics, st.x)
        a = A[r, xj]
        for p in nzrange(At, r)
            c = rowvals(At)[p]
            c == xj && continue
            v = nonzeros(At)[p]
            T[xj, :] .-= (v / a) .* T[c, :]
            t[xj] -= (v / a) * t[c]
        end
        t[xj] += b[r] / a
    end
    z = (T' * Q * T) \ (-(T' * (Q * t + q)))
    return T * z + t
end

@testset "Generic consumer: stage-wise elimination of an LQ problem" begin
    for case in ((;), (; fixed_x0 = true), (; parents = [0, 1, 1, 2, 3]), (; nseg = 1), (; nglob = 1))
        g = lifted_nlp(; N = 5, nx = 2, nu = 1, case...)
        s = analyze(g.H, g.J; continuity_rows = g.shooting, jacobian_values = (g.J0, g.J1))
        rows = sort(reduce(vcat, (collect(continuity_rows(s, k)) for k in 1:nstages(s))))
        A = g.J0[rows, :]
        rng = Xoshiro(3)
        b = randn(rng, length(rows))
        M = Matrix(g.H) .* randn(rng, g.n, g.n)
        Q = M' * M + g.n * I
        q = randn(rng, g.n)
        x = eliminate_and_solve(s, sparse(g.J0), (r = zeros(g.m); r[rows] = b; r), Q, q)
        K = [Q Matrix(A)'; Matrix(A) zeros(length(rows), length(rows))]
        ref = (K \ vcat(-q, b))[1:g.n]
        @test x ≈ ref rtol = 1.0e-8
    end
end

@testset "Permuted callbacks and problems" begin
    g = lifted_nlp(; N = 4, nx = 2, nu = 1, nglob = 1)
    s = analyze(g.H, g.J; continuity_rows = g.shooting)
    P = stage_permutation(s)
    rng = Xoshiro(5)
    W = sparse(g.J0)
    Hs = Float64.(sparse(g.H))
    obj(x, p) = sum(abs2, x) + p[1] * sum(x)
    grad!(G, x, p) = (G .= 2 .* x .+ p[1]; G)
    cons!(c, x, p) = (c .= W * x .+ sin.(W * x); c)
    function jac!(J, x, p)
        v = W * x
        fill!(nonzeros(J), 0.0)
        for j in 1:size(W, 2), k in nzrange(W, j)
            i = rowvals(W)[k]
            J[i, j] = nonzeros(W)[k] * (1 + cos(v[i]))
        end
        return J
    end
    function lag!(H, x, σ, μ, p)
        fill!(nonzeros(H), 0.0)
        for j in 1:size(H, 2)
            H[j, j] = 2σ + sum(μ) * 1.0e-3 * x[j]
        end
        return H
    end
    Hproto = Hs + sparse(I, g.n, g.n)
    f = OptimizationFunction{true}(
        obj, SciMLBase.NoAD(); grad = grad!, cons = cons!, cons_j = jac!, lag_h = lag!,
        cons_jac_prototype = Float64.(W), lag_hess_prototype = Hproto, hess_prototype = Hproto
    )
    x0 = randn(rng, g.n)
    prob = OptimizationProblem(f, x0, [0.5]; lb = fill(-10.0, g.n), ub = fill(10.0, g.n), lcons = g.lcons, ucons = g.ucons)
    pp = permuted_problem(prob, s)
    @test pp.u0 == x0[P.colperm]
    @test pp.lcons == g.lcons[P.rowperm]
    xp = permute_columns(x0, P)
    @test pp.f.f(xp, [0.5]) ≈ obj(x0, [0.5])
    Gp = similar(xp)
    pp.f.grad(Gp, xp, [0.5])
    G = similar(x0)
    @test Gp == permute_columns(grad!(G, x0, [0.5]), P)
    cp = zeros(g.m)
    pp.f.cons(cp, xp, [0.5])
    @test cp ≈ permute_rows(cons!(zeros(g.m), x0, [0.5]), P)
    Jp = copy(pp.f.cons_jac_prototype)
    pp.f.cons_j(Jp, xp, [0.5])
    @test Jp ≈ jac!(Float64.(W), x0, [0.5])[P.rowperm, P.colperm]
    μ = randn(rng, g.m)
    Hp = copy(pp.f.lag_hess_prototype)
    pp.f.lag_h(Hp, xp, 1.5, permute_rows(μ, P), [0.5])
    @test Hp ≈ lag!(copy(Hproto), x0, 1.5, μ, [0.5])[P.colperm, P.colperm]
    # vector form (MathOptInterface): upper triangle of the permuted prototype, CSC order
    r, c, _ = findnz(pp.f.lag_hess_prototype)
    hv = zeros(count(r .<= c))
    pp.f.lag_h(hv, xp, 1.5, permute_rows(μ, P), [0.5])
    @test hv ≈ [Hp[i, j] for (i, j) in zip(r, c) if i <= j]
    # no allocations in the hot path
    p = [0.5]
    for _ in 1:2
        pp.f.f(xp, p); pp.f.grad(Gp, xp, p); pp.f.cons(cp, xp, p); pp.f.cons_j(Jp, xp, p)
    end
    # the wrappers add no allocations to the user callbacks
    c0 = zeros(g.m)
    J0 = Float64.(W)
    G0 = similar(x0)
    for _ in 1:2
        obj(x0, p); grad!(G0, x0, p); cons!(c0, x0, p); jac!(J0, x0, p)
    end
    # measured behind a function barrier: at testset scope Julia 1.10 also counts dispatch
    allocs(h, args...) = (h(args...); @allocated h(args...))
    @test allocs(pp.f.f, xp, p) == allocs(obj, x0, p)
    @test allocs(pp.f.grad, Gp, xp, p) == allocs(grad!, G0, x0, p)
    @test allocs(pp.f.cons, cp, xp, p) == allocs(cons!, c0, x0, p)
    @test allocs(pp.f.cons_j, Jp, xp, p) == allocs(jac!, J0, x0, p)
    @test allocs(pp.f.grad, Gp, xp, p) == 0
    # other element types (AD duals rebuilding derivatives, BigFloat) use fresh buffers
    xb = BigFloat.(xp)
    cb = zeros(BigFloat, g.m)
    pp.f.cons(cb, xb, p)
    @test cb ≈ cp
    Gb = zeros(BigFloat, g.n)
    pp.f.grad(Gb, xb, p)
    @test Gb ≈ Gp
    @test pp.f.f(xb, p) ≈ pp.f.f(xp, p)
    # multipliers and solutions map back exactly
    @test unpermute_rows(permute_rows(μ, P), P) == μ
    @test unpermute_columns(pp.u0, P) == x0
end

@testset "Inference" begin
    g = lifted_nlp(; N = 3, nseg = 1)
    s = @inferred analyze(g.H, g.J; continuity_rows = g.shooting, parameters = g.ps)
    @inferred analyze(g.H, g.J)
    @inferred stage_permutation(s)
    @inferred hessian_blocks(s)
    @inferred ocp_view(s)
    @inferred condensing_description(s)
    @inferred scaling_groups(s)
    for f in (stage_columns, dependent_columns, continuity_rows, free_columns, stage_rows, stage_parent, stage_children, stage_system, stage_depth, is_system_link)
        @inferred f(s, 1)
    end
    @inferred Union{Nothing, NTuple{2, Float64}} stage_timespan(s, 1)
    for f in (column_stage, column_role, column_collection, row_stage, row_kind, row_dependent, is_copy_row)
        @inferred f(s, 1)
    end
    for f in (nstages, ncolumns, nconstraints, nsystems, global_columns, global_rows, collections, diagnostics, is_hessian_block_diagonal)
        @inferred f(s)
    end
    @inferred detect_global_columns(BlockOptStructures.adjacency(g.H))
    @inferred cluster(HessianComponents(), BlockOptStructures.adjacency(g.H), falses(g.n))
end
