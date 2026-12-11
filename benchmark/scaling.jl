# Setup cost of the analysis and the exporters at 100, 1k and 10k stages, and the
# per-call cost of the permutation helpers and permuted callbacks.
#
#   julia --project=benchmark benchmark/scaling.jl

using BlockOptStructures, BenchmarkTools, SparseArrays, Random, LinearAlgebra, SciMLBase
include(joinpath(@__DIR__, "..", "test", "generator.jl"))

const SIZES = (100, 1_000, 10_000)

med(b) = median(b).time / 1.0e6   # ms
mem(b) = median(b).memory / 2^20  # MiB

function setup_table()
    println("| stages | columns | rows | hint | hint + values | detection | detection + values | hint, linear cost state | stage_permutation | condensing_description | memory (hint) |")
    println("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    rows = []
    for N in SIZES
        g = lifted_nlp(; N, nx = 4, nu = 2, nseg = 1, resets = true)
        hint = @benchmark analyze($g.H, $g.J; continuity_rows = $g.shooting, parameters = $g.ps) samples = 20 seconds = 30
        hintv = @benchmark analyze($g.H, $g.J; continuity_rows = $g.shooting, parameters = $g.ps, jacobian_values = $g.J0) samples = 20 seconds = 30
        det = @benchmark analyze($g.H, $g.J; lcons = $g.lcons, ucons = $g.ucons, parameters = $g.ps) samples = 20 seconds = 30
        detv = @benchmark analyze($g.H, $g.J; lcons = $g.lcons, ucons = $g.ucons, parameters = $g.ps, jacobian_values = $g.J0) samples = 20 seconds = 30
        gl = lifted_nlp(; N, nx = 4, nu = 2, nseg = 1, linear_state = true)
        lin = @benchmark analyze($gl.H, $gl.J; continuity_rows = $gl.shooting, parameters = $gl.ps) samples = 20 seconds = 30
        s = analyze(g.H, g.J; continuity_rows = g.shooting, parameters = g.ps)
        perm = @benchmark stage_permutation($s) samples = 20 seconds = 10
        cond = @benchmark condensing_description($s) samples = 20 seconds = 10
        r = (; N, n = g.n, m = g.m, hint = med(hint), hintv = med(hintv), det = med(det), detv = med(detv), lin = med(lin), perm = med(perm), cond = med(cond), memory = mem(hint))
        push!(rows, r)
        println("| $N | $(g.n) | $(g.m) | $(round(r.hint; digits = 2)) ms | $(round(r.hintv; digits = 2)) ms | $(round(r.det; digits = 2)) ms | $(round(r.detv; digits = 2)) ms | $(round(r.lin; digits = 2)) ms | $(round(r.perm; digits = 2)) ms | $(round(r.cond; digits = 2)) ms | $(round(r.memory; digits = 1)) MiB |")
    end
    # near-linear setup: time per stage should stay roughly constant
    per = [r.hint / r.N for r in rows]
    println("\nhint-mode time per stage (µs): ", round.(1000 .* per; digits = 2))
    println("linear-cost-state time per stage (µs): ", round.([1000 * r.lin / r.N for r in rows]; digits = 2))
    return rows
end

function per_call_table()
    println("\n| stages | copy! x | permute_columns! | unpermute_columns! | permute_rows! | objective | permuted objective | constraints | permuted constraints | Jacobian | permuted Jacobian |")
    println("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for N in SIZES
        g = lifted_nlp(; N, nx = 4, nu = 2, nseg = 1)
        s = analyze(g.H, g.J; continuity_rows = g.shooting)
        P = stage_permutation(s)
        x = randn(g.n); y = similar(x); c = randn(g.m); d = similar(c)
        A = sparse(Float64.(g.J0))
        Q = Diagonal(1.0 .+ rand(g.n))
        f(u, p) = 0.5 * dot(u, Q, u)
        cons!(r, u, p) = mul!(r, A, u)
        jac!(Jm, u, p) = (copyto!(nonzeros(Jm), nonzeros(A)); Jm)
        of = OptimizationFunction{true}(f, SciMLBase.NoAD(); cons = cons!, cons_j = jac!, cons_jac_prototype = copy(A))
        prob = OptimizationProblem(of, zeros(g.n), nothing; lcons = g.lcons, ucons = g.ucons)
        pp = permuted_problem(prob, P)
        Jm = copy(A); Jp = copy(pp.f.cons_jac_prototype)
        t(b) = round(median(b).time / 1.0e3; digits = 2)   # µs
        b0 = @benchmark copyto!($y, $x)
        b1 = @benchmark permute_columns!($y, $x, $P)
        b2 = @benchmark unpermute_columns!($y, $x, $P)
        b3 = @benchmark permute_rows!($d, $c, $P)
        b4 = @benchmark $f($x, nothing)
        b5 = @benchmark $(pp.f.f)($x, nothing)
        b6 = @benchmark $cons!($c, $x, nothing)
        b7 = @benchmark $(pp.f.cons)($d, $x, nothing)
        b8 = @benchmark $jac!($Jm, $x, nothing)
        b9 = @benchmark $(pp.f.cons_j)($Jp, $x, nothing)
        allocs = (b1, b2, b3, b5, b7, b9) .|> b -> median(b).allocs
        println("| $N | $(t(b0)) µs | $(t(b1)) µs | $(t(b2)) µs | $(t(b3)) µs | $(t(b4)) µs | $(t(b5)) µs | $(t(b6)) µs | $(t(b7)) µs | $(t(b8)) µs | $(t(b9)) µs |")
        all(iszero, allocs[1:3]) || println("  allocations in permutation helpers: ", allocs[1:3])
    end
    return nothing
end

flush(stdout); setup_table(); flush(stdout)
per_call_table()
