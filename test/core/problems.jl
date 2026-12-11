using BlockOptStructures, SparseArrays, Random, Test, SciMLBase
include(joinpath(@__DIR__, "..", "generator.jl"))
include(joinpath(@__DIR__, "..", "checks.jl"))

# A duck-typed stand-in for a Corleone problem: ps, lcons, ucons, nshooting.
struct FakeModel{P}
    ps::P
    lcons::Vector{Float64}
    ucons::Vector{Float64}
    nshooting::Int
end

function fake_problem(g; with_prototypes = true, lag = true)
    cons!(c, x, p) = (c .= g.J0 * x; c)
    kw = with_prototypes ?
        (
            lag ? (; lag_hess_prototype = Float64.(g.H), cons_jac_prototype = Float64.(g.J)) :
            (; hess_prototype = Float64.(g.H), cons_jac_prototype = Float64.(g.J))
        ) : (;)
    f = OptimizationFunction{true}((x, p) -> sum(abs2, x), SciMLBase.NoAD(); cons = cons!, kw...)
    return OptimizationProblem(f, zeros(g.n), nothing; lcons = g.lcons, ucons = g.ucons)
end

@testset "OptimizationProblem front end" begin
    g = lifted_nlp(; N = 4, nseg = 1, resets = true)
    prob = fake_problem(g)
    s = analyze(prob; continuity_rows = g.shooting, parameters = g.ps)
    @test isempty(truth_mismatches(s, g))
    s = analyze(prob)   # detection with lcons/ucons from the problem
    @test isempty(truth_mismatches(s, g))
    @test isempty(truth_mismatches(analyze(fake_problem(g; lag = false)), g))
    @test_throws ArgumentError analyze(fake_problem(g; with_prototypes = false))
    model = FakeModel(g.ps, g.lcons, g.ucons, length(g.shooting))
    h = lifted_hints(model)
    @test h.continuity_rows == g.shooting
    s = analyze(model, prob)
    @test isempty(truth_mismatches(s, g))
    @test length(collections(s)) == 4
    # samples from a callback
    J0, J1 = jacobian_samples(x -> g.J0 .* (1 .+ 0 .* x[1]), zeros(g.n))
    @test J0 == g.J0
end

@testset "Multistage duck typing" begin
    g = lifted_nlp(; N = 4)
    staged = (; stage_1 = (; a = zeros(4)), stage_2 = (; b = zeros(g.n - 4)))
    model = FakeModel(staged, g.lcons, g.ucons, length(g.shooting))
    h = lifted_hints(model)
    @test h.continuity_rows === nothing && h.detect && !h.link_detected
    h = lifted_hints(model; nuser = g.nuser)
    @test h.continuity_rows == g.shooting
    @test_throws ArgumentError lifted_hints(model; nuser = g.m)
end
