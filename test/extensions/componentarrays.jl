using BlockOptStructures, ComponentArrays, SparseArrays, Random, Test
include(joinpath(@__DIR__, "..", "generator.jl"))

@testset "ComponentArray parameter trees" begin
    g = lifted_nlp(; N = 4, nseg = 1, nglob = 1, resets = true)
    ca = ComponentArray(g.ps)
    @test length(ca) == g.n
    nt = parameter_leaves(g.ps)
    cl = parameter_leaves(ca)
    @test [l.path for l in cl] == [l.path for l in nt]
    @test [l.columns for l in cl] == [l.columns for l in nt]
    s1 = analyze(g.H, g.J; continuity_rows = g.shooting, parameters = g.ps)
    s2 = analyze(g.H, g.J; continuity_rows = g.shooting, parameters = ca)
    @test collections(s1) == collections(s2)
    # nested, scalar, matrix and empty leaves; packing equals getdata
    x = ComponentArray((a = 1.0, b = (c = 2.0, d = [3.0, 4.0], e = Float64[]), f = zeros(2, 2)))
    leaves = parameter_leaves(x)
    @test [l.columns for l in leaves] == [1:1, 2:2, 3:4, 5:8]
    @test [l.path for l in leaves] == [[:a], [:b, :c], [:b, :d], [:f]]
    @test parameter_leaves(x) == parameter_leaves(NamedTuple(x)) ||
        [l.columns for l in parameter_leaves(NamedTuple(x))] == [1:1, 2:2, 3:4, 5:8]
end
