using BlockOptStructures, Metis, SparseArrays, Random, Test
include(joinpath(@__DIR__, "..", "generator.jl"))
include(joinpath(@__DIR__, "..", "checks.jl"))

@testset "Metis clustering strategy" begin
    MetisPartition = Base.get_extension(BlockOptStructures, :BlockOptStructuresMetisExt).MetisPartition
    @test MetisPartition <: AbstractClustering
    # a problem whose Hessian is one dense block: split it into small stages
    g = lifted_nlp(; N = 6, nx = 3, nglob = 1)
    s0 = analyze(g.H, g.J; continuity_rows = g.shooting, global_columns = :none)
    @test nstages(s0) == 1
    s = analyze(g.H, g.J; detect = false, global_columns = :none, clustering = MetisPartition(; max_stage_size = 8))
    @test nstages(s) >= 3
    @test all(k -> length(stage_columns(s, k)) <= 12, 1:nstages(s))
    @test !is_hessian_block_diagonal(s)
    # small components stay untouched and the result is exact
    s1 = analyze(g.H, g.J; continuity_rows = g.shooting, clustering = MetisPartition(; max_stage_size = 100))
    @test isempty(truth_mismatches(s1, g))
end
