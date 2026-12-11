using BlockOptStructures, Aqua, ExplicitImports, JET, SparseArrays, Random, Test
using ComponentArrays, Metis, SparseConnectivityTracer
include(joinpath(@__DIR__, "generator.jl"))

@testset "Aqua" begin
    Aqua.test_all(BlockOptStructures)
end

@testset "ExplicitImports" begin
    @test check_no_implicit_imports(BlockOptStructures) === nothing
    @test check_no_stale_explicit_imports(BlockOptStructures) === nothing
    @test check_all_explicit_imports_via_owners(BlockOptStructures) === nothing
    @test check_all_qualified_accesses_via_owners(BlockOptStructures) === nothing
    @test check_no_self_qualified_accesses(BlockOptStructures) === nothing
    for ext in (:BlockOptStructuresComponentArraysExt, :BlockOptStructuresMetisExt, :BlockOptStructuresSparseConnectivityTracerExt)
        mod = Base.get_extension(BlockOptStructures, ext)
        @test check_no_implicit_imports(mod) === nothing
        @test check_no_stale_explicit_imports(mod) === nothing
    end
end

@testset "JET" begin
    JET.test_package(BlockOptStructures; target_modules = (BlockOptStructures,))

    g = lifted_nlp(; N = 8, nseg = 1, resets = true)
    s = analyze(g.H, g.J; continuity_rows = g.shooting, parameters = g.ps, jacobian_values = g.J0)
    P = stage_permutation(s)
    x = randn(g.n); y = similar(x); c = randn(g.m); d = similar(c)

    # analysis entry points: no errors; setup-time code may dispatch dynamically
    @test_call analyze(g.H, g.J; continuity_rows = g.shooting, parameters = g.ps)
    @test_call analyze(g.H, g.J; detect = true, jacobian_values = (g.J0, g.J1))
    @test_call stage_permutation(s)
    @test_call hessian_blocks(s)
    @test_call ocp_view(s)
    @test_call condensing_description(s)
    @test_call scaling_groups(s)

    # everything called per iteration or per stage is statically dispatched
    # analysis: no dynamic dispatch in our own frames (Base error paths excluded), except
    # the deliberate one of the open check_block hook behind its barrier
    nohook(@nospecialize f) = f !== BlockOptStructures.check_block
    @test_opt target_modules = (BlockOptStructures,) function_filter = nohook analyze(g.H, g.J; continuity_rows = g.shooting)
    @test_opt target_modules = (BlockOptStructures,) function_filter = nohook analyze(g.H, g.J; detect = true, jacobian_values = g.J0)
    @test_opt stage_permutation(s)
    @test_opt permute_columns!(y, x, P)
    @test_opt unpermute_columns!(y, x, P)
    @test_opt permute_rows!(d, c, P)
    @test_opt unpermute_rows!(d, c, P)
    @test_opt stage_columns(s, 2)
    @test_opt dependent_columns(s, 2)
    @test_opt free_columns(s, 2)
    @test_opt continuity_rows(s, 2)
    @test_opt column_stage(s, 3)
    @test_opt row_kind(s, 1)
    for k in 1:nstages(s)
        @inferred stage_columns(s, k)
        @inferred dependent_columns(s, k)
        @inferred stage_parent(s, k)
    end
    @inferred stage_permutation(s)
    @inferred permute_columns!(y, x, P)

    # extensions
    # walking the axis tree dispatches on its heterogeneous axis types (setup only)
    @test_call parameter_leaves(ComponentArray(g.ps))
    MetisPartition = Base.get_extension(BlockOptStructures, :BlockOptStructuresMetisExt).MetisPartition
    @test_call analyze(g.H, g.J; detect = false, clustering = MetisPartition(; max_stage_size = 4))
end
