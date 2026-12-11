using Test

const GROUP = get(ENV, "GROUP", "All")

@testset "BlockOptStructures" begin
    if GROUP in ("All", "Core")
        @testset "Core: layout" include("core/layout.jl")
        @testset "Core: analysis" include("core/analysis.jl")
        @testset "Core: exporters" include("core/exporters.jl")
        @testset "Core: problems" include("core/problems.jl")
    end
    if GROUP == "Core"
        @testset "Core runs without extensions" begin
            using BlockOptStructures
            for ext in (:BlockOptStructuresComponentArraysExt, :BlockOptStructuresMetisExt, :BlockOptStructuresSparseConnectivityTracerExt)
                @test Base.get_extension(BlockOptStructures, ext) === nothing
            end
        end
    end
    if GROUP in ("All", "Extensions")
        @testset "Extension: ComponentArrays" include("extensions/componentarrays.jl")
        @testset "Extension: SparseConnectivityTracer" include("extensions/sparseconnectivitytracer.jl")
        @testset "Extension: Metis" include("extensions/metis.jl")
    end
    if GROUP in ("All", "QA")
        @testset "Quality" include("qa.jl")
    end
end
