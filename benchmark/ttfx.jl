# Load time and time to first analysis, each in a fresh process.
#   julia --project=benchmark benchmark/ttfx.jl
const PROJECT = dirname(Base.active_project())
const GEN = joinpath(@__DIR__, "..", "test", "generator.jl")

function fresh(code; n = 5)
    times = Float64[]
    for _ in 1:n
        out = read(`$(Base.julia_cmd()) --startup-file=no --project=$PROJECT -e $code`, String)
        push!(times, parse(Float64, strip(last(split(strip(out), '\n')))))
    end
    return minimum(times)
end

base = fresh("t = time(); using SparseArrays; println(time() - t)")
sciml = fresh("t = time(); using SparseArrays, SciMLBase; println(time() - t)")
ours = fresh("t = time(); using BlockOptStructures; println(time() - t)")
ttfx = fresh(
    """
        include("$GEN"); g = lifted_nlp(; N = 20, nseg = 1)
        using BlockOptStructures
        t = time(); s = analyze(g.H, g.J; continuity_rows = g.shooting, parameters = g.ps); P = stage_permutation(s)
        println(time() - t)
    """
)
ttfx_detect = fresh(
    """
        include("$GEN"); g = lifted_nlp(; N = 20, nseg = 1)
        using BlockOptStructures
        t = time(); s = analyze(g.H, g.J; lcons = g.lcons, ucons = g.ucons, jacobian_values = g.J0); println(time() - t)
    """
)
println("| measurement | seconds (min of 5 fresh processes) |")
println("|---|---:|")
println("| `using SparseArrays` | $(round(base; digits = 3)) |")
println("| `using SparseArrays, SciMLBase` | $(round(sciml; digits = 3)) |")
println("| `using BlockOptStructures` | $(round(ours; digits = 3)) |")
println("| first `analyze` (hint) + `stage_permutation` | $(round(ttfx; digits = 3)) |")
println("| first `analyze` (detection, values) | $(round(ttfx_detect; digits = 3)) |")
