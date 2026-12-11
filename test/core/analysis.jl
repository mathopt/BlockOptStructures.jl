using BlockOptStructures, SparseArrays, Random, Test
include(joinpath(@__DIR__, "..", "generator.jl"))
include(joinpath(@__DIR__, "..", "checks.jl"))

const CASES = [
    "free x0" => (;),
    "fixed x0" => (; fixed_x0 = true),
    "segmented parameters" => (; nseg = 2),
    "global parameters" => (; nglob = 2),
    "sparse dynamics" => (; sparse_dynamics = true),
    "partial resets" => (; resets = true),
    "user equality" => (; user_equality = true),
    "periodicity" => (; periodic = true),
    "branching tree" => (; parents = [0, 1, 1, 2, 3, 3, 4]),
    "shuffled columns" => (; shuffle = true, seed = 7),
    "fixed x0, sparse, segmented" => (; fixed_x0 = true, sparse_dynamics = true, nseg = 1),
    "everything" => (; nseg = 1, nglob = 1, resets = true, user_equality = true, periodic = true),
    "100 stages x 10 states" => (; N = 100, nx = 10),
]

@testset "Synthetic lifted NLPs" begin
    for (name, case) in CASES, mode in (:hint, :detect), withvalues in (false, true)
        g = lifted_nlp(; case...)
        kw = mode === :hint ? (; continuity_rows = g.shooting) : (; lcons = g.lcons, ucons = g.ucons)
        s = analyze(
            g.H, g.J; kw..., parameters = g.ps,
            jacobian_values = withvalues ? (g.J0, g.J1) : nothing
        )
        @testset "$name, $mode, values=$withvalues" begin
            @test isempty(truth_mismatches(s, g))
            @test isempty(invariant_mismatches(s, g.H, g.J; values = withvalues ? g.J0 : nothing))
            @test sort(global_columns(s)) == sort(g.globals)
            @test all(r -> is_copy_row(s, r), g.copyrows) || g.ps === nothing
        end
    end
end

@testset "Row kinds and systems" begin
    g = lifted_nlp(; nseg = 1, resets = true, user_equality = true, periodic = true)
    s = analyze(g.H, g.J; continuity_rows = g.shooting, parameters = g.ps)
    @test nsystems(s) == 1
    @test count(i -> row_kind(s, i) === :multistage, 1:nconstraints(s)) == 2      # periodicity rows
    @test all(row_kind(s, r) === :stage for r in 1:g.m if g.kind[r] === :stage)
    @test count(r -> is_copy_row(s, r), 1:g.m) == g.nstages - 1
    # partial reset rows inside a stage stay ordinary even though they are hinted
    @test any(d -> d.rule === :inside_stage, diagnostics(s))
end

@testset "Known hard case: scalar dynamics, shuffled, no hints" begin
    wrong_somewhere = false
    for seed in 1:6
        g = lifted_nlp(; N = 8, nx = 1, nu = 0, shuffle = true, seed)
        base = (; lcons = g.lcons, ucons = g.ucons)
        s = analyze(g.H, g.J; base...)
        @test any(d -> d.rule === :column_order, diagnostics(s))
        wrong_somewhere |= !isempty(truth_mismatches(s, g))
        # any one of Jacobian values, initial columns or times fixes it
        for extra in (
                (; jacobian_values = (g.J0, g.J1)), (; jacobian_values = g.J0),
                (; initial_columns = g.initial), (; times = g.times),
            )
            s2 = analyze(g.H, g.J; base..., extra...)
            @test isempty(truth_mismatches(s2, g))
            @test !any(d -> d.rule === :column_order, diagnostics(s2))
        end
    end
    @test wrong_somewhere   # column order alone is not enough
end

@testset "Hint contradictions throw" begin
    g = lifted_nlp(; N = 4, periodic = true)
    periodic_rows = 2:3
    # a cycle
    err = try
        analyze(g.H, g.J; continuity_rows = vcat(collect(periodic_rows), collect(g.shooting)))
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("cycle", err.msg) || occursin("second parent", err.msg)
    # fixing an initial column
    err = try
        analyze(g.H, g.J; continuity_rows = periodic_rows, initial_columns = g.initial)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError && occursin("initial", err.msg)
    # a second parent: an unsegmented parameter declared as copied into stages
    h = lifted_nlp(; N = 3, nx = 1, nu = 1)
    q1 = 4   # control of stage 1 (columns: s1 s2 s3 q1 q2 q3)
    Jx = vcat(h.J, sparse([1, 1], [q1, 2], [true, true], 1, h.n))  # extra row: q1 -> s2 again
    err = try
        analyze(h.H, Jx; continuity_rows = vcat(collect(h.shooting), h.m + 1))
        nothing
    catch e
        e
    end
    @test err isa ArgumentError && occursin("fixed by two continuity rows", err.msg)
    Jy = vcat(h.J, sparse([1, 1], [5, 3], [true, true], 1, h.n))   # q2 also fixes s3 twice
    @test_throws ArgumentError analyze(h.H, Jy; continuity_rows = vcat(collect(h.shooting), h.m + 1))
    # rows with several columns on both sides cannot be continuity rows
    Jz = vcat(h.J, sparse([1, 1, 1, 1], [1, 4, 2, 5], trues(4), 1, h.n))
    @test_throws ArgumentError analyze(h.H, Jz; continuity_rows = vcat(collect(h.shooting), h.m + 1))
    # detection: the same rows fall back with a diagnostic
    s = analyze(h.H, Jz; lcons = zeros(h.m + 1), ucons = zeros(h.m + 1))
    @test row_kind(s, h.m + 1) === :multistage
    # a stage with two parents in hint mode suggests segmenting or declaring global
    k = lifted_nlp(; N = 3, nx = 2, nu = 1)
    # stage 3 gets a second parent: row touching stage 1 (two columns) and a free column of stage 3
    s3_q = 9    # columns: s(1..3,1), s(1..3,2), q1..q3 -> q3 = 9
    Jw = vcat(k.J, sparse([1, 1, 1], [1, 4, s3_q], trues(3), 1, k.n))
    err = try
        analyze(k.H, Jw; continuity_rows = vcat(collect(k.shooting), k.m + 1))
        nothing
    catch e
        e
    end
    @test err isa ArgumentError && occursin("add_parameter_segments!", err.msg)
end

@testset "Global columns" begin
    g = lifted_nlp(; N = 5, nglob = 2)
    @test sort(findall(detect_global_columns(BlockOptStructures.adjacency(g.H)))) == g.globals
    s = analyze(g.H, g.J; continuity_rows = g.shooting, global_columns = :none)
    @test nstages(s) == 1          # unsegmented parameters merge all stages
    s = analyze(g.H, g.J; continuity_rows = g.shooting, global_columns = g.globals)
    @test nstages(s) == 5
    @test all(j -> column_role(s, j) === :global, g.globals)
    # single-stage problems stay untouched
    H1 = sparse(trues(4, 4))
    @test !any(detect_global_columns(BlockOptStructures.adjacency(H1)))
    s1 = analyze(H1, spzeros(Bool, 0, 4))
    @test nstages(s1) == 1 && isempty(global_columns(s1))
    # a shared parameter entering linearly: its Hessian row touches two stages only, so
    # the degree rule misses it; the parameter tree marks it as a scalar non-state leaf
    g = lifted_nlp(; N = 5, nglob = 1)
    q = only(g.globals)
    H = copy(g.H)
    for j in 1:g.n
        j == q || g.stage[j] in (1, 2) || (H[q, j] = H[j, q] = false)
    end
    dropzeros!(H)
    @test !any(detect_global_columns(BlockOptStructures.adjacency(H)))
    @test_throws ArgumentError analyze(H, g.J; continuity_rows = g.shooting)
    s = analyze(H, g.J; continuity_rows = g.shooting, parameters = g.ps)
    @test global_columns(s) == [q] && nstages(s) == 5
    @test isempty(truth_mismatches(s, g))
end

@testset "Columns without Hessian coupling" begin
    # A Lagrange cost state enters linearly: its columns are singleton Hessian components.
    for fixed_x0 in (false, true), parents in ([0, 1, 2, 3], [0, 1, 1, 2]), withtimes in (false, true)
        g = lifted_nlp(; parents, nx = 3, fixed_x0, linear_state = true)
        times = withtimes ? g.times : nothing
        s = analyze(g.H, g.J; continuity_rows = g.shooting, times, parameters = g.ps)
        @test isempty(invariant_mismatches(s, g.H, g.J))
        @test any(d -> d.rule === :free_columns, diagnostics(s))
        @test any(d -> d.rule === :column_order, diagnostics(s)) == !withtimes
        # the chain has a unique child everywhere: exact recovery
        parents == [0, 1, 2, 3] && @test isempty(truth_mismatches(s, g))
        @test nstages(s) >= g.nstages
    end
    # a final interval without curvature whose controls enter no row (nothing follows the
    # last node): its dependents form one stage, its controls follow their leaf
    g = lifted_nlp(; N = 4, nx = 2, nu = 2)
    fin = g.stage .== 4
    H = copy(g.H)
    H[fin, :] .= false
    H[:, fin] .= false
    dropzeros!(H)
    J = g.J[g.shooting, :]                 # drop the user row, which reads the last stage
    s = analyze(H, J; continuity_rows = 1:size(J, 1), parameters = g.ps)
    partition(v) = Set(Set(findall(==(k), v)) for k in unique(v))
    @test partition([column_stage(s, j) for j in 1:g.n]) == partition(g.stage)
    @test nstages(s) == 4 && nsystems(s) == 1
    # without hints nothing is placed
    g = lifted_nlp(; nx = 3, linear_state = true)
    @test !any(d -> d.rule === :free_columns, diagnostics(analyze(g.H, g.J)))
end

@testset "Clustering interface" begin
    # A toy strategy defined in the tests: merge consecutive Hessian components pairwise.
    struct PairwiseMerge <: AbstractClustering end
    BlockOptStructures.cluster(::PairwiseMerge, A, isglobal) =
        map(l -> l == 0 ? 0 : cld(l, 2), cluster(HessianComponents(), A, isglobal))
    g = lifted_nlp(; N = 6, nx = 2)
    s = analyze(g.H, g.J; continuity_rows = g.shooting, clustering = PairwiseMerge())
    @test nstages(s) == 3
    @test count(i -> row_kind(s, i) === :continuity, 1:nconstraints(s)) == 2 * 2
    @test count(i -> row_kind(s, i) === :stage, 1:nconstraints(s)) == 1 + 3 * 2     # user row + merged continuity rows
    @test is_hessian_block_diagonal(s)
    @test isempty(invariant_mismatches(s, g.H, g.J))
    # A strategy that cuts Hessian entries is reported as an approximation.
    struct SplitStates <: AbstractClustering end
    BlockOptStructures.cluster(::SplitStates, A, isglobal) = collect(1:size(A, 2))
    s = analyze(g.H, g.J; detect = false, clustering = SplitStates())
    @test !is_hessian_block_diagonal(s)
    # GivenStages: user-supplied map, 0 marks globals
    h = lifted_nlp(; N = 3, nglob = 1)
    s = analyze(h.H, h.J; continuity_rows = h.shooting, clustering = GivenStages(h.stage))
    @test isempty(truth_mismatches(s, h))
    # contract violations throw
    struct Bad <: AbstractClustering end
    BlockOptStructures.cluster(::Bad, A, isglobal) = ones(Int, size(A, 2))
    @test_throws ArgumentError analyze(h.H, h.J; clustering = Bad(), global_columns = h.globals)
    struct Short <: AbstractClustering end
    BlockOptStructures.cluster(::Short, A, isglobal) = [1]
    @test_throws ArgumentError analyze(h.H, h.J; clustering = Short())
end

@testset "Collections" begin
    g = lifted_nlp(; N = 4, nx = 2, nu = 1, nseg = 1, nglob = 1, resets = true, fixed_x0 = true)
    s = analyze(g.H, g.J; continuity_rows = g.shooting, parameters = g.ps)
    cs = collections(s)
    @test [c.name for c in cs] == [
        "initialcondition.initialconditions.u1.parameter", "initialcondition.initialconditions.u2.parameter",
        "parameter.parameters.q1.parameter", "parameter.parameters.p1.parameter", "parameter.parameters.g1.parameter",
    ]
    @test [c.kind for c in cs] == [:state, :state, :control, :parameter, :parameter]
    @test sort(reduce(vcat, scaling_groups(s))) == 1:g.n
    # columns in time order (stage depth, then index)
    for c in cs
        d = [column_stage(s, j) == 0 ? -1 : stage_depth(s, column_stage(s, j)) for j in c.columns]
        @test issorted(d)
    end
    @test all(column_collection(s, j) != 0 for j in 1:g.n)
    # user override of the kind
    s2 = analyze(g.H, g.J; continuity_rows = g.shooting, parameters = g.ps, collection_kind = p -> :parameter)
    @test all(c -> c.kind === :parameter, collections(s2))
    # merge rule (Corleone StageLinkage)
    s3 = merge_collections(s, "parameter.parameters.g1.parameter", ["initialcondition.initialconditions.u2.parameter"])
    @test length(collections(s3)) == 4
    @test first(collections(s3)[2].columns) == only(g.globals)
    s4 = merge_collections(s, "parameter.parameters.g1.parameter", ["link.x"]; kind = :state)
    @test last(collections(s4)).name == "link.x" && last(collections(s4)).kind === :state
    @test_throws ArgumentError merge_collections(s, "nope", ["x"])
    # SciML's initial-state name marks a state leaf (Corleone StageLinkage: `stage_2.u0`)
    @test BlockOptStructures.default_collection_tag([:stage_2, :u0]) === :state
    @test BlockOptStructures.default_collection_tag([:a, :u0, :ps]) === :state
    @test BlockOptStructures.default_collection_tag([:u0x]) === :unknown
    @test_throws DimensionMismatch analyze(g.H, g.J; parameters = (; x = zeros(g.n + 1)))
    @test_throws ArgumentError parameter_leaves((; a = "x"))
    @test isempty(parameter_leaves((; a = Float64[], b = (;))))
end

@testset "Time spans and consistency" begin
    g = lifted_nlp(; N = 4)
    s = analyze(g.H, g.J; continuity_rows = g.shooting, times = g.times)
    @test [first(stage_timespan(s, k)) for k in 1:4] == 0:3
    bad = copy(g.times)
    bad[g.stage .== 4] .= -1.0
    s = analyze(g.H, g.J; continuity_rows = g.shooting, times = bad)
    @test any(d -> d.rule === :time, diagnostics(s))
    @test stage_timespan(analyze(g.H, g.J), 1) === nothing
end

@testset "Value checks" begin
    g = lifted_nlp(; N = 3, nx = 1, nu = 1)
    V = copy(g.J0)
    r = first(g.shooting)
    V[r, g.dep[r]] = 0.0
    dropzeros!(V)
    V2 = copy(V)
    @test_throws ArgumentError analyze(g.H, g.J; continuity_rows = g.shooting, jacobian_values = V)
    s = analyze(g.H, g.J; lcons = g.lcons, ucons = g.ucons, jacobian_values = V2)
    @test row_kind(s, r) !== :continuity
    @test any(d -> d.rule === :fallback, diagnostics(s))
    # nonlinear dependent variable
    V1 = copy(g.J1)
    V1[r, g.dep[r]] = 3.0
    @test_throws ArgumentError analyze(g.H, g.J; continuity_rows = g.shooting, jacobian_values = (g.J0, V1))
end
