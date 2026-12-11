using BlockOptStructures, SparseArrays, Test
include(joinpath(@__DIR__, "..", "generator.jl"))
include(joinpath(@__DIR__, "..", "checks.jl"))

@testset "Block trees of the core schema" begin
    g = lifted_nlp(; N = 5, nx = 2, nu = 1, nseg = 1, nglob = 1, resets = true, user_equality = true)
    s = analyze(g.H, g.J; continuity_rows = g.shooting, parameters = g.ps, global_columns = g.globals)
    V, K, C = variable_layout(s), collection_layout(s), constraint_layout(s)
    @test block_layout(s, :variables) === V && block_layout(s, :constraints) === C
    @test_throws ArgumentError block_layout(s, :rows)
    # the layout orders are the stage-major permutation
    P = stage_permutation(s)
    @test V.perm == P.colperm && C.perm == P.rowperm
    @test block_kind(V, 1) === :problem && block_range(V, 1) == 1:g.n
    @test length(blocks_of_kind(V, :stage)) == nstages(s) == length(blocks_of_kind(C, :stage))
    @test length(blocks_of_kind(V, :system)) == nsystems(s)
    for (k, vb) in enumerate(sort(blocks_of_kind(V, :stage); by = b -> first(block_range(V, b))))
        @test block_indices(V, vb) == stage_columns(s, k)
        d, f = block_children(V, vb)
        @test block_kind(V, d) === :dependent && block_kind(V, f) === :free
        @test block_indices(V, d) == dependent_columns(s, k)
        @test block_indices(V, f) == free_columns(s, k)
        L, cb = resolve_block(s, block_attribute(V, vb, :rows, BlockRef))
        @test L === C && block_kind(C, cb) === :stage
        mb = first(block_children(C, cb))
        @test block_kind(C, mb) === :matching && block_indices(C, mb) == continuity_rows(s, k)
        @test block_attribute(C, cb, :columns, BlockRef) == BlockRef(:variables, vb)
        p = stage_parent(s, k)
        @test has_block_attribute(V, vb, :parent) == (p != 0)
        @test block_ancestor(V, d, :system) != 0
        # every row of the stage block has the kind of its innermost kind block
        rowkind = Dict(:matching => :continuity, :path => :stage, :multistage => :multistage, :coupling => :coupling)
        for c in block_children(C, cb), r in block_indices(C, c)
            @test row_kind(s, r) === rowkind[block_kind(C, c)]
        end
    end
    gb = findblock(V, :global)
    @test gb !== nothing && sort(collect(block_indices(V, gb))) == global_columns(s)
    @test block_kind(V, leaf_block(V, only(g.globals))) === :global
    # collections: collection-major order of the same columns
    @test sort(K.perm) == 1:g.n
    for (i, c) in enumerate(collections(s))
        b = findblock(K, Symbol(c.name))
        @test collect(block_indices(K, b)) == c.columns
        @test block_attribute(K, b, :kind, Symbol) === c.kind
    end
    # typed attribute access
    vb = first(blocks_of_kind(V, :stage))
    @test_throws ArgumentError block_attribute(V, vb, :rows, Int)
    @test block_attribute(V, vb, :missing, Int, 7) == 7
    @test_throws KeyError block_attribute(V, vb, :missing)
    @test sprint(show, s) isa String && sprint(show, V) isa String
end

# a custom block kind with its own validation
BlockOptStructures.check_block(::Val{:control_part}, nlp::NLPLayout, side::Symbol, b::Int) =
    block_kind(block_layout(nlp, side), block_parent(block_layout(nlp, side), b)) === :free ||
    throw(ArgumentError("a :control_part block must lie in a :free block"))

@testset "Refining layouts with new block kinds" begin
    g = lifted_nlp(; N = 3, nx = 2, nu = 2)
    s = analyze(g.H, g.J; continuity_rows = g.shooting, parameters = g.ps)
    V = variable_layout(s)
    f = first(blocks_of_kind(V, :free))
    r = block_range(V, f)
    s2 = add_blocks(
        s, :variables, [
            BlockSpec(:control_part, :first_control, block_tag(V, f), first(r):first(r); index = 1),
            BlockSpec(:control_part, :second_control, block_tag(V, f), (first(r) + 1):last(r)),
        ]
    )
    V2 = variable_layout(s2)
    b = findblock(V2, :first_control)
    @test b == nblocks(V) + 1 && block_attribute(V2, b, :index, Int) == 1
    @test leaf_block(V2, V2.perm[first(r)]) == b
    # the core queries and existing blocks are unchanged
    @test all(k -> stage_columns(s2, k) == stage_columns(s, k), 1:nstages(s))
    @test column_role(s2, V2.perm[first(r)]) === :free
    @test isempty(invariant_mismatches(s2, g.H, g.J))
    # the custom check rejects a misplaced block
    d = first(blocks_of_kind(V, :dependent))
    @test_throws ArgumentError add_blocks(s, :variables, [BlockSpec(:control_part, :bad, block_tag(V, d), block_range(V, d))])
    # geometry is checked for every kind
    @test_throws ArgumentError add_blocks(s, :variables, [BlockSpec(:anything, :out, block_tag(V, f), (last(r) + 1):(last(r) + 2))])
    @test_throws ArgumentError add_blocks(s, :variables, [BlockSpec(:anything, :problem, :problem, 1:1)])
    @test_throws ArgumentError add_blocks(s, :variables, [BlockSpec(:anything, :x, :nope, 1:1)])
    @test_throws ArgumentError add_blocks(
        s, :variables, [BlockSpec(:a, :a1, block_tag(V, f), r), BlockSpec(:a, :a2, block_tag(V, f), r)]
    )
end

@testset "Invalid trees are rejected" begin
    @test_throws ArgumentError BlockLayout([1, 1], [Block(:problem, :problem, 0, 1:2)])
    @test_throws ArgumentError BlockLayout([1, 2], [Block(:problem, :problem, 0, 1:1)])
    @test_throws ArgumentError BlockLayout([1, 2], [Block(:problem, :problem, 0, 1:2), Block(:x, :x, 3, 1:1)])
    # a stage without :free block
    V = BlockLayout(
        [1], [
            Block(:problem, :problem, 0, 1:1), Block(:system, :s, 1, 1:1), Block(:stage, :k, 2, 1:1),
            Block(:dependent, :d, 3, 1:0),
        ], Dict{Tuple{Int, Symbol}, AttributeValue}((3, :rows) => BlockRef(:constraints, 2))
    )
    C = BlockLayout(
        Int[], [Block(:problem, :problem, 0, 1:0), Block(:stage, :k, 1, 1:0), Block(:matching, :m, 2, 1:0)],
        Dict{Tuple{Int, Symbol}, AttributeValue}((2, :columns) => BlockRef(:variables, 3))
    )
    K = BlockLayout([1], [Block(:problem, :problem, 0, 1:1)])
    @test_throws ArgumentError NLPLayout(V, K, C)
    # with the :free block it is valid
    V = BlockLayout(
        [1], [
            Block(:problem, :problem, 0, 1:1), Block(:system, :s, 1, 1:1), Block(:stage, :k, 2, 1:1),
            Block(:dependent, :d, 3, 1:0), Block(:free, :f, 3, 1:1),
        ], Dict{Tuple{Int, Symbol}, AttributeValue}((3, :rows) => BlockRef(:constraints, 2))
    )
    nlp = NLPLayout(V, K, C)
    @test nstages(nlp) == 1 && free_columns(nlp, 1) == [1]
end
