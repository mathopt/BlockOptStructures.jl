# The NLP layout: a tree of blocks over each of the variables (stage-major order), the
# same variables in collection-major order, and the constraints (stage-major order).

"""
    BlockRef(layout::Symbol, block::Int)

A reference to block `block` of the layout `layout` (`:variables`, `:collections` or
`:constraints`) of the same [`NLPLayout`](@ref). Used as an attribute value to link
blocks, for example a stage to its parent stage or to its constraint rows.
"""
struct BlockRef
    layout::Symbol
    block::Int
end

"""
    AttributeValue

The types an attribute of a block can hold: `Bool`, `Int`, `Float64`, `Symbol`,
`String`, `NTuple{2, Float64}`, `Vector{Int}`, `Vector{Symbol}` and [`BlockRef`](@ref).
"""
const AttributeValue = Union{
    Bool, Int, Float64, Symbol, String, NTuple{2, Float64}, Vector{Int}, Vector{Symbol}, BlockRef,
}

"""
    Block(kind::Symbol, tag::Symbol, parent::Int, range::UnitRange{Int})

One block of a [`BlockLayout`](@ref): a contiguous `range` of positions in the layout's
order. `kind` is open: the core uses the kinds listed in [`NLPLayout`](@ref), algorithms
may add their own (see [`add_blocks`](@ref) and [`check_block`](@ref)). `tag` is unique
within the layout. `parent` is the index of the enclosing block (`0` for the root).
"""
struct Block
    kind::Symbol
    tag::Symbol
    parent::Int
    range::UnitRange{Int}
end

"""
    BlockLayout

A tree of [`Block`](@ref)s over one ordering of the variables or the constraints.

  - `perm[i]` is the original index at position `i`; `invperm` is its inverse.
  - Block `1` is the root; it covers all positions. Every other block lies inside its
    parent's range, siblings do not overlap, and parents come before their children.
  - Attributes are typed values ([`AttributeValue`](@ref)) keyed by block and name.

Query it with [`nblocks`](@ref), [`block_kind`](@ref), [`block_tag`](@ref),
[`block_parent`](@ref), [`block_children`](@ref), [`block_range`](@ref),
[`block_indices`](@ref), [`findblock`](@ref), [`blocks_of_kind`](@ref),
[`leaf_block`](@ref), [`block_attribute`](@ref) and [`has_block_attribute`](@ref).
"""
struct BlockLayout
    perm::Vector{Int}
    invperm::Vector{Int}
    blocks::Vector{Block}
    childptr::Vector{Int}
    children::Vector{Int}
    leaf::Vector{Int}
    tags::Dict{Symbol, Int}
    attributes::Dict{Tuple{Int, Symbol}, AttributeValue}
end

function BlockLayout(
        perm::Vector{Int}, blocks::Vector{Block},
        attributes::Dict{Tuple{Int, Symbol}, AttributeValue} = Dict{Tuple{Int, Symbol}, AttributeValue}()
    )
    N = length(perm)
    isperm(perm) || throw(ArgumentError("The layout order is not a permutation of 1:$N."))
    isempty(blocks) && throw(ArgumentError("A layout needs a root block."))
    root = blocks[1]
    (root.parent == 0 && root.range == 1:N) ||
        throw(ArgumentError("Block 1 must be the root: parent 0 and range 1:$N."))
    nb = length(blocks)
    tags = Dict{Symbol, Int}()
    for (b, blk) in enumerate(blocks)
        haskey(tags, blk.tag) && throw(ArgumentError("Block tag $(blk.tag) is used twice."))
        tags[blk.tag] = b
        b == 1 && continue
        0 < blk.parent < b ||
            throw(ArgumentError("Block $b ($(blk.tag)) must have a parent among the blocks before it."))
        pr = blocks[blk.parent].range
        r = blk.range
        inside = isempty(r) ? first(pr) <= first(r) <= last(pr) + 1 : first(pr) <= first(r) && last(r) <= last(pr)
        inside || throw(ArgumentError("Block $(blk.tag) (positions $r) does not lie inside its parent $(blocks[blk.parent].tag) (positions $pr)."))
    end
    parents = Int[blk.parent for blk in blocks]
    childptr, children = bucket(parents, nb)
    for b in 1:nb
        kids = view(children, childptr[b]:(childptr[b + 1] - 1))
        sort!(kids; by = c -> (first(blocks[c].range), length(blocks[c].range)))
        for i in 2:length(kids)
            a, c = blocks[kids[i - 1]].range, blocks[kids[i]].range
            (isempty(a) || isempty(c) || last(a) < first(c)) ||
                throw(ArgumentError("Sibling blocks $(blocks[kids[i - 1]].tag) and $(blocks[kids[i]].tag) overlap."))
        end
    end
    leaf = zeros(Int, N)
    for b in 1:nb, i in blocks[b].range
        leaf[i] = b   # children come after their parents, so the innermost block wins
    end
    for (b, _) in keys(attributes)
        1 <= b <= nb || throw(ArgumentError("An attribute refers to block $b; the layout has $nb blocks."))
    end
    return BlockLayout(perm, invperm(perm), blocks, childptr, children, leaf, tags, attributes)
end

"""
    nblocks(L::BlockLayout) -> Int

Number of blocks, the root included.
"""
nblocks(L::BlockLayout) = length(L.blocks)

"""
    block_kind(L::BlockLayout, b) -> Symbol
"""
block_kind(L::BlockLayout, b::Integer) = L.blocks[b].kind

"""
    block_tag(L::BlockLayout, b) -> Symbol
"""
block_tag(L::BlockLayout, b::Integer) = L.blocks[b].tag

"""
    block_parent(L::BlockLayout, b) -> Int

The enclosing block, `0` for the root.
"""
block_parent(L::BlockLayout, b::Integer) = L.blocks[b].parent

"""
    block_children(L::BlockLayout, b)

Child blocks of `b` in layout order.
"""
block_children(L::BlockLayout, b::Integer) = view(L.children, L.childptr[b]:(L.childptr[b + 1] - 1))

"""
    block_range(L::BlockLayout, b) -> UnitRange{Int}

Positions of block `b` in the layout's order.
"""
block_range(L::BlockLayout, b::Integer) = L.blocks[b].range

"""
    block_indices(L::BlockLayout, b)

Original indices (columns or rows) of block `b`, in layout order.
"""
block_indices(L::BlockLayout, b::Integer) = view(L.perm, L.blocks[b].range)

"""
    findblock(L::BlockLayout, tag::Symbol) -> Union{Int, Nothing}
"""
findblock(L::BlockLayout, tag::Symbol) = get(L.tags, tag, nothing)

"""
    blocks_of_kind(L::BlockLayout, kind::Symbol) -> Vector{Int}

Blocks of kind `kind`, in block order.
"""
blocks_of_kind(L::BlockLayout, kind::Symbol) = Int[b for b in eachindex(L.blocks) if L.blocks[b].kind === kind]

"""
    leaf_block(L::BlockLayout, i) -> Int

The innermost block containing original index `i`.
"""
leaf_block(L::BlockLayout, i::Integer) = L.leaf[L.invperm[i]]

"""
    block_attribute(L::BlockLayout, b, name) -> AttributeValue
    block_attribute(L::BlockLayout, b, name, ::Type{T}) -> T
    block_attribute(L::BlockLayout, b, name, ::Type{T}, default) -> T

Attribute `name` of block `b`. The typed forms check the type (and are inferable);
the last one returns `default` if the attribute is absent.
"""
block_attribute(L::BlockLayout, b::Integer, name::Symbol) = L.attributes[(Int(b), name)]
function block_attribute(L::BlockLayout, b::Integer, name::Symbol, ::Type{T}) where {T}
    v = L.attributes[(Int(b), name)]
    v isa T || throw(ArgumentError("Attribute $name of block $(block_tag(L, b)) is a $(typeof(v)), not a $T."))
    return v
end
function block_attribute(L::BlockLayout, b::Integer, name::Symbol, ::Type{T}, default::T) where {T}
    v = get(L.attributes, (Int(b), name), default)
    v isa T || throw(ArgumentError("Attribute $name of block $(block_tag(L, b)) is a $(typeof(v)), not a $T."))
    return v
end

"""
    has_block_attribute(L::BlockLayout, b, name) -> Bool
"""
has_block_attribute(L::BlockLayout, b::Integer, name::Symbol) = haskey(L.attributes, (Int(b), name))

"""
    block_ancestor(L::BlockLayout, b, kind::Symbol) -> Int

The nearest block of kind `kind` enclosing `b` (`b` itself included), or `0`.
"""
function block_ancestor(L::BlockLayout, b::Integer, kind::Symbol)
    while b != 0
        L.blocks[b].kind === kind && return Int(b)
        b = L.blocks[b].parent
    end
    return 0
end

function Base.show(io::IO, ::MIME"text/plain", L::BlockLayout)
    print(io, "BlockLayout: ", length(L.perm), " positions, ", nblocks(L), " blocks")
    kinds = unique(blk.kind for blk in L.blocks)
    print(io, " (", join(("$(count(blk -> blk.kind === k, L.blocks)) $k" for k in kinds), ", "), ")")
    return nothing
end
Base.show(io::IO, L::BlockLayout) = show(io, MIME"text/plain"(), L)

# ---------------------------------------------------------------------------
# Tables derived from the trees: O(1) answers for the stage queries

struct _Tables
    ncols::Int
    nrows::Int
    stageblock::Vector{Int}        # stage -> variable :stage block
    rowblock::Vector{Int}          # stage -> constraint :stage block
    stageof::Vector{Int}           # variable block -> stage (0 if not a stage)
    depptr::Vector{Int}
    deps::Vector{Int}
    deprows::Vector{Int}
    freeptr::Vector{Int}
    free::Vector{Int}
    colptr::Vector{Int}
    cols::Vector{Int}
    rowptr::Vector{Int}
    rows::Vector{Int}
    parent::Vector{Int}
    childptr::Vector{Int}
    children::Vector{Int}
    system::Vector{Int}
    nsystems::Int
    depth::Vector{Int}
    link::BitVector
    timespan::Union{Nothing, Vector{NTuple{2, Float64}}}
    column_stage::Vector{Int}
    column_role::Vector{Symbol}
    column_collection::Vector{Int}
    global_cols::Vector{Int}
    row_stage::Vector{Int}
    row_kind::Vector{Symbol}
    row_dependent::Vector{Int}
    copy_rows::BitVector
    global_rowlist::Vector{Int}
    collections::Vector{Collection}
end

const _ROW_KINDS = (matching = :continuity, path = :stage, multistage = :multistage, coupling = :coupling)

function _only_child(L::BlockLayout, b::Int, kind::Symbol, what::String)
    found = 0
    for c in block_children(L, b)
        if L.blocks[c].kind === kind
            found == 0 || throw(ArgumentError("$what $(block_tag(L, b)) has several :$kind blocks."))
            found = c
        end
    end
    found == 0 && throw(ArgumentError("$what $(block_tag(L, b)) has no :$kind block."))
    return found
end

function _derive(V::BlockLayout, K::BlockLayout, C::BlockLayout)
    n, m = length(V.perm), length(C.perm)
    length(K.perm) == n ||
        throw(ArgumentError("The collection layout has $(length(K.perm)) positions, the variable layout $n."))
    vroot = block_children(V, 1)
    # stages in layout order
    stageblock = sort!(blocks_of_kind(V, :stage); by = b -> first(V.blocks[b].range))
    S = length(stageblock)
    stageof = zeros(Int, nblocks(V))
    for (k, b) in enumerate(stageblock)
        isempty(V.blocks[b].range) && throw(ArgumentError("Stage $(block_tag(V, b)) is empty."))
        stageof[b] = k
    end
    systems = sort!(blocks_of_kind(V, :system); by = b -> first(V.blocks[b].range))
    sysof = zeros(Int, nblocks(V))
    for (i, b) in enumerate(systems)
        sysof[b] = i
    end
    parent = zeros(Int, S)
    system = zeros(Int, S)
    depth = zeros(Int, S)
    link = falses(S)
    rowblock = zeros(Int, S)
    hastime = S > 0 && has_block_attribute(V, stageblock[1], :timespan)
    spanvec = Vector{NTuple{2, Float64}}(undef, hastime ? S : 0)
    depptr = ones(Int, S + 1)
    freeptr = ones(Int, S + 1)
    colptr = ones(Int, S + 1)
    rowptr = ones(Int, S + 1)
    deps, deprows, free, cols, rows = Int[], Int[], Int[], Int[], Int[]
    column_stage = zeros(Int, n)
    column_role = fill(:none, n)
    row_stage = zeros(Int, m)
    row_kind = fill(:none, m)
    row_dependent = zeros(Int, m)
    copy_rows = falses(m)
    cstageof = zeros(Int, nblocks(C))
    for (k, b) in enumerate(stageblock)
        sb = block_ancestor(V, V.blocks[b].parent, :system)
        sb == 0 && throw(ArgumentError("Stage $(block_tag(V, b)) is not inside a :system block."))
        system[k] = sysof[sb]
        if has_block_attribute(V, b, :parent)
            ref = block_attribute(V, b, :parent, BlockRef)
            (ref.layout === :variables && 1 <= ref.block <= nblocks(V) && stageof[ref.block] != 0) ||
                throw(ArgumentError("The :parent of stage $(block_tag(V, b)) is not a variable :stage block."))
            p = stageof[ref.block]
            p < k || throw(ArgumentError("Stage $(block_tag(V, b)) comes before its parent; stages must be in causal order."))
            parent[k] = p
            depth[k] = depth[p] + 1
        end
        link[k] = block_attribute(V, b, :link, Bool, false)
        hastime && (spanvec[k] = block_attribute(V, b, :timespan, NTuple{2, Float64}))
        db = _only_child(V, b, :dependent, "Stage")
        fb = _only_child(V, b, :free, "Stage")
        dr, fr, sr = V.blocks[db].range, V.blocks[fb].range, V.blocks[b].range
        (first(dr) == first(sr) && first(fr) == last(dr) + 1 && last(fr) == last(sr)) ||
            throw(ArgumentError("Stage $(block_tag(V, b)) must be its :dependent block followed by its :free block."))
        ref = block_attribute(V, b, :rows, BlockRef)
        (ref.layout === :constraints && 1 <= ref.block <= nblocks(C) && C.blocks[ref.block].kind === :stage) ||
            throw(ArgumentError("The :rows of stage $(block_tag(V, b)) is not a constraint :stage block."))
        cb = ref.block
        cstageof[cb] == 0 || throw(ArgumentError("Two stages share the constraint block $(block_tag(C, cb))."))
        cstageof[cb] = k
        rowblock[k] = cb
        mb = _only_child(C, cb, :matching, "Constraint stage")
        length(C.blocks[mb].range) == length(dr) ||
            throw(ArgumentError("Stage $(block_tag(V, b)) has $(length(dr)) dependent columns but $(length(C.blocks[mb].range)) matching rows."))
        first(C.blocks[mb].range) == first(C.blocks[cb].range) ||
            throw(ArgumentError("The matching rows of $(block_tag(C, cb)) must come first."))
        for (j, r) in zip(view(V.perm, dr), view(C.perm, C.blocks[mb].range))
            push!(deps, j)
            push!(deprows, r)
            row_dependent[r] = j
            column_role[j] = :dependent
        end
        for r in block_attribute(C, mb, :copies, Vector{Int}, Int[])
            1 <= r <= m || throw(ArgumentError("A copy row of $(block_tag(C, mb)) is out of range."))
            copy_rows[r] = true
        end
        for j in view(V.perm, fr)
            push!(free, j)
            column_role[j] = :free
        end
        for j in view(V.perm, sr)
            push!(cols, j)
            column_stage[j] = k
        end
        for c in block_children(C, cb)
            c == mb && continue
            for r in block_indices(C, c)
                push!(rows, r)
            end
        end
        depptr[k + 1] = length(deps) + 1
        freeptr[k + 1] = length(free) + 1
        colptr[k + 1] = length(cols) + 1
        rowptr[k + 1] = length(rows) + 1
    end
    spans = hastime ? spanvec : nothing
    childptr, children = bucket(parent, S)
    # globals: the :global blocks below the roots
    gv = [b for b in vroot if V.blocks[b].kind === :global]
    gc = [b for b in block_children(C, 1) if C.blocks[b].kind === :global]
    (length(gv) <= 1 && length(gc) <= 1) || throw(ArgumentError("A layout has several :global blocks."))
    global_cols = isempty(gv) ? Int[] : sort!(collect(block_indices(V, only(gv))))
    global_rowlist = isempty(gc) ? Int[] : sort!(collect(block_indices(C, only(gc))))
    for j in global_cols
        column_role[j] = :global
    end
    bad = findfirst(==(:none), column_role)
    bad === nothing || throw(ArgumentError("Column $bad lies in no stage and in no :global block."))
    # row kinds and stages from the innermost row-kind block
    for i in 1:m
        b = C.leaf[i]
        kind = :none
        while b != 0
            k = C.blocks[b].kind
            if k === :global
                kind = :global
                break
            elseif haskey(_ROW_KINDS, k)
                kind = _ROW_KINDS[k]
                break
            end
            b = C.blocks[b].parent
        end
        kind === :none && throw(ArgumentError("Row $(C.perm[i]) lies in no :matching, :path, :multistage, :coupling or :global block."))
        r = C.perm[i]
        row_kind[r] = kind
        if kind !== :global
            cb = block_ancestor(C, b, :stage)
            (cb != 0 && cstageof[cb] != 0) || throw(ArgumentError("Row $r lies in no constraint stage of a variable stage."))
            row_stage[r] = cstageof[cb]
        end
    end
    # collections
    colls = Collection[]
    colcoll = zeros(Int, n)
    for b in sort!(blocks_of_kind(K, :collection); by = b -> first(K.blocks[b].range))
        cols_b = collect(block_indices(K, b))
        push!(
            colls, Collection(
                block_attribute(K, b, :name, String), block_attribute(K, b, :path, Vector{Symbol}),
                block_attribute(K, b, :kind, Symbol), cols_b,
            )
        )
        for j in cols_b
            colcoll[j] = length(colls)
        end
    end
    return _Tables(
        n, m, stageblock, rowblock, stageof, depptr, deps, deprows, freeptr, free, colptr, cols, rowptr, rows,
        parent, childptr, children, system, length(systems), depth, link, spans,
        column_stage, column_role, colcoll, global_cols, row_stage, row_kind, row_dependent,
        copy_rows, global_rowlist, colls,
    )
end

# ---------------------------------------------------------------------------

"""
    NLPLayout

The result of [`analyze`](@ref): the structure of a nonlinear program as three
[`BlockLayout`](@ref)s, with diagnostics.

  - `variables`: stage-major order. Kinds produced by the core:

    ```
    :problem
    ├─ :system          (one per system)
    │  └─ :stage        attributes :parent (BlockRef), :link (Bool), :timespan,
    │     │             :rows (BlockRef to the constraint stage)
    │     ├─ :dependent ordered like the :matching rows of the stage
    │     └─ :free      possibly empty
    └─ :global
    ```

  - `collections`: the same variables in collection-major order: `:collection` blocks
    with attributes `:name` (String), `:path` (`Vector{Symbol}`) and `:kind`
    (`:state`, `:control`, `:parameter` or `:unknown`), then `:uncollected`.
  - `constraints`: stage-major order:

    ```
    :problem
    ├─ :system
    │  └─ :stage        attribute :columns (BlockRef to the variable stage)
    │     ├─ :matching  continuity rows; row i fixes dependent column i;
    │     │             attribute :copies (parameter copy rows)
    │     ├─ :path      rows inside the stage (row kind :stage)
    │     ├─ :multistage, :coupling
    └─ :global
    ```

Every block is a contiguous range of its layout's order. The stage-level queries
([`nstages`](@ref), [`stage_columns`](@ref), [`row_kind`](@ref), …) answer from tables
derived from the trees at construction. Algorithms refine the trees with
[`add_blocks`](@ref); [`check_block`](@ref) validates every block at construction.
"""
struct NLPLayout
    variables::BlockLayout
    collections::BlockLayout
    constraints::BlockLayout
    tables::_Tables
    hessian_block_diagonal::Bool
    diagnostics::Vector{Diagnostic}
    function NLPLayout(
            variables::BlockLayout, collections::BlockLayout, constraints::BlockLayout;
            hessian_block_diagonal::Bool = true, diagnostics::Vector{Diagnostic} = Diagnostic[]
        )
        tables = _derive(variables, collections, constraints)
        nlp = new(variables, collections, constraints, tables, hessian_block_diagonal, diagnostics)
        for side in (:variables, :collections, :constraints)
            L = block_layout(nlp, side)
            for b in eachindex(L.blocks)
                _run_check(L.blocks[b].kind, nlp, side, b)
            end
        end
        return nlp
    end
end

"""
    block_layout(nlp::NLPLayout, side::Symbol) -> BlockLayout

`side` is `:variables`, `:collections` or `:constraints`.
"""
function block_layout(nlp::NLPLayout, side::Symbol)
    side === :variables && return nlp.variables
    side === :collections && return nlp.collections
    side === :constraints && return nlp.constraints
    throw(ArgumentError("side must be :variables, :collections or :constraints, got :$side."))
end

"""
    variable_layout(nlp::NLPLayout) -> BlockLayout

The variables in stage-major order.
"""
variable_layout(nlp::NLPLayout) = nlp.variables

"""
    collection_layout(nlp::NLPLayout) -> BlockLayout

The variables in collection-major order.
"""
collection_layout(nlp::NLPLayout) = nlp.collections

"""
    constraint_layout(nlp::NLPLayout) -> BlockLayout

The constraints in stage-major order.
"""
constraint_layout(nlp::NLPLayout) = nlp.constraints

"""
    resolve_block(nlp::NLPLayout, ref::BlockRef) -> Tuple{BlockLayout, Int}
"""
resolve_block(nlp::NLPLayout, ref::BlockRef) = (block_layout(nlp, ref.layout), ref.block)

"""
    check_block(::Val{kind}, nlp::NLPLayout, side::Symbol, b::Int)

Validation hook, called for every block when an [`NLPLayout`](@ref) is built. Add a
method for your own block kinds; throw an `ArgumentError` if block `b` of layout
`side` is invalid. The fallback accepts every block.
"""
check_block(::Val, ::NLPLayout, ::Symbol, ::Int) = nothing

# The hook dispatches on the block kind at run time: that is what keeps kinds open.
# This barrier is the only dynamic call of the layout code.
@noinline _run_check(kind::Symbol, nlp, side::Symbol, b::Int) = (check_block(Val(kind), nlp, side, b); nothing)

function check_block(::Val{:system}, nlp::NLPLayout, side::Symbol, b::Int)
    side === :collections && throw(ArgumentError("The collection layout has no :system blocks."))
    L = block_layout(nlp, side)
    block_parent(L, b) == 1 || throw(ArgumentError("System $(block_tag(L, b)) must be a child of the root."))
    for c in block_children(L, b)
        block_kind(L, c) === :stage || throw(ArgumentError("System $(block_tag(L, b)) has a child of kind :$(block_kind(L, c)); systems hold stages."))
    end
    return nothing
end

function check_block(::Val{:stage}, nlp::NLPLayout, side::Symbol, b::Int)
    side === :constraints || return nothing
    L = nlp.constraints
    ref = block_attribute(L, b, :columns, BlockRef)
    t = nlp.tables
    k = ref.layout === :variables && 1 <= ref.block <= length(t.stageof) ? t.stageof[ref.block] : 0
    (k != 0 && t.rowblock[k] == b) ||
        throw(ArgumentError("The :columns of constraint stage $(block_tag(L, b)) does not point back to its variable stage."))
    return nothing
end

function check_block(::Val{:global}, nlp::NLPLayout, side::Symbol, b::Int)
    L = block_layout(nlp, side)
    block_parent(L, b) == 1 || throw(ArgumentError("The :global block must be a child of the root."))
    return nothing
end

function check_block(::Val{:collection}, nlp::NLPLayout, side::Symbol, b::Int)
    side === :collections || throw(ArgumentError(":collection blocks belong to the collection layout."))
    return nothing
end

# ---------------------------------------------------------------------------
# Refinement

"""
    BlockSpec(kind, tag, parent, range; attributes...)

A new block for [`add_blocks`](@ref): `parent` is the tag of an existing block (or of
an earlier new block), `range` its positions in the layout's order.
"""
struct BlockSpec
    kind::Symbol
    tag::Symbol
    parent::Symbol
    range::UnitRange{Int}
    attributes::Vector{Pair{Symbol, AttributeValue}}
end
BlockSpec(kind::Symbol, tag::Symbol, parent::Symbol, range::UnitRange{Int}; attributes...) =
    BlockSpec(kind, tag, parent, range, Pair{Symbol, AttributeValue}[k => v for (k, v) in attributes])

"""
    add_blocks(nlp::NLPLayout, side::Symbol, specs::AbstractVector{BlockSpec}) -> NLPLayout

A new layout whose `side` layout has the blocks `specs` added (existing block indices
and [`BlockRef`](@ref)s stay valid). The result is validated, including
[`check_block`](@ref) for the new kinds. Use it to attach structure that an algorithm
needs, for example splitting the `:free` block of a stage into controls and parameters,
or sub-blocks of a Hessian block.
"""
function add_blocks(nlp::NLPLayout, side::Symbol, specs::AbstractVector{BlockSpec})
    L = block_layout(nlp, side)
    blocks = copy(L.blocks)
    attrs = copy(L.attributes)
    tags = copy(L.tags)
    for s in specs
        p = get(tags, s.parent, 0)
        p == 0 && throw(ArgumentError("No block tagged $(s.parent) in the $side layout."))
        push!(blocks, Block(s.kind, s.tag, p, s.range))
        haskey(tags, s.tag) && throw(ArgumentError("Block tag $(s.tag) is used twice."))
        tags[s.tag] = length(blocks)
        for (k, v) in s.attributes
            attrs[(length(blocks), k)] = v
        end
    end
    newL = BlockLayout(copy(L.perm), blocks, attrs)
    V = side === :variables ? newL : nlp.variables
    K = side === :collections ? newL : nlp.collections
    C = side === :constraints ? newL : nlp.constraints
    return NLPLayout(V, K, C; hessian_block_diagonal = nlp.hessian_block_diagonal, diagnostics = copy(nlp.diagnostics))
end

# ---------------------------------------------------------------------------
# Building the core layouts from per-stage lists (used by analyze)

function _build_layout(
        n::Int, m::Int, system::Vector{Int}, parent::Vector{Int}, link::BitVector,
        timespan::Union{Nothing, Vector{NTuple{2, Float64}}},
        deps::Vector{Vector{Int}}, deprows::Vector{Vector{Int}}, copies::Vector{Vector{Int}},
        free::Vector{Vector{Int}}, rowgroups::Vector{NTuple{3, Vector{Int}}},
        global_cols::Vector{Int}, global_rows::Vector{Int}, colls::Vector{Collection};
        hessian_block_diagonal::Bool, diagnostics::Vector{Diagnostic}
    )
    S = length(parent)
    nsys = S == 0 ? 0 : maximum(system)
    vperm, cperm = Int[], Int[]
    vblocks = Block[Block(:problem, :problem, 0, 1:n)]
    cblocks = Block[Block(:problem, :problem, 0, 1:m)]
    vattr = Dict{Tuple{Int, Symbol}, AttributeValue}()
    cattr = Dict{Tuple{Int, Symbol}, AttributeValue}()
    vstage = zeros(Int, S)
    k = 1
    for sys in 1:nsys
        vs = length(vblocks) + 1
        cs = length(cblocks) + 1
        push!(vblocks, Block(:system, Symbol(:system_, sys), 1, 1:0))
        push!(cblocks, Block(:system, Symbol(:system_, sys), 1, 1:0))
        v0, c0 = length(vperm) + 1, length(cperm) + 1
        while k <= S && system[k] == sys
            vb = length(vblocks) + 1
            cb = length(cblocks) + 1
            vstage[k] = vb
            a = length(vperm) + 1
            append!(vperm, deps[k])
            append!(vperm, free[k])
            push!(vblocks, Block(:stage, Symbol(:stage_, k), vs, a:length(vperm)))
            push!(vblocks, Block(:dependent, Symbol(:stage_, k, :_dependent), vb, a:(a + length(deps[k]) - 1)))
            push!(vblocks, Block(:free, Symbol(:stage_, k, :_free), vb, (a + length(deps[k])):length(vperm)))
            parent[k] == 0 || (vattr[(vb, :parent)] = BlockRef(:variables, vstage[parent[k]]))
            link[k] && (vattr[(vb, :link)] = true)
            timespan === nothing || (vattr[(vb, :timespan)] = timespan[k])
            vattr[(vb, :rows)] = BlockRef(:constraints, cb)
            r0 = length(cperm) + 1
            append!(cperm, deprows[k])
            mb = cb + 1
            sub = Block[Block(:matching, Symbol(:stage_, k, :_matching), cb, r0:length(cperm))]
            isempty(copies[k]) || (cattr[(mb, :copies)] = copies[k])
            for (kind, rs) in zip((:path, :multistage, :coupling), rowgroups[k])
                isempty(rs) && continue
                a2 = length(cperm) + 1
                append!(cperm, rs)
                push!(sub, Block(kind, Symbol(:stage_, k, :_, kind), cb, a2:length(cperm)))
            end
            push!(cblocks, Block(:stage, Symbol(:stage_, k), cs, r0:length(cperm)))
            append!(cblocks, sub)
            cattr[(cb, :columns)] = BlockRef(:variables, vb)
            k += 1
        end
        vblocks[vs] = Block(:system, Symbol(:system_, sys), 1, v0:length(vperm))
        cblocks[cs] = Block(:system, Symbol(:system_, sys), 1, c0:length(cperm))
    end
    a = length(vperm) + 1
    append!(vperm, global_cols)
    push!(vblocks, Block(:global, :global, 1, a:length(vperm)))
    a = length(cperm) + 1
    append!(cperm, global_rows)
    push!(cblocks, Block(:global, :global, 1, a:length(cperm)))
    V = BlockLayout(vperm, vblocks, vattr)
    C = BlockLayout(cperm, cblocks, cattr)
    K = _collection_layout(n, colls)
    return NLPLayout(V, K, C; hessian_block_diagonal, diagnostics)
end

function _collection_layout(n::Int, colls::Vector{Collection})
    perm = Int[]
    blocks = Block[Block(:problem, :problem, 0, 1:n)]
    attr = Dict{Tuple{Int, Symbol}, AttributeValue}()
    seen = falses(n)
    for c in colls
        a = length(perm) + 1
        for j in c.columns
            seen[j] && throw(ArgumentError("Column $j lies in several collections."))
            seen[j] = true
            push!(perm, j)
        end
        push!(blocks, Block(:collection, Symbol(c.name), 1, a:length(perm)))
        b = length(blocks)
        attr[(b, :name)] = c.name
        attr[(b, :path)] = copy(c.path)
        attr[(b, :kind)] = c.kind
    end
    a = length(perm) + 1
    for j in 1:n
        seen[j] || push!(perm, j)
    end
    a <= length(perm) && push!(blocks, Block(:uncollected, :uncollected, 1, a:length(perm)))
    return BlockLayout(perm, blocks, attr)
end
