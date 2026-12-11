"""
    OCPStage

One stage of a [`StagewiseOCP`](@ref).

  - `parent`: parent stage (`0` for a root).
  - `x`: state-like (dependent) columns.
  - `u`: input-like (free) columns.
  - `dynamics`: continuity rows from the parent; `dynamics[i]` fixes `x[i]`.
  - `constraints`: rows that touch only this stage (kind `:stage`).
  - `multistage`: rows that also reach back to ancestors in the same system.
  - `coupling`: rows that couple stages on different branches or systems.
"""
struct OCPStage
    parent::Int
    x::Vector{Int}
    u::Vector{Int}
    dynamics::Vector{Int}
    constraints::Vector{Int}
    multistage::Vector{Int}
    coupling::Vector{Int}
end

"""
    StagewiseOCP

Stage-wise view of the NLP for Riccati-type and stage-wise OCP solvers: one
[`OCPStage`](@ref) per stage in causal order, plus the global columns and global rows.
Indices refer to the original columns and rows.
"""
struct StagewiseOCP
    stages::Vector{OCPStage}
    global_columns::Vector{Int}
    global_rows::Vector{Int}
end

"""
    ocp_view(s::NLPLayout) -> StagewiseOCP

Per stage: state-like and input-like columns, the continuity rows from the parent with
their row-to-column pairing, the stage constraints and the coupling constraints.
"""
function ocp_view(s::NLPLayout)
    stages = Vector{OCPStage}(undef, nstages(s))
    for k in 1:nstages(s)
        rows = stage_rows(s, k)
        cons = Int[]
        multi = Int[]
        coup = Int[]
        for r in rows
            kind = row_kind(s, r)
            kind === :stage ? push!(cons, r) : kind === :multistage ? push!(multi, r) : push!(coup, r)
        end
        stages[k] = OCPStage(
            stage_parent(s, k), collect(dependent_columns(s, k)), collect(free_columns(s, k)),
            collect(continuity_rows(s, k)), cons, multi, coup
        )
    end
    return StagewiseOCP(stages, copy(global_columns(s)), copy(global_rows(s)))
end

"""
    CondensingChain

A path of stages `stages[1] → stages[2] → …` (each the parent of the next) along which
dependent variables are eliminated.

  - `eliminated[ptr[i]:ptr[i+1]-1]` are the columns of `stages[i]` eliminated by the rows
    `rows[ptr[i]:ptr[i+1]-1]` (row `t` eliminates column `t`). The head stage eliminates
    nothing.
  - `link[i]` tells whether the boundary between `stages[i]` and `stages[i+1]` is a
    system link. Any boundary may be split for partial condensing; system links are the
    natural split points.
"""
struct CondensingChain
    stages::Vector{Int}
    ptr::Vector{Int}
    eliminated::Vector{Int}
    rows::Vector{Int}
    link::BitVector
end

"""
    CondensingDescription

Which variables are eliminated by which rows, chain by chain.

  - `chains`: the [`CondensingChain`](@ref)s, in causal order of their heads.
  - `kept_rows`: continuity rows that are not eliminated (branch cuts, copy rows when
    copies are kept, links when chains stop at systems); they stay constraints.
  - `kept_dependents`: their dependent columns, which then act as free variables.
"""
struct CondensingDescription
    chains::Vector{CondensingChain}
    kept_rows::Vector{Int}
    kept_dependents::Vector{Int}
end

"""
    condensing_description(s::NLPLayout; across_systems = true, eliminate_copies = true)

Decompose the stage forest into chains for condensing. A chain follows, at every stage,
the first child (in causal order) whose continuity rows can be eliminated; other
children start new chains and their incoming rows are kept as constraints.

  - `across_systems = false` stops chains at system links.
  - `eliminate_copies = false` keeps copy rows ([`is_copy_row`](@ref)) as constraints and
    their dependents free.
"""
function condensing_description(s::NLPLayout; across_systems::Bool = true, eliminate_copies::Bool = true)
    S = nstages(s)
    elim(r) = eliminate_copies || !is_copy_row(s, r)
    condensable = falses(S)
    for k in 1:S
        stage_parent(s, k) == 0 && continue
        (across_systems || !is_system_link(s, k)) || continue
        for r in continuity_rows(s, k)
            elim(r) && (condensable[k] = true; break)
        end
    end
    next = zeros(Int, S)          # chosen continuation child
    for k in 1:S
        for c in stage_children(s, k)
            if condensable[c]
                next[k] = c
                break
            end
        end
    end
    chained = falses(S)
    for k in 1:S
        next[k] != 0 && (chained[next[k]] = true)
    end
    chains = CondensingChain[]
    kept_rows = Int[]
    kept_deps = Int[]
    for h in 1:S
        chained[h] && continue
        stages = Int[]
        ptr = [1]
        el = Int[]
        rows = Int[]
        link = BitVector()
        k = h
        while k != 0
            if k != h
                push!(link, is_system_link(s, k))
            end
            for (r, j) in zip(continuity_rows(s, k), dependent_columns(s, k))
                if k != h && elim(r)
                    push!(el, j)
                    push!(rows, r)
                else
                    push!(kept_rows, r)
                    push!(kept_deps, j)
                end
            end
            push!(stages, k)
            push!(ptr, length(el) + 1)
            k = next[k]
        end
        push!(chains, CondensingChain(stages, ptr, el, rows, link))
    end
    return CondensingDescription(chains, kept_rows, kept_deps)
end

"""
    scaling_groups(s::NLPLayout) -> Vector{Vector{Int}}

The columns of each collection ([`collections`](@ref)), in the same order. Solvers can
scale all values of one quantity with a common factor.
"""
scaling_groups(s::NLPLayout) = [copy(c.columns) for c in collections(s)]
