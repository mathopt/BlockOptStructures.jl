# Front ends: OptimizationProblem and duck-typed lifted problems.

"""
    hessian_pattern(prob::OptimizationProblem) -> Union{Nothing, AbstractMatrix}

The Lagrangian Hessian pattern carried by `prob`: `lag_hess_prototype` if present,
otherwise `hess_prototype` (which then must describe the Lagrangian, as Corleone's
does), otherwise `nothing`.
"""
function hessian_pattern(prob::SciMLBase.OptimizationProblem)
    f = prob.f
    f.lag_hess_prototype === nothing || return f.lag_hess_prototype
    return f.hess_prototype
end

"""
    jacobian_pattern(prob::OptimizationProblem) -> Union{Nothing, AbstractMatrix}

The constraint Jacobian pattern `cons_jac_prototype` of `prob`, an empty `0 × n`
pattern if `prob` has no constraints, or `nothing`.
"""
function jacobian_pattern(prob::SciMLBase.OptimizationProblem)
    f = prob.f
    f.cons_jac_prototype === nothing || return f.cons_jac_prototype
    f.cons === nothing && return spzeros(Bool, 0, length(prob.u0))
    return nothing
end

"""
    analyze(prob::OptimizationProblem; kwargs...) -> NLPLayout

Analyze an `OptimizationProblem` using its prototypes (see [`hessian_pattern`](@ref)
and [`jacobian_pattern`](@ref)) and its constraint bounds `lcons`/`ucons`. Keyword
arguments are those of [`analyze(H, J)`](@ref analyze); `hessian` and `jacobian`
override the prototypes. Load SparseConnectivityTracer to compute missing patterns with
[`trace_patterns`](@ref).
"""
function analyze(
        prob::SciMLBase.OptimizationProblem;
        hessian = hessian_pattern(prob), jacobian = jacobian_pattern(prob),
        lcons = prob.lcons, ucons = prob.ucons, kwargs...
    )
    hessian === nothing && throw(ArgumentError("The problem carries no Hessian pattern. Pass `lag_hess_prototype` (or `hess_prototype` for the Lagrangian) to the OptimizationFunction, pass `hessian`, or load SparseConnectivityTracer and use `trace_patterns`."))
    jacobian === nothing && throw(ArgumentError("The problem carries no constraint Jacobian pattern. Pass `cons_jac_prototype` to the OptimizationFunction, pass `jacobian`, or load SparseConnectivityTracer and use `trace_patterns`."))
    lc, uc = lcons === nothing || ucons === nothing ? (nothing, nothing) : (lcons, ucons)
    return analyze(hessian, jacobian; lcons = lc, ucons = uc, kwargs...)
end

"""
    lifted_hints(model; nuser = nothing) -> NamedTuple

Hints for a lifted (multiple-shooting) model, read by duck typing. `model` must have the
properties `ps` (parameter tree whose packing equals the optimization vector), `lcons`,
`ucons` and `nshooting`, with Corleone's row convention: `nuser` user (path) rows, then
`nshooting` shooting rows, then for multistage models the linkage and parameter rows.

  - The shooting rows `nuser+1 : nuser+nshooting` become exact `continuity_rows` hints.
    Hinted rows inside one stage (partial resets, parameter matches inside a merged
    stage) stay ordinary constraints.
  - Continuity rows among the other equality rows are detected (`detect = true`); they
    start a new system (`link_detected = true`), as Corleone's `StageLinkage` does.
  - `nuser` defaults to the single-phase rule `length(lcons) - nshooting`. If the keys of
    `ps` are `stage_1, stage_2, …` (a multistage model) and `nuser` is not given, the
    rows after the shooting block cannot be told apart from it: no row is hinted and
    detection alone is used (systems are then whole trees). Pass `nuser` (the number of
    path rows) for exact hints.
"""
function lifted_hints(model; nuser::Union{Nothing, Integer} = nothing)
    lcons = getproperty(model, :lcons)
    ps = getproperty(model, :ps)
    nshooting = Int(getproperty(model, :nshooting))
    m = length(lcons)
    0 <= nshooting <= m || throw(ArgumentError("nshooting = $nshooting does not fit $m constraint rows."))
    if nuser === nothing && _is_multistage_tree(ps)
        return (;
            continuity_rows = nothing, detect = true, link_detected = false, parameters = ps,
            lcons = lcons, ucons = getproperty(model, :ucons),
        )
    end
    nu = nuser === nothing ? m - nshooting : Int(nuser)
    0 <= nu && nu + nshooting <= m ||
        throw(ArgumentError("nuser = $nu and nshooting = $nshooting do not fit $m constraint rows."))
    return (;
        continuity_rows = (nu + 1):(nu + nshooting), detect = true, link_detected = true,
        parameters = ps, lcons = lcons, ucons = getproperty(model, :ucons),
    )
end

function _is_multistage_tree(ps)
    ks = _tree_keys(ps)
    isempty(ks) && return false
    for (i, k) in enumerate(ks)
        k === Symbol(:stage_, i) || return false
    end
    return true
end
_tree_keys(ps::NamedTuple) = keys(ps)
_tree_keys(ps) = propertynames(ps)

"""
    analyze(model, prob::OptimizationProblem; kwargs...) -> NLPLayout

Analyze `prob` with the [`lifted_hints`](@ref) of `model` (`nuser` is passed on).
Explicit keyword arguments override the hints.
"""
function analyze(model, prob::SciMLBase.OptimizationProblem; nuser = nothing, kwargs...)
    hints = lifted_hints(model; nuser)
    return analyze(prob; hints..., kwargs...)
end

"""
    jacobian_samples(jac, x; scale = 1e-2, seed = 1) -> NTuple{2, Matrix or SparseMatrixCSC}

Evaluate a Jacobian callback `jac(x)` at `x` and at a perturbed point, for the
`jacobian_values` keyword of [`analyze`](@ref). Two samples let the analysis test
linearity: a coefficient that does not change between the samples is taken as linear.
The perturbation is deterministic (`seed`).
"""
function jacobian_samples(jac, x::AbstractVector; scale::Real = 1.0e-2, seed::Integer = 1)
    x1 = copy(x)
    state = UInt64(seed)
    for i in eachindex(x1)
        state = state * 0x5851f42d4c957f2d + 0x14057b7ef767814f
        u = (state >> 11) * 2.0^-53
        x1[i] += scale * (1 + abs(x1[i])) * (2u - 1 + (u >= 0.5 ? 0.5 : -0.5))
    end
    return jac(x), jac(x1)
end

"""
    jacobian_samples(prob::OptimizationProblem; kwargs...)

Samples of the constraint Jacobian of `prob` at `prob.u0` using `prob.f.cons_j` (which
must be instantiated, e.g. supplied by the user or by Corleone's sparse options).
"""
function jacobian_samples(prob::SciMLBase.OptimizationProblem; kwargs...)
    f = prob.f
    f.cons_j === nothing && throw(ArgumentError("The problem has no cons_j callback."))
    proto = f.cons_jac_prototype
    jac = function (x)
        J = proto === nothing ? zeros(eltype(x), length(prob.lcons), length(x)) : similar(proto, Float64)
        proto isa SparseMatrixCSC && fill!(nonzeros(J), 0.0)
        f.cons_j(J, x, prob.p)
        return J
    end
    return jacobian_samples(jac, collect(Float64, prob.u0); kwargs...)
end

"""
    trace_patterns(prob::OptimizationProblem) -> (hessian, jacobian)

Compute conservative Lagrangian Hessian and constraint Jacobian patterns by tracing the
objective and constraints of `prob`. Requires SparseConnectivityTracer to be loaded.
"""
function trace_patterns end
