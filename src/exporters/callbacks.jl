# Callback wrappers that let a solver work in stage-major order. Every wrapper owns its
# buffers, so the hot path only permutes indices and does not allocate for the buffer's
# element type. Wrappers are not thread-safe; use one per thread.

# Positions of the stored entries of `A[rp, cp]` in `A` (`map[k]` is the index into
# `nonzeros(A)` of the `k`-th stored entry of the permuted matrix) and the permuted
# pattern itself.
function _permuted_sparse(A::SparseMatrixCSC, rp::Vector{Int}, cp::Vector{Int})
    pos = SparseMatrixCSC{Int, Int}(size(A, 1), size(A, 2), copy(getcolptr(A)), copy(rowvals(A)), collect(1:nnz(A)))
    B = pos[rp, cp]
    map = copy(nonzeros(B))
    proto = SparseMatrixCSC(size(B, 1), size(B, 2), copy(getcolptr(B)), copy(rowvals(B)), nonzeros(A)[map])
    return proto, map
end

@inline function _original!(buf::Vector{T}, xp::AbstractVector{T}, P::StagePermutation) where {T}
    return unpermute_columns!(buf, xp, P)
end
@inline _original!(buf::Vector, xp::AbstractVector, P::StagePermutation) = unpermute_columns(xp, P)

"""
    PermutedObjective(f, P, T = Float64)

`(xp, p) -> f(x, p)` with `xp` in stage-major order.
"""
struct PermutedObjective{F, T}
    f::F
    P::StagePermutation
    x::Vector{T}
end
PermutedObjective(f, P::StagePermutation, ::Type{T} = Float64) where {T} = PermutedObjective(f, P, Vector{T}(undef, length(P.colperm)))
(o::PermutedObjective)(xp, p) = o.f(_original!(o.x, xp, o.P), p)
(o::PermutedObjective)(xp, p, args...) = o.f(_original!(o.x, xp, o.P), p, args...)

"""
    PermutedGradient(grad!, P, T = Float64)

In-place gradient `(gp, xp, p)` in stage-major order.
"""
struct PermutedGradient{F, T}
    f::F
    P::StagePermutation
    x::Vector{T}
    g::Vector{T}
end
PermutedGradient(f, P::StagePermutation, ::Type{T} = Float64) where {T} =
    PermutedGradient(f, P, Vector{T}(undef, length(P.colperm)), Vector{T}(undef, length(P.colperm)))
function (o::PermutedGradient{F, T})(gp, xp, p) where {F, T}
    # other element types (AD duals, BigFloat) get fresh buffers; Float64 stays allocation-free
    g = eltype(gp) === T ? o.g : similar(gp, length(o.g))
    o.f(g, _original!(o.x, xp, o.P), p)
    return permute_columns!(gp, g, o.P)
end

"""
    PermutedConstraints(cons!, P, T = Float64)

In-place constraints `(cp, xp, p)` in stage-major row and column order.
"""
struct PermutedConstraints{F, T}
    f::F
    P::StagePermutation
    x::Vector{T}
    c::Vector{T}
end
PermutedConstraints(f, P::StagePermutation, ::Type{T} = Float64) where {T} =
    PermutedConstraints(f, P, Vector{T}(undef, length(P.colperm)), Vector{T}(undef, length(P.rowperm)))
function (o::PermutedConstraints{F, T})(cp, xp, p) where {F, T}
    c = eltype(cp) === T ? o.c : similar(cp, length(o.c))
    o.f(c, _original!(o.x, xp, o.P), p)
    return permute_rows!(cp, c, o.P)
end

"""
    PermutedMatrixCallback(f!, prototype, rows, cols, P, T = Float64)

In-place matrix callback (Jacobian or Hessian) `(Mp, xp, args...)`: evaluates
`f!(M, x, args...)` into an internal buffer shaped like `prototype` and gathers
`M[rows, cols]` into `Mp`. For a sparse prototype `Mp` must have the pattern of
`prototype[rows, cols]` (see [`permuted_callbacks`](@ref)); the gather then touches only
stored entries. `μ`-style row-indexed arguments are not permuted here; see
`PermutedLagrangianHessian`.

For a Hessian (`rows == cols`), `Mp` may also be a vector: the values of the upper
triangle (`i ≤ j`) of the permuted prototype in CSC column order (column-major for a
dense prototype), which is the MathOptInterface convention used by OptimizationMOI. A
sparse prototype must then store both triangles.
"""
struct PermutedMatrixCallback{F, M, T}
    f::F
    P::StagePermutation
    x::Vector{T}
    M::M
    rows::Vector{Int}
    cols::Vector{Int}
    map::Vector{Int}
    upper::Vector{Int}   # positions in `map` of the permuted upper-triangle entries
end
function PermutedMatrixCallback(f, proto::AbstractMatrix, rows::Vector{Int}, cols::Vector{Int}, P::StagePermutation, ::Type{T} = Float64) where {T}
    if proto isa SparseMatrixCSC
        M = SparseMatrixCSC{T, Int}(size(proto, 1), size(proto, 2), copy(getcolptr(proto)), copy(rowvals(proto)), zeros(T, nnz(proto)))
        B, map = _permuted_sparse(proto, rows, cols)
        upper = [k for j in axes(B, 2) for k in nzrange(B, j) if rowvals(B)[k] <= j]
        return PermutedMatrixCallback(f, P, Vector{T}(undef, length(P.colperm)), M, rows, cols, map, upper)
    end
    M = zeros(T, size(proto))
    return PermutedMatrixCallback(f, P, Vector{T}(undef, length(P.colperm)), M, rows, cols, Int[], Int[])
end
function (o::PermutedMatrixCallback{F, <:SparseMatrixCSC{T}, T})(hp::AbstractVector, xp, args...) where {F, T}
    length(hp) == length(o.upper) || throw(DimensionMismatch("The Hessian value vector has length $(length(hp)), the permuted upper triangle $(length(o.upper)) entries."))
    M = eltype(hp) === T ? o.M : _buffer(o.M, eltype(hp))
    o.f(M, _original!(o.x, xp, o.P), args...)
    src, map, upper = nonzeros(M), o.map, o.upper
    @inbounds for i in eachindex(upper)
        hp[i] = src[map[upper[i]]]
    end
    return hp
end
function (o::PermutedMatrixCallback{F, <:Matrix{T}, T})(hp::AbstractVector, xp, args...) where {F, T}
    M = eltype(hp) === T ? o.M : _buffer(o.M, eltype(hp))
    o.f(M, _original!(o.x, xp, o.P), args...)
    cols = o.cols
    i = 0
    @inbounds for j in eachindex(cols), r in 1:j
        hp[i += 1] = M[cols[r], cols[j]]
    end
    return hp
end
_buffer(M::SparseMatrixCSC, ::Type{S}) where {S} =
    SparseMatrixCSC{S, Int}(size(M, 1), size(M, 2), getcolptr(M), rowvals(M), zeros(S, nnz(M)))
_buffer(M::Matrix, ::Type{S}) where {S} = zeros(S, size(M))

function (o::PermutedMatrixCallback{F, <:SparseMatrixCSC{T}, T})(Mp::SparseMatrixCSC, xp, args...) where {F, T}
    M = eltype(Mp) === T ? o.M : _buffer(o.M, eltype(Mp))
    o.f(M, _original!(o.x, xp, o.P), args...)
    src, dst, map = nonzeros(M), nonzeros(Mp), o.map
    @inbounds for k in eachindex(map)
        dst[k] = src[map[k]]
    end
    return Mp
end
function (o::PermutedMatrixCallback{F, <:Matrix{T}, T})(Mp::AbstractMatrix, xp, args...) where {F, T}
    M = eltype(Mp) === T ? o.M : _buffer(o.M, eltype(Mp))
    o.f(M, _original!(o.x, xp, o.P), args...)
    rows, cols = o.rows, o.cols
    @inbounds for j in eachindex(cols), i in eachindex(rows)
        Mp[i, j] = M[rows[i], cols[j]]
    end
    return Mp
end

"""
    PermutedLagrangianHessian(lag_h!, prototype, P, T = Float64)

In-place Lagrangian Hessian `(Hp, xp, σ, μp, p)` with multipliers `μp` in stage-major
row order.
"""
struct PermutedLagrangianHessian{C <: PermutedMatrixCallback, T}
    inner::C
    μ::Vector{T}
end
PermutedLagrangianHessian(f, proto::AbstractMatrix, P::StagePermutation, ::Type{T} = Float64) where {T} =
    PermutedLagrangianHessian(PermutedMatrixCallback(f, proto, P.colperm, P.colperm, P, T), Vector{T}(undef, length(P.rowperm)))
function (o::PermutedLagrangianHessian)(Hp, xp, σ, μp, p)
    μ = eltype(μp) === eltype(o.μ) ? unpermute_rows!(o.μ, μp, o.inner.P) : unpermute_rows(μp, o.inner.P)
    return o.inner(Hp, xp, σ, μ, p)
end

_permute_proto(::Nothing, rows, cols) = nothing
_permute_proto(A::SparseMatrixCSC, rows, cols) = first(_permuted_sparse(A, rows, cols))
_permute_proto(A::AbstractMatrix, rows, cols) = A[rows, cols]

"""
    permuted_callbacks(f::OptimizationFunction, P::StagePermutation; T = Float64) -> NamedTuple

Stage-major wrappers of the in-place callbacks of `f` that are present (`f`, `grad`,
`hess`, `cons`, `cons_j`, `lag_h`) and the permuted prototypes (`hess_prototype`,
`cons_jac_prototype`, `lag_hess_prototype`). Absent callbacks are `nothing`. Matrix
callbacks with a sparse prototype gather only the stored entries.
"""
function permuted_callbacks(f::SciMLBase.OptimizationFunction, P::StagePermutation; T::Type = Float64)
    cp, rp = P.colperm, P.rowperm
    n = length(cp)
    m = length(rp)
    hproto = f.hess_prototype === nothing ? nothing : f.hess_prototype
    jproto = f.cons_jac_prototype
    lproto = f.lag_hess_prototype
    obj = PermutedObjective(f.f, P, T)
    grad = f.grad === nothing ? nothing : PermutedGradient(f.grad, P, T)
    hess = f.hess === nothing ? nothing :
        PermutedMatrixCallback(f.hess, something(hproto, zeros(T, n, n)), cp, cp, P, T)
    cons = f.cons === nothing ? nothing : PermutedConstraints(f.cons, P, T)
    cons_j = f.cons_j === nothing ? nothing :
        PermutedMatrixCallback(f.cons_j, something(jproto, zeros(T, m, n)), rp, cp, P, T)
    lag_h = f.lag_h === nothing ? nothing :
        PermutedLagrangianHessian(f.lag_h, something(lproto, hproto, zeros(T, n, n)), P, T)
    return (;
        f = obj, grad, hess, cons, cons_j, lag_h,
        hess_prototype = _permute_proto(hproto, cp, cp),
        cons_jac_prototype = _permute_proto(jproto, rp, cp),
        lag_hess_prototype = _permute_proto(lproto, cp, cp),
    )
end

_permute_or_nothing(::Nothing, p) = nothing
_permute_or_nothing(x::AbstractVector, p::Vector{Int}) = x[p]

"""
    permuted_problem(prob::OptimizationProblem, P::StagePermutation; T = Float64) -> OptimizationProblem
    permuted_problem(prob::OptimizationProblem, s::NLPLayout; T = Float64)

An `OptimizationProblem` in stage-major order: wrapped callbacks
([`permuted_callbacks`](@ref)), permuted prototypes, `u0`, `lb`, `ub`, `int`, `lcons`
and `ucons`. Map solutions back with [`unpermute_columns`](@ref) and multipliers with
[`unpermute_rows`](@ref). Only in-place (`iip = true`) problems are supported. The
Lagrangian Hessian must be the matrix form `lag_h(H, x, σ, μ, p)`. Callbacks without a
permuted wrapper (`fg`, `fgh`, `hv`, `cons_jvp`, `cons_vjp`, `cons_h`, `observed`) are
dropped; with an AD backend they are rebuilt from the wrapped callbacks.
"""
function permuted_problem(prob::SciMLBase.OptimizationProblem, P::StagePermutation; T::Type = Float64)
    SciMLBase.isinplace(prob) || throw(ArgumentError("permuted_problem supports in-place problems only."))
    f = prob.f
    cb = permuted_callbacks(f, P; T)
    cp, rp = P.colperm, P.rowperm
    nf = SciMLBase.OptimizationFunction{true}(
        cb.f, f.adtype;
        grad = cb.grad, hess = cb.hess, cons = cb.cons, cons_j = cb.cons_j, lag_h = cb.lag_h,
        hess_prototype = cb.hess_prototype, cons_jac_prototype = cb.cons_jac_prototype,
        lag_hess_prototype = cb.lag_hess_prototype,
        hess_colorvec = _permute_or_nothing(f.hess_colorvec, cp),
        cons_jac_colorvec = _permute_or_nothing(f.cons_jac_colorvec, cp),
        lag_hess_colorvec = _permute_or_nothing(f.lag_hess_colorvec, cp),
    )
    return SciMLBase.OptimizationProblem{true}(
        nf, collect(prob.u0)[cp], prob.p;
        lb = _permute_or_nothing(prob.lb, cp), ub = _permute_or_nothing(prob.ub, cp),
        int = _permute_or_nothing(prob.int, cp),
        lcons = _permute_or_nothing(prob.lcons, rp), ucons = _permute_or_nothing(prob.ucons, rp),
        sense = prob.sense, prob.kwargs...
    )
end
permuted_problem(prob::SciMLBase.OptimizationProblem, s::NLPLayout; kwargs...) =
    permuted_problem(prob, stage_permutation(s); kwargs...)
