# Sparse pattern and graph utilities. Everything here is linear in nnz + n.

"""
    pattern(A) -> SparseMatrixCSC{Bool, Int}

Structural pattern of `A`. Stored zeros of a sparse matrix count as structural
entries. Dense matrices contribute their nonzero entries.
"""
function pattern(A::SparseMatrixCSC)
    return SparseMatrixCSC{Bool, Int}(
        size(A, 1), size(A, 2), Vector{Int}(getcolptr(A)),
        Vector{Int}(rowvals(A)), fill(true, nnz(A))
    )
end
pattern(A::AbstractSparseMatrix) = pattern(SparseMatrixCSC(A))
pattern(A::AbstractMatrix) = pattern(sparse(map(!iszero, A)))

# Symmetric adjacency (no diagonal) of a square pattern given as either triangle or both.
function adjacency(H::AbstractMatrix)
    P = pattern(H)
    n = size(P, 1)
    size(P, 2) == n || throw(DimensionMismatch("The Hessian pattern must be square, got $(size(P))."))
    cp, rv = getcolptr(P), rowvals(P)
    deg = zeros(Int, n)
    @inbounds for j in 1:n, p in cp[j]:(cp[j + 1] - 1)
        i = rv[p]
        i == j && continue
        deg[i] += 1
        deg[j] += 1
    end
    ptr = Vector{Int}(undef, n + 1)
    ptr[1] = 1
    @inbounds for j in 1:n
        ptr[j + 1] = ptr[j] + deg[j]
    end
    nbr = Vector{Int}(undef, ptr[n + 1] - 1)
    fill!(deg, 0)
    @inbounds for j in 1:n, p in cp[j]:(cp[j + 1] - 1)
        i = rv[p]
        i == j && continue
        nbr[ptr[j] + deg[j]] = i
        deg[j] += 1
        nbr[ptr[i] + deg[i]] = j
        deg[i] += 1
    end
    # Sort and deduplicate each neighbor list (both triangles may be given).
    out = Vector{Int}(undef, length(nbr))
    optr = Vector{Int}(undef, n + 1)
    optr[1] = 1
    stamp = zeros(Int, n)
    k = 0
    @inbounds for j in 1:n
        for p in ptr[j]:(ptr[j + 1] - 1)
            i = nbr[p]
            if stamp[i] != j
                stamp[i] = j
                k += 1
                out[k] = i
            end
        end
        optr[j + 1] = k + 1
        sort!(view(out, optr[j]:k))
    end
    resize!(out, k)
    return SparseMatrixCSC{Bool, Int}(n, n, optr, out, fill(true, k))
end

# Row-major access: column i of the result lists the columns of row i.
rowmajor(P::SparseMatrixCSC{Bool, Int}) = SparseMatrixCSC{Bool, Int}(permutedims(P))

"""
    connected_components(A, isglobal) -> (labels, ncomponents)

Connected components of the symmetric adjacency `A` restricted to the columns
with `isglobal[j] == false`. Global columns get label `0`. Labels are numbered in
order of the smallest column of each component.
"""
function connected_components(A::SparseMatrixCSC{Bool, Int}, isglobal::AbstractVector{Bool})
    n = size(A, 2)
    labels = zeros(Int, n)
    cp, rv = getcolptr(A), rowvals(A)
    stack = Int[]
    nc = 0
    @inbounds for s in 1:n
        (isglobal[s] || labels[s] != 0) && continue
        nc += 1
        labels[s] = nc
        push!(stack, s)
        while !isempty(stack)
            v = pop!(stack)
            for p in cp[v]:(cp[v + 1] - 1)
                w = rv[p]
                if !isglobal[w] && labels[w] == 0
                    labels[w] = nc
                    push!(stack, w)
                end
            end
        end
    end
    return labels, nc
end

# Disjoint-set forest with path halving and union by size.
struct UnionFind
    parent::Vector{Int}
    size::Vector{Int}
end
UnionFind(n::Integer) = UnionFind(collect(1:n), ones(Int, n))

@inline function find_root!(uf::UnionFind, x::Int)
    p = uf.parent
    @inbounds while p[x] != x
        p[x] = p[p[x]]
        x = p[x]
    end
    return x
end

@inline function unite!(uf::UnionFind, a::Int, b::Int)
    ra, rb = find_root!(uf, a), find_root!(uf, b)
    ra == rb && return ra
    @inbounds if uf.size[ra] < uf.size[rb]
        ra, rb = rb, ra
    end
    @inbounds uf.parent[rb] = ra
    @inbounds uf.size[ra] += uf.size[rb]
    return ra
end

# Counting sort of `items` into buckets `keys[item] in 1:nb`; returns CSR (ptr, list).
# The order inside each bucket follows the order of `items`.
function bucket(keys::AbstractVector{Int}, nb::Int, items = eachindex(keys))
    ptr = zeros(Int, nb + 1)
    @inbounds for it in items
        k = keys[it]
        k > 0 && (ptr[k + 1] += 1)
    end
    ptr[1] = 1
    @inbounds for b in 1:nb
        ptr[b + 1] += ptr[b]
    end
    list = Vector{Int}(undef, ptr[nb + 1] - 1)
    fill_ = copy(ptr)
    @inbounds for it in items
        k = keys[it]
        k > 0 || continue
        list[fill_[k]] = it
        fill_[k] += 1
    end
    return ptr, list
end
