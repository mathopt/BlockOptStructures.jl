module BlockOptStructuresSparseConnectivityTracerExt

using BlockOptStructures: BlockOptStructures
using SparseConnectivityTracer: TracerSparsityDetector
using SciMLBase: SciMLBase
using SparseArrays: spzeros
using SciMLBase.ADTypes: hessian_sparsity, jacobian_sparsity

function BlockOptStructures.trace_patterns(prob::SciMLBase.OptimizationProblem; detector = TracerSparsityDetector())
    f = prob.f
    x = collect(float.(prob.u0))
    p = prob.p
    m = prob.lcons === nothing ? 0 : length(prob.lcons)
    if m == 0 || f.cons === nothing
        H = hessian_sparsity(z -> f.f(z, p), x, detector)
        return H, spzeros(Bool, 0, length(x))
    end
    iip = SciMLBase.isinplace(prob)
    cons = iip ? ((c, z) -> f.cons(c, z, p)) : nothing
    J = iip ? jacobian_sparsity(cons, zeros(m), x, detector) :
        jacobian_sparsity(z -> f.cons(z, p), x, detector)
    lagrangian = function (z)
        c = iip ? (cz = similar(z, m); f.cons(cz, z, p); cz) : f.cons(z, p)
        return f.f(z, p) + sum(c)
    end
    H = hessian_sparsity(lagrangian, x, detector)
    return H, J
end

end
