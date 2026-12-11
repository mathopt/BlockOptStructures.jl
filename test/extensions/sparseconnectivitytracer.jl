using BlockOptStructures, SparseConnectivityTracer, SparseArrays, SciMLBase, Test

@testset "Pattern generation by tracing" begin
    # a 3-interval lifted problem: x = [s1, s2, q0, q1, q2] (s0 fixed at 1)
    N = 3
    obj(x, p) = sum(abs2, x[3:5]) + x[1]^2 + x[2]^2
    function cons!(c, x, p)
        s = (1.0, x[1], x[2])
        q = x[3:5]
        c[1] = x[1] - s[1] * exp(q[1])
        c[2] = x[2] - s[2] * exp(q[2])
        c[3] = x[2] * q[3]             # a path constraint in the last interval
        return c
    end
    f = OptimizationFunction{true}(obj, SciMLBase.NoAD(); cons = cons!)
    prob = OptimizationProblem(f, ones(5), nothing; lcons = [0.0, 0.0, -Inf], ucons = [0.0, 0.0, 1.0])
    H, J = trace_patterns(prob)
    @test size(H) == (5, 5) && size(J) == (3, 5)
    # row 1 (s1 = exp(q0)) is ambiguous from the pattern alone; one Jacobian sample decides it
    J0 = Float64.(J)
    J0[1, 3] = -exp(1.0); J0[2, 1] = -exp(1.0); J0[2, 4] = -exp(1.0); J0[3, 2] = 1.0; J0[3, 5] = 1.0
    s = analyze(prob; hessian = H, jacobian = J, jacobian_values = J0)
    @test any(d -> d.rule === :column_order, diagnostics(analyze(prob; hessian = H, jacobian = J)))
    @test nstages(s) == 3
    @test row_kind(s, 1) === :continuity && row_kind(s, 2) === :continuity
    @test row_kind(s, 3) === :stage
    @test row_dependent(s, 1) == 1 && row_dependent(s, 2) == 2
    # unconstrained problems
    g = OptimizationFunction{true}(obj, SciMLBase.NoAD())
    H2, J2 = trace_patterns(OptimizationProblem(g, ones(5), nothing))
    @test size(J2) == (0, 5)
end
