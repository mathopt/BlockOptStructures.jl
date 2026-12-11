# Corleone

BlockOptStructures reads Corleone problems through duck typing: it uses the fields
`ps`, `lcons`, `ucons` and `nshooting` of a `CorleoneDynamicOptProblem`, plus
Corleone's structural patterns. The package does not depend on Corleone.

```julia
using Corleone, BlockOptStructures, ComponentArrays

dynprob = CorleoneDynamicOptProblem(layer, objective; ps, st)
H = lagrangian_hessian_sparsity(dynprob)
J = constraint_jacobian_sparsity(dynprob)

# ShootingLayer / EvaluationLayer: user rows come first, then nshooting shooting rows.
s = analyze(H, J; lifted_hints(dynprob)...)
# Stages: Corleone does not expose the number of user rows. Pass it to get system
# links for StageLinkage; without it, everything is detected (one system).
s = analyze(H, J; lifted_hints(dynprob; nuser)...)
```

[`lifted_hints`](@ref) does the following:

- marks rows `nuser+1 : nuser+nshooting` as continuity rows;
- detects further continuity rows, such as `StageLinkage` rows, as system links;
- passes the parameter tree, so collections follow Corleone's naming:
  `initialcondition…` and `u0` leaves are states, and segmented parameter copies are
  linked.

To reproduce the collections of Corleone PR #216 for a `StageLinkage`, merge the
linkage state into the following phase:

```julia
s = merge_collections(s, "stage_2.u0", ["stage_3.initialcondition.initialconditions.u₁.parameter.u₁", …]; kind = :state)
```

Element `i` of the `u0` leaf goes to `targets[i]`; targets that do not exist yet are
created with `kind`.

Supplying `jacobian_values` (for example from [`jacobian_samples`](@ref)) makes
orientation exact for hard cases. These include a state that only feeds a control,
or reset states that look symmetric.
