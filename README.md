# BlockOptStructures.jl

[![CI](https://github.com/mathopt/BlockOptStructures.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/mathopt/BlockOptStructures.jl/actions/workflows/CI.yml)
[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://mathopt.github.io/BlockOptStructures.jl/dev/)
[![Code Style: Runic](https://img.shields.io/badge/code_style-Runic-blue)](https://github.com/fredrikekre/Runic.jl)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

BlockOptStructures derives the block structure of a nonlinear program from two
sparsity patterns: the Hessian of the Lagrangian and the constraint Jacobian. It
finds stages, continuity (matching) rows, dependent and free variables, systems,
global variables and collections, and returns them as one `NLPLayout`: block trees
over the variables and the constraints.

Structure-exploiting algorithms consume this one representation instead of each
defining their own: condensing SQP methods such as
[BlockSQP2.jl](https://github.com/ReWittmann/BlockSQP2.jl), Riccati and tree QP
solvers, and Schur-complement interior-point methods. Typical inputs are lifted
multiple-shooting problems: optimal control, multistage and multi-experiment
problems, and optimal experimental design. The package knows nothing about ODEs,
modeling languages or any particular solver.

## Installation

The package is not registered yet. Add it from its repository:

```julia
using Pkg
Pkg.add(url = "https://github.com/mathopt/BlockOptStructures.jl")
```

## Usage

```julia
using BlockOptStructures

# H: Lagrangian Hessian pattern, J: constraint Jacobian pattern (sparse Bool matrices)
s = analyze(H, J; continuity_rows = 11:40, parameters = ps)   # an NLPLayout

nstages(s), nsystems(s)
dependent_columns(s, 3), free_columns(s, 3), continuity_rows(s, 3)
row_kind(s, 1)                        # :continuity, :stage, :multistage, :coupling or :global

V = variable_layout(s)                # block tree over the variables, stage-major
blocks_of_kind(V, :stage)             # one Hessian block per stage

P = stage_permutation(s)              # reorder the problem stage by stage
prob_s = permuted_problem(prob, P)
```

Hints make the result exact; without them the structure is detected:

- `continuity_rows`: rows known to link consecutive stages;
- `parameters`: the parameter tree, which names the collections (states, controls,
  parameters);
- `jacobian_values`: numerical Jacobian samples, which orient ambiguous rows;
- `times`: physical times of the columns.

For a SciML `OptimizationProblem`, `trace_patterns(prob)` (with
SparseConnectivityTracer loaded) computes `H` and `J`, and `lifted_hints` reads the
hints from a Corleone problem by duck typing.

## Solvers

Conversions to a solver's own format live in the solver package, as an extension
on BlockOptStructures. The generic exporters here cover the rest: stage
permutations, Hessian blocks, a stage-wise OCP view (`ocp_view`), a condensing
description, scaling groups, and permuted problems and callbacks.

## Dependencies

The core depends only on `SparseArrays` and `SciMLBase`. Package extensions:

| trigger | adds |
|---|---|
| `ComponentArrays` | `parameter_leaves(::ComponentVector)` |
| `SparseConnectivityTracer` | `trace_patterns(prob)` |
| `Metis` | the `MetisPartition` clustering strategy |

## Development

```sh
julia --project=test test/runtests.jl     # all tests (GROUP=Core|Extensions|QA to select)
julia --project=docs docs/make.jl         # documentation
julia --project=benchmark benchmark/scaling.jl
```

Code is formatted with [Runic](https://github.com/fredrikekre/Runic.jl).

## License

MIT, see [LICENSE](LICENSE).
