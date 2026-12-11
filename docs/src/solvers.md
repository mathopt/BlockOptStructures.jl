# Other solvers

This is a design note on mapping an `NLPLayout` to other structure-exploiting
solvers. The interfaces were checked against the sources on 2026-12-09:
MadNLP 0.11 (`src/KKT`), the HPIPM headers, FATROP's `ocp_abstract.hpp`, and
the acados documentation.

## MadNLP

MadNLP selects the linear algebra with the option `kkt_system`. The available
choices are `SparseKKTSystem`, `ScaledSparseKKTSystem`, `SparseUnreducedKKTSystem`,
`SparseCondensedKKTSystem` (condenses inequality slacks, not states),
`DenseKKTSystem`, `DenseCondensedKKTSystem` and `SchurComplementKKTSystem`.
MadNLP reads only sparsity patterns from NLPModels. It takes no ordering or
blocks, but the option `kkt_ordering` sets a fill-reducing ordering.

- Generic path: pass `permuted_problem(prob, s)`. A stage-major order gives the sparse
  factorization a banded structure.
- `SchurComplementKKTSystem` expects the variable layout `[v_1, …, v_ns, d]` and the
  constraint layout `[c_1, …, c_ns]`, with equal block sizes (`schur_ns`, `schur_nv`,
  `schur_nd`, `schur_nc`). This matches **systems or experiments plus global columns**:
  - map each system to a scenario `v_k` and the global columns to `d`;
  - all continuity rows stay inside their system;
  - coupling rows between systems are not allowed.
  
  An exporter would check that the sizes are uniform and then emit the permutation
  and the four sizes. Multi-experiment OED with shared parameters is the natural use
  case.

## HPIPM (QP subproblems)

`d_ocp_qp_dim` holds `N` and, per stage, `nx[]`, `nu[]`, `nbx[]`, `nbu[]`, `ng[]`
and `ns[]` (setters `d_ocp_qp_dim_set_nx(stage, value, dim)` and so on). Dynamics
are given as `x_{k+1} = A_k x_k + B_k u_k + b_k` (`d_ocp_qp_set_A/B/b`). The
`d_tree_ocp_qp` variant takes a `struct tree` of nodes with `dad` and `kids`.

How an `NLPLayout` maps to HPIPM:

| BlockOptStructures | HPIPM |
|---|---|
| `dependent_columns(s, k)` | `x_k` (`nx[k]`). Our ordering gives the identity block in front of `x_{k+1}`. |
| `free_columns(s, k)` | `u_k` |
| continuity rows | the dynamics |
| `:stage` rows | `ng[k]` |
| `stage_parent`, `stage_children` | the tree QP |
| a single chain | the plain OCP QP |

There is one mismatch. In a lifted NLP the parent's columns that a continuity row
reads are not only its `x`, but any of its columns. The exporter therefore has to
present `[x_k; u_k]` as the stage vector, as HPIPM does with `BAbt`.

Not representable in HPIPM:

- **Free initial states** of a root become `u_0`.
- **Global columns** need augmenting every stage state (or a Schur step outside
  HPIPM).
- **`:multistage` and `:coupling` rows** are not representable either.

## FATROP

`OcpAbstract` asks per stage for `get_nx(k)`, `get_nu(k)`, `get_ng(k)` and
`get_ng_ineq(k)`, plus `get_horizon_length()`. Callbacks per stage include
`eval_BAbt`, `eval_b`, `eval_g`, `eval_gineq`, `eval_RSQrqt` and `eval_L`. Dynamics
are explicit: `b_k = -x_{k+1} + f_k(u_k, x_k, p_k, p)`, so the next state enters with
the identity, which is exactly our dependent-column convention.

An adapter would:

- require a single chain (`nsystems(s) == 1`, no branching);
- set `nx(k) = length(dependent_columns(s, k+1))` and
  `nu(k) = length(free_columns(s, k))`;
- evaluate the original callbacks through `permuted_callbacks`.

Two gaps remain:

- I found no global-parameter getter in the header.
- Multi-phase problems must be flattened into one horizon with varying sizes,
  which `get_nx(k)` allows.

## acados

acados builds OCPs from symbolic models (`AcadosModel` with `f_expl_expr`,
`f_impl_expr` or `disc_dyn_expr`) rather than from a black-box NLP, so it cannot
consume a lifted NLP directly. The documentation states that "all problem
functions and dimensions can vary between all stages". Multi-phase problems use
`AcadosMultiphaseOcp`. Global parameters exist (`p_global`, `np_global`,
`set_p_global_and_precompute_dependencies`).

An `NLPLayout` is still useful for acados as **structure metadata** when
generating an acados model from a lifted problem. It provides:

- the phase boundaries (systems);
- per-stage dimensions;
- the global columns, which become `p_global`;
- which rows are dynamics and which are path constraints.

The acados details beyond the index page were confirmed from the Python interface
table of contents only.

## Summary

| solver | needs | from `NLPLayout` | gaps |
|---|---|---|---|
| BlockSQP2 | NLP layout | extension in BlockSQP2 (planned) | branch points start new chains |
| MadNLP | permuted NLP; Schur layout | `permuted_problem`; systems + globals | uniform sizes for Schur |
| HPIPM | per-stage dims, tree | `ocp_view`, parent/children | globals, coupling rows |
| FATROP | per-stage dims, explicit dynamics | `ocp_view`, `permuted_callbacks` | single chain only |
| acados | symbolic model | metadata only | not a black-box consumer |
