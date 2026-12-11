"""
    BlockOptStructures

Derive the time-stage structure of a nonlinear program from the sparsity patterns of
the Hessian of the Lagrangian and the constraint Jacobian: stages, continuity rows,
causality (parents, depth, systems), free and dependent variables, row kinds and
collections. Export it to structure-exploiting solvers through generic exporters and
solver extensions.

The core is solver-agnostic and knows nothing about ODEs or modeling packages.
"""
module BlockOptStructures

using SparseArrays: SparseArrays, AbstractSparseMatrix, SparseMatrixCSC, getcolptr, nnz, nzrange,
    nonzeros, rowvals, sparse, spzeros
using SciMLBase: SciMLBase

include("types.jl")
include("graph.jl")
include("layout.jl")
include("queries.jl")
include("clustering.jl")
include("collections.jl")
include("analyze.jl")
include("problems.jl")
include("exporters/permutation.jl")
include("exporters/views.jl")
include("exporters/callbacks.jl")

# core representation
export NLPLayout, BlockLayout, Block, BlockRef, BlockSpec, AttributeValue, Collection, Diagnostic, analyze
export block_layout, variable_layout, collection_layout, constraint_layout, resolve_block
export nblocks, block_kind, block_tag, block_parent, block_children, block_range, block_indices
export findblock, blocks_of_kind, leaf_block, block_ancestor, block_attribute, has_block_attribute
export add_blocks, check_block
export nstages, ncolumns, nconstraints, nsystems
export stage_columns, dependent_columns, continuity_rows, free_columns, stage_rows
export stage_parent, stage_children, stage_system, stage_depth, stage_timespan, is_system_link
export column_stage, column_role, column_collection
export row_stage, row_kind, row_dependent, is_copy_row
export global_columns, global_rows, collections, diagnostics, is_hessian_block_diagonal
export merge_collections, parameter_leaves
# clustering
export AbstractClustering, HessianComponents, GivenStages, cluster, detect_global_columns
# problems
export lifted_hints, jacobian_samples, trace_patterns
# generic exporters
export StagePermutation, stage_permutation, hessian_blocks
export StagewiseOCP, OCPStage, ocp_view
export CondensingDescription, CondensingChain, condensing_description
export scaling_groups
export permute_columns, permute_rows, unpermute_columns, unpermute_rows
export permute_columns!, permute_rows!, unpermute_columns!, unpermute_rows!
export permuted_problem, permuted_callbacks
# solver hooks (methods live in extensions)

end
