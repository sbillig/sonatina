//! Optimization pipeline for composing and running optimization passes.
//!
//! The pipeline sequences two kinds of work:
//!
//! - **Module-level passes** like inlining that need cross-function access
//! - **Per-function passes** (SCCP, LICM, etc.) that run independently and
//!   in parallel across all functions
//!
//! [`Step`] represents one unit of work in the pipeline. [`Pipeline`] holds
//! an ordered sequence of steps and executes them against a module.

use std::sync::atomic::{AtomicBool, Ordering};

use rustc_hash::FxHashSet;
use sonatina_ir::{
    ControlFlowGraph, Function,
    module::{FuncRef, Module},
};
use tracing::{debug_span, info_span, trace_span};

use crate::{
    analysis::{
        func_behavior,
        tail_position::{recursive_tail_callees, tail_callers, tail_calls, tail_switches},
    },
    compile::OptLevel,
    domtree::DomTree,
    loop_analysis::LoopTree,
    object::lowering::{MachinePassKind, StepFacts, StepKind},
    range_analysis::{BYTE_LEN_BOUND, ByteLenBounds},
    transform::aggregate::{
        ObjectArgPromotion,
        object_arg_invariance::{FunctionArgInvariance, compute_arg_invariance},
    },
};

use super::{
    adce::{AdceCallPolicy, AdceSolver},
    aggregate::{
        AggregateCombine, AggregateScalarize, LocalObjectArgMap, ModuleObjectFacts,
        ObjectEffectSummaryMap, ObjectLoadStore, ObjectMemoryAnalysis,
    },
    bool_phi_fold::BoolPhiFold,
    branch_canonicalize::BranchCanonicalize,
    cfg_cleanup::CfgCleanup,
    checked_arith_elim::{CheckedArithElim, has_supported_checked_arith},
    coalesce_object_copies::CoalesceObjectCopies,
    code_sink::CodeSink,
    compare_sub_fusion::CompareSubFusion,
    dead_arg::{DeadArgElimConfig, run_dead_arg_elim},
    dead_func::{DeadFuncElimConfig, collect_object_roots, run_dead_func_elim},
    gvn::GvnSolver,
    hoist_insert_chains::HoistInsertChains,
    if_convert::IfConvert,
    inliner::{Inliner, InlinerConfig},
    jump_thread::JumpThread,
    known_bits_simplify::KnownBitsSimplify,
    licm::LicmSolver,
    load_store::LoadStoreSolver,
    loop_rotate::LoopRotate,
    loop_strength_reduce::LoopStrengthReduce,
    loop_unroll::LoopUnroll,
    merge_index_checks::MergeIndexChecks,
    multi_result_legalize::legalize_multi_result,
    narrow_object_loads::NarrowObjectLoads,
    range_branch_simplify::{RangeBranchSimplify, has_conditional_branch},
    return_thread::ReturnThread,
    scalar_canonicalize::ScalarCanonicalize,
    sccp::SccpSolver,
    steps::{StepLog, StepRecorder},
    switch_formation::SwitchFormation,
};

/// A per-function optimization pass.
///
/// [`Pass::Sccp`] is a composite pass that internally runs CfgCleanup, SCCP
/// solving, CfgCleanup, and ADCE. Use [`Pass::Adce`] only in custom pipelines
/// where standalone dead code elimination is needed without constant propagation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Pass {
    LegalizeMultiResult,
    /// Control flow graph cleanup (dead block removal, phi pruning, terminator repair).
    CfgCleanup,
    /// Local aggregate InstCombine rewrites.
    AggregateCombine,
    /// Canonicalize boolean branch conditions and invert expensive compares.
    BranchCanonicalize,
    /// Object-space load/store forwarding and dead-store elimination for fresh semantic objects.
    ObjectLoadStore,
    /// Aggregate scalarization (SROA + closed SSA-web scalarization).
    AggregateScalarize,
    /// Per-space load/store forwarding and dead-store elimination.
    LoadStore,
    /// Cheap local scalar canonicalization (zero-compares, neg-arith, pow2 mul, cast chains).
    ScalarCanonicalize,
    /// Simplify expressions with precise known-bit reasoning.
    KnownBitsSimplify,
    /// Eliminate checked arithmetic and div/mod overflow flags proven unreachable by range analysis.
    CheckedArithElim,
    /// Thread predecessors past a branch on a phi of constants.
    JumpThread,
    /// Strengthen the first of a run of bounds checks on consecutive indexes
    /// to cover the run, for `RangeBranchSimplify` to fold the rest.
    MergeIndexChecks,
    /// Remove conditional branches whose truth is proven by range analysis.
    RangeBranchSimplify,
    /// Sparse conditional constant propagation (composite: CfgCleanup + SCCP + CfgCleanup + ADCE).
    Sccp,
    /// Standalone aggressive dead code elimination.
    Adce,
    /// Loop invariant code motion.
    Licm,
    /// Move a loop's exit test from its header to its latch.
    LoopRotate,
    /// Run each iteration of a one-block loop with a constant trip count in
    /// sequence (native pipelines only).
    LoopUnroll,
    /// Unroll the loops with a constant trip count that unrolling makes no
    /// larger (size pipelines only).
    LoopUnrollSmall,
    /// Loop strength reduction for affine memory addresses.
    LoopStrengthReduce,
    /// Sink pure instructions into the blocks that use their results.
    CodeSink,
    /// Complete Global Value Numbering (legacy sparse predicated solver).
    Gvn,
    /// Replace a binary MSB search with a bit count on Osaka.
    BitScan,
    /// Turn a phi of 1 and 0 at the join of a branch into a `zext` of its
    /// condition (native pipelines only).
    BoolPhiFold,
    /// Turn trees of branches on comparisons of one integer with constants into
    /// a `br_table` (native pipelines only).
    SwitchFormation,
    /// Fuse an unsigned comparison with the subtractions of its operands it
    /// dominates into `usubo` (native pipelines only).
    CompareSubFusion,
    /// Move a `return` of an aggregate phi into the predecessors that jump to
    /// it, which then build the value in the return buffer (native pipelines
    /// only).
    ReturnThread,
    /// Load only the fields that `extract_value`s read of a loaded struct or
    /// array (native pipelines only).
    NarrowObjectLoads,
    IfConvert,
    /// Read a local object instead of a whole copy of it that nothing else
    /// writes, when nothing writes it after the copy (native pipelines only).
    CoalesceObjectCopies,
    /// Move an `agg.make`, with the inserts updating it in place, up to its
    /// last input when its result fills a field of another chain or is
    /// returned (native pipelines only).
    HoistInsertChains,
    /// Recompute `dfg.users` from layout-inserted instructions only.
    ///
    /// Use after passes that can leave stale user entries
    /// due to `change_to_alias` + layout removal interactions.
    RebuildUsers,
}

/// What the function passes may assume, know and merge, wherever they run:
/// in the module schedule, the EVM section pipeline and the machine round. The
/// default is what the optimization levels run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PassOptions {
    /// The range analysis bounds the return data size below `2**62` bytes,
    /// as it bounds the other byte lengths the EVM reports.
    pub return_data_size_bound: bool,
    /// The largest calldata size, in bytes, that the range analysis assumes.
    /// `None` assumes nothing: the size has the full range of its type.
    pub calldata_size_bound: Option<u64>,
    /// The largest size of the running code, in bytes, that the range
    /// analysis assumes; `None` assumes nothing.
    pub code_size_bound: Option<u64>,
    /// The largest size of another account's code, in bytes, that the range
    /// analysis assumes; `None` assumes nothing.
    pub ext_code_size_bound: Option<u64>,
    /// The largest memory size, in bytes, that the range analysis assumes;
    /// `None` assumes nothing.
    pub msize_bound: Option<u64>,
    /// `object_load_store` reads the module's object facts: the objects a
    /// function's parameters name for its callers and the effects of its
    /// callees on the objects they are passed. Without them it runs on each
    /// function alone in the module schedule, and does not run in the EVM
    /// section pipeline, where it has no other form.
    pub object_module_facts: bool,
    /// `aggregate_scalarize` reads the module's object facts, as
    /// `object_module_facts`: the roots of a function's parameters, the
    /// effects of its callees, and which parameters its callers leave
    /// unchanged. Without them it runs on each function alone.
    pub scalarize_module_facts: bool,
    /// The dead-code removal of `sccp` removes a call whose result nothing
    /// uses when the effects of the callee, as they are now, allow it.
    /// Without this it keeps every call.
    pub sccp_removes_dead_calls: bool,
    /// `gvn` gives a call without effects the value of an equal earlier call.
    /// Without this every call gets a class of its own, as an instruction
    /// with an effect does.
    pub gvn_merges_calls: bool,
    /// `gvn` gives a read of an object the class of an equal earlier read when
    /// nothing between them may write it. Without this every object read gets
    /// a class of its own, as a call does without `gvn_merges_calls`.
    pub gvn_merges_object_reads: bool,
    /// A parameter marked `noalias` is a root of the object memory: no other
    /// reference of the function reaches its object during the call, so a
    /// write through another reference or a call cannot change it, and it
    /// starts with the contents its caller holds. Every pass that tracks
    /// objects reads this: `object_load_store`, `load_store`, `licm`, `gvn`,
    /// `aggregate_combine`, `aggregate_scalarize`, `promote_object_args`, the
    /// object ABI lowering of the EVM section, and the effect summaries they
    /// share. Without it no parameter is `noalias` for them: it is no root,
    /// and overlaps every reference that is not an allocation of the
    /// function. The inliner's cost model still reads the attribute.
    pub object_noalias_roots: bool,
}

impl PassOptions {
    /// The bounds of the byte lengths that the range analysis assumes.
    pub fn byte_len_bounds(&self) -> ByteLenBounds {
        ByteLenBounds {
            calldata_size: self.calldata_size_bound,
            return_data_size: self.return_data_size_bound.then_some(BYTE_LEN_BOUND),
            code_size: self.code_size_bound,
            ext_code_size: self.ext_code_size_bound,
            msize: self.msize_bound,
        }
    }
}

impl Default for PassOptions {
    fn default() -> Self {
        Self {
            return_data_size_bound: true,
            calldata_size_bound: Some(BYTE_LEN_BOUND),
            code_size_bound: Some(BYTE_LEN_BOUND),
            ext_code_size_bound: Some(BYTE_LEN_BOUND),
            msize_bound: Some(BYTE_LEN_BOUND),
            object_module_facts: true,
            scalarize_module_facts: true,
            sccp_removes_dead_calls: true,
            gvn_merges_calls: true,
            gvn_merges_object_reads: true,
            object_noalias_roots: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PassInfo {
    name: &'static str,
    needs_func_behavior: bool,
    invalidates_func_behavior: bool,
}

impl Pass {
    const fn info(self) -> PassInfo {
        match self {
            Pass::LegalizeMultiResult => PassInfo {
                name: "legalize_multi_result",
                needs_func_behavior: false,
                invalidates_func_behavior: false,
            },
            Pass::CfgCleanup => PassInfo {
                name: "cfg_cleanup",
                needs_func_behavior: true,
                invalidates_func_behavior: true,
            },
            Pass::AggregateCombine => PassInfo {
                name: "aggregate_combine",
                needs_func_behavior: false,
                invalidates_func_behavior: true,
            },
            Pass::BranchCanonicalize => PassInfo {
                name: "branch_canonicalize",
                needs_func_behavior: false,
                invalidates_func_behavior: true,
            },
            Pass::ObjectLoadStore => PassInfo {
                name: "object_load_store",
                needs_func_behavior: false,
                invalidates_func_behavior: true,
            },
            Pass::AggregateScalarize => PassInfo {
                name: "aggregate_scalarize",
                needs_func_behavior: false,
                invalidates_func_behavior: true,
            },
            Pass::LoadStore => PassInfo {
                name: "load_store",
                needs_func_behavior: true,
                invalidates_func_behavior: true,
            },
            Pass::ScalarCanonicalize => PassInfo {
                name: "scalar_canonicalize",
                needs_func_behavior: false,
                invalidates_func_behavior: true,
            },
            Pass::KnownBitsSimplify => PassInfo {
                name: "known_bits_simplify",
                needs_func_behavior: false,
                invalidates_func_behavior: true,
            },
            Pass::CheckedArithElim => PassInfo {
                name: "checked_arith_elim",
                needs_func_behavior: false,
                invalidates_func_behavior: true,
            },
            Pass::JumpThread => PassInfo {
                name: "jump_thread",
                needs_func_behavior: false,
                invalidates_func_behavior: true,
            },
            Pass::MergeIndexChecks => PassInfo {
                name: "merge_index_checks",
                needs_func_behavior: false,
                invalidates_func_behavior: false,
            },
            Pass::RangeBranchSimplify => PassInfo {
                name: "range_branch_simplify",
                needs_func_behavior: false,
                invalidates_func_behavior: true,
            },
            Pass::Sccp => PassInfo {
                name: "sccp",
                needs_func_behavior: true,
                invalidates_func_behavior: true,
            },
            Pass::Adce => PassInfo {
                name: "adce",
                needs_func_behavior: true,
                invalidates_func_behavior: true,
            },
            Pass::Licm => PassInfo {
                name: "licm",
                needs_func_behavior: true,
                invalidates_func_behavior: true,
            },
            Pass::BitScan => PassInfo {
                name: "bit_scan",
                needs_func_behavior: false,
                invalidates_func_behavior: true,
            },
            Pass::LoopRotate => PassInfo {
                name: "loop_rotate",
                needs_func_behavior: false,
                invalidates_func_behavior: true,
            },
            Pass::LoopUnroll => PassInfo {
                name: "loop_unroll",
                needs_func_behavior: false,
                invalidates_func_behavior: true,
            },
            Pass::LoopUnrollSmall => PassInfo {
                name: "loop_unroll_small",
                needs_func_behavior: false,
                invalidates_func_behavior: true,
            },
            Pass::LoopStrengthReduce => PassInfo {
                name: "loop_strength_reduce",
                needs_func_behavior: false,
                invalidates_func_behavior: true,
            },
            Pass::CodeSink => PassInfo {
                name: "code_sink",
                needs_func_behavior: false,
                invalidates_func_behavior: false,
            },
            Pass::Gvn => PassInfo {
                name: "gvn",
                needs_func_behavior: true,
                invalidates_func_behavior: true,
            },
            Pass::BoolPhiFold => PassInfo {
                name: "bool_phi_fold",
                needs_func_behavior: false,
                invalidates_func_behavior: false,
            },
            Pass::SwitchFormation => PassInfo {
                name: "switch_formation",
                needs_func_behavior: false,
                invalidates_func_behavior: true,
            },
            Pass::CompareSubFusion => PassInfo {
                name: "compare_sub_fusion",
                needs_func_behavior: false,
                invalidates_func_behavior: false,
            },
            Pass::ReturnThread => PassInfo {
                name: "return_thread",
                needs_func_behavior: false,
                invalidates_func_behavior: true,
            },
            Pass::NarrowObjectLoads => PassInfo {
                name: "narrow_object_loads",
                needs_func_behavior: false,
                invalidates_func_behavior: false,
            },
            Pass::IfConvert => PassInfo {
                name: "if_convert",
                needs_func_behavior: false,
                invalidates_func_behavior: false,
            },
            Pass::CoalesceObjectCopies => PassInfo {
                name: "coalesce_object_copies",
                needs_func_behavior: false,
                invalidates_func_behavior: false,
            },
            Pass::HoistInsertChains => PassInfo {
                name: "hoist_insert_chains",
                needs_func_behavior: false,
                invalidates_func_behavior: false,
            },
            Pass::RebuildUsers => PassInfo {
                name: "rebuild_users",
                needs_func_behavior: false,
                invalidates_func_behavior: false,
            },
        }
    }

    pub const fn as_str(self) -> &'static str {
        self.info().name
    }

    const fn needs_func_behavior(self) -> bool {
        self.info().needs_func_behavior
    }

    const fn needs_object_facts(self) -> bool {
        matches!(
            self,
            Pass::AggregateCombine
                | Pass::ObjectLoadStore
                | Pass::AggregateScalarize
                | Pass::LoadStore
                | Pass::Licm
                | Pass::Gvn
        )
    }

    const fn invalidates_func_behavior(self) -> bool {
        self.info().invalidates_func_behavior
    }

    const fn invalidates_object_facts(self) -> bool {
        !matches!(self, Pass::CodeSink | Pass::RebuildUsers)
    }
}

/// A step in the module-level optimization pipeline.
///
/// Steps execute sequentially. [`Step::Inline`] operates on the whole module;
/// [`Step::FuncPasses`] runs per-function passes in parallel across all
/// functions; [`Step::DeadArgElim`] rewrites dead private formals; [`Step::DeadFuncElim`]
/// prunes unreachable function definitions.
#[derive(Debug, Clone)]
pub enum Step {
    /// Run the inliner across the whole module (cross-function).
    Inline,
    /// Run per-function optimization passes in parallel across all functions.
    FuncPasses(Vec<Pass>),
    /// Remove dead formal arguments from rewritable functions and update direct callsites.
    DeadArgElim,
    /// Pass private object arguments as bounded sets of unconditionally read scalar fields.
    PromoteObjectArgs,
    /// Remove unreachable function definitions rooted at object `entry`/`include` directives.
    DeadFuncElim,
}

impl Step {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Step::Inline => "inline",
            Step::FuncPasses(_) => "func_passes",
            Step::DeadArgElim => "dead_arg_elim",
            Step::PromoteObjectArgs => "promote_object_args",
            Step::DeadFuncElim => "dead_func_elim",
        }
    }
}

/// An ordered sequence of optimization steps.
///
/// Use [`Pipeline::default_pipeline`] for the default speed-oriented preset, or build a
/// custom sequence with [`Pipeline::new`] and [`Pipeline::add_step`].
///
/// # Analysis lifecycle
///
/// Each per-function pass that requires analyses (CFG, dominator tree, loop
/// tree) recomputes them from the current IR state. Module pipelines execute
/// pass-major function rounds so cross-function behavior summaries stay fresh
/// between passes.
#[derive(Debug, Clone)]
pub struct Pipeline {
    steps: Vec<Step>,
    /// Configuration for all [`Step::Inline`] steps in this pipeline.
    pub inliner_config: InlinerConfig,
    /// Whether [`Step::DeadArgElim`] keeps the parameters of functions that
    /// recursive cycles tail-call, which native code makes tail calls.
    keep_tail_callee_args: bool,
}

const PRIMARY_FUNC_PASSES: &[Pass] = &[
    Pass::CfgCleanup,
    Pass::AggregateCombine,
    Pass::BranchCanonicalize,
    Pass::ObjectLoadStore,
    Pass::AggregateScalarize,
    Pass::LoadStore,
    Pass::CheckedArithElim,
    Pass::JumpThread,
    Pass::MergeIndexChecks,
    Pass::RangeBranchSimplify,
    Pass::LoopRotate,
    Pass::LoopUnroll,
    Pass::Sccp,
    Pass::ScalarCanonicalize,
    Pass::Gvn,
    Pass::Licm,
    Pass::CfgCleanup,
    Pass::ScalarCanonicalize,
    Pass::Gvn,
    Pass::KnownBitsSimplify,
    Pass::Sccp,
    Pass::BranchCanonicalize,
    Pass::CodeSink,
    Pass::BitScan,
    Pass::CfgCleanup,
];

/// The function passes after the second and third inline rounds. Code they
/// inline into loops gets the first round's `Gvn`, `Licm`, `Gvn`, so the round
/// costs a little less than the first, which also runs `KnownBitsSimplify` and
/// another `Sccp`. Each of these passes reanalyzes call behavior and object
/// facts across the module when the pass before it changed a function. O1 runs
/// this list once, after its last inline round: its builds are quicker for
/// having half the rounds, and each round optimizes as at O2.
const SECONDARY_FUNC_PASSES: &[Pass] = &[
    Pass::CfgCleanup,
    Pass::AggregateCombine,
    Pass::BranchCanonicalize,
    Pass::ObjectLoadStore,
    Pass::AggregateScalarize,
    Pass::LoadStore,
    Pass::CheckedArithElim,
    Pass::JumpThread,
    Pass::MergeIndexChecks,
    Pass::RangeBranchSimplify,
    Pass::LoopRotate,
    Pass::LoopUnroll,
    Pass::Sccp,
    Pass::ScalarCanonicalize,
    Pass::Gvn,
    Pass::Licm,
    Pass::Gvn,
    Pass::BranchCanonicalize,
    Pass::CodeSink,
    Pass::BitScan,
    Pass::CfgCleanup,
];

const POST_DEAD_ARG_CLEANUP_PASSES: &[Pass] = &[
    Pass::CfgCleanup,
    Pass::Sccp,
    Pass::BranchCanonicalize,
    Pass::CodeSink,
    Pass::CfgCleanup,
];

const POST_INLINE_CLEANUP_PASSES: &[Pass] = &[
    Pass::CfgCleanup,
    Pass::AggregateCombine,
    Pass::AggregateScalarize,
    Pass::BranchCanonicalize,
    Pass::Sccp,
    Pass::ScalarCanonicalize,
    Pass::CodeSink,
    Pass::CfgCleanup,
];

/// What the optimization schedule does to loops.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Loops {
    /// Unroll the loops that unrolling makes no larger, without rotating.
    UnrollSmall,
    /// Rotate, then unroll only when the estimated IR size does not grow.
    RotateAndUnrollSmall,
    /// Rotate, then unroll the one-block loops that run a few times.
    Unroll,
}

fn size_inliner_config() -> InlinerConfig {
    InlinerConfig {
        // The size-oriented mode still runs the full optimization schedule, but
        // uses a wider full-inlining budget because that tends to reduce overall
        // bytecode once later cleanup and dead-function elimination run.
        enable_full_inliner: true,
        splice_max_insts: 6,
        max_inlinee_blocks: 8,
        max_inlinee_insts: 48,
        max_growth_per_caller: 64,
        max_total_growth: 640,
        max_inline_depth: 3,
        call_site_insts: 4,
        inline_threshold: 16,
        inline_threshold_cold: 10,
        small_function_block_limit: 4,
        small_function_inst_limit: 16,
        small_function_bonus: 4,
        callsite_known_arg_use_bonus: 6,
        callsite_known_arg_bonus_cap: 32,
        single_use_bonus: 8,
        leaf_bonus: 2,
        call_overhead_bonus: 6,
        call_return_overhead_bonus: 6,
        call_arg_shuffle_bonus: 2,
        call_result_shuffle_bonus: 2,
        duplicated_block_penalty: 1,
        multi_use_inst_free_allowance: 5,
        multi_use_excess_inst_penalty: 1,
        loop_penalty: 32,
        scalarization_bonus_cap: 8,
        scalarization_helper_cluster_bonus: 3,
        ..InlinerConfig::default()
    }
}

fn speed_inliner_config() -> InlinerConfig {
    InlinerConfig {
        // The speed-oriented mode stays more selective about inlining, because
        // on the EVM a smaller post-inline body often wins on runtime gas.
        enable_full_inliner: true,
        splice_max_insts: 6,
        max_inlinee_blocks: 8,
        max_inlinee_insts: 32,
        max_growth_per_caller: 48,
        // No module cap: the per-caller cap already bounds growth by the
        // number of callers, and a fixed module cap leaves a large module's
        // later callers uninlined.
        max_total_growth: 0,
        max_inline_depth: 3,
        call_site_insts: 4,
        inline_threshold: 8,
        inline_threshold_cold: 4,
        small_function_block_limit: 4,
        small_function_inst_limit: 16,
        small_function_bonus: 8,
        callsite_known_arg_use_bonus: 8,
        callsite_known_arg_bonus_cap: 64,
        single_use_bonus: 8,
        leaf_bonus: 2,
        call_overhead_bonus: 6,
        call_return_overhead_bonus: 6,
        call_arg_shuffle_bonus: 2,
        call_result_shuffle_bonus: 2,
        // A call in a loop pays its overhead on every iteration.
        loop_call_overhead_scale: 1,
        duplicated_block_penalty: 1,
        multi_use_inst_free_allowance: 5,
        multi_use_excess_inst_penalty: 1,
        // Inlining a call in a loop copies the callee once and saves the
        // call's overhead on every iteration.
        loop_calls_skip_multi_use_penalty: true,
        loop_penalty: 32,
        scalarization_bonus_cap: 10,
        scalarization_helper_cluster_bonus: 4,
        ..InlinerConfig::default()
    }
}

fn native_inliner_config() -> InlinerConfig {
    InlinerConfig {
        // A native call passes i256 and aggregate values through memory and
        // stops optimization at its boundary, while code size costs little,
        // so native code inlines small callees however many call sites they
        // have. A callee is measured before cleanup, just after its own
        // callees are inlined into it, so the caps allow twice what it
        // usually shrinks to. A call inside a callee, often a slow path,
        // does not make it cold.
        max_inlinee_blocks: 32,
        max_inlinee_insts: 128,
        // Native code lowers `zext i64 -> i128` and truncations to nothing
        // (on wasm32, those to 64 bits or more), so a limb of a multi-limb
        // addition, `(a as u128) + (b as u128) + carry`, counts its
        // additions and shift, not its casts.
        free_casts: true,
        max_growth_per_caller: 4096,
        // No module cap, as in the speed config: a native build is one
        // module, so a fixed cap is spent partway through a large one and
        // its later callers, identical or not, keep their calls. The
        // per-caller cap bounds growth instead. It holds for one inliner
        // run, and the pipeline starts a run for each inline round (four at
        // O2, two at O1), so a caller grows by at most 4096 instructions a
        // round and the module by that much for each caller, besides forced
        // inlines and single-block splices, which spend no budget.
        max_total_growth: 0,
        // The EVM call sequence the speed config credits differs from a
        // native call's.
        call_site_insts: 0,
        inline_threshold: 64,
        inline_threshold_cold: 64,
        duplicated_block_penalty: 0,
        multi_use_excess_inst_penalty: 0,
        ..speed_inliner_config()
    }
}

impl Pipeline {
    /// The optimization schedule. Without `late_rounds` it stops after the
    /// second of its four inline rounds.
    fn optimized(inliner_config: InlinerConfig, loops: Loops, late_rounds: bool) -> Self {
        // Size-oriented code avoids rotation. EVM speed code rotates loops,
        // then unrolls only when the estimated IR size does not grow. Native
        // code also allows the bounded code growth of full unrolling.
        let passes = |passes: &[Pass]| {
            passes
                .iter()
                .filter_map(|&pass| match pass {
                    Pass::LoopRotate => (loops != Loops::UnrollSmall).then_some(pass),
                    Pass::LoopUnroll => match loops {
                        Loops::UnrollSmall => Some(Pass::LoopUnrollSmall),
                        Loops::RotateAndUnrollSmall => Some(Pass::LoopUnrollSmall),
                        Loops::Unroll => Some(pass),
                    },
                    _ => Some(pass),
                })
                .collect()
        };
        let mut p = Self::new();
        p.inliner_config = inliner_config;
        p.add_step(Step::Inline);
        // Prune helpers made unreachable by inlining before analyzing their bodies.
        p.add_step(Step::DeadFuncElim);
        p.add_step(Step::FuncPasses(passes(PRIMARY_FUNC_PASSES)));
        p.add_step(Step::Inline);
        p.add_step(Step::FuncPasses(passes(SECONDARY_FUNC_PASSES)));
        p.add_step(Step::DeadArgElim);
        p.add_step(Step::FuncPasses(POST_DEAD_ARG_CLEANUP_PASSES.to_vec()));
        p.add_step(Step::DeadFuncElim);
        if late_rounds {
            p.add_step(Step::PromoteObjectArgs);
            p.add_step(Step::Inline);
            p.add_step(Step::FuncPasses(passes(SECONDARY_FUNC_PASSES)));
            p.add_step(Step::Inline);
            p.add_step(Step::FuncPasses(POST_INLINE_CLEANUP_PASSES.to_vec()));
            p.add_step(Step::DeadFuncElim);
        }
        p
    }

    /// Create an empty pipeline with default inliner configuration.
    pub fn new() -> Self {
        Self {
            steps: Vec::new(),
            inliner_config: InlinerConfig::default(),
            keep_tail_callee_args: false,
        }
    }

    /// No optimization pipeline.
    ///
    /// This is equivalent to [`Pipeline::new`].
    pub fn none() -> Self {
        Self::new()
    }

    /// Size-oriented optimization pipeline preset.
    ///
    /// It uses the same aggressive pass schedule as [`Pipeline::speed`], but
    /// keeps inlining biased toward avoiding code size growth and skips loop
    /// rotation. Both EVM presets limit unrolling by estimated IR size.
    pub fn size() -> Self {
        Self::optimized(size_inliner_config(), Loops::UnrollSmall, true)
    }

    /// Speed-oriented optimization pipeline preset.
    ///
    /// Uses the same pass schedule as [`Pipeline::size`], but widens the
    /// inliner budget for runtime speed and rotates loops before conservatively
    /// unrolling those whose estimated IR size does not grow.
    pub fn speed() -> Self {
        Self::optimized(speed_inliner_config(), Loops::RotateAndUnrollSmall, true)
    }

    /// Optimization pipeline for native code, which runs on a register
    /// machine rather than the EVM.
    ///
    /// O2 runs the speed schedule with an inliner tuned for native code,
    /// unrolling the loops that run a few times after rotating them. O1
    /// stops that schedule after its second of four inline rounds, for
    /// quicker builds. Both end by eliminating checked arithmetic, with the
    /// overflow paths it leaves unreachable, and simplifying with known bits
    /// and ranges again, so code inlined after the first round has its
    /// provably safe overflow checks removed and bounded shift counts masked
    /// too, then coalescing local object copies, narrowing aggregate loads to
    /// the fields read, folding boolean phis, threading returns, forming
    /// switches from comparison trees, fusing comparisons with the
    /// subtractions they guard and converting branches whose paths meet at
    /// once to selects, then hoisting aggregate construction to its inputs.
    /// Os runs the size pipeline, whose inliner and loop unrolling do not
    /// grow code, and ends the same way: a switch is smaller than the tree
    /// of comparisons it replaces, and it takes one jump where the tree
    /// takes a comparison per case.
    pub fn native(level: OptLevel) -> Self {
        let mut pipeline = match level {
            OptLevel::O0 => return Self::none(),
            OptLevel::O1 => Self::optimized(native_inliner_config(), Loops::Unroll, false),
            OptLevel::Os => Self::size(),
            OptLevel::O2 => Self::optimized(native_inliner_config(), Loops::Unroll, true),
        };
        pipeline.add_step(Step::FuncPasses(vec![
            Pass::CoalesceObjectCopies,
            Pass::NarrowObjectLoads,
            Pass::CheckedArithElim,
            Pass::Sccp,
            Pass::KnownBitsSimplify,
            Pass::BoolPhiFold,
            Pass::ReturnThread,
            Pass::CfgCleanup,
            Pass::SwitchFormation,
            Pass::CompareSubFusion,
            Pass::IfConvert,
            Pass::CfgCleanup,
            Pass::HoistInsertChains,
        ]));
        pipeline.keep_tail_callee_args = true;
        pipeline
    }

    /// Default optimization pipeline with a speed-oriented ordering.
    ///
    /// Current sequence:
    /// 1. `Inline` — module-level inlining (trivial + constrained full inliner),
    ///    followed by `DeadFuncElim` to prune helpers made unreachable by inlining
    /// 2. Per-function passes (parallel):
    ///    - `CfgCleanup`
    ///    - `AggregateCombine`
    ///    - `BranchCanonicalize`
    ///    - `ObjectLoadStore`
    ///    - `AggregateScalarize`
    ///    - `LoadStore`
    ///    - `CheckedArithElim`
    ///    - `JumpThread`
    ///    - `MergeIndexChecks`
    ///    - `RangeBranchSimplify`
    ///    - `LoopRotate` — move header exit tests to the latch
    ///    - `Sccp` — constant propagation + dead code elimination (composite)
    ///    - `ScalarCanonicalize` — local canonical forms for scalar SSA instructions
    ///    - `Gvn` — sparse predicated global value numbering with value-phi resolution
    ///    - `Licm` — loop invariant code motion
    ///    - `CfgCleanup` — clean up after LICM structural changes
    ///    - `ScalarCanonicalize` — canonicalize new local forms exposed by LICM cleanup
    ///    - `Gvn` — second value-numbering round for LICM-exposed redundancy
    ///    - `KnownBitsSimplify` — fact-driven local simplification
    ///    - `Sccp` — second round catches constants exposed by the new local rewrites
    ///    - `BranchCanonicalize`
    ///    - `CfgCleanup` — final cleanup
    /// 3. `Inline` — repeat inlining with freshly simplified callees/callers
    /// 4. Per-function passes (parallel):
    ///    - `CfgCleanup`
    ///    - `AggregateCombine`
    ///    - `BranchCanonicalize`
    ///    - `ObjectLoadStore`
    ///    - `AggregateScalarize`
    ///    - `LoadStore`
    ///    - `CheckedArithElim`
    ///    - `JumpThread`
    ///    - `MergeIndexChecks`
    ///    - `RangeBranchSimplify`
    ///    - `LoopRotate`
    ///    - `Sccp`
    ///    - `ScalarCanonicalize`
    ///    - `Gvn`
    ///    - `Licm` — hoist the invariants of callees this round inlined into loops
    ///    - `Gvn` — fold what hoisting exposes, such as a callee's bounds check
    ///      that the loop's own test decides
    ///    - `BranchCanonicalize`
    ///    - `CfgCleanup`
    /// 5. `DeadArgElim` — remove dead private formals and rewrite direct calls
    /// 6. Per-function cleanup:
    ///    - `CfgCleanup`
    ///    - `Sccp`
    ///    - `BranchCanonicalize`
    ///    - `CfgCleanup`
    /// 7. `DeadFuncElim` — prune unreachable private definitions from object roots
    pub fn default_pipeline() -> Self {
        Self::speed()
    }

    /// Append a step to the pipeline. Returns `&mut Self` for chaining.
    pub fn add_step(&mut self, step: Step) -> &mut Self {
        self.steps.push(step);
        self
    }

    /// The steps, in the order they run.
    pub fn steps(&self) -> &[Step] {
        &self.steps
    }

    /// Whether [`Step::DeadArgElim`] keeps the parameters of functions that
    /// recursive cycles tail-call.
    pub fn keep_tail_callee_args(&self) -> bool {
        self.keep_tail_callee_args
    }

    /// Keeps the steps `keep_step` accepts and, in their function-pass
    /// rounds, the passes `keep_pass` accepts.
    pub fn retain(&mut self, keep_step: impl Fn(&Step) -> bool, keep_pass: impl Fn(Pass) -> bool) {
        self.steps.retain(keep_step);
        for step in &mut self.steps {
            if let Step::FuncPasses(passes) = step {
                passes.retain(|&pass| keep_pass(pass));
            }
        }
    }

    /// Run the full pipeline on a module.
    ///
    /// Steps execute sequentially. [`Step::Inline`] mutates the module
    /// directly; [`Step::FuncPasses`] parallelizes across functions via
    /// `FuncStore::par_for_each`.
    ///
    /// Function behavior analysis runs lazily before `Inline` and before each
    /// pass round in [`Step::FuncPasses`] that needs call attributes. Mutating
    /// rounds mark summaries dirty again, while no-op inline rounds keep the
    /// already-analyzed summaries live for later passes.
    pub fn run(&self, module: &mut Module) {
        self.run_with(module, PassOptions::default());
    }

    /// [`Pipeline::run`], with the function passes under `options`.
    pub fn run_with(&self, module: &mut Module, options: PassOptions) {
        self.run_steps(module, options, None);
    }

    /// `run_with`, which records each step, and each pass of a step of
    /// function passes, in `recorder` as a pass of `ModuleSteps`.
    pub(crate) fn run_recorded(
        &self,
        module: &mut Module,
        options: PassOptions,
        recorder: &mut StepRecorder,
    ) {
        self.run_steps(module, options, Some(recorder));
    }

    fn run_steps(
        &self,
        module: &mut Module,
        options: PassOptions,
        mut recorder: Option<&mut StepRecorder>,
    ) {
        let _run_span = info_span!(
            "sonatina.optim.pipeline.run",
            steps_len = self.steps.len(),
            func_count = module.funcs().len()
        )
        .entered();
        let mut func_behavior_dirty = true;
        // One inliner for every inline step, so its history spans them.
        let mut inliner = Inliner::new(self.inliner_config)
            .with_sccp_dead_call_removal(options.sccp_removes_dead_calls);

        for (step_index, step) in self.steps.iter().enumerate() {
            let _step_span = debug_span!(
                "sonatina.optim.pipeline.step",
                step_index,
                step = step.as_str()
            )
            .entered();
            match step {
                Step::Inline => {
                    if func_behavior_dirty {
                        let _span =
                            trace_span!("sonatina.optim.pipeline.func_behavior_analyze").entered();
                        func_behavior::analyze_module(module);
                    }
                    let _span = debug_span!("sonatina.optim.pipeline.inline").entered();
                    let stats = {
                        let _span = trace_span!("sonatina.optim.pipeline.pass.inliner").entered();
                        inliner.run_with_steps(module, recorder.as_deref_mut())
                    };
                    func_behavior_dirty = stats.changed;
                }
                Step::FuncPasses(passes) => {
                    let _span = debug_span!(
                        "sonatina.optim.pipeline.func_passes",
                        pass_count = passes.len()
                    )
                    .entered();
                    // A record lists the functions in the order of the module.
                    let funcs = recorder.is_some().then(|| module.funcs());
                    run_function_pass_round(
                        module,
                        passes,
                        &mut func_behavior_dirty,
                        funcs.as_deref(),
                        recorder.as_deref_mut(),
                        options,
                    );
                }
                Step::DeadArgElim => {
                    let _span = debug_span!("sonatina.optim.pipeline.dead_arg_elim").entered();
                    let roots = if self.keep_tail_callee_args {
                        recursive_tail_callees(module)
                    } else {
                        Vec::new()
                    };
                    StepRecorder::run_module_pass(
                        recorder.as_deref_mut(),
                        module,
                        (MachinePassKind::DeadArgElim, StepKind::DeadArgElim),
                        || run_dead_arg_elim(module, &roots, DeadArgElimConfig::default()),
                    );
                    func_behavior_dirty = true;
                }
                Step::PromoteObjectArgs => {
                    let _span =
                        debug_span!("sonatina.optim.pipeline.promote_object_args").entered();
                    StepRecorder::run_module_pass(
                        recorder.as_deref_mut(),
                        module,
                        (
                            MachinePassKind::PromoteObjectArgs,
                            StepKind::PromoteObjectArgs,
                        ),
                        || {
                            ObjectArgPromotion::default()
                                .trusting_noalias(options.object_noalias_roots)
                                .run(module)
                        },
                    );
                    func_behavior_dirty = true;
                }
                Step::DeadFuncElim => {
                    let _span = debug_span!("sonatina.optim.pipeline.dead_func_elim").entered();
                    let roots = collect_object_roots(module);
                    if let Some(recorder) = recorder.as_deref_mut() {
                        recorder.begin_module_pass(module, MachinePassKind::DeadFuncElim);
                    }
                    run_dead_func_elim(module, &roots, DeadFuncElimConfig::default());
                    if let Some(recorder) = recorder.as_deref_mut() {
                        recorder.end_module_pass(module, None, None);
                    }
                    func_behavior_dirty = true;
                }
            }
        }
    }
}

impl Default for Pipeline {
    /// Returns [`Pipeline::default_pipeline`], not an empty pipeline.
    fn default() -> Self {
        Self::default_pipeline()
    }
}

/// Runs `passes` under `options` over `funcs`, or every function of
/// `module`, reporting their steps on `funcs` to `recorder` if one records.
pub(crate) fn run_function_pass_round(
    module: &Module,
    passes: &[Pass],
    func_behavior_dirty: &mut bool,
    funcs: Option<&[FuncRef]>,
    mut recorder: Option<&mut StepRecorder>,
    options: PassOptions,
) {
    let mut round_facts = RoundFacts::default();
    for &pass in passes {
        if *func_behavior_dirty && pass.needs_func_behavior() {
            let _span = trace_span!("sonatina.optim.pipeline.func_behavior_analyze").entered();
            func_behavior::analyze_module(module);
            *func_behavior_dirty = false;
        }
        let result = run_module_pass(
            pass,
            module,
            funcs,
            &mut round_facts,
            recorder.as_deref_mut(),
            options,
        );
        if result.changed && result.invalidates_func_behavior {
            *func_behavior_dirty = true;
        }
        if result.changed && result.invalidates_object_facts {
            round_facts.clear();
        }
    }
}

#[derive(Default)]
struct RoundFacts {
    objects: Option<ModuleObjectFacts>,
}

impl RoundFacts {
    fn clear(&mut self) {
        self.objects = None;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PassResult {
    changed: bool,
    invalidates_func_behavior: bool,
    invalidates_object_facts: bool,
}

impl PassResult {
    fn new(pass: Pass, changed: bool) -> Self {
        Self {
            changed,
            invalidates_func_behavior: pass.invalidates_func_behavior(),
            invalidates_object_facts: pass.invalidates_object_facts(),
        }
    }
}

fn run_module_pass(
    pass: Pass,
    module: &Module,
    funcs: Option<&[FuncRef]>,
    round_facts: &mut RoundFacts,
    recorder: Option<&mut StepRecorder>,
    options: PassOptions,
) -> PassResult {
    let _span = debug_span!("sonatina.optim.pipeline.pass_round", pass = pass.as_str()).entered();
    if pass.needs_object_facts() {
        round_facts.objects.get_or_insert_with(|| {
            ModuleObjectFacts::compute(module, options.object_noalias_roots)
        });
    }
    let object_effects = round_facts.objects.as_ref().map(ModuleObjectFacts::effects);
    let local_object_args = round_facts
        .objects
        .as_ref()
        .map(ModuleObjectFacts::local_args);
    // Infer from the complete baseline before any caller/callee is scalarized.
    // This map is owned by this one batch, never by the reusable round cache.
    let arg_invariance = (pass == Pass::AggregateScalarize)
        .then(|| compute_arg_invariance(module, round_facts.objects.as_ref().unwrap()));
    let tail_callers: FxHashSet<_> = if pass == Pass::CompareSubFusion {
        tail_callers(module).into_iter().collect()
    } else {
        FxHashSet::default()
    };
    let changed = AtomicBool::new(false);
    let run_on = |func_ref: FuncRef, func: &mut Function, log: Option<&mut StepLog>| {
        let _span = debug_span!(
            "sonatina.optim.pipeline.function",
            func_ref = func_ref.as_u32()
        )
        .entered();
        let mut ctx = PassContext::default();
        if run_pass(
            pass,
            Some(func_ref),
            func,
            &mut ctx,
            local_object_args,
            object_effects,
            arg_invariance
                .as_ref()
                .and_then(|proofs| proofs.get(&func_ref)),
            tail_callers.contains(&func_ref),
            options,
            log,
        )
        .changed
        {
            changed.store(true, Ordering::Relaxed);
        }
    };
    match (funcs, recorder) {
        (Some(funcs), Some(recorder)) => {
            let logs = recorder.begin_passes(module, &[pass.into()]);
            let logs = sonatina_ir::parallel::map_owned(
                &module.func_store,
                funcs.iter().copied().zip(logs).collect(),
                |(func_ref, mut log)| {
                    module
                        .func_store
                        .modify(func_ref, |func| run_on(func_ref, func, Some(&mut log)));
                    log
                },
            );
            recorder.end_passes(module, logs);
        }
        (Some(funcs), None) => {
            sonatina_ir::parallel::for_each(&module.func_store, funcs, |&func_ref| {
                module
                    .func_store
                    .modify(func_ref, |func| run_on(func_ref, func, None));
            })
        }
        (None, None) => module
            .func_store
            .par_for_each(|func_ref, func| run_on(func_ref, func, None)),
        (None, Some(_)) => unreachable!("steps are recorded of the listed functions"),
    }
    PassResult::new(pass, changed.load(Ordering::Relaxed))
}

/// Reusable analysis allocations for a single pass sequence on one function.
///
/// Analyses are recomputed fresh before each pass that needs them;
/// the allocated storage is reused across passes to avoid repeated heap
/// allocation.
#[derive(Default)]
struct PassContext {
    cfg: ControlFlowGraph,
    domtree: DomTree,
    lpt: LoopTree,
}

/// Dispatch a single pass, recomputing any required analyses from the
/// current function state. The passes of the EVM machine round report their
/// steps to `log`.
#[allow(clippy::too_many_arguments)]
fn run_pass(
    pass: Pass,
    func_ref: Option<FuncRef>,
    func: &mut Function,
    ctx: &mut PassContext,
    local_object_args: Option<&LocalObjectArgMap>,
    object_effects: Option<&ObjectEffectSummaryMap>,
    arg_invariance: Option<&FunctionArgInvariance>,
    tail_caller: bool,
    options: PassOptions,
    mut log: Option<&mut StepLog>,
) -> PassResult {
    let _span = trace_span!("sonatina.optim.pipeline.pass", pass = pass.as_str()).entered();
    // The facts of the pass's step, for a pass that has some and takes one step.
    let mut facts = None;
    let changed = match pass {
        Pass::LegalizeMultiResult => {
            let _span = trace_span!("sonatina.optim.pipeline.pass.legalize_multi_result").entered();
            legalize_multi_result(func)
        }
        Pass::CfgCleanup => {
            let _span = trace_span!("sonatina.optim.pipeline.pass.cfg_cleanup").entered();
            let changed = CfgCleanup::new().run(func);
            StepLog::step(&mut log, 0, StepKind::CfgCleanup, func, None);
            changed
        }
        Pass::AggregateCombine => {
            let _span = trace_span!("sonatina.optim.pipeline.pass.aggregate_combine").entered();
            AggregateCombine::default()
                .trusting_noalias(options.object_noalias_roots)
                .run_with_effects(func, object_effects)
        }
        Pass::BranchCanonicalize => {
            let _span = trace_span!("sonatina.optim.pipeline.pass.branch_canonicalize").entered();
            let changed = BranchCanonicalize::new().run(func);
            StepLog::step(&mut log, 0, StepKind::BranchCanonicalize, func, None);
            changed
        }
        Pass::ObjectLoadStore => {
            let _span = trace_span!("sonatina.optim.pipeline.pass.object_load_store").entered();
            let mut solver =
                ObjectLoadStore::default().trusting_noalias(options.object_noalias_roots);
            if options.object_module_facts
                && let (Some(func_ref), Some(local_object_args), Some(object_effects)) =
                    (func_ref, local_object_args, object_effects)
            {
                solver.run_for_func(func_ref, func, local_object_args, object_effects)
            } else {
                solver.run(func)
            }
        }
        Pass::AggregateScalarize => {
            let _span = trace_span!("sonatina.optim.pipeline.pass.aggregate_scalarize").entered();
            let mut solver =
                AggregateScalarize::default().trusting_noalias(options.object_noalias_roots);
            if options.scalarize_module_facts
                && let (Some(func_ref), Some(local_object_args), Some(object_effects)) =
                    (func_ref, local_object_args, object_effects)
            {
                solver.run_for_func(
                    func_ref,
                    func,
                    local_object_args,
                    object_effects,
                    arg_invariance,
                )
            } else {
                solver.run(func)
            }
        }
        Pass::LoadStore => {
            let _span = trace_span!("sonatina.optim.pipeline.pass.load_store").entered();
            {
                let _span = trace_span!("sonatina.optim.pipeline.load_store.compute_cfg").entered();
                ctx.cfg.compute(func);
            }
            let mut solver = LoadStoreSolver::recording(log.is_some())
                .trusting_noalias(options.object_noalias_roots);
            let changed = {
                let _span = trace_span!("sonatina.optim.pipeline.load_store.solve").entered();
                solver.run_with_effects(func, &mut ctx.cfg, object_effects)
            };
            facts = solver.take_facts();
            changed
        }
        Pass::ScalarCanonicalize => {
            let _span = trace_span!("sonatina.optim.pipeline.pass.scalar_canonicalize").entered();
            ScalarCanonicalize::new().run_with_steps(func, log.as_deref_mut())
        }
        Pass::BitScan => {
            let _span = trace_span!("sonatina.optim.pipeline.pass.bit_scan").entered();
            super::bit_scan::run(func)
        }
        Pass::KnownBitsSimplify => {
            let _span = trace_span!("sonatina.optim.pipeline.pass.known_bits_simplify").entered();
            KnownBitsSimplify::new()
                .with_byte_len_bounds(options.byte_len_bounds())
                .run_with_steps(func, log.as_deref_mut())
        }
        Pass::CheckedArithElim => {
            let _span = trace_span!("sonatina.optim.pipeline.pass.checked_arith_elim").entered();
            if !has_supported_checked_arith(func) {
                false
            } else {
                {
                    let _span =
                        trace_span!("sonatina.optim.pipeline.checked_arith_elim.compute_cfg")
                            .entered();
                    ctx.cfg.compute(func);
                }
                {
                    let _span =
                        trace_span!("sonatina.optim.pipeline.checked_arith_elim.compute_domtree")
                            .entered();
                    ctx.domtree.compute(&ctx.cfg);
                }
                {
                    let _span =
                        trace_span!("sonatina.optim.pipeline.checked_arith_elim.compute_looptree")
                            .entered();
                    ctx.lpt.compute(&ctx.cfg, &ctx.domtree);
                }
                {
                    let _span =
                        trace_span!("sonatina.optim.pipeline.checked_arith_elim.solve").entered();
                    CheckedArithElim::new()
                        .with_byte_len_bounds(options.byte_len_bounds())
                        .run(func, &ctx.cfg, &ctx.domtree, &ctx.lpt)
                }
            }
        }
        Pass::JumpThread => {
            let _span = trace_span!("sonatina.optim.pipeline.pass.jump_thread").entered();
            JumpThread::new().run(func)
        }
        Pass::BoolPhiFold => {
            let _span = trace_span!("sonatina.optim.pipeline.pass.bool_phi_fold").entered();
            BoolPhiFold::new().run(func)
        }
        Pass::ReturnThread => {
            let _span = trace_span!("sonatina.optim.pipeline.pass.return_thread").entered();
            ReturnThread.run(func)
        }
        Pass::NarrowObjectLoads => {
            let _span = trace_span!("sonatina.optim.pipeline.pass.narrow_object_loads").entered();
            NarrowObjectLoads.run(func)
        }
        Pass::IfConvert => {
            let _span = trace_span!("sonatina.optim.pipeline.pass.if_convert").entered();
            IfConvert.run(func)
        }
        Pass::CoalesceObjectCopies => {
            let _span =
                trace_span!("sonatina.optim.pipeline.pass.coalesce_object_copies").entered();
            ctx.cfg.compute(func);
            ctx.domtree.compute(&ctx.cfg);
            CoalesceObjectCopies.run(func, &ctx.cfg, &ctx.domtree)
        }
        Pass::HoistInsertChains => {
            let _span = trace_span!("sonatina.optim.pipeline.pass.hoist_insert_chains").entered();
            ctx.cfg.compute(func);
            ctx.domtree.compute(&ctx.cfg);
            ctx.lpt.compute(&ctx.cfg, &ctx.domtree);
            HoistInsertChains.run(func, &ctx.domtree, &ctx.lpt)
        }
        Pass::SwitchFormation => {
            let _span = trace_span!("sonatina.optim.pipeline.pass.switch_formation").entered();
            SwitchFormation::new().run(func)
        }
        Pass::CompareSubFusion => {
            let _span = trace_span!("sonatina.optim.pipeline.pass.compare_sub_fusion").entered();
            ctx.cfg.compute(func);
            ctx.domtree.compute(&ctx.cfg);
            let switches: Vec<_> = match func_ref.filter(|_| tail_caller) {
                Some(func_ref) => {
                    let sites = tail_calls(func_ref, func)
                        .into_iter()
                        .map(|(call, _)| call)
                        .collect();
                    tail_switches(func, &sites)
                        .into_iter()
                        .map(|(br_table, _)| br_table)
                        .collect()
                }
                None => Vec::new(),
            };
            CompareSubFusion::new().run(func, &ctx.domtree, &switches)
        }
        Pass::MergeIndexChecks => {
            let _span = trace_span!("sonatina.optim.pipeline.pass.merge_index_checks").entered();
            if !has_conditional_branch(func) {
                false
            } else {
                ctx.cfg.compute(func);
                MergeIndexChecks.run(func, &ctx.cfg)
            }
        }
        Pass::RangeBranchSimplify => {
            let _span = trace_span!("sonatina.optim.pipeline.pass.range_branch_simplify").entered();
            if !has_conditional_branch(func) {
                false
            } else {
                {
                    let _span =
                        trace_span!("sonatina.optim.pipeline.range_branch_simplify.compute_cfg")
                            .entered();
                    ctx.cfg.compute(func);
                }
                {
                    let _span = trace_span!(
                        "sonatina.optim.pipeline.range_branch_simplify.compute_domtree"
                    )
                    .entered();
                    ctx.domtree.compute(&ctx.cfg);
                }
                {
                    let _span = trace_span!(
                        "sonatina.optim.pipeline.range_branch_simplify.compute_looptree"
                    )
                    .entered();
                    ctx.lpt.compute(&ctx.cfg, &ctx.domtree);
                }
                {
                    let _span = trace_span!("sonatina.optim.pipeline.range_branch_simplify.solve")
                        .entered();
                    let (changed, ranges) = RangeBranchSimplify::new()
                        .with_byte_len_bounds(options.byte_len_bounds())
                        .run_recording(func, &ctx.cfg, &ctx.domtree, &ctx.lpt, log.is_some());
                    facts = ranges.map(|ranges| StepFacts {
                        ranges: Some(ranges),
                        ..StepFacts::default()
                    });
                    changed
                }
            }
        }
        Pass::Sccp => {
            let _span = trace_span!("sonatina.optim.pipeline.pass.sccp").entered();
            // SccpSolver::run is composite: internally does
            //   CfgCleanup → SCCP solving → CfgCleanup → ADCE.
            {
                let _span = trace_span!("sonatina.optim.pipeline.sccp.compute_cfg").entered();
                ctx.cfg.compute(func);
            }
            let mut solver =
                SccpSolver::new().with_dead_call_removal(options.sccp_removes_dead_calls);
            let changed = {
                let _span = trace_span!("sonatina.optim.pipeline.sccp.solve").entered();
                solver.run_with_steps(func, &mut ctx.cfg, log.as_deref_mut())
            };
            let cleaned = {
                let _span = trace_span!("sonatina.optim.pipeline.sccp.cleanup").entered();
                CfgCleanup::new().run(func)
            };
            StepLog::step(&mut log, 6, StepKind::CfgCleanup, func, None);
            changed || cleaned
        }
        Pass::Adce => {
            let _span = trace_span!("sonatina.optim.pipeline.pass.adce").entered();
            AdceSolver::with_call_policy(AdceCallPolicy::UseCurrentFuncEffects).run_with_steps(
                func,
                log.as_deref_mut(),
                0,
            )
        }
        Pass::Licm => {
            let _span = trace_span!("sonatina.optim.pipeline.pass.licm").entered();
            {
                let _span = trace_span!("sonatina.optim.pipeline.licm.compute_cfg").entered();
                ctx.cfg.compute(func);
            }
            {
                let _span = trace_span!("sonatina.optim.pipeline.licm.compute_domtree").entered();
                ctx.domtree.compute(&ctx.cfg);
            }
            {
                let _span = trace_span!("sonatina.optim.pipeline.licm.compute_looptree").entered();
                ctx.lpt.compute(&ctx.cfg, &ctx.domtree);
            }
            let mut solver = LicmSolver::new();
            let mut object_memory =
                ObjectMemoryAnalysis::default().trusting_noalias(options.object_noalias_roots);
            let func_local_object_args = func_ref
                .and_then(|func_ref| local_object_args.and_then(|args| args.get(&func_ref)));
            object_memory.compute(func, func_local_object_args, object_effects);
            let changed = {
                let _span = trace_span!("sonatina.optim.pipeline.licm.solve").entered();
                solver.run_with_object_memory(
                    func,
                    &mut ctx.cfg,
                    &mut ctx.lpt,
                    Some(&object_memory),
                )
            };
            let hoists = solver.take_hoists();
            let hoisted = (!hoists.is_empty()).then(|| StepFacts {
                hoists,
                ..StepFacts::default()
            });
            StepLog::step(&mut log, 0, StepKind::Licm, func, hoisted);
            let cleaned = {
                let _span = trace_span!("sonatina.optim.pipeline.licm.cleanup").entered();
                CfgCleanup::new().run(func)
            };
            StepLog::step(&mut log, 1, StepKind::CfgCleanup, func, None);
            changed || cleaned
        }
        Pass::LoopRotate => {
            let _span = trace_span!("sonatina.optim.pipeline.pass.loop_rotate").entered();
            LoopRotate::new().run(func)
        }
        Pass::LoopUnroll => {
            let _span = trace_span!("sonatina.optim.pipeline.pass.loop_unroll").entered();
            LoopUnroll::default().run(func)
        }
        Pass::LoopUnrollSmall => {
            let _span = trace_span!("sonatina.optim.pipeline.pass.loop_unroll_small").entered();
            LoopUnroll::small().run(func)
        }
        Pass::LoopStrengthReduce => {
            let _span = trace_span!("sonatina.optim.pipeline.pass.loop_strength_reduce").entered();
            {
                let _span = trace_span!("sonatina.optim.pipeline.loop_strength_reduce.compute_cfg")
                    .entered();
                ctx.cfg.compute(func);
            }
            {
                let _span =
                    trace_span!("sonatina.optim.pipeline.loop_strength_reduce.compute_domtree")
                        .entered();
                ctx.domtree.compute(&ctx.cfg);
            }
            {
                let _span =
                    trace_span!("sonatina.optim.pipeline.loop_strength_reduce.compute_looptree")
                        .entered();
                ctx.lpt.compute(&ctx.cfg, &ctx.domtree);
            }
            {
                let _span =
                    trace_span!("sonatina.optim.pipeline.loop_strength_reduce.solve").entered();
                let mut solver = LoopStrengthReduce::new();
                let changed = solver.run(func, &mut ctx.cfg, &mut ctx.domtree, &mut ctx.lpt);
                let strength = solver.take_strength();
                facts = (!strength.is_empty()).then(|| StepFacts {
                    strength,
                    ..StepFacts::default()
                });
                changed
            }
        }
        Pass::CodeSink => {
            let _span = trace_span!("sonatina.optim.pipeline.pass.code_sink").entered();
            {
                let _span = trace_span!("sonatina.optim.pipeline.code_sink.compute_cfg").entered();
                ctx.cfg.compute(func);
            }
            {
                let _span =
                    trace_span!("sonatina.optim.pipeline.code_sink.compute_domtree").entered();
                ctx.domtree.compute(&ctx.cfg);
            }
            {
                let _span =
                    trace_span!("sonatina.optim.pipeline.code_sink.compute_looptree").entered();
                ctx.lpt.compute(&ctx.cfg, &ctx.domtree);
            }
            CodeSink::new().run(func, &ctx.cfg, &ctx.domtree, &ctx.lpt)
        }
        Pass::Gvn => {
            let _span = trace_span!("sonatina.optim.pipeline.pass.gvn").entered();
            {
                let _span = trace_span!("sonatina.optim.pipeline.gvn.compute_cfg").entered();
                ctx.cfg.compute(func);
            }
            {
                let _span = trace_span!("sonatina.optim.pipeline.gvn.compute_domtree").entered();
                ctx.domtree.compute(&ctx.cfg);
            }
            let mut solver = GvnSolver::new().with_call_merging(options.gvn_merges_calls);
            let object_memory = options.gvn_merges_object_reads.then(|| {
                let mut object_memory =
                    ObjectMemoryAnalysis::default().trusting_noalias(options.object_noalias_roots);
                let func_local_object_args = func_ref
                    .and_then(|func_ref| local_object_args.and_then(|args| args.get(&func_ref)));
                object_memory.compute(func, func_local_object_args, object_effects);
                object_memory
            });
            {
                let _span = trace_span!("sonatina.optim.pipeline.gvn.solve").entered();
                solver.run_with_steps(
                    func,
                    &mut ctx.cfg,
                    &mut ctx.domtree,
                    object_memory.as_ref(),
                    log.as_deref_mut(),
                )
            }
        }
        Pass::RebuildUsers => {
            let _span = trace_span!("sonatina.optim.pipeline.pass.rebuild_users").entered();
            func.rebuild_users();
            false
        }
    };
    // The passes of one step.
    let step = match pass {
        Pass::AggregateCombine => Some(StepKind::AggregateCombine),
        Pass::AggregateScalarize => Some(StepKind::AggregateScalarize),
        Pass::LoadStore => Some(StepKind::LoadStore),
        Pass::CheckedArithElim => Some(StepKind::CheckedArithElim),
        Pass::MergeIndexChecks => Some(StepKind::MergeIndexChecks),
        Pass::RangeBranchSimplify => Some(StepKind::RangeBranchSimplify),
        Pass::LoopStrengthReduce => Some(StepKind::LoopStrengthReduce),
        Pass::ObjectLoadStore => Some(StepKind::ObjectLoadStore),
        Pass::JumpThread => Some(StepKind::JumpThread),
        Pass::LoopRotate => Some(StepKind::LoopRotate),
        Pass::LoopUnrollSmall => Some(StepKind::LoopUnrollSmall),
        Pass::CodeSink => Some(StepKind::CodeSink),
        Pass::BitScan => Some(StepKind::BitScan),
        _ => None,
    };
    if let Some(step) = step {
        StepLog::step(&mut log, 0, step, func, facts);
    }
    PassResult::new(pass, changed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use smallvec::smallvec;
    use sonatina_ir::{
        BlockId, Type,
        builder::test_util::*,
        inst::{
            arith::{Add, Mul},
            control_flow::{Call, Return},
            data::ObjLoad,
        },
        ir_writer::{FuncWriter, ModuleWriter},
        module::{FuncHints, InlineHint},
        prelude::*,
    };
    use sonatina_parser::parse_module;
    use sonatina_verifier::{VerificationLevel, VerifierConfig, verify_module};

    use crate::object::module_steps::{IdRun, InlineShape, rebuild};

    /// Without [`PassOptions::return_data_size_bound`], known bits keeps a
    /// mask of the return data size that the bound makes redundant.
    #[test]
    fn return_data_size_bound_is_a_pass_option() {
        for return_data_size_bound in [true, false] {
            let module = parse_module(
                r#"
target = "evm-ethereum-osaka"

func public %size() -> i256 {
    block0:
        v0.i256 = evm_return_data_size;
        v1.i256 = and v0 4611686018427387903.i256;
        return v1;
}
"#,
            )
            .unwrap()
            .module;
            run_function_pass_round(
                &module,
                &[Pass::KnownBitsSimplify],
                &mut true,
                None,
                None,
                PassOptions {
                    return_data_size_bound,
                    ..PassOptions::default()
                },
            );
            let func = module.funcs()[0];
            let text = module.func_store.view(func, |function| {
                FuncWriter::new(func, function).dump_string()
            });
            assert_eq!(text.contains(" and "), !return_data_size_bound, "{text}");
        }
    }

    /// Without a bound, a comparison that only the bound of the byte length
    /// decides stays: `gt` of a length with `BYTE_LEN_BOUND` is false if the
    /// bound is at most that, whichever of the four lengths it is.
    #[test]
    fn byte_length_bounds_are_pass_options() {
        type Set = fn(&mut PassOptions, Option<u64>);
        let sources: [(&str, Set); 4] = [
            ("evm_calldata_size", |options, bound| {
                options.calldata_size_bound = bound
            }),
            ("evm_code_size", |options, bound| {
                options.code_size_bound = bound
            }),
            ("evm_ext_code_size v0", |options, bound| {
                options.ext_code_size_bound = bound
            }),
            ("evm_msize", |options, bound| options.msize_bound = bound),
        ];
        for (instruction, set) in sources {
            for (bound, remains) in [
                (Some(BYTE_LEN_BOUND), false),
                (Some(BYTE_LEN_BOUND + 1), true),
                (None, true),
            ] {
                let mut options = PassOptions::default();
                set(&mut options, bound);
                let text = run_passes_and_dump_f(
                    &format!(
                        r#"
target = "evm-ethereum-osaka"

func public %f(v0.i256) -> i256 {{
    block0:
        v1.i256 = {instruction};
        v2.i1 = gt v1 {BYTE_LEN_BOUND}.i256;
        br v2 block1 block2;

    block1:
        return 1.i256;

    block2:
        return v1;
}}
"#
                    ),
                    &[Pass::RangeBranchSimplify],
                    options,
                );
                assert_eq!(
                    text.contains("br v2"),
                    remains,
                    "{instruction} {bound:?}\n{text}"
                );
            }
        }
    }

    /// The bound is a value: a calldata size at most `2**64 - 32` decides the
    /// length check of a size truncated to 64 bits, one more does not.
    #[test]
    fn calldata_size_bound_is_a_value() {
        for (bound, remains) in [
            (Some(u64::MAX - 31), false),
            (Some(u64::MAX - 30), true),
            (None, true),
        ] {
            let text = run_passes_and_dump_f(
                r#"
target = "evm-ethereum-osaka"

func public %f() -> i256 {
    block0:
        v0.i256 = evm_calldata_size;
        v1.i64 = trunc v0 i64;
        v2.i256 = zext v1 i256;
        v3.i1 = gt v2 18446744073709551584.i256;
        br v3 block1 block2;

    block1:
        return 1.i256;

    block2:
        return v2;
}
"#,
                &[Pass::RangeBranchSimplify],
                PassOptions {
                    calldata_size_bound: bound,
                    ..PassOptions::default()
                },
            );
            assert_eq!(text.contains("br v3"), remains, "{bound:?}\n{text}");
        }
    }

    /// The text of `%f` of `module`, after the function passes `passes` ran
    /// on the module under `options`.
    fn run_passes_and_dump_f(source: &str, passes: &[Pass], options: PassOptions) -> String {
        let module = parse_module(source).unwrap().module;
        run_function_pass_round(&module, passes, &mut true, None, None, options);
        let f = module
            .funcs()
            .into_iter()
            .find(|&func| module.ctx.func_sig(func, |sig| sig.name() == "f"))
            .unwrap();
        module
            .func_store
            .view(f, |func| FuncWriter::new(f, func).dump_string())
    }

    /// Without [`PassOptions::sccp_removes_dead_calls`], the dead-code
    /// removal of `sccp` keeps a call to a function without effects whose
    /// result nothing uses.
    #[test]
    fn sccp_dead_call_removal_is_a_pass_option() {
        for sccp_removes_dead_calls in [true, false] {
            let text = run_passes_and_dump_f(
                r#"
target = "evm-ethereum-osaka"

func private %inc(v0.i256) -> i256 {
    block0:
        v1.i256 = add v0 1.i256;
        return v1;
}

func public %f(v0.i256) -> i256 {
    block0:
        v1.i256 = call %inc v0;
        return v0;
}
"#,
                &[Pass::Sccp],
                PassOptions {
                    sccp_removes_dead_calls,
                    ..PassOptions::default()
                },
            );
            assert_eq!(
                text.contains("call %inc"),
                !sccp_removes_dead_calls,
                "{text}"
            );
        }
    }

    /// Without [`PassOptions::gvn_merges_calls`], `gvn` keeps both of two
    /// equal calls to a function without effects.
    #[test]
    fn gvn_call_merging_is_a_pass_option() {
        for gvn_merges_calls in [true, false] {
            let text = run_passes_and_dump_f(
                r#"
target = "evm-ethereum-osaka"

func private %inc(v0.i256) -> i256 {
    block0:
        v1.i256 = add v0 1.i256;
        return v1;
}

func public %f(v0.i256) -> i256 {
    block0:
        v1.i256 = call %inc v0;
        v2.i256 = call %inc v0;
        v3.i256 = add v1 v2;
        return v3;
}
"#,
                &[Pass::Gvn],
                PassOptions {
                    gvn_merges_calls,
                    ..PassOptions::default()
                },
            );
            let calls = if gvn_merges_calls { 1 } else { 2 };
            assert_eq!(text.matches("call %inc").count(), calls, "{text}");
        }
    }

    /// Without [`PassOptions::gvn_merges_object_reads`], `gvn` keeps both of
    /// two reads of an object that nothing writes between them.
    #[test]
    fn gvn_object_read_merging_is_a_pass_option() {
        for gvn_merges_object_reads in [true, false] {
            let text = run_passes_and_dump_f(
                r#"
target = "evm-ethereum-osaka"

func private %f(v0.i256) -> i256 {
    block0:
        v1.objref<i256> = obj.alloc i256;
        obj.store v1 v0;
        v2.i256 = obj.load v1;
        v3.i256 = obj.load v1;
        v4.i256 = add v2 v3;
        return v4;
}
"#,
                &[Pass::Gvn],
                PassOptions {
                    gvn_merges_object_reads,
                    ..PassOptions::default()
                },
            );
            let loads = if gvn_merges_object_reads { 0 } else { 2 };
            assert_eq!(text.matches("obj.load").count(), loads, "{text}");
        }
    }

    /// Without [`PassOptions::object_noalias_roots`], `object_load_store`
    /// takes no parameter for `noalias`: the opaque call may write the object.
    #[test]
    fn object_load_store_noalias_roots_are_a_pass_option() {
        for object_noalias_roots in [true, false] {
            let text = run_passes_and_dump_f(
                r#"
target = "x86_64-unknown-native"

declare external %opaque();

func private %f(noalias v0.objref<i64>) -> i64 {
    block0:
        obj.store v0 7.i64;
        call %opaque;
        v1.i64 = obj.load v0;
        return v1;
}
"#,
                &[Pass::ObjectLoadStore],
                PassOptions {
                    object_noalias_roots,
                    ..PassOptions::default()
                },
            );
            assert_eq!(
                text.contains("return 7.i64"),
                object_noalias_roots,
                "{text}"
            );
        }
    }

    /// Without [`PassOptions::object_noalias_roots`], `gvn` numbers the second
    /// read of a `noalias` parameter across the opaque call as a new value.
    #[test]
    fn gvn_noalias_roots_are_a_pass_option() {
        for object_noalias_roots in [true, false] {
            let text = run_passes_and_dump_f(
                r#"
target = "x86_64-unknown-native"

declare external %opaque();

func private %f(noalias v0.objref<i64>) -> i64 {
    block0:
        v1.i64 = obj.load v0;
        call %opaque;
        v2.i64 = obj.load v0;
        v3.i64 = add v1 v2;
        return v3;
}
"#,
                &[Pass::Gvn],
                PassOptions {
                    object_noalias_roots,
                    ..PassOptions::default()
                },
            );
            let loads = if object_noalias_roots { 1 } else { 2 };
            assert_eq!(text.matches("obj.load").count(), loads, "{text}");
        }
    }

    /// Without [`PassOptions::object_noalias_roots`], `licm` keeps the read of
    /// `len` in the loop: the store through `v0` may write it.
    #[test]
    fn licm_noalias_roots_are_a_pass_option() {
        for object_noalias_roots in [true, false] {
            let text = run_passes_and_dump_f(
                r#"
target = "x86_64-unknown-native"

type @vm = { i64, i64 };
type @code = { i64, i64 };

func private %f(noalias v0.objref<@vm>, v1.objref<@code>) -> i64 {
    block0:
        v2.objref<i64> = obj.proj v0 0.i64;
        v3.objref<i64> = obj.proj v1 1.i64;
        v8.i64 = obj.load v3;
        jump block1;
    block1:
        v4.i64 = obj.load v2;
        v5.i64 = obj.load v3;
        v6.i1 = lt v4 v5;
        br v6 block2 block3;
    block2:
        v7.i64 = add v4 1.i64;
        obj.store v2 v7;
        jump block1;
    block3:
        return v4;
}
"#,
                &[Pass::Licm],
                PassOptions {
                    object_noalias_roots,
                    ..PassOptions::default()
                },
            );
            let header = text.split("block1:").nth(1).unwrap();
            assert_eq!(
                header.contains("obj.load v3"),
                !object_noalias_roots,
                "{text}"
            );
        }
    }

    /// Without [`PassOptions::object_noalias_roots`], `load_store` lets the
    /// store through a `noalias` object write the memory of a raw pointer.
    #[test]
    fn load_store_noalias_roots_are_a_pass_option() {
        for object_noalias_roots in [true, false] {
            let text = run_passes_and_dump_f(
                r#"
target = "evm-ethereum-osaka"

func public %f(noalias v0.objref<i256>, v9.*i256) -> i256 {
block0:
    mstore v9 1.i256 i256;
    obj.store v0 5.i256;
    v2.i256 = mload v9 i256;
    return v2;
}
"#,
                &[Pass::LoadStore],
                PassOptions {
                    object_noalias_roots,
                    ..PassOptions::default()
                },
            );
            assert_eq!(text.contains("mload"), !object_noalias_roots, "{text}");
        }
    }

    /// Without [`PassOptions::object_noalias_roots`], `aggregate_combine`
    /// takes the store through `v1` for one that may write the payload that
    /// `v0` holds.
    #[test]
    fn aggregate_combine_noalias_roots_are_a_pass_option() {
        for object_noalias_roots in [true, false] {
            let text = run_passes_and_dump_f(
                r#"
target = "evm-ethereum-osaka"

type @OptionI256 = enum {
    #None,
    #Some(i256),
};

func private %f(noalias v0.objref<@OptionI256>, v1.objref<i256>) -> i256 {
block0:
    enum.write_variant v0 #Some (9.i256);
    obj.store v1 3.i256;
    v2.objref<i256> = enum.proj v0 #Some 0.i8;
    v3.i256 = obj.load v2;
    return v3;
}
"#,
                &[Pass::AggregateCombine],
                PassOptions {
                    object_noalias_roots,
                    ..PassOptions::default()
                },
            );
            assert_eq!(
                text.contains("return 9.i256"),
                object_noalias_roots,
                "{text}"
            );
        }
    }

    /// Build a module with a single function: `fn test(i32) -> i32 { arg0 + 1 }`.
    fn build_test_module() -> sonatina_ir::module::Module {
        let mb = test_module_builder();
        let (evm, mut builder) = test_func_builder(&mb, &[Type::I32], Type::I32);
        let is = evm.inst_set();

        let b0 = builder.append_block();
        builder.switch_to_block(b0);

        let arg = builder.args()[0];
        let c1 = builder.make_imm_value(1i32);
        let sum = builder.insert_inst_with(|| Add::new(is, arg, c1), Type::I32);
        builder.insert_inst_no_result_with(|| Return::new_single(is, sum));
        builder.seal_all();
        builder.finish();

        mb.build()
    }

    fn run_test_func_passes(module: &mut sonatina_ir::module::Module, passes: &[Pass]) {
        let mut pipeline = Pipeline::new();
        pipeline.add_step(Step::FuncPasses(passes.to_vec()));
        pipeline.run(module);
    }

    #[test]
    fn load_store_forwards_across_calls_without_memory_accesses() {
        // `load_store` reads the callee's object accesses from the object
        // effect summaries; without them every call may access any memory.
        let mut module = parse_module(
            r#"
target = "evm-ethereum-osaka"
func private %inc(v0.i256) -> i256 {
block0:
    v1.i256 = add v0 1.i256;
    return v1;
}
func public %f(v0.*i256, v1.i256) -> i256 {
block0:
    mstore v0 1.i256 i256;
    v2.i256 = call %inc v1;
    v3.i256 = mload v0 i256;
    v4.i256 = add v2 v3;
    return v4;
}
"#,
        )
        .unwrap()
        .module;
        run_test_func_passes(&mut module, &[Pass::LoadStore]);
        let f = module
            .funcs()
            .into_iter()
            .find(|&func| module.ctx.func_sig(func, |sig| sig.name() == "f"))
            .unwrap();
        module.func_store.view(f, |func| {
            let text = FuncWriter::new(f, func).dump_string();
            assert!(!text.contains("mload"), "{text}");
        });
    }

    #[test]
    fn object_facts_are_recomputed_after_same_signature_call_changes() {
        for change_call in [false, true] {
            let module = parse_module(
                r#"
target = "evm-ethereum-osaka"
func private %read(v0.objref<i256>) {
block0:
    v1.i256 = obj.load v0;
    return;
}
func private %write(v0.objref<i256>) {
block0:
    obj.store v0 22.i256;
    return;
}
func private %helper(v0.objref<i256>) {
block0:
    call %read v0;
    return;
}
func private %f(v0.objref<i256>, v1.objref<i256>) -> i256 {
block0:
    v2.i256 = obj.load v0;
    call %helper v1;
    v3.i256 = obj.load v0;
    v4.i256 = add v2 v3;
    return v4;
}
"#,
            )
            .unwrap()
            .module;
            let lookup = |name| {
                module
                    .funcs()
                    .into_iter()
                    .find(|&func| module.ctx.func_sig(func, |sig| sig.name() == name))
                    .unwrap()
            };
            let helper = lookup("helper");
            let observer = lookup("f");
            let writer = lookup("write");
            let config = VerifierConfig::for_level(VerificationLevel::Full);
            assert!(verify_module(&module, &config).is_ok());

            // Warm the module analyses without rewriting the observer. The round
            // owns its snapshot; it cannot be supplied to the next round.
            let mut behavior_dirty = true;
            run_function_pass_round(
                &module,
                &[Pass::AggregateCombine],
                &mut behavior_dirty,
                Some(&[helper]),
                None,
                PassOptions::default(),
            );
            if change_call {
                module.func_store.modify(helper, |func| {
                    let inst = func
                        .layout
                        .iter_inst(func.layout.entry_block().unwrap())
                        .find(|&inst| func.dfg.downcast::<&Call>(inst).is_some())
                        .unwrap();
                    let call =
                        Call::new_unchecked(func.inst_set(), writer, smallvec![func.arg_values[0]]);
                    func.dfg.replace_inst(inst, Box::new(call));
                    func.rebuild_users();
                });
            }
            run_function_pass_round(
                &module,
                &[Pass::AggregateScalarize],
                &mut behavior_dirty,
                Some(&[observer]),
                None,
                PassOptions::default(),
            );
            assert!(verify_module(&module, &config).is_ok());
            module.func_store.view(observer, |func| {
                let text = FuncWriter::new(observer, func).dump_string();
                assert_eq!(
                    text.matches("obj.load").count(),
                    if change_call { 2 } else { 1 },
                    "{text}"
                );
            });
        }
    }

    #[test]
    fn object_facts_refresh_within_a_round_after_cfg_rewrites() {
        let mut module = parse_module(
            r#"
target = "evm-ethereum-osaka"
func private %helper(v0.objref<i256>) {
block0:
    br 0.i1 block1 block2;
block1:
    obj.store v0 22.i256;
    return;
block2:
    return;
}
func private %f(v0.objref<i256>, v1.objref<i256>) -> i256 {
block0:
    v2.i256 = obj.load v0;
    call %helper v1;
    v3.i256 = obj.load v0;
    v4.i256 = add v2 v3;
    return v4;
}
"#,
        )
        .unwrap()
        .module;
        let config = VerifierConfig::for_level(VerificationLevel::Full);
        assert!(verify_module(&module, &config).is_ok());
        run_test_func_passes(
            &mut module,
            &[Pass::AggregateCombine, Pass::Sccp, Pass::AggregateScalarize],
        );
        assert!(verify_module(&module, &config).is_ok());
        let observer = module
            .funcs()
            .into_iter()
            .find(|&func| module.ctx.func_sig(func, |sig| sig.name() == "f"))
            .unwrap();
        module.func_store.view(observer, |func| {
            let text = FuncWriter::new(observer, func).dump_string();
            assert_eq!(text.matches("obj.load").count(), 1, "{text}");
        });
    }

    #[test]
    fn final_inline_cleanup_scalarizes_reconstructed_aggregate_stores() {
        let mut module = parse_module(
            r#"
target = "evm-ethereum-osaka"
type @Pair = { i256, i256 };
func private %entry(v0.objref<@Pair>, v1.i256) -> i256 {
block0:
    v2.objref<i256> = obj.proj v0 0.i8;
    v3.i256 = obj.load v2;
    v5.@Pair = agg.make @Pair v3 v1;
    v6.objref<@Pair> = obj.alloc @Pair;
    obj.store v6 v5;
    v7.objref<i256> = obj.proj v6 0.i8;
    v8.i256 = obj.load v7;
    return v8;
}
"#,
        )
        .unwrap()
        .module;
        let config = VerifierConfig::for_level(VerificationLevel::Full);
        let report = verify_module(&module, &config);
        assert!(report.is_ok(), "{report:?}");
        run_test_func_passes(&mut module, POST_INLINE_CLEANUP_PASSES);
        let report = verify_module(&module, &config);
        assert!(report.is_ok(), "{report:?}");
        let function = module.funcs()[0];
        let text = module.func_store.view(function, |func| {
            FuncWriter::new(function, func).dump_string()
        });
        assert!(!text.contains("insert_value"), "{text}");
        assert!(!text.contains("obj.alloc"), "{text}");
        assert_eq!(text.matches("obj.load").count(), 1, "{text}");
    }

    #[test]
    fn secondary_passes_hoist_loop_invariant_loads_of_inlined_helpers() {
        // `%bump_all` is a vector update loop just after a later inline round
        // spliced the helper that bounds-checks and indexes the vector into
        // its body: the helper reloads the vector's length and pointer on
        // every iteration, and its bounds check repeats the loop's own test.
        // In `%store_either`, both arms multiply by a header phi of equal
        // values: only GVN shows the products invariant, and they become one
        // only once LICM has moved both to the preheader, so LICM must run
        // between the two GVNs.
        let mut module = parse_module(
            r#"
target = "x86_64-unknown-native"
type @vec = {*i8, i64, i64};
declare external %panic(i64);
func private %bump_all(noalias nocapture v0.objref<@vec>) {
block0:
    v1.objref<i64> = obj.proj v0 1.i256;
    v2.i64 = obj.load v1;
    jump block1;
block1:
    v3.i64 = phi (0.i64 block0) (v16 block6);
    v4.i1 = lt v3 v2;
    br v4 block2 block7;
block2:
    v5.objref<i64> = obj.proj v0 1.i256;
    v6.i64 = obj.load v5;
    v7.i1 = lt v3 v6;
    br v7 block4 block3;
block3:
    call %panic 50.i64;
    unreachable;
block4:
    v8.objref<*i8> = obj.proj v0 0.i256;
    v9.*i8 = obj.load v8;
    v10.i64 = shl 3.i64 v3;
    v11.*i8 = gep v9 v10;
    v12.i64 = mload v11 i64;
    (v13.i64, v14.i1) = uaddo v12 1.i64;
    br v14 block5 block6;
block5:
    call %panic 17.i64;
    unreachable;
block6:
    mstore v11 v13 i64;
    v16.i64 = add v3 1.i64;
    jump block1;
block7:
    return;
}
func private %store_either(v0.*i64, v1.i64, v2.i64) {
block0:
    v3.i64 = add v2 1.i64;
    jump block1;
block1:
    v4.i64 = phi (0.i64 block0) (v12 block5);
    v5.i64 = phi (v3 block0) (v13 block5);
    v6.i1 = lt v4 v1;
    br v6 block2 block6;
block2:
    v7.i64 = and v4 1.i64;
    v8.i1 = is_zero v7;
    br v8 block3 block4;
block3:
    v9.i64 = mul v5 v2;
    mstore v0 v9 i64;
    jump block5;
block4:
    v10.i64 = mul v5 v2;
    v11.*i64 = gep v0 1.i64;
    mstore v11 v10 i64;
    jump block5;
block5:
    v12.i64 = add v4 1.i64;
    v13.i64 = add v2 1.i64;
    jump block1;
block6:
    return;
}
"#,
        )
        .unwrap()
        .module;
        run_test_func_passes(&mut module, SECONDARY_FUNC_PASSES);
        let config = VerifierConfig::for_level(VerificationLevel::Full);
        let report = verify_module(&module, &config);
        assert!(report.is_ok(), "{report:?}");
        // The loads and products each function must leave outside its loop.
        for (name, loads, products) in [("bump_all", 2, 0), ("store_either", 0, 1)] {
            let func_ref = module
                .funcs()
                .into_iter()
                .find(|&func| module.ctx.func_sig(func, |sig| sig.name() == name))
                .unwrap();
            module.func_store.view(func_ref, |func| {
                let text = FuncWriter::new(func_ref, func).dump_string();
                let mut cfg = ControlFlowGraph::new();
                cfg.compute(func);
                let mut domtree = DomTree::new();
                domtree.compute(&cfg);
                let mut lpt = LoopTree::new();
                lpt.compute(&cfg, &domtree);
                assert_eq!(lpt.loop_num(), 1, "{text}");
                let hoisted: Vec<_> = func
                    .layout
                    .iter_all_insts()
                    .filter(|&inst| {
                        func.dfg.downcast::<&ObjLoad>(inst).is_some()
                            || func.dfg.downcast::<&Mul>(inst).is_some()
                    })
                    .collect();
                let count = |is_load: bool| {
                    hoisted
                        .iter()
                        .filter(|&&inst| func.dfg.downcast::<&ObjLoad>(inst).is_some() == is_load)
                        .count()
                };
                assert_eq!((count(true), count(false)), (loads, products), "{text}");
                assert!(
                    hoisted
                        .iter()
                        .all(|&inst| lpt.loop_of_block(func.layout.inst_block(inst)).is_none()),
                    "{text}"
                );
                assert!(!text.contains("call %panic 50"), "{text}");
            });
        }
    }

    #[test]
    fn default_pipeline_runs() {
        let pipeline = Pipeline::default_pipeline();
        let mut module = build_test_module();
        pipeline.run(&mut module);
    }

    #[test]
    fn default_pipeline_uses_speed_profile() {
        let pipeline = Pipeline::default_pipeline();
        assert_eq!(
            pipeline.inliner_config.splice_max_insts,
            Pipeline::speed().inliner_config.splice_max_insts
        );
        assert_eq!(
            pipeline.inliner_config.max_total_growth,
            Pipeline::speed().inliner_config.max_total_growth
        );
        assert_ne!(
            pipeline.inliner_config.max_total_growth,
            Pipeline::size().inliner_config.max_total_growth
        );
    }

    #[test]
    fn custom_pipeline_runs() {
        let mut pipeline = Pipeline::new();
        pipeline.add_step(Step::FuncPasses(vec![
            Pass::CfgCleanup,
            Pass::Adce,
            Pass::CfgCleanup,
        ]));

        let mut module = build_test_module();
        pipeline.run(&mut module);
    }

    #[test]
    fn inline_then_optimize() {
        let mut pipeline = Pipeline::new();
        pipeline
            .add_step(Step::Inline)
            .add_step(Step::FuncPasses(vec![Pass::CfgCleanup, Pass::Sccp]));

        let mut module = build_test_module();
        pipeline.run(&mut module);
    }

    #[test]
    fn empty_pipeline_is_identity() {
        let pipeline = Pipeline::new();
        let mut module = build_test_module();
        pipeline.run(&mut module);
    }

    #[test]
    fn licm_pass_triggers_func_behavior_analysis() {
        assert!(Pass::Licm.needs_func_behavior());
        assert!(Pass::Licm.invalidates_func_behavior());
    }

    #[test]
    fn func_passes_single_function_module() {
        let mut module = build_test_module();
        run_test_func_passes(
            &mut module,
            &[
                Pass::CfgCleanup,
                Pass::Sccp,
                Pass::ScalarCanonicalize,
                Pass::Gvn,
                Pass::KnownBitsSimplify,
            ],
        );
    }

    #[test]
    fn func_passes_refresh_func_behavior_between_passes() {
        let source = r#"
target = "evm-ethereum-osaka"

func private %exit_now() {
    block0:
        br 1.i1 block1 block2;

    block1:
        evm_return 0.i256 0.i256;

    block2:
        return;
}

func private %caller() {
    block0:
        call %exit_now;
        return;
}
"#;

        let mut module = parse_module(source).expect("parse should succeed").module;
        let mut pipeline = Pipeline::new();
        pipeline.add_step(Step::FuncPasses(vec![
            Pass::CfgCleanup,
            Pass::Sccp,
            Pass::CfgCleanup,
        ]));
        pipeline.run(&mut module);

        let caller = module
            .funcs()
            .into_iter()
            .find(|func_ref| module.ctx.func_sig(*func_ref, |sig| sig.name() == "caller"))
            .expect("caller should exist");
        module.func_store.view(caller, |func| {
            let dumped = FuncWriter::new(caller, func).dump_string();
            assert!(
                dumped.contains("unreachable;"),
                "caller should be trimmed after a now-noreturn call:\n{dumped}"
            );
            assert!(
                !dumped.contains("return;"),
                "return after noreturn call should be removed:\n{dumped}"
            );
        });
    }

    #[test]
    fn cfg_cleanup_trims_noreturn_call_with_split_continuation() {
        let source = r#"
target = "evm-ethereum-osaka"

func private %run() -> i256 {
block0:
    evm_return 0.i256 0.i256;
}

func private %test_run() {
block0:
    v0.i256 = call %run;
    v3.i1 = eq v0 2.i256;
    jump block2;

block2:
    v4.i1 = is_zero v3;
    br v4 block3 block4;

block3:
    evm_revert 0.i256 0.i256;

block4:
    jump block1;

block1:
    return;
}
"#;

        let mut module = parse_module(source).expect("parse should succeed").module;
        run_test_func_passes(&mut module, &[Pass::CfgCleanup]);

        let test_run = module
            .funcs()
            .into_iter()
            .find(|func_ref| {
                module
                    .ctx
                    .func_sig(*func_ref, |sig| sig.name() == "test_run")
            })
            .expect("test_run should exist");
        module.func_store.view(test_run, |func| {
            let dumped = FuncWriter::new(test_run, func).dump_string();
            // Nothing of the continuation is left, and no value is made for it.
            assert_eq!(
                dumped,
                "func private %test_run() {\n    block0:\n        v0.i256 = call %run;\n        unreachable;\n}\n",
            );
        });
    }

    #[test]
    fn default_pipeline_prunes_unreachable_private_functions() {
        let source = r#"
target = "evm-ethereum-london"

func private %entry() {
    block0:
        return;
}

func private %dead() {
    block0:
        return;
}

object @O {
    section runtime {
        entry %entry;
    }
}
"#;

        let mut module = parse_module(source).expect("parse should succeed").module;
        Pipeline::default_pipeline().run(&mut module);

        let mut names = module
            .funcs()
            .into_iter()
            .map(|func_ref| module.ctx.func_sig(func_ref, |sig| sig.name().to_string()))
            .collect::<Vec<_>>();
        names.sort();
        assert_eq!(names, vec!["entry".to_string()]);
    }

    #[test]
    fn sccp_folds_logical_shr_mask_with_known_bits() {
        let source = r#"
target = "evm-ethereum-london"

func private %entry(v0.i256) -> i256 {
    block0:
        v1.i256 = shr 224.i256 v0;
        v2.i256 = and v1 4294967295.i256;
        return v2;
}
"#;

        let mut module = parse_module(source).expect("parse should succeed").module;
        let func_ref = module.funcs()[0];
        run_test_func_passes(
            &mut module,
            &[Pass::CfgCleanup, Pass::Sccp, Pass::CfgCleanup],
        );

        module.func_store.view(func_ref, |func| {
            let dumped = FuncWriter::new(func_ref, func).dump_string();
            assert!(dumped.contains("v1.i256 = shr 224.i256 v0;"), "{dumped}");
            assert!(!dumped.contains(" and "), "{dumped}");
            assert!(dumped.contains("return v1;"), "{dumped}");
        });
    }

    #[test]
    fn sccp_keeps_sar_mask_when_sign_is_unknown() {
        let source = r#"
target = "evm-ethereum-london"

func private %entry(v0.i256) -> i256 {
    block0:
        v1.i256 = sar 224.i256 v0;
        v2.i256 = and v1 4294967295.i256;
        return v2;
}
"#;

        let mut module = parse_module(source).expect("parse should succeed").module;
        let func_ref = module.funcs()[0];
        run_test_func_passes(
            &mut module,
            &[Pass::CfgCleanup, Pass::Sccp, Pass::CfgCleanup],
        );

        module.func_store.view(func_ref, |func| {
            let dumped = FuncWriter::new(func_ref, func).dump_string();
            assert!(
                dumped.contains("v2.i256 = and v1 4294967295.i256;"),
                "{dumped}"
            );
        });
    }

    #[test]
    fn sccp_folds_compare_contradiction_on_nonconst_operands() {
        let source = r#"
target = "evm-ethereum-london"

func private %entry(v0.i8) -> i256 {
    block0:
        v1.i8 = and v0 1.i8;
        v2.i8 = or v1 2.i8;
        v3.i1 = eq v1 v2;
        br v3 block1 block2;

    block1:
        return 1.i256;

    block2:
        return 2.i256;
}
"#;

        let mut module = parse_module(source).expect("parse should succeed").module;
        let func_ref = module.funcs()[0];
        run_test_func_passes(
            &mut module,
            &[Pass::CfgCleanup, Pass::Sccp, Pass::CfgCleanup],
        );

        module.func_store.view(func_ref, |func| {
            let dumped = FuncWriter::new(func_ref, func).dump_string();
            assert!(!dumped.contains("return 1.i256;"), "{dumped}");
            assert!(dumped.contains("return 2.i256;"), "{dumped}");
        });
    }

    #[test]
    fn gvn_cses_pure_opaque_gep_with_identical_operands() {
        let source = r#"
target = "evm-ethereum-london"

func private %entry(v0.*i256) -> *i256 {
    block0:
        v1.*i256 = gep v0 0.i256 1.i256;
        v2.*i256 = gep v0 0.i256 1.i256;
        return v2;
}
"#;

        let mut module = parse_module(source).expect("parse should succeed").module;
        let func_ref = module.funcs()[0];
        run_test_func_passes(
            &mut module,
            &[Pass::CfgCleanup, Pass::Gvn, Pass::CfgCleanup],
        );

        module.func_store.view(func_ref, |func| {
            let dumped = FuncWriter::new(func_ref, func).dump_string();
            let gep_count = dumped.matches(" = gep ").count();
            assert_eq!(
                gep_count, 1,
                "expected duplicate pure opaque geps to CSE:\n{dumped}"
            );
        });
    }

    #[test]
    fn gvn_canonicalizes_non_binary_operands_before_cse() {
        let source = r#"
target = "evm-ethereum-london"

func private %entry(v0.*i256, v1.i256) -> *i256 {
    block0:
        v2.i256 = add v1 0.i256;
        v3.*i256 = gep v0 0.i256 v2;
        v4.*i256 = gep v0 0.i256 v1;
        return v4;
}
"#;

        let mut module = parse_module(source).expect("parse should succeed").module;
        let func_ref = module.funcs()[0];
        run_test_func_passes(
            &mut module,
            &[Pass::CfgCleanup, Pass::Gvn, Pass::CfgCleanup],
        );

        module.func_store.view(func_ref, |func| {
            let dumped = FuncWriter::new(func_ref, func).dump_string();
            let gep_count = dumped.matches(" = gep ").count();
            assert_eq!(
                gep_count, 1,
                "expected congruent n-ary operands to canonicalize before CSE:\n{dumped}"
            );
        });
    }

    #[test]
    fn gvn_keeps_distinct_obj_allocs_unique() {
        let source = r#"
target = "evm-ethereum-london"

type @box = { i256 };

func private %entry() -> i256 {
    block0:
        v0.objref<@box> = obj.alloc @box;
        v1.objref<i256> = obj.proj v0 0.i8;
        obj.store v1 1.i256;
        v2.objref<@box> = obj.alloc @box;
        v3.objref<i256> = obj.proj v2 0.i8;
        obj.store v3 2.i256;
        v4.i256 = obj.load v1;
        v5.i256 = obj.load v3;
        v6.i256 = add v4 v5;
        return v6;
}
"#;

        let mut module = parse_module(source).expect("parse should succeed").module;
        let func_ref = module.funcs()[0];
        run_test_func_passes(
            &mut module,
            &[Pass::CfgCleanup, Pass::Gvn, Pass::CfgCleanup],
        );

        module.func_store.view(func_ref, |func| {
            let dumped = FuncWriter::new(func_ref, func).dump_string();
            let alloc_count = dumped.matches(" = obj.alloc ").count();
            assert_eq!(
                alloc_count, 2,
                "distinct object allocations must not CSE:\n{dumped}"
            );
        });
    }

    #[test]
    fn gvn_does_not_reuse_obj_load_across_obj_store() {
        let source = r#"
target = "evm-ethereum-london"

func private %entry() -> i256 {
    block0:
        v0.objref<i256> = obj.alloc i256;
        obj.store v0 1.i256;
        v1.i256 = obj.load v0;
        obj.store v0 2.i256;
        v2.i256 = obj.load v0;
        v3.i256 = add v1 v2;
        return v3;
}
"#;

        let mut module = parse_module(source).expect("parse should succeed").module;
        let func_ref = module.funcs()[0];
        run_test_func_passes(
            &mut module,
            &[Pass::CfgCleanup, Pass::Gvn, Pass::CfgCleanup],
        );

        module.func_store.view(func_ref, |func| {
            let dumped = FuncWriter::new(func_ref, func).dump_string();
            assert!(
                !dumped.contains(" = obj.load "),
                "GVN should fold each load to its reaching stored value:\n{dumped}"
            );
            assert!(
                dumped.contains("return 3.i256;"),
                "intervening store must still keep the two load results distinct:\n{dumped}"
            );
        });
    }

    #[test]
    fn gvn_cses_uninitialized_obj_loads_from_fresh_alloc() {
        // Both reads see the same unwritten contents, so they agree whatever
        // those contents are.
        let source = r#"
target = "evm-ethereum-london"

func private %entry() -> i256 {
    block0:
        v0.objref<i256> = obj.alloc i256;
        v1.i256 = obj.load v0;
        v2.i256 = obj.load v0;
        v3.i256 = add v1 v2;
        return v3;
}
"#;

        let mut module = parse_module(source).expect("parse should succeed").module;
        let func_ref = module.funcs()[0];
        run_test_func_passes(
            &mut module,
            &[Pass::CfgCleanup, Pass::Gvn, Pass::CfgCleanup],
        );

        module.func_store.view(func_ref, |func| {
            let dumped = FuncWriter::new(func_ref, func).dump_string();
            assert_eq!(dumped.matches(" = obj.load ").count(), 1, "{dumped}");
        });
    }

    #[test]
    fn gvn_cses_obj_loads_across_read_only_helper_call() {
        let mut parsed = parse_module(
            r#"
target = "evm-ethereum-london"

func private %peek(v0.objref<i256>) {
    block0:
        v1.i256 = obj.load v0;
        return;
}

func private %entry(v0.i256) -> i256 {
    block0:
        v1.objref<i256> = obj.alloc i256;
        obj.store v1 v0;
        call %peek v1;
        v2.i256 = obj.load v1;
        v3.i256 = obj.load v1;
        v4.i256 = add v2 v3;
        return v4;
}
"#,
        )
        .expect("parse should succeed");
        let entry = parsed
            .module
            .funcs()
            .into_iter()
            .find(|&func_ref| {
                parsed
                    .module
                    .ctx
                    .func_sig(func_ref, |sig| sig.name() == "entry")
            })
            .expect("entry should exist");

        let mut pipeline = Pipeline::new();
        pipeline.add_step(Step::FuncPasses(vec![
            Pass::CfgCleanup,
            Pass::Gvn,
            Pass::CfgCleanup,
        ]));
        pipeline.run(&mut parsed.module);

        let dumped = parsed
            .module
            .func_store
            .view(entry, |func| FuncWriter::new(entry, func).dump_string());
        assert!(
            dumped.contains("call %peek v1;"),
            "helper call should remain visible:\n{dumped}"
        );
        assert!(
            !dumped.contains("obj.load v1"),
            "summary-aware GVN should eliminate repeated loads after the read-only helper:\n{dumped}"
        );
    }

    #[test]
    fn gvn_cses_repeated_join_obj_loads_through_object_memory_phi() {
        let source = r#"
target = "evm-ethereum-london"

func private %entry(v0.i1, v1.i256, v2.i256) -> i256 {
    block0:
        v3.objref<i256> = obj.alloc i256;
        br v0 block1 block2;

    block1:
        obj.store v3 v1;
        jump block3;

    block2:
        obj.store v3 v2;
        jump block3;

    block3:
        v4.i256 = obj.load v3;
        v5.i256 = obj.load v3;
        v6.i256 = add v4 v5;
        return v6;
}
"#;

        let mut module = parse_module(source).expect("parse should succeed").module;
        let func_ref = module.funcs()[0];
        run_test_func_passes(
            &mut module,
            &[Pass::CfgCleanup, Pass::Gvn, Pass::CfgCleanup],
        );

        module.func_store.view(func_ref, |func| {
            let dumped = FuncWriter::new(func_ref, func).dump_string();
            let load_count = dumped.matches(" = obj.load ").count();
            assert_eq!(
                load_count, 1,
                "GVN should CSE repeated join loads keyed by the same object-memory phi:\n{dumped}"
            );
        });
    }

    #[test]
    fn gvn_treats_globals_as_always_available() {
        let source = r#"
target = "evm-ethereum-london"

global public const i256 $G = 0;

func private %entry(v0.i1) -> *i256 {
    block0:
        br v0 block1 block2;

    block1:
        jump block3;

    block2:
        jump block3;

    block3:
        v1.*i256 = phi ($G block1) ($G block2);
        return v1;
}
"#;

        let mut module = parse_module(source).expect("parse should succeed").module;
        let func_ref = module.funcs()[0];
        run_test_func_passes(
            &mut module,
            &[Pass::CfgCleanup, Pass::Gvn, Pass::CfgCleanup],
        );

        module.func_store.view(func_ref, |func| {
            let dumped = FuncWriter::new(func_ref, func).dump_string();
            assert!(
                dumped.contains("return $G;"),
                "expected global to be available for phi simplification:\n{dumped}"
            );
            assert!(
                !dumped.contains(" = phi "),
                "phi over identical globals should be eliminated:\n{dumped}"
            );
        });
    }

    #[test]
    fn licm_hoists_initialized_obj_load_out_of_loop() {
        let source = r#"
target = "evm-ethereum-london"

func private %entry(v0.i256, v1.i1) -> i256 {
    block0:
        v2.objref<i256> = obj.alloc i256;
        obj.store v2 v0;
        jump block1;

    block1:
        br v1 block2 block3;

    block2:
        v3.i256 = obj.load v2;
        v4.i256 = add v3 1.i256;
        jump block1;

    block3:
        return 0.i256;
}
"#;

        let mut module = parse_module(source).expect("parse should succeed").module;
        let func_ref = module.funcs()[0];
        module.func_store.view(func_ref, |func| {
            let mut object_memory = ObjectMemoryAnalysis::default();
            object_memory.compute(func, None, None);
            let mut cfg = ControlFlowGraph::new();
            cfg.compute(func);
            let mut domtree = DomTree::new();
            domtree.compute(&cfg);
            let mut lpt = LoopTree::new();
            lpt.compute(&cfg, &domtree);
            let load = func
                .layout
                .iter_all_insts()
                .find(|&inst| {
                    sonatina_ir::inst::downcast::<&sonatina_ir::inst::data::ObjLoad>(
                        func.inst_set(),
                        func.dfg.inst(inst),
                    )
                    .is_some()
                })
                .expect("loop load should exist before LICM");
            let lp = lpt.loops().next().expect("loop should exist");
            assert!(
                object_memory.read_is_loop_invariant(func, &cfg, &domtree, &lpt, lp, load),
                "object-memory analysis should mark the loop load as invariant before LICM"
            );
        });
        run_test_func_passes(
            &mut module,
            &[Pass::CfgCleanup, Pass::Licm, Pass::CfgCleanup],
        );

        module.func_store.view(func_ref, |func| {
            let dumped = FuncWriter::new(func_ref, func).dump_string();
            let block0 = dumped
                .split("block0:")
                .nth(1)
                .and_then(|tail| tail.split("block1:").next())
                .expect("block0 section should exist");
            let block2 = dumped
                .split("block2:")
                .nth(1)
                .and_then(|tail| tail.split("block3:").next())
                .expect("block2 section should exist");
            assert!(
                block0.contains("obj.load"),
                "loop-invariant object load should hoist to the preheader:\n{dumped}"
            );
            assert!(
                !block2.contains("obj.load"),
                "loop body should no longer contain the hoisted object load:\n{dumped}"
            );
        });
    }

    #[test]
    fn licm_hoists_initialized_obj_load_out_of_loop_across_read_only_helper_call() {
        let mut parsed = parse_module(
            r#"
target = "evm-ethereum-london"

func private %peek(v0.objref<i256>) {
    block0:
        v1.i256 = obj.load v0;
        return;
}

func private %entry(v0.i256, v1.i1) -> i256 {
    block0:
        v2.objref<i256> = obj.alloc i256;
        obj.store v2 v0;
        jump block1;

    block1:
        br v1 block2 block3;

    block2:
        call %peek v2;
        v3.i256 = obj.load v2;
        v4.i256 = add v3 1.i256;
        jump block1;

    block3:
        return 0.i256;
}
"#,
        )
        .expect("parse should succeed");
        let entry = parsed
            .module
            .funcs()
            .into_iter()
            .find(|&func_ref| {
                parsed
                    .module
                    .ctx
                    .func_sig(func_ref, |sig| sig.name() == "entry")
            })
            .expect("entry should exist");

        let mut pipeline = Pipeline::new();
        pipeline.add_step(Step::FuncPasses(vec![
            Pass::CfgCleanup,
            Pass::Licm,
            Pass::CfgCleanup,
        ]));
        pipeline.run(&mut parsed.module);

        let dumped = parsed
            .module
            .func_store
            .view(entry, |func| FuncWriter::new(entry, func).dump_string());
        let block0 = dumped
            .split("block0:")
            .nth(1)
            .and_then(|tail| tail.split("block1:").next())
            .expect("block0 section should exist");
        let block2 = dumped
            .split("block2:")
            .nth(1)
            .and_then(|tail| tail.split("block3:").next())
            .expect("block2 section should exist");
        assert!(
            block0.contains("obj.load"),
            "LICM should hoist the loop-invariant load into the preheader even across a read-only helper call:\n{dumped}"
        );
        assert!(
            !block2.contains("obj.load"),
            "loop body should no longer contain the hoisted load:\n{dumped}"
        );
    }

    #[test]
    fn licm_does_not_hoist_obj_load_across_loop_store() {
        let source = r#"
target = "evm-ethereum-london"

func private %entry(v0.i256, v1.i1) -> i256 {
    block0:
        v2.objref<i256> = obj.alloc i256;
        obj.store v2 0.i256;
        jump block1;

    block1:
        br v1 block2 block3;

    block2:
        obj.store v2 v0;
        v3.i256 = obj.load v2;
        v4.i256 = add v3 1.i256;
        jump block1;

    block3:
        return 0.i256;
}
"#;

        let mut module = parse_module(source).expect("parse should succeed").module;
        let func_ref = module.funcs()[0];
        run_test_func_passes(
            &mut module,
            &[Pass::CfgCleanup, Pass::Licm, Pass::CfgCleanup],
        );

        module.func_store.view(func_ref, |func| {
            let dumped = FuncWriter::new(func_ref, func).dump_string();
            let block0 = dumped
                .split("block0:")
                .nth(1)
                .and_then(|tail| tail.split("block1:").next())
                .expect("block0 section should exist");
            let block2 = dumped
                .split("block2:")
                .nth(1)
                .and_then(|tail| tail.split("block3:").next())
                .expect("block2 section should exist");
            assert!(
                !block0.contains("obj.load"),
                "loop-clobbered object load must not hoist:\n{dumped}"
            );
            assert!(
                block2.contains("obj.load"),
                "loop body should retain the load when the slice is clobbered each iteration:\n{dumped}"
            );
        });
    }

    #[test]
    fn gvn_keeps_duplicate_branch_dest_reachable() {
        let source = r#"
target = "evm-ethereum-london"

func private %entry() -> i256 {
    block0:
        v0.i1 = eq 0.i256 0.i256;
        br v0 block1 block1;

    block1:
        return 1.i256;
}
"#;

        let mut module = parse_module(source).expect("parse should succeed").module;
        let func_ref = module.funcs()[0];
        run_test_func_passes(
            &mut module,
            &[Pass::CfgCleanup, Pass::Sccp, Pass::Gvn, Pass::CfgCleanup],
        );

        module.func_store.view(func_ref, |func| {
            let dumped = FuncWriter::new(func_ref, func).dump_string();
            assert!(
                dumped.contains("return 1.i256;"),
                "expected return to survive duplicate-branch GVN:\n{dumped}"
            );
            assert!(
                !dumped.contains("unreachable;"),
                "duplicate branch destination collapsed to unreachable:\n{dumped}"
            );
        });
    }

    #[test]
    fn gvn_uses_br_table_default_when_known_scrutinee_has_no_match() {
        let source = r#"
target = "evm-ethereum-london"

func private %entry() -> i32 {
    block0:
        br_table 42.i8 block3 (0.i8 block1) (1.i8 block2);

    block1:
        return 11.i32;

    block2:
        return 22.i32;

    block3:
        return 33.i32;
}
"#;

        let mut module = parse_module(source).expect("parse should succeed").module;
        let func_ref = module.funcs()[0];
        run_test_func_passes(
            &mut module,
            &[Pass::CfgCleanup, Pass::Gvn, Pass::CfgCleanup],
        );

        module.func_store.view(func_ref, |func| {
            let dumped = FuncWriter::new(func_ref, func).dump_string();
            assert!(
                dumped.contains("return 33.i32;"),
                "expected default arm to stay reachable:\n{dumped}"
            );
            assert!(
                !dumped.contains("return 11.i32;"),
                "keyed arm with non-matching immediate scrutinee should be unreachable:\n{dumped}"
            );
            assert!(
                !dumped.contains("return 22.i32;"),
                "all non-default keyed arms should be unreachable when no key matches:\n{dumped}"
            );
        });
    }

    #[test]
    fn gvn_preserves_reachable_br_table_entry_with_duplicate_dest() {
        let source = r#"
target = "evm-ethereum-london"

func private %entry() -> i32 {
    block0:
        br_table 0.i8 block3 (0.i8 block1) (1.i8 block2) (2.i8 block1);

    block1:
        return 11.i32;

    block2:
        return 22.i32;

    block3:
        return 33.i32;
}
"#;

        let mut module = parse_module(source).expect("parse should succeed").module;
        let func_ref = module.funcs()[0];
        run_test_func_passes(
            &mut module,
            &[Pass::CfgCleanup, Pass::Gvn, Pass::CfgCleanup],
        );

        module.func_store.view(func_ref, |func| {
            let dumped = FuncWriter::new(func_ref, func).dump_string();
            assert!(
                dumped.contains("return 11.i32;"),
                "expected reachable br_table arm to survive duplicate-dest pruning:\n{dumped}"
            );
            assert!(
                !dumped.contains("return 33.i32;"),
                "default arm should be removed for constant scrutinee:\n{dumped}"
            );
        });
    }

    #[test]
    fn gvn_preserves_phi_arg_when_duplicate_pred_edge_remains_reachable() {
        let source = r#"
target = "evm-ethereum-london"

func private %entry() -> i32 {
    block0:
        br_table 0.i8 block2 (0.i8 block1) (1.i8 block1);

    block1:
        v0.i32 = phi (7.i32 block0);
        return v0;

    block2:
        return 9.i32;
}
"#;

        let mut module = parse_module(source).expect("parse should succeed").module;
        let func_ref = module.funcs()[0];
        run_test_func_passes(
            &mut module,
            &[Pass::CfgCleanup, Pass::Gvn, Pass::CfgCleanup],
        );

        module.func_store.view(func_ref, |func| {
            let dumped = FuncWriter::new(func_ref, func).dump_string();
            assert!(
                dumped.contains("return 7.i32;"),
                "phi argument from block0 should remain when one duplicate edge is reachable:\n{dumped}"
            );
            assert!(
                !dumped.contains("return 9.i32;"),
                "unreachable default arm should be removed for constant scrutinee:\n{dumped}"
            );
        });
    }

    #[test]
    fn gvn_phi_pruning_keeps_users_consistent_for_followup_sccp_dce() {
        let source = r#"
target = "evm-ethereum-london"

func private %entry(v0.i1, v1.i32) -> i32 {
    block0:
        br v0 block1 block2;

    block1:
        v2.i32 = add v1 3.i32;
        br 0.i1 block3 block4;

    block2:
        jump block3;

    block3:
        v3.i32 = phi (v2 block1) (7.i32 block2);
        return v3;

    block4:
        return 9.i32;
}
"#;

        let mut module = parse_module(source).expect("parse should succeed").module;
        let func_ref = module.funcs()[0];
        run_test_func_passes(
            &mut module,
            &[
                Pass::CfgCleanup,
                Pass::ScalarCanonicalize,
                Pass::Gvn,
                Pass::KnownBitsSimplify,
                Pass::Sccp,
                Pass::CfgCleanup,
            ],
        );

        module.func_store.view(func_ref, |func| {
            let dumped = FuncWriter::new(func_ref, func).dump_string();
            assert!(
                !dumped.contains(" = add "),
                "dead add should be removed after phi pruning:\n{dumped}"
            );
        });
    }

    #[test]
    fn gvn_folds_self_cmp_on_nonconst_value() {
        let source = r#"
target = "evm-ethereum-london"

func private %entry(v0.i256) -> i256 {
    block0:
        v1.i256 = add v0 1.i256;
        v2.i1 = eq v1 v1;
        br v2 block1 block2;

    block1:
        return 1.i256;

    block2:
        return 2.i256;
}
"#;

        let mut module = parse_module(source).expect("parse should succeed").module;
        let func_ref = module.funcs()[0];
        run_test_func_passes(
            &mut module,
            &[Pass::CfgCleanup, Pass::Gvn, Pass::CfgCleanup],
        );

        module.func_store.view(func_ref, |func| {
            let dumped = FuncWriter::new(func_ref, func).dump_string();
            assert!(dumped.contains("return 1.i256;"), "{dumped}");
            assert!(!dumped.contains("return 2.i256;"), "{dumped}");
        });
    }

    #[test]
    fn gvn_folds_logical_shr_mask_with_known_bits() {
        let source = r#"
target = "evm-ethereum-london"

func private %entry(v0.i256) -> i256 {
    block0:
        v1.i256 = shr 224.i256 v0;
        v2.i256 = and v1 4294967295.i256;
        return v2;
}
"#;

        let mut module = parse_module(source).expect("parse should succeed").module;
        let func_ref = module.funcs()[0];
        run_test_func_passes(
            &mut module,
            &[Pass::CfgCleanup, Pass::Gvn, Pass::CfgCleanup],
        );

        module.func_store.view(func_ref, |func| {
            let dumped = FuncWriter::new(func_ref, func).dump_string();
            assert!(dumped.contains("v1.i256 = shr 224.i256 v0;"), "{dumped}");
            assert!(!dumped.contains(" and "), "{dumped}");
            assert!(dumped.contains("return v1;"), "{dumped}");
        });
    }

    #[test]
    fn gvn_folds_compare_contradiction_on_nonconst_operands() {
        let source = r#"
target = "evm-ethereum-london"

func private %entry(v0.i8) -> i256 {
    block0:
        v1.i8 = and v0 1.i8;
        v2.i8 = or v1 2.i8;
        v3.i1 = eq v1 v2;
        br v3 block1 block2;

    block1:
        return 1.i256;

    block2:
        return 2.i256;
}
"#;

        let mut module = parse_module(source).expect("parse should succeed").module;
        let func_ref = module.funcs()[0];
        run_test_func_passes(
            &mut module,
            &[Pass::CfgCleanup, Pass::Gvn, Pass::CfgCleanup],
        );

        module.func_store.view(func_ref, |func| {
            let dumped = FuncWriter::new(func_ref, func).dump_string();
            assert!(!dumped.contains("return 1.i256;"), "{dumped}");
            assert!(dumped.contains("return 2.i256;"), "{dumped}");
        });
    }

    #[test]
    fn gvn_cancels_add_sub_when_operand_is_defined() {
        let source = r#"
target = "evm-ethereum-london"

func private %entry(v0.i256, v1.i256) -> i256 {
    block0:
        v2.i256 = sub v0 v1;
        v3.i256 = add v1 v2;
        return v3;
}
"#;

        let mut module = parse_module(source).expect("parse should succeed").module;
        let func_ref = module.funcs()[0];
        run_test_func_passes(
            &mut module,
            &[Pass::CfgCleanup, Pass::Gvn, Pass::CfgCleanup],
        );

        module.func_store.view(func_ref, |func| {
            let dumped = FuncWriter::new(func_ref, func).dump_string();
            assert!(
                dumped.contains("return v0;"),
                "expected add/sub cancellation to fold to v0:\n{dumped}"
            );
            assert!(
                !dumped.contains(" = add "),
                "expected add instruction to be removed:\n{dumped}"
            );
        });
    }

    #[test]
    fn gvn_folds_constant_shifts() {
        let source = r#"
target = "evm-ethereum-london"

func private %entry() -> i32 {
    block0:
        v1.i32 = shl 2.i32 3.i32;
        v2.i32 = shr 1.i32 v1;
        return v2;
}
"#;

        let mut module = parse_module(source).expect("parse should succeed").module;
        let func_ref = module.funcs()[0];
        run_test_func_passes(
            &mut module,
            &[Pass::CfgCleanup, Pass::Gvn, Pass::CfgCleanup],
        );

        module.func_store.view(func_ref, |func| {
            let dumped = FuncWriter::new(func_ref, func).dump_string();
            assert!(
                dumped.contains("return 6.i32;"),
                "expected constant-shift chain to fold:\n{dumped}"
            );
            assert!(
                !dumped.contains(" = shl "),
                "expected shl instruction to be removed:\n{dumped}"
            );
            assert!(
                !dumped.contains(" = shr "),
                "expected shr instruction to be removed:\n{dumped}"
            );
        });
    }

    #[test]
    fn gvn_infers_equality_through_bool_zero_compare() {
        let source = r#"
target = "evm-ethereum-london"

func private %entry(v0.i32, v1.i32) -> i32 {
    block0:
        v2.i1 = ne v0 v1;
        v3.i1 = eq v2 0.i1;
        br v3 block1 block2;

    block1:
        v4.i32 = sub v0 v1;
        return v4;

    block2:
        return 7.i32;
}
"#;

        let mut module = parse_module(source).expect("parse should succeed").module;
        let func_ref = module.funcs()[0];
        run_test_func_passes(
            &mut module,
            &[Pass::CfgCleanup, Pass::Gvn, Pass::CfgCleanup],
        );

        module.func_store.view(func_ref, |func| {
            let dumped = FuncWriter::new(func_ref, func).dump_string();
            assert!(
                dumped.contains("return 0.i32;"),
                "expected inferred equality from eq(ne x y, 0) to fold sub in true branch:\n{dumped}"
            );
        });
    }

    #[test]
    fn size_and_speed_use_distinct_inliner_profiles() {
        let size = Pipeline::size();
        assert!(size.inliner_config.enable_full_inliner);
        assert_eq!(size.inliner_config.splice_max_insts, 6);
        assert!(size.inliner_config.call_overhead_bonus > 0);

        let speed = Pipeline::speed();
        assert!(speed.inliner_config.enable_full_inliner);
        assert_eq!(
            speed.inliner_config.splice_max_insts,
            size.inliner_config.splice_max_insts
        );
        assert!(speed.inliner_config.max_inlinee_blocks > 0);
        assert!(speed.inliner_config.max_inlinee_insts > 0);
        assert!(
            size.inliner_config.max_growth_per_caller >= speed.inliner_config.max_growth_per_caller
        );
        assert!(size.inliner_config.max_total_growth > 0);
        assert_eq!(speed.inliner_config.max_total_growth, 0);
        assert!(
            speed.inliner_config.small_function_bonus > size.inliner_config.small_function_bonus
        );
        assert!(
            speed.inliner_config.callsite_known_arg_use_bonus
                > size.inliner_config.callsite_known_arg_use_bonus
        );
        assert_ne!(
            speed.inliner_config.inline_threshold,
            size.inliner_config.inline_threshold
        );
        assert_ne!(
            speed.inliner_config.inline_threshold_cold,
            size.inliner_config.inline_threshold_cold
        );
    }

    #[test]
    fn native_o2_runs_the_speed_schedule_unrolling_loops_and_o1_its_first_two_inline_rounds() {
        let steps = |pipeline: &Pipeline| -> Vec<String> {
            pipeline
                .steps
                .iter()
                .map(|step| format!("{step:?}"))
                .collect()
        };
        // Both end by coalescing object copies, narrowing aggregate loads,
        // eliminating checked arithmetic, simplifying with known bits, folding
        // boolean phis, threading returns, forming switches, fusing comparisons
        // with subtractions, converting branches to selects and hoisting insert
        // chains.
        let switches = format!(
            "{:?}",
            Step::FuncPasses(vec![
                Pass::CoalesceObjectCopies,
                Pass::NarrowObjectLoads,
                Pass::CheckedArithElim,
                Pass::Sccp,
                Pass::KnownBitsSimplify,
                Pass::BoolPhiFold,
                Pass::ReturnThread,
                Pass::CfgCleanup,
                Pass::SwitchFormation,
                Pass::CompareSubFusion,
                Pass::IfConvert,
                Pass::CfgCleanup,
                Pass::HoistInsertChains,
            ])
        );
        let mut o1 = steps(&Pipeline::native(OptLevel::O1));
        let mut o2 = steps(&Pipeline::native(OptLevel::O2));
        let mut os = steps(&Pipeline::native(OptLevel::Os));
        assert_eq!(o1.pop(), Some(switches.clone()));
        assert_eq!(o2.pop(), Some(switches.clone()));
        assert_eq!(os.pop(), Some(switches));
        // Native code unrolls loops after rotating them.
        assert!(
            o2.iter()
                .any(|step| step.contains("LoopRotate, LoopUnroll, Sccp"))
        );
        let rotated: Vec<_> = o2
            .iter()
            .map(|step| step.replace("LoopUnroll, ", "LoopUnrollSmall, "))
            .collect();
        assert_eq!(rotated, steps(&Pipeline::speed()));
        assert!(o2.starts_with(&o1));
        let inline_rounds =
            |steps: &[String]| steps.iter().filter(|step| *step == "Inline").count();
        assert_eq!((inline_rounds(&o1), inline_rounds(&o2)), (2, 4));
        assert_eq!(o1.last().map(String::as_str), Some("DeadFuncElim"));
        assert!(Pipeline::native(OptLevel::O0).steps.is_empty());
        assert_eq!(os, steps(&Pipeline::size()));
    }

    #[test]
    fn native_inliner_ignores_call_site_counts_and_widens_budgets() {
        let speed = Pipeline::speed().inliner_config;
        for level in [OptLevel::O1, OptLevel::O2] {
            let native = Pipeline::native(level).inliner_config;
            assert_eq!(native.multi_use_excess_inst_penalty, 0);
            assert_eq!(native.duplicated_block_penalty, 0);
            assert!(native.max_inlinee_insts > speed.max_inlinee_insts);
            assert!(native.inline_threshold > speed.inline_threshold);
            assert!(native.max_growth_per_caller > speed.max_growth_per_caller);
            assert_eq!(native.max_total_growth, 0);
        }
        // Os inlines as the size pipeline does, within a module cap.
        let os = Pipeline::native(OptLevel::Os).inliner_config;
        assert_eq!(
            os.max_total_growth,
            Pipeline::size().inliner_config.max_total_growth
        );
        assert!(os.max_total_growth > 0);
    }

    #[test]
    fn size_and_speed_differ_only_in_loop_passes() {
        let size = Pipeline::size();
        let speed = Pipeline::speed();
        assert_eq!(size.steps.len(), speed.steps.len());
        let mut rotates = false;
        for (size_step, speed_step) in size.steps.iter().zip(speed.steps.iter()) {
            match (size_step, speed_step) {
                (Step::Inline, Step::Inline)
                | (Step::DeadArgElim, Step::DeadArgElim)
                | (Step::PromoteObjectArgs, Step::PromoteObjectArgs)
                | (Step::DeadFuncElim, Step::DeadFuncElim) => {}
                (Step::FuncPasses(size_passes), Step::FuncPasses(speed_passes)) => {
                    rotates |= speed_passes.contains(&Pass::LoopRotate);
                    let unrolling: Vec<_> = speed_passes
                        .iter()
                        .copied()
                        .filter(|pass| *pass != Pass::LoopRotate)
                        .collect();
                    assert_eq!(size_passes, &unrolling);
                }
                _ => panic!("size and speed should share their step schedule"),
            }
        }
        assert!(rotates);
    }

    #[test]
    fn optimized_pipelines_preserve_noinline_hint_across_second_inline_round() {
        let source = r#"
target = "evm-ethereum-london"

func private %id(v0.i32) -> i32 {
    block0:
        return v0;
}

func public %caller(v0.i32) -> i32 {
    block0:
        v1.i32 = call %id v0;
        return v1;
}
"#;

        for (name, pipeline) in [("size", Pipeline::size()), ("speed", Pipeline::speed())] {
            let mut module = parse_module(source).expect("parse should succeed").module;
            let id = module
                .funcs()
                .into_iter()
                .find(|&func_ref| module.ctx.func_sig(func_ref, |sig| sig.name() == "id"))
                .expect("id function should exist");
            let caller = module
                .funcs()
                .into_iter()
                .find(|&func_ref| module.ctx.func_sig(func_ref, |sig| sig.name() == "caller"))
                .expect("caller function should exist");

            module.ctx.set_func_hints(id, FuncHints::NOINLINE);

            pipeline.run(&mut module);

            module.func_store.view(caller, |func| {
                let dumped = FuncWriter::new(caller, func).dump_string();
                assert!(
                    dumped.contains("call %id"),
                    "NOINLINE hint should survive the {name} pipeline:\n{dumped}"
                );
            });
        }
    }

    #[test]
    fn optimized_pipelines_keep_cold_callees_out_of_line() {
        let body = r#"
func cold private %id(v0.i32) -> i32 {
    block0:
        return v0;
}

func public %caller(v0.i32) -> i32 {
    block0:
        v1.i32 = call %id v0;
        return v1;
}
"#;

        for (name, target, pipeline) in [
            ("size", "evm-ethereum-london", Pipeline::size()),
            ("speed", "evm-ethereum-london", Pipeline::speed()),
            (
                "native",
                "x86_64-unknown-native",
                Pipeline::native(OptLevel::O2),
            ),
        ] {
            let source = format!("target = \"{target}\"\n{body}");
            let mut module = parse_module(&source).expect("parse should succeed").module;
            let caller = module
                .funcs()
                .into_iter()
                .find(|&func_ref| module.ctx.func_sig(func_ref, |sig| sig.name() == "caller"))
                .expect("caller function should exist");

            pipeline.run(&mut module);

            module.func_store.view(caller, |func| {
                let dumped = FuncWriter::new(caller, func).dump_string();
                assert!(
                    dumped.contains("call %id"),
                    "the {name} pipeline should keep a cold callee out of line:\n{dumped}"
                );
            });
        }
    }

    #[test]
    fn optimized_pipelines_treat_inline_hint_as_strong_preference() {
        let source = r#"
target = "evm-ethereum-london"

func private %costly(v0.i1, v1.i32) -> i32 {
    block0:
        br v0 block1 block2;

    block1:
        return v1;

    block2:
        v2.i32 = add v1 1.i32;
        v3.i32 = add v2 1.i32;
        v4.i32 = add v3 1.i32;
        v5.i32 = add v4 1.i32;
        v6.i32 = add v5 1.i32;
        v7.i32 = add v6 1.i32;
        v8.i32 = add v7 1.i32;
        v9.i32 = add v8 1.i32;
        v10.i32 = add v9 1.i32;
        v11.i32 = add v10 1.i32;
        v12.i32 = add v11 1.i32;
        v13.i32 = add v12 1.i32;
        v14.i32 = add v13 1.i32;
        v15.i32 = add v14 1.i32;
        v16.i32 = add v15 1.i32;
        v17.i32 = add v16 1.i32;
        v18.i32 = add v17 1.i32;
        v19.i32 = add v18 1.i32;
        return v19;
}

func public %caller(v0.i1, v1.i32) -> i32 {
    block0:
        v2.i32 = call %costly v0 v1;
        v3.i32 = call %costly v0 v2;
        return v3;
}
"#;

        for (name, pipeline) in [("size", Pipeline::size()), ("speed", Pipeline::speed())] {
            let mut baseline = parse_module(source).expect("parse should succeed").module;
            let caller = baseline
                .funcs()
                .into_iter()
                .find(|&func_ref| {
                    baseline
                        .ctx
                        .func_sig(func_ref, |sig| sig.name() == "caller")
                })
                .expect("caller function should exist");

            pipeline.run(&mut baseline);

            baseline.func_store.view(caller, |func| {
                let dumped = FuncWriter::new(caller, func).dump_string();
                assert!(
                    dumped.contains("call %costly"),
                    "baseline {name} pipeline should leave the costly helper uninlined:\n{dumped}"
                );
            });

            let mut hinted = parse_module(source).expect("parse should succeed").module;
            let costly = hinted
                .funcs()
                .into_iter()
                .find(|&func_ref| hinted.ctx.func_sig(func_ref, |sig| sig.name() == "costly"))
                .expect("costly function should exist");
            let caller = hinted
                .funcs()
                .into_iter()
                .find(|&func_ref| hinted.ctx.func_sig(func_ref, |sig| sig.name() == "caller"))
                .expect("caller function should exist");

            hinted.ctx.set_inline_hint(costly, InlineHint::Inline);
            pipeline.run(&mut hinted);

            hinted.func_store.view(caller, |func| {
                let dumped = FuncWriter::new(caller, func).dump_string();
                assert!(
                    !dumped.contains("call %costly"),
                    "inline hint should force the {name} pipeline past heuristic cost:\n{dumped}"
                );
            });
        }
    }

    #[test]
    fn inline_analyzes_func_behavior_before_first_round() {
        let source = r#"
target = "evm-ethereum-london"

func private %pure(v0.i1, v1.i32) -> i32 {
    block0:
        br v0 block1 block2;

    block1:
        return v1;

    block2:
        v2.i32 = add v1 2.i32;
        return v2;
}

func private %helper(v0.i1, v1.i32) -> i32 {
    block0:
        v2.i32 = call %pure v0 v1;
        v3.i32 = add v2 1.i32;
        return v3;
}

func public %caller(v0.i1, v1.i32) -> i32 {
    block0:
        v2.i32 = call %helper v0 v1;
        return v2;
}
"#;

        let mut module = parse_module(source).expect("parse should succeed").module;
        let caller = module
            .funcs()
            .into_iter()
            .find(|&func_ref| module.ctx.func_sig(func_ref, |sig| sig.name() == "caller"))
            .expect("caller function should exist");
        let mut pipeline = Pipeline::new();
        pipeline.inliner_config = InlinerConfig {
            splice_require_pure: true,
            ..InlinerConfig::default()
        };
        pipeline.add_step(Step::Inline);

        pipeline.run(&mut module);

        module.func_store.view(caller, |func| {
            let dumped = FuncWriter::new(caller, func).dump_string();
            assert!(
                !dumped.contains("call %helper"),
                "first inline round should splice helper once callee purity is analyzed:\n{dumped}"
            );
            assert!(
                dumped.contains("call %pure"),
                "multi-block pure callee should remain as a call after helper splicing:\n{dumped}"
            );
        });
    }

    #[test]
    fn inline_recomputes_func_behavior_before_second_round() {
        let source = r#"
target = "evm-ethereum-london"

func private %pure_after_cleanup(v0.i1, v1.*i32, v2.i32) -> i32 {
    block0:
        br v0 block1 block2;

    block1:
        br 0.i1 block3 block4;

    block2:
        return v2;

    block3:
        mstore v1 1.i32 i32;
        return 99.i32;

    block4:
        v3.i32 = add v2 2.i32;
        return v3;
}

func private %helper(v0.i1, v1.*i32, v2.i32) -> i32 {
    block0:
        v3.i32 = call %pure_after_cleanup v0 v1 v2;
        v4.i32 = add v3 1.i32;
        return v4;
}

func public %caller(v0.i1, v1.*i32, v2.i32) -> i32 {
    block0:
        v3.i32 = call %helper v0 v1 v2;
        return v3;
}
"#;

        let mut module = parse_module(source).expect("parse should succeed").module;
        let caller = module
            .funcs()
            .into_iter()
            .find(|&func_ref| module.ctx.func_sig(func_ref, |sig| sig.name() == "caller"))
            .expect("caller function should exist");
        let mut pipeline = Pipeline::new();
        pipeline.inliner_config = InlinerConfig {
            splice_require_pure: true,
            ..InlinerConfig::default()
        };
        pipeline
            .add_step(Step::Inline)
            .add_step(Step::FuncPasses(vec![
                Pass::CfgCleanup,
                Pass::Sccp,
                Pass::CfgCleanup,
            ]))
            .add_step(Step::Inline);

        pipeline.run(&mut module);

        module.func_store.view(caller, |func| {
            let dumped = FuncWriter::new(caller, func).dump_string();
            assert!(
                !dumped.contains("call %helper"),
                "second inline round should see updated callee purity after optimization:\n{dumped}"
            );
            assert!(
                dumped.contains("call %pure_after_cleanup"),
                "helper splicing should leave the still-multi-block inner call in place:\n{dumped}"
            );
        });
    }

    #[test]
    fn licm_recomputes_func_behavior_before_licm_only_step() {
        let source = r#"
target = "evm-ethereum-london"

func private %pure_after_cleanup(v0.i1, v1.*i32, v2.i32) -> i32 {
    block0:
        br v0 block1 block2;

    block1:
        br 0.i1 block3 block4;

    block2:
        return v2;

    block3:
        mstore v1 1.i32 i32;
        return 99.i32;

    block4:
        v3.i32 = add v2 2.i32;
        return v3;
}

func private %entry(v0.i1, v1.*i32, v2.i32) -> i32 {
    block0:
        jump block1;

    block1:
        v3.i32 = call %pure_after_cleanup v0 v1 v2;
        v4.i32 = add v3 1.i32;
        br v0 block1 block2;

    block2:
        return 0.i32;
}
"#;

        let mut module = parse_module(source).expect("parse should succeed").module;
        let entry = module
            .funcs()
            .into_iter()
            .find(|&func_ref| module.ctx.func_sig(func_ref, |sig| sig.name() == "entry"))
            .expect("entry should exist");
        let mut pipeline = Pipeline::new();
        pipeline
            .add_step(Step::FuncPasses(vec![
                Pass::CfgCleanup,
                Pass::Sccp,
                Pass::CfgCleanup,
            ]))
            .add_step(Step::FuncPasses(vec![Pass::Licm]));

        pipeline.run(&mut module);

        let dumped = module
            .func_store
            .view(entry, |func| FuncWriter::new(entry, func).dump_string());
        let block0 = dumped
            .split("block0:")
            .nth(1)
            .and_then(|tail| tail.split("block1:").next())
            .expect("block0 section should exist");
        let block1 = dumped
            .split("block1:")
            .nth(1)
            .and_then(|tail| tail.split("block2:").next())
            .expect("block1 section should exist");
        assert!(
            block0.contains("call %pure_after_cleanup"),
            "LICM-only step should see refreshed callee effects and hoist the invariant call:\n{dumped}"
        );
        assert!(
            !block1.contains("call %pure_after_cleanup"),
            "loop body should no longer contain the hoisted call after LICM:\n{dumped}"
        );
    }

    #[test]
    fn dead_arg_elim_step_is_followed_by_cleanup_that_erases_dead_actual_computation() {
        let source = r#"
target = "evm-ethereum-osaka"

func private %sink(v0.i256) -> i256 {
    block0:
        return 7.i256;
}

func private %caller(v0.i256) -> i256 {
    block0:
        v1.i256 = add v0 1.i256;
        v2.i256 = call %sink v1;
        return v2;
}

func public %entry(v0.i256) -> i256 {
    block0:
        v1.i256 = call %caller v0;
        return v1;
}
"#;

        let mut module = parse_module(source).expect("parse should succeed").module;
        let caller = module
            .funcs()
            .into_iter()
            .find(|&func_ref| module.ctx.func_sig(func_ref, |sig| sig.name() == "caller"))
            .expect("caller function should exist");
        let mut pipeline = Pipeline::new();
        pipeline
            .add_step(Step::DeadArgElim)
            .add_step(Step::FuncPasses(POST_DEAD_ARG_CLEANUP_PASSES.to_vec()));

        pipeline.run(&mut module);

        let sig = module
            .ctx
            .get_sig(caller)
            .expect("caller signature should exist");
        assert!(sig.args().is_empty(), "caller arg should be eliminated");
        module.func_store.view(caller, |func| {
            let dumped = FuncWriter::new(caller, func).dump_string();
            assert!(
                !dumped.contains("add "),
                "cleanup after dead-arg elim should remove dead actual computation:\n{dumped}"
            );
            assert!(
                dumped.contains("call %sink"),
                "caller should still call sink after cleanup:\n{dumped}"
            );
        });
    }

    #[test]
    fn explicit_func_subset_only_runs_passes_on_selected_functions() {
        let source = r#"
target = "evm-ethereum-osaka"

func private %selected() -> i256 {
block0:
    br 1.i1 block1 block2;

block1:
    return 7.i256;

block2:
    return 9.i256;
}

func private %other() -> i256 {
block0:
    br 1.i1 block1 block2;

block1:
    return 11.i256;

block2:
    return 13.i256;
}
"#;

        let module = parse_module(source).expect("parse should succeed").module;
        let funcs = module.funcs();
        let selected = funcs
            .iter()
            .copied()
            .find(|func_ref| {
                module
                    .ctx
                    .func_sig(*func_ref, |sig| sig.name() == "selected")
            })
            .expect("selected should exist");
        let other = funcs
            .iter()
            .copied()
            .find(|func_ref| module.ctx.func_sig(*func_ref, |sig| sig.name() == "other"))
            .expect("other should exist");

        let mut func_behavior_dirty = true;
        run_function_pass_round(
            &module,
            &[Pass::Sccp, Pass::CfgCleanup],
            &mut func_behavior_dirty,
            Some(&[selected]),
            None,
            PassOptions::default(),
        );

        module.func_store.view(selected, |func| {
            let dumped = FuncWriter::new(selected, func).dump_string();
            assert!(
                !dumped.contains("block2"),
                "selected function should be optimized by the subset pass round:\n{dumped}"
            );
        });
        module.func_store.view(other, |func| {
            let dumped = FuncWriter::new(other, func).dump_string();
            assert!(
                dumped.contains("block2"),
                "unselected function should not be mutated by the subset pass round:\n{dumped}"
            );
        });
    }

    /// `%entry` calls a function that returns its argument, one of a single
    /// statement and one of three blocks the inliner must inline.
    const CALLS: &str = r#"
target = "evm-ethereum-osaka"

func private %id(v0.i256) -> i256 {
    block0:
        return v0;
}

func private %inc(v0.i256) -> i256 {
    block0:
        v1.i256 = add v0 1.i256;
        return v1;
}

func inline(always) private %pick(v0.i256) -> i256 {
    block0:
        v1.i1 = lt v0 10.i256;
        br v1 block1 block2;

    block1:
        return 1.i256;

    block2:
        v2.i256 = add v0 2.i256;
        return v2;
}

func public %entry(v0.i256) -> i256 {
    block0:
        v1.i256 = call %id v0;
        v2.i256 = call %inc v1;
        v3.i256 = call %pick v2;
        return v3;
}

object @O {
    section runtime {
        entry %entry;
    }
}
"#;

    /// A recorded run lists a pass for each step of the schedule and for each
    /// pass of a step of function passes, which lead from the module before
    /// it to the module after, and that is the module a run that does not
    /// record leaves.
    #[test]
    fn recorded_runs_list_each_pass_and_replay() {
        for pipeline in [Pipeline::speed(), Pipeline::size()] {
            let mut module = parse_module(CALLS).unwrap().module;
            let before = ModuleWriter::new(&module).dump_string();
            let mut recorder = StepRecorder::for_module(&module);
            pipeline.run_recorded(&mut module, PassOptions::default(), &mut recorder);
            let steps = recorder.finish_module();
            let expected: Vec<MachinePassKind> = pipeline
                .steps
                .iter()
                .flat_map(|step| match step {
                    Step::Inline => vec![MachinePassKind::Inline],
                    Step::FuncPasses(passes) => passes.iter().map(|&pass| pass.into()).collect(),
                    Step::DeadArgElim => vec![MachinePassKind::DeadArgElim],
                    Step::PromoteObjectArgs => vec![MachinePassKind::PromoteObjectArgs],
                    Step::DeadFuncElim => vec![MachinePassKind::DeadFuncElim],
                })
                .collect();
            let kinds: Vec<_> = steps.passes.iter().map(|pass| pass.kind).collect();
            assert_eq!(kinds, expected);
            assert_eq!(steps.passes[1].removed, ["id", "inc", "pick"]);
            let after = ModuleWriter::new(&module).dump_string();
            assert_eq!(steps.check(&before, &after), Ok(()));

            let mut unrecorded = parse_module(CALLS).unwrap().module;
            pipeline.run(&mut unrecorded);
            assert_eq!(ModuleWriter::new(&unrecorded).dump_string(), after);
        }
    }

    /// The first inline round takes a step for each call it inlines, of the
    /// caller, with what it copied of the callee and what the call's results
    /// stand for after it, from which `rebuild` makes the caller.
    #[test]
    fn recorded_inline_steps_list_their_call() {
        let mut module = parse_module(CALLS).unwrap().module;
        let mut recorder = StepRecorder::for_module(&module);
        Pipeline::speed().run_recorded(&mut module, PassOptions::default(), &mut recorder);
        let steps = recorder.finish_module();
        let sites: Vec<_> = steps.passes[0]
            .steps
            .iter()
            .map(|step| {
                let [func] = &step.funcs[..] else {
                    panic!("an inline step changes one function: {step:?}");
                };
                assert_eq!(func.func, "entry");
                assert!(func.edits.is_empty(), "{step:?}");
                (step.kind, func.inline.clone().unwrap())
            })
            .collect();
        let [
            (StepKind::InlineTrivial, id),
            (StepKind::InlineTrivial, inc),
            (StepKind::InlineFull, pick),
        ] = &sites[..]
        else {
            panic!("{sites:?}");
        };
        let ids = |runs: &[IdRun]| -> Vec<u32> {
            runs.iter()
                .flat_map(|run| run.callee..run.callee + run.len)
                .collect()
        };

        assert_eq!(
            (id.callee.as_str(), id.shape, id.block, id.index),
            ("id", InlineShape::Remove, BlockId(0), 0)
        );
        assert_eq!(id.results, ["v0"]);
        assert!(id.values.is_empty() && id.blocks.is_empty() && id.cont.is_none());

        // The call to `%inc` is first in its block once the call to `%id` is
        // gone.
        assert_eq!(
            (inc.callee.as_str(), inc.shape, inc.block, inc.index),
            ("inc", InlineShape::Splice, BlockId(0), 0)
        );
        let [
            IdRun {
                callee: 1,
                caller: added,
                len: 1,
            },
        ] = inc.values[..]
        else {
            panic!("{inc:?}");
        };
        assert_eq!(inc.results, [format!("v{added}")]);

        // The added statement goes before the call to `%pick`, whose two
        // returns meet in a phi.
        assert_eq!(
            (pick.callee.as_str(), pick.shape, pick.block, pick.index),
            ("pick", InlineShape::Full, BlockId(0), 1)
        );
        assert_eq!(ids(&pick.blocks), [0, 1, 2]);
        assert_eq!(ids(&pick.values), [1, 2]);
        assert!(pick.cont.is_some());
        let mut returns = pick.returns.clone();
        returns.sort_unstable();
        assert_eq!(returns, [BlockId(1), BlockId(2)]);
        assert_eq!(pick.results.len(), 1);
    }

    /// The inliner's steps of the shapes that end a block, `splice_term` and
    /// `full` with a callee that never returns, are made by `rebuild`: the
    /// rest of the call's block goes, and so do the phi incoming values from
    /// it, which leaves a phi of one value that goes too.
    #[test]
    fn recorded_inline_steps_that_end_a_block_rebuild() {
        let source = r#"
target = "evm-ethereum-osaka"

func private %stop(v0.i256) {
    block0:
        mstore 0.i256 v0 i256;
        evm_revert 0.i256 32.i256;
}

func inline(always) private %fail(v0.i256) {
    block0:
        v1.i1 = lt v0 10.i256;
        br v1 block1 block2;

    block1:
        evm_revert 0.i256 0.i256;

    block2:
        evm_revert 0.i256 32.i256;
}

func public %ends(v0.i256) {
    block0:
        call %stop v0;
        evm_stop;
}

func public %entry(v0.i256) -> i256 {
    block0:
        v1.i1 = is_zero v0;
        br v1 block1 block2;

    block1:
        call %fail v0;
        jump block2;

    block2:
        v2.i256 = phi (1.i256 block0) (v0 block1);
        return v2;
}

object @O {
    section runtime {
        entry %entry;
        include %ends;
    }
}
"#;
        let mut module = parse_module(source).unwrap().module;
        let before = ModuleWriter::new(&module).dump_string();
        let mut recorder = StepRecorder::for_module(&module);
        Pipeline::speed().run_recorded(&mut module, PassOptions::default(), &mut recorder);
        let steps = recorder.finish_module();
        assert_eq!(
            steps.check(&before, &ModuleWriter::new(&module).dump_string()),
            Ok(())
        );
        let shapes: Vec<_> = steps.passes[0]
            .steps
            .iter()
            .map(|step| {
                let site = step.funcs[0].inline.as_ref().unwrap();
                (step.kind, site.shape, site.cont)
            })
            .collect();
        assert_eq!(shapes.len(), 2, "{shapes:?}");
        assert!(shapes.contains(&(StepKind::InlineTrivial, InlineShape::SpliceTerm, None)));
        assert!(shapes.contains(&(StepKind::InlineFull, InlineShape::Full, None)));
    }

    /// A full inline of a call with two results that two returns give takes
    /// a phi of each result, the last first, which `rebuild` makes too. Fe
    /// makes no such call, so this is the hand-off's test vector of several
    /// results, which the test prints.
    #[test]
    fn recorded_full_inline_of_two_results_rebuilds() {
        let source = r#"
target = "evm-ethereum-osaka"

func inline(always) private %two(v0.i256) -> (i256, i256) {
    block0:
        v1.i1 = lt v0 10.i256;
        br v1 block1 block2;

    block1:
        return (v0, 1.i256);

    block2:
        v2.i256 = add v0 1.i256;
        return (v2, 2.i256);
}

func public %entry(v0.i256) -> i256 {
    block0:
        (v1.i256, v2.i256) = call %two v0;
        v3.i256 = add v1 v2;
        return v3;
}

object @O {
    section runtime {
        entry %entry;
    }
}
"#;
        let mut module = parse_module(source).unwrap().module;
        let text = |module: &Module, name: &str| {
            let func = module
                .funcs()
                .into_iter()
                .find(|&func| module.ctx.func_sig(func, |sig| sig.name() == name))
                .unwrap();
            module.func_store.view(func, |function| {
                FuncWriter::new(func, function).dump_string()
            })
        };
        let (caller, callee) = (text(&module, "entry"), text(&module, "two"));
        let before = ModuleWriter::new(&module).dump_string();
        let mut recorder = StepRecorder::for_module(&module);
        Pipeline::speed().run_recorded(&mut module, PassOptions::default(), &mut recorder);
        let steps = recorder.finish_module();
        assert_eq!(
            steps.check(&before, &ModuleWriter::new(&module).dump_string()),
            Ok(())
        );
        let step = &steps.passes[0].steps[0];
        assert_eq!(step.kind, StepKind::InlineFull);
        let site = step.funcs[0].inline.as_ref().unwrap();
        assert_eq!(site.results.len(), 2);
        let after = rebuild(&caller, &callee, site).unwrap();
        assert_eq!(after.matches(" = phi ").count(), 2, "{after}");
        println!("caller:\n{caller}\ncallee:\n{callee}\nsite: {site:?}\nafter:\n{after}");
    }
}
