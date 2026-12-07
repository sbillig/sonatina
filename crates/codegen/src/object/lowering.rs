//! A record of how the EVM backend lowered a section: the IR machine lowering
//! read and the memory legalization, the IR pipeline passes after it and the
//! critical-edge split that made it from the IR before them
//! (`SectionLowering::pre_machine_steps`), the
//! machine IR the section's code is emitted from, each step of the machine
//! stage between the machine IR lowering built and that one
//! (`SectionLowering::machine_steps`), and what connects the machine IR to
//! the bytes. It is meant for an external checker that validates each
//! compilation's bytes against its IR.
//!
//! The record is an in-memory API with no version and no stability promise.
//! Sonatina does not serialize it; its consumer does. Turn it on with
//! `EvmCompile::with_lowering_record`, which puts it in
//! `SectionArtifact::lowering`. Calling `compile_all_objects` directly, it
//! takes both `EvmBackend::with_lowering_record`, which keeps what the record
//! is built from, and `CompileOptions::emit_lowering`, which builds it.
//! Recording does not change the generated code: the tests compile each
//! fixture with and without it and compare the bytes.
//!
//! Functions and symbols are named as the IR text of the section's module
//! names them, values and blocks by their ids in the text of their module
//! (`v12`, `block3`).
//!
//! The record says where memory placement put each allocation of the source
//! IR, as machine lowering used it: each `alloca`'s location and size
//! (`FuncLowering::allocas`), each `evm_malloc`'s base or how the code
//! computes it (`FuncLowering::mallocs`), each function's frame
//! (`FuncLowering::frame`), the words it reserves for spills
//! (`FuncLowering::spill_reserve`) and whether it gives back the heap it
//! allocated (`FuncLowering::restores_free_ptr`), and of the section the
//! arena base, the free pointer the entry starts with and whether code
//! spills to the fixed slots (`SectionLowering::fixed_slot_spills`). Frame
//! words are counted from the arena base: frame word `w` is the bytes at
//! `arena_base + 32 * w`. Memory placement runs again until spills fit their
//! reserves; the record is of the run whose code is emitted.
//! `FuncLowering::lowered_blocks` maps each source block to the block of
//! the lowered machine IR lowering made for it.
//!
//! The same switch records the module optimizer, which runs before any
//! section is lowered: `ModuleSteps`, which `EvmCompile::module_steps` gives,
//! leads from the module the compiler was given to the module the backend
//! compiles, step by step.

use sonatina_ir::{BlockId, Function, I256, Immediate, InstId, U256, ValueId, module::FuncRef};

use super::SymbolDef;
use crate::isa::evm::LateCleanupProfile;

#[derive(Debug, Clone)]
pub struct SectionLowering {
    /// The section's module after the backend's IR pipeline and its
    /// critical-edge split: what machine lowering reads. `pre_machine_steps`
    /// records how the pipeline's memory legalization, its last passes and the
    /// split made it.
    pub source_ir: String,
    /// The machine module the section's code is emitted from.
    pub machine_ir: String,
    /// The bytes the code takes; data and embeds follow it.
    pub code_size: u32,
    pub arena_base: u32,
    pub dyn_base: u32,
    /// The free pointer the section entry stores at `0x40` before anything
    /// else, if it stores one.
    pub entry_free_ptr: Option<u32>,
    /// The section entry may run again, so it stores `entry_free_ptr` only
    /// while the slot holds zero.
    pub entry_free_ptr_checked: bool,
    /// Some function's code spills to the fixed slots, the words at `0` and
    /// `0x20` (`SpillLocation::Memory(0)` and `Memory(32)`).
    pub fixed_slot_spills: bool,
    pub funcs: Vec<FuncLowering>,
    /// The offset and size of each code unit the late merges outlined.
    pub units: Vec<(String, u32, u32)>,
    /// Each label the late merges redirected, as `(old, new)`: code that
    /// jumped or called to `old` now goes to `new`.
    pub redirects: Vec<(CodeLabel, CodeLabel)>,
    /// The section's symbol table, by offset, each symbol as the IR text
    /// writes it (`%func`, `$global`, `&embed`, `.` for the section). The
    /// pipeline adds functions and globals to the section's module, which the
    /// compiled module does not name.
    pub symbols: Vec<(String, SymbolDef)>,
    /// How the machine stage turned the lowered machine IR into `machine_ir`.
    pub machine_steps: MachineSteps,
    /// Every pass from the selection of the section's functions to the
    /// critical-edge split that made `source_ir`: `lowered` is each function of
    /// the section just after its selection and `decls` the declarations of
    /// its module. The passes are always these seventy-one, in this order,
    /// whether they ran or not; one that did not run has no step, adds and
    /// drops no function and lists no function behavior:
    ///
    /// - `ConstrefSpecialize`, which runs where the profile cleans up, and, if
    ///   it cloned a function, `DeadArgElim`, `PruneFuncs`, `Sccp`,
    ///   `CfgCleanup` and `PruneFuncs`;
    /// - `ConstData`, `ObjectCombine`, `ObjOutParam`, `ObjByvalAbi`,
    ///   `ObjAbiElide`, `ObjLoadStore`, `ObjLower`, `ExpandAbi`, `PruneFuncs`,
    ///   `EvmLegalize`, `EvmLegalizeAdce`, `EvmLegalizeCfgCleanup` and
    ///   `PostEvmLegalizeCfgCleanup`, which only `-O0` runs;
    /// - the cleanup of the aggregates, where the profile cleans up:
    ///   `CfgCleanup`, `AggregateCombine`, `AggregateScalarize`; `CfgCleanup`,
    ///   `ScalarCanonicalize`, `KnownBitsSimplify`, `Sccp`, `CfgCleanup`;
    ///   `UniformConstArg`, `DeadArgElim`, `ForwardedRetElim`, `DeadRetElim`
    ///   and, if a return lane went, `DeadArgElim`; `CfgCleanup`,
    ///   `BranchCanonicalize`, `LoadStore`, `ScalarCanonicalize`,
    ///   `KnownBitsSimplify`, `Sccp`, `BranchCanonicalize`, `CfgCleanup`;
    /// - `PostValidatePrune`, `LegalizeEdgeSplit`, `MemLegalize` and
    ///   `MemCleanup`;
    /// - the raw memory cleanup, where the profile cleans up: `CfgCleanup`,
    ///   `BranchCanonicalize`, `ScalarCanonicalize`, `Gvn`, `Licm`,
    ///   `CfgCleanup`; `BranchCanonicalize`, `LoadStore`, `CheckedArithElim`,
    ///   `MergeIndexChecks`, `RangeBranchSimplify`, `Sccp`,
    ///   `LoopStrengthReduce`, `ScalarCanonicalize`, `LoadStore`, `Sccp`,
    ///   `BranchCanonicalize`, `CfgCleanup`; `DeadAllocaTrees` and
    ///   `ReuseTerminalWordBuffers`, which take each function in turn; and,
    ///   if a terminal word buffer was reused, `Sccp` and `LoadStore`;
    /// - `FoldFresh`, `KeccakWords`, `PromoteMallocs`, `UnitErasure` and
    ///   `EdgeSplit`.
    ///
    /// A pass of a round of passes is of the kind of the pass it runs, and
    /// takes the steps that pass takes in `machine_steps`; the others take one
    /// step of their own kind, but `MemCleanup` and `DeadAllocaTrees`, which
    /// take a `DeadSlots`, a `MemAdce` and a `MemCfgCleanup` for each round of
    /// their cleanup, and `Licm`, which takes a `Licm` and a `CfgCleanup`.
    /// The two prunes have no step. A pass that reads function behavior lists
    /// it. `machine_steps` has none of these passes or steps but `EdgeSplit`
    /// and those of the machine kinds.
    pub pre_machine_steps: MachineSteps,
}

/// Each transformation of the machine stage, from the machine IR that
/// lowering built to `SectionLowering::machine_ir`, with the facts each step
/// relied on. Of the placement iterations of a section, only the one whose
/// code is emitted is recorded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineSteps {
    /// The profile the passes ran under, which decides which of them run.
    pub profile: LateCleanupProfile,
    /// Every function of the section as the first pass found it: as lowering
    /// built it, for `machine_steps`, and for `pre_machine_steps`, just after
    /// the section's functions were selected, in the order the pipeline kept
    /// them in.
    pub lowered: Vec<FuncSnap>,
    /// The declarations of the section's module that `lowered` is read with,
    /// in the module writer's text: the target, the fixed memory limit, the
    /// struct and enum types and the global variables. `None` for
    /// `machine_steps`.
    pub decls: Option<String>,
    /// The passes in the order they ran. Every function finishes a pass
    /// before any starts the next, but for the passes of `pre_machine_steps`
    /// that the EVM legalization and the memory legalization run on one
    /// function after another, which are recorded as if each ran on all of
    /// them in turn: a function's passes depend on no other function.
    pub passes: Vec<MachinePass>,
}

/// How the module optimizer changed the module: a pass for each step of the
/// pipeline (`Pipeline::run_recorded`) in the order they ran, the passes of
/// a step of function passes one by one, after `FoldFresh`, which
/// `Compile::optimize` runs before the pipeline. A pass lists the functions
/// it changed in the order of the module, which keeps the functions in the
/// order of their ids; one that changed nothing has no step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModuleSteps {
    pub passes: Vec<MachinePass>,
}

impl ModuleSteps {
    /// The text of the module the passes lead to from `before`, the text of
    /// the module before them as `ModuleWriter` writes it: each pass's
    /// declarations in place of those before, the functions of its steps in
    /// place of theirs, by name, the functions it dropped gone and those it
    /// added after the rest. An error names a function a pass does not find.
    pub fn replay(&self, before: &str) -> Result<String, String> {
        let name = |line: &str| {
            line.split_once('%')
                .and_then(|(_, rest)| rest.split_once('('))
                .map(|(name, _)| name.to_string())
                .ok_or_else(|| format!("no function name in `{}`", line.trim_end()))
        };
        // The declarations end where the declarations of functions, or the
        // functions, begin.
        let start = ["\ndeclare ", "\nfunc "]
            .iter()
            .find_map(|head| before.find(head))
            .ok_or("the module has no function")?;
        let (decls, rest) = before.split_at(start + 1);
        let mut decls = decls.to_string();
        let mut lines = rest.split_inclusive('\n').peekable();
        let mut externs = Vec::new();
        while let Some(line) = lines.next_if(|line| line.starts_with("declare ")) {
            externs.push((name(line)?, line));
        }
        if !externs.is_empty() {
            lines.next_if_eq(&"\n");
        }
        let mut funcs = Vec::new();
        while let Some(head) = lines.next_if(|line| line.starts_with("func ")) {
            let mut text = head.to_string();
            loop {
                let line = lines
                    .next()
                    .ok_or_else(|| format!("%{} does not end", name(head).unwrap_or_default()))?;
                text.push_str(line);
                if line == "}\n" {
                    break;
                }
            }
            lines.next_if_eq(&"\n");
            funcs.push((name(head)?, text));
        }
        let rest: String = lines.collect();

        for pass in &self.passes {
            let kind = pass.kind;
            if let Some(new) = &pass.decls {
                decls.clone_from(new);
            }
            for step in pass.steps.iter().flat_map(|step| &step.funcs) {
                let (_, text) = funcs
                    .iter_mut()
                    .find(|(name, _)| *name == step.out.func)
                    .ok_or_else(|| format!("{kind:?}: no function %{} to change", step.out.func))?;
                text.clone_from(&step.out.text);
            }
            for removed in &pass.removed {
                if let Some(at) = funcs.iter().position(|(name, _)| name == removed) {
                    funcs.remove(at);
                } else if let Some(at) = externs.iter().position(|(name, _)| name == removed) {
                    externs.remove(at);
                } else {
                    return Err(format!("{kind:?}: no function %{removed} to drop"));
                }
            }
            funcs.extend(
                pass.added
                    .iter()
                    .map(|snap| (snap.func.clone(), snap.text.clone())),
            );
        }

        let mut after = decls;
        after.extend(externs.iter().map(|(_, line)| *line));
        if !externs.is_empty() && !funcs.is_empty() {
            after.push('\n');
        }
        for (_, text) in &funcs {
            after.push_str(text);
            after.push('\n');
        }
        after.push_str(&rest);
        Ok(after)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachinePass {
    pub kind: MachinePassKind,
    /// What the pass read of the behavior of each function of the module,
    /// as analyzed of the module before it, or before an earlier pass whose
    /// changes did not lead the round to analyze it again. `None` for a pass
    /// that reads none, and in `ModuleSteps`.
    pub func_behavior: Option<Vec<FuncSummary>>,
    /// The declarations of the module after the pass, if it changed them.
    /// Only in `pre_machine_steps` and `ModuleSteps`, where a pass that runs
    /// on one function after another puts the change of all in its first
    /// pass.
    pub decls: Option<String>,
    /// The functions the pass added, as they were when it ended, and the names
    /// of those it dropped. Only in `pre_machine_steps` and `ModuleSteps`.
    pub added: Vec<FuncSnap>,
    pub removed: Vec<String>,
    /// The steps of the pass in order. A function a step did not change is
    /// not in it, and a step that changed no function is left out.
    pub steps: Vec<MachineStep>,
}

/// What machine passes read of a function's effect summary. A function not
/// listed may do anything.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FuncSummary {
    pub func: String,
    /// Never returns to its caller.
    pub noreturn: bool,
    /// Always returns to its caller.
    pub will_return: bool,
    /// May read memory or observe other state.
    pub reads: bool,
    /// May write memory.
    pub writes: bool,
    /// May change any state: write memory, change other state, or allocate,
    /// as the passes that drop an unused call read it. A function nothing
    /// has analyzed may do anything, so it does.
    pub mutates: bool,
}

/// The pass of a `MachinePass`. `CfgCleanup` to `CoalesceCopies` are the passes
/// of `machine_steps`, and `CfgCleanup` to `Gvn` are passes of
/// `pre_machine_steps` too, in the rounds of its cleanups; `ConstrefSpecialize`
/// to `EdgeSplit` are of `pre_machine_steps` only, but `EdgeSplit`, which is in
/// both. A prune drops the functions unreachable from the section's roots and
/// has no step. `ModuleSteps` has `FoldFresh`, the passes of the rounds of the
/// cleanups, `DeadArgElim`, and the passes from `Inline` on, which are of it
/// only; `DeadFuncElim` drops the functions unreachable from the roots of the
/// module's objects and has no step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MachinePassKind {
    CfgCleanup,
    BranchCanonicalize,
    ScalarCanonicalize,
    KnownBitsSimplify,
    Sccp,
    Gvn,
    Adce,
    LowerSwitches,
    BranchConditions,
    CoalesceCopies,
    ConstrefSpecialize,
    ConstData,
    ObjectCombine,
    ObjOutParam,
    ObjByvalAbi,
    ObjAbiElide,
    ObjLoadStore,
    ObjLower,
    ExpandAbi,
    PruneFuncs,
    EvmLegalize,
    EvmLegalizeAdce,
    EvmLegalizeCfgCleanup,
    PostEvmLegalizeCfgCleanup,
    AggregateCombine,
    AggregateScalarize,
    UniformConstArg,
    DeadArgElim,
    ForwardedRetElim,
    DeadRetElim,
    Licm,
    LoadStore,
    CheckedArithElim,
    MergeIndexChecks,
    RangeBranchSimplify,
    LoopStrengthReduce,
    PostValidatePrune,
    LegalizeEdgeSplit,
    MemLegalize,
    MemCleanup,
    DeadAllocaTrees,
    ReuseTerminalWordBuffers,
    FoldFresh,
    KeccakWords,
    PromoteMallocs,
    UnitErasure,
    EdgeSplit,
    Inline,
    DeadFuncElim,
    PromoteObjectArgs,
    ObjectLoadStore,
    JumpThread,
    LoopRotate,
    LoopUnrollSmall,
    CodeSink,
    BitScan,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineStep {
    pub kind: StepKind,
    /// The functions the step changed, in the section's function order.
    pub funcs: Vec<FuncStep>,
}

/// A step of a machine pass. A pass of one step has a step of its own kind;
/// `Sccp` runs `CfgCleanup`, `SccpPrune`, `SccpFold`, `CfgCleanup`, `Adce`
/// rounds, `CfgCleanup` and `CfgCleanup`, `Gvn` runs `GvnPrune` and
/// `GvnRewrite`, and `Adce` runs `Adce` rounds and `CfgCleanup`. A pass of
/// `ScalarCanonicalize` or `KnownBitsSimplify` runs rounds of its step. A step
/// of rounds is one round, the same round of each function it lists. The
/// other passes of `SectionLowering::pre_machine_steps` are of one step of
/// their own kind each, but `MemCleanup` and `DeadAllocaTrees`, which run
/// `DeadSlots`, `MemAdce` and `MemCfgCleanup` in turn, one triple for each round
/// of the cleanup that some function took, and `Licm`, which runs `Licm` and
/// `CfgCleanup`. `MemAdce` is the dead code one round of an `AdceSolver` run
/// removed, a step for each round of the run, with the loops it removed, and
/// `MemCfgCleanup` the `CfgCleanup` that ends the run. In `ModuleSteps` a pass
/// of the rounds takes the steps it takes elsewhere, `Inline` an
/// `InlineTrivial` or `InlineFull` step for each call it inlined, of the
/// caller alone, and the others one step of their own kind each.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepKind {
    CfgCleanup,
    BranchCanonicalize,
    ScalarCanonicalize,
    KnownBitsSimplify,
    SccpPrune,
    SccpFold,
    Adce,
    GvnPrune,
    GvnRewrite,
    LowerSwitches,
    BranchConditions,
    CoalesceCopies,
    ConstrefSpecialize,
    ConstData,
    ObjectCombine,
    ObjOutParam,
    ObjByvalAbi,
    ObjAbiElide,
    ObjLoadStore,
    ObjLower,
    ExpandAbi,
    EvmLegalize,
    EvmLegalizeAdce,
    EvmLegalizeCfgCleanup,
    PostEvmLegalizeCfgCleanup,
    AggregateCombine,
    AggregateScalarize,
    UniformConstArg,
    DeadArgElim,
    ForwardedRetElim,
    DeadRetElim,
    Licm,
    LoadStore,
    CheckedArithElim,
    MergeIndexChecks,
    RangeBranchSimplify,
    LoopStrengthReduce,
    LegalizeEdgeSplit,
    MemLegalize,
    DeadSlots,
    MemAdce,
    MemCfgCleanup,
    ReuseTerminalWordBuffers,
    FoldFresh,
    KeccakWords,
    PromoteMallocs,
    UnitErasure,
    EdgeSplit,
    InlineTrivial,
    InlineFull,
    PromoteObjectArgs,
    ObjectLoadStore,
    JumpThread,
    LoopRotate,
    LoopUnrollSmall,
    CodeSink,
    BitScan,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FuncStep {
    /// The whole function after the step.
    pub out: FuncSnap,
    /// What the step relied on, true of the function before the step.
    pub facts: StepFacts,
}

/// The facts of a step, of the function before it. A value without a fact
/// is unknown, except as `demanded_bits` says.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StepFacts {
    /// `(value, known_zero, known_one)`: the bits of the value known to be
    /// zero and known to be one, for `KnownBitsSimplify`, `SccpPrune`,
    /// `SccpFold`, `GvnPrune` and `GvnRewrite`.
    pub known_bits: Vec<(ValueId, U256, U256)>,
    /// The bits of each value its uses read, for a `KnownBitsSimplify` round
    /// that rewrote values whose uses read only bits the rewrite keeps. A
    /// value not listed has no bit read.
    pub demanded_bits: Option<Vec<(ValueId, U256)>>,
    /// For `SccpPrune` and `SccpFold`.
    pub sccp: Option<SccpFacts>,
    /// For a round of dead code elimination (`Adce`, `EvmLegalizeAdce`,
    /// `MemAdce`): the loops the round removed, whose back edge is gone from
    /// the function after the step, each of which it proved finite in the
    /// function before it. A loop that is proved finite and stays is not
    /// listed.
    pub finite_loops: Vec<FiniteLoop>,
    /// For `GvnPrune` and `GvnRewrite`.
    pub gvn: Option<GvnFacts>,
    /// For a `KnownBitsSimplify` round with a rewrite that may rest on a
    /// range fact, and a `RangeBranchSimplify` step that decides a branch.
    pub ranges: Option<RangeFacts>,
    /// For a `Licm` step: the loops it hoisted statements out of, in the
    /// order it did.
    pub hoists: Vec<LoopHoist>,
    /// For a `LoopStrengthReduce` step: the address recurrences it made, in
    /// the order it did.
    pub strength: Vec<StrengthFamily>,
    /// For a `LoadStore` step that changed the function.
    pub load_store: Option<LoadStoreFacts>,
    /// For an `InlineTrivial` or `InlineFull` step: the call it inlined.
    pub inline: Option<InlineSite>,
}

/// A call the inliner replaced by its callee, in the caller, the one
/// function of its step. Blocks and values are the caller's after the step,
/// but `block` and `index`, which are of the caller before it, and the
/// callee's of `blocks` and `values`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InlineSite {
    /// The callee, by name.
    pub callee: String,
    /// The block of the call, and its position in the block, phis included.
    pub block: BlockId,
    pub index: u32,
    pub shape: InlineShape,
    /// For `Full`: each block of the callee its entry reaches, with its copy.
    pub blocks: Vec<(BlockId, BlockId)>,
    /// Each result of a statement of the callee the step copied, with the
    /// result of its copy, in the order copied.
    pub values: Vec<(ValueId, ValueId)>,
    /// For `Full`: the block that holds what followed the call in its block,
    /// where each copied `return` jumps; `None` if the callee never returns,
    /// when the step removed that block and the blocks only it reached.
    pub cont: Option<BlockId>,
    /// What each result of the call stands for after the step: what the one
    /// return gave, a phi in `cont` of what several gave, the argument or
    /// constant a removed call returned, or for `Rewrite` the result itself.
    /// Empty if the callee never returns.
    pub results: Vec<GvnOperand>,
    /// The iteration of the inliner's run that inlined the call, from 0.
    pub iteration: u32,
    /// The callee copied is not the callee's current body but the copy of a
    /// recursive callee the iteration took when it began, which the
    /// iteration changed since.
    pub stale_callee: bool,
}

/// How the inliner replaced a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InlineShape {
    /// The call is removed: its results are an argument or a constant the
    /// callee's one block returns (`InlineTrivial`).
    Remove,
    /// The call calls what the callee's one block calls and returns instead
    /// (`InlineTrivial`).
    Rewrite,
    /// The statements of the callee's one block go before the call, which is
    /// removed (`InlineTrivial`).
    Splice,
    /// The callee's one block, which ends without returning, replaces the
    /// call and the rest of its block (`InlineTrivial`).
    SpliceTerm,
    /// The callee's blocks are copied in, the call's block jumping to the
    /// copy of its entry in place of the call and what followed it
    /// (`InlineFull`).
    Full,
}

/// The solution of SCCP. A value without a constant may be anything.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SccpFacts {
    /// The constant of each value that has one where it runs.
    pub consts: Vec<(ValueId, Immediate)>,
    /// The edges, as `(block, slot)`, of the blocks that may run that never
    /// run. The slots of a terminator are numbered in the order of its
    /// destinations: `br`'s nonzero then zero destination, `br_table`'s
    /// default then its cases.
    pub dead_edges: Vec<(BlockId, u32)>,
}

/// A natural loop with one latch whose test leaves it once the basic
/// induction variable `iv` passes a loop-invariant bound it cannot step over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FiniteLoop {
    pub header: BlockId,
    pub latch: BlockId,
    /// A phi of `header` that takes `step` from `latch`.
    pub iv: ValueId,
    /// `iv` plus or minus a nonzero constant.
    pub step: ValueId,
    /// The block whose `br` tests `iv` or `step` against the bound.
    pub exit: BlockId,
}

/// The statements `Licm` moved out of one loop to its preheader. A later hoist
/// out of an enclosing loop may move them on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopHoist {
    /// The loop's header, a block of the function before the step.
    pub header: BlockId,
    /// The block the statements went to, which runs once each time the loop is
    /// entered: a block of the function after the step.
    pub preheader: BlockId,
    /// The preheader is a block the step made, which takes the header's
    /// incoming edges from outside the loop.
    pub created: bool,
    /// In the order moved, which keeps their order in the preheader. The
    /// statements keep their ids and values.
    pub hoisted: Vec<Hoisted>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hoisted {
    pub inst: InstId,
    /// The block of the loop it was in when moved: one of the function before
    /// the step, or the preheader an inner loop's hoist made.
    pub from: BlockId,
    pub why: HoistReason,
}

/// Why a statement may run in the preheader, where it runs once each time the
/// loop is entered, though an iteration may not have run it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HoistReason {
    /// A read of an object that no write in the loop reaches.
    ObjectRead,
    /// It has no effect, cannot fault and is not a call, an `enum.extract` or
    /// a `trunc_nuw`: it may run on a path that did not run it.
    Speculable,
    /// It has no effect, but may fault or depend on a guard, and the first
    /// iteration of every entry to the loop reaches it.
    FirstIteration,
}

/// The memory accesses of a loop whose addresses `LoopStrengthReduce` made
/// one recurrence of: the access with `old_addr` for operand now reads
/// `phi + offset_bytes`, and `phi` is the integer address of
/// `base + const_bytes + coeff_bytes * iv` in each iteration, which the
/// instructions it inserted compute.
///
/// A value of the step's input is the value before the step; one a step
/// made earlier in the step is its value there (an earlier family's `phi` may
/// be the `iv` or the `base` of a later one). `ptr_to_int` of the base is the
/// base itself for an integer base, and a missing base is address zero.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StrengthFamily {
    /// The loop's header and its latch, blocks of the function before the
    /// step.
    pub header: BlockId,
    pub latch: BlockId,
    /// The block that runs once each time the loop is entered: a block of
    /// the function after the step, which the step may have made.
    pub preheader: BlockId,
    /// A phi of `header` that takes `init` from `preheader` and `iv + step`
    /// from `latch`.
    pub iv: ValueId,
    pub init: GvnOperand,
    pub step: i64,
    pub base: Option<GvnOperand>,
    pub coeff_bytes: i64,
    pub const_bytes: i64,
    /// `coeff_bytes * step`: what `phi` gains in an iteration.
    pub step_bytes: i64,
    /// A phi of `header` that takes `init_addr` from `preheader` and
    /// `step_value` from `latch`.
    pub phi: ValueId,
    /// The address in the first iteration, computed in `preheader`.
    pub init_addr: ValueId,
    /// `phi + step_bytes`, computed in `latch`.
    pub step_value: ValueId,
    pub users: Vec<StrengthUser>,
}

/// A load or store whose address `LoopStrengthReduce` replaced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StrengthUser {
    pub inst: InstId,
    /// Its address operand before the step, `ptr_to_int(base) + const_bytes +
    /// offset_bytes + coeff_bytes * iv` in each iteration.
    pub old_addr: ValueId,
    /// Its address operand after the step is `phi + offset_bytes`.
    pub offset_bytes: i64,
}

/// What a `LoadStore` step removed, in the order it did, of the function
/// before it: it makes no instruction or value.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LoadStoreFacts {
    /// The loads whose result a value replaced.
    pub forwarded: Vec<ForwardedLoad>,
    /// The stores that were removed.
    pub removed_stores: Vec<RemovedStore>,
    /// The instructions the removal of dead `evm_malloc`s took with them,
    /// in the order of the function: each `evm_malloc` of a dead allocation,
    /// the address arithmetic derived from it and the stores into it.
    pub dead_mallocs: Vec<InstId>,
}

/// A load that read the location of an earlier access, whose value is `value`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ForwardedLoad {
    pub load: InstId,
    /// What replaced the load's result. It may be the result of a load that
    /// an earlier entry replaced.
    pub value: GvnOperand,
    pub source: AvailSource,
}

/// Where the value a location holds came from: the last access of the
/// location, on the way to the instruction, that made it available.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AvailSource {
    /// A store of the value earlier in the block.
    Store(InstId),
    /// A load earlier in the block, whose result is the value.
    Load(InstId),
    /// The block's entry: the value was available there on every path.
    Entry,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RemovedStore {
    pub inst: InstId,
    pub why: StoreRemoval,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreRemoval {
    /// It wrote what its location already held: `value`, from `source`.
    Redundant {
        value: GvnOperand,
        source: AvailSource,
    },
    /// Nothing reads what it wrote before the location is written again or
    /// no longer matters.
    Dead,
}

/// The solution of GVN. A value without a class is in a class of its own.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GvnFacts {
    /// The edges of the blocks that may run that never run, numbered as in
    /// `SccpFacts::dead_edges`.
    pub dead_edges: Vec<(BlockId, u32)>,
    /// Each value whose class has another representative, with it.
    pub class: Vec<(ValueId, GvnOperand)>,
    /// `(block, slot, lhs, rhs)`: `lhs` equals `rhs` once the edge is taken.
    pub preds: Vec<(BlockId, u32, GvnOperand, GvnOperand)>,
    /// For `GvnRewrite`: each phi the step inserted, of the function after
    /// it, in the order inserted, which lists a phi before the phis that
    /// take it as an incoming value.
    pub phis: Vec<InsertedPhi>,
    /// For `GvnRewrite`: `(value, phi)`, where the step replaced `value` with
    /// `phi`, one of `phis`.
    pub value_phis: Vec<(ValueId, ValueId)>,
}

/// A phi a `GvnRewrite` step inserted at the top of `block`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InsertedPhi {
    pub phi: ValueId,
    pub block: BlockId,
    /// What the phi stands for at `block`, if GVN's reasoning reduces to a
    /// term of the step input whose leaves are phis of `block`,
    /// immediates and values that strictly dominate `block`: the phi's
    /// incoming value from each predecessor is the term with each phi of
    /// `block` replaced by its incoming value from it. For a phi in
    /// `value_phis`, its value's definition unfolds to the term; for another,
    /// the term is that of a phi taking it as an incoming value, on that edge.
    pub term: Option<GvnTerm>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GvnTerm {
    Value(ValueId),
    Imm(Immediate),
    /// The operation of `inst`, an instruction of the step input, on `args`
    /// in place of its operands.
    Inst {
        inst: InstId,
        args: Vec<GvnTerm>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GvnOperand {
    Value(ValueId),
    Imm(Immediate),
}

impl GvnOperand {
    /// `value` of `func` as the text names it: an immediate has no name, and
    /// any other value, a global too, is listed by its id.
    pub(crate) fn of(func: &Function, value: ValueId) -> Self {
        func.dfg
            .value_imm(value)
            .map_or(Self::Value(value), Self::Imm)
    }
}

/// The value is in both intervals, bounds included.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValueRange {
    pub value: ValueId,
    pub unsigned: (U256, U256),
    pub signed: (I256, I256),
}

/// The solution of range analysis.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RangeFacts {
    /// The blocks that never run.
    pub unreachable: Vec<BlockId>,
    /// The facts at the entry of each other block. A value not listed may be
    /// anything.
    pub entry: Vec<(BlockId, Vec<ValueRange>)>,
    /// The `sub` and `usubo` instructions that cannot wrap, as a dominating
    /// unsigned comparison of their operands proves.
    pub guarded_subs: Vec<InstId>,
}

/// A function of the machine module at one point of the machine stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FuncSnap {
    pub func: String,
    pub func_ref: FuncRef,
    /// The function's IR text, values and blocks named by their ids.
    pub text: String,
    /// The instruction of each line of `text`, by block in the order the
    /// text lists them, phis and terminators included.
    pub insts: Vec<Vec<InstId>>,
}

#[derive(Debug, Clone)]
pub struct FuncLowering {
    pub name: String,
    /// Where the function's code starts; `None` if its code is another's.
    pub offset: Option<u32>,
    pub blocks: Vec<BlockLowering>,
    /// Each block of the source IR, in its function's layout order, with the
    /// block of the lowered machine IR (`MachineSteps::lowered`) that lowering
    /// made for it and that its code starts in.
    pub lowered_blocks: Vec<(BlockId, BlockId)>,
    /// Where each value the stack does not hold everywhere is kept, and where
    /// the function's code stores and reloads it.
    pub spills: Vec<SpillLowering>,
    pub frame: FrameLowering,
    /// The placement of each `evm_malloc` of the source IR, by its result.
    pub mallocs: Vec<(ValueId, MallocLowering)>,
    /// The placement of each `alloca` of the source IR, by its result.
    pub allocas: Vec<(ValueId, AllocaLowering)>,
    /// Before each `return`, the code stores back at `0x40` the free pointer
    /// the function was entered with, which it loads at entry: what the
    /// function allocated from the heap is free again.
    pub restores_free_ptr: bool,
    pub spill_reserve: SpillReserveLowering,
}

/// An `alloca`'s `words` words at `loc`: its type's size rounded up to a
/// word. An `alloca` of no words is at word 0 of the scratch overlay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AllocaLowering {
    pub loc: ObjLocLowering,
    pub words: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObjLocLowering {
    /// This frame word of the scratch overlay, at `arena_base + 32 * word`.
    ScratchAbs(u32),
    /// This frame word of the function's stable frame
    /// (`StableLowering::Abs`), at `arena_base + 32 * word`: `base_word` and
    /// the word's offset in the frame.
    StableAbs(u32),
    /// This word of the dynamic frame, which the code addresses from the
    /// dynamic stack pointer.
    StableFrame(u32),
}

/// The memory words placement reserved for a function's spills, where final
/// spills put each value `SpillLocation::Memory` names other than in the
/// fixed slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpillReserveLowering {
    /// Words of the scratch overlay, above its objects.
    pub scratch: WordRange,
    /// The top words of the stable frame; `None` if the frame is not
    /// `StableLowering::Abs`.
    pub stable: Option<WordRange>,
}

/// The frame words `[start, start + words)`, frame word `w` being the bytes
/// `[arena_base + 32 * w, arena_base + 32 * w + 32)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WordRange {
    pub start: u32,
    pub words: u32,
}

#[derive(Debug, Clone)]
pub struct BlockLowering {
    /// The block of the machine IR.
    pub block: BlockId,
    /// The blocks of the source IR it comes from.
    pub sources: Vec<BlockId>,
    /// Where its code starts, if it is laid out.
    pub offset: Option<u32>,
    /// The block whose code it is emitted as: a jump-only block is.
    pub alias: Option<BlockId>,
    /// The stack the block starts with, top first. Below it the stack is
    /// the caller's or unused. Empty unless the block is planned.
    pub entry_stack: Vec<StackSlot>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StackSlot {
    Value(ValueId),
    Imm(Immediate),
    /// The address the function returns to.
    FuncReturn,
    /// The address an internal call returns to, pushed for the call.
    CallReturn,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpillLowering {
    pub value: ValueId,
    pub location: SpillLocation,
    /// The points at which the code stores the value into its location, in
    /// emission order: after its definition, at entry for an argument, and
    /// for a phi before the terminator of each predecessor (an edge block,
    /// for a critical edge) that gives it an operand other than itself,
    /// except where the edge would reload that operand from the phi's own
    /// location. The stack top holds the value stored, a phi's operand on its
    /// edge, and the store may take it off the stack.
    pub stores: Vec<CodePoint>,
    /// The points at which the code reloads the value from its location onto
    /// the stack, in emission order.
    pub reloads: Vec<CodePoint>,
}

/// A point of a function's machine IR at which its code runs the stack
/// allocator's moves. `index` is the position of an instruction in its block,
/// phis included. A function without code of its own
/// (`FuncLowering::offset` is `None`) has no points.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodePoint {
    /// Function entry, before the entry block's first instruction.
    Entry,
    /// Before the instruction's opcodes: where its operands are prepared, and
    /// for a terminator, the moves into its successors.
    Before { block: BlockId, index: u32 },
    /// After the instruction's opcodes, where its results are stored.
    After { block: BlockId, index: u32 },
    /// Before the comparison of case `case` of the `br_table` instruction.
    Case {
        block: BlockId,
        index: u32,
        case: u32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpillLocation {
    /// The word at this memory address.
    Memory(u32),
    /// This word slot of the function's dynamic frame.
    Frame(u32),
    /// Recomputed, not stored.
    Rematerialized,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameLowering {
    /// No stable objects, objects at `base_word`, or a dynamic frame.
    pub stable: StableLowering,
    pub scratch_words: u32,
    pub stable_words: u32,
    /// The function's code enters and leaves a dynamic frame.
    pub lazy_frame: bool,
    /// The function's entry initializes the dynamic stack pointer at `0x80`:
    /// always, or only when it is unset (`checked`).
    pub dyn_sp_entry_init: Option<DynSpInitLowering>,
    /// The calls before which the code initializes the dynamic stack pointer.
    pub dyn_sp_init_calls: u32,
    /// Each call around which the code saves and restores the caller's
    /// scratch objects, as its block and its position in the block. What is
    /// saved where is not recorded.
    pub call_preserves: Vec<(BlockId, u32)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DynSpInitLowering {
    Always,
    Checked,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StableLowering {
    None,
    Abs { base_word: u32 },
    DynamicFrame,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MallocLowering {
    /// At this constant address, by `rule`.
    Fixed { base: u32, rule: FixedMallocRule },
    /// At the free pointer, raised to `min_base`, or at `exact_base` when
    /// the free pointer is known; `update_free_ptr` if it moves the pointer.
    Heap {
        min_base: u32,
        exact_base: Option<u32>,
        update_free_ptr: bool,
        /// The base is also raised to the dynamic stack pointer at `0x80`:
        /// a dynamic frame may be live at the malloc.
        needs_dyn_sp_clamp: bool,
        /// A value the free pointer is at least before the malloc. When it
        /// is at least `min_base`, the code does not raise the base to
        /// `min_base`.
        free_ptr_floor: Option<u32>,
    },
}

/// Why a malloc has a fixed base. Each rule but `PrivateStatic` puts a
/// transient malloc, whose buffer is dead when its function returns, at its
/// minimum base.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixedMallocRule {
    /// Its buffer only feeds the halting payload.
    Terminal,
    /// The section has no malloc that is not transient and never accesses
    /// the free-pointer slot.
    Program,
    /// The section entry, which runs once, allocates it before anything
    /// moves the free pointer.
    ExactEntry,
    /// In the function's private static malloc words.
    PrivateStatic,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CodeLabel {
    Block {
        func: String,
        block: BlockId,
    },
    Func(String),
    Unit(String),
    /// An instruction of the emitted code, which no IR names.
    Inst,
}
