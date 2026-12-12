//! The record of the machine stage (`SectionLowering::machine_steps`): the
//! steps compose to the machine IR the code is emitted from, every snapshot
//! names each instruction once and keeps the instruction of each value, the
//! facts of a step name values of its input and hold of it, the record is the
//! same in every compilation, and recording it changes no byte. The record of
//! the passes of the EVM pipeline from the selection of a section's functions,
//! the memory legalization, the last passes of the IR pipeline and the
//! critical-edge split before machine lowering
//! (`SectionLowering::pre_machine_steps`) is seventy-one passes, which compose
//! to the IR machine lowering reads.

use std::{
    collections::{BTreeMap, BTreeSet},
    mem,
    ops::Range,
};

use dir_test::{Fixture, dir_test};
use rayon::ThreadPoolBuilder;
use sonatina_codegen::{
    EvmCompile, OptLevel,
    analysis::known_bits::KnownBitsQuery,
    isa::evm::LateCleanupProfile,
    object::{
        ObjectArtifact,
        lowering::{
            AvailSource, FuncSnap, GvnFacts, GvnOperand, GvnTerm, HoistReason, MachinePass,
            MachinePassKind, MachineSteps, SectionLowering, StepFacts, StepKind, StoreRemoval,
        },
    },
};
use sonatina_ir::{
    Function, Immediate, InstId, Type, U256, ValueId,
    inst::{BinaryInstKind, InstClassKind, UnaryInstKind, evm::EvmMstore8},
    module::FuncRef,
};
use sonatina_parser::parse_module;
use sonatina_verifier::{VerificationLevel, VerifierConfig, verify_module};

/// When a pass of `pre_machine_steps` runs: the passes that do not are in the
/// record all the same, without a step and without function behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum When {
    Always,
    /// At the profiles that clean up, which `-O0` does not.
    Cleaning,
    /// At `-O0` alone.
    Unoptimized,
    /// Where the specialization of constant references cloned a function.
    Specialized,
    /// Where the elimination of return lanes removed some.
    RetsRemoved,
    /// Where the reuse of terminal word buffers changed a function.
    PayloadsReused,
}

#[derive(Debug, Clone, Copy)]
struct PrePass {
    kind: MachinePassKind,
    /// The kinds of the steps it has, in order.
    steps: &'static [StepKind],
    when: When,
}

/// A pass of `PRE_PASSES`, with the steps it takes: those of the pass it is,
/// where it is a slot of a round of passes.
const fn pass(kind: MachinePassKind, when: When) -> PrePass {
    let steps: &[StepKind] = match kind {
        MachinePassKind::PruneFuncs | MachinePassKind::PostValidatePrune => &[],
        MachinePassKind::CfgCleanup => &[StepKind::CfgCleanup],
        MachinePassKind::BranchCanonicalize => &[StepKind::BranchCanonicalize],
        MachinePassKind::ScalarCanonicalize => &[StepKind::ScalarCanonicalize],
        MachinePassKind::KnownBitsSimplify => &[StepKind::KnownBitsSimplify],
        MachinePassKind::Sccp => &[
            StepKind::CfgCleanup,
            StepKind::SccpPrune,
            StepKind::SccpFold,
            StepKind::Adce,
        ],
        MachinePassKind::Gvn => &[StepKind::GvnPrune, StepKind::GvnRewrite],
        MachinePassKind::Licm => &[StepKind::Licm, StepKind::CfgCleanup],
        MachinePassKind::MemCleanup | MachinePassKind::DeadAllocaTrees => &[
            StepKind::DeadSlots,
            StepKind::MemAdce,
            StepKind::MemCfgCleanup,
        ],
        MachinePassKind::ConstrefSpecialize => &[StepKind::ConstrefSpecialize],
        MachinePassKind::ConstData => &[StepKind::ConstData],
        MachinePassKind::ObjectCombine => &[StepKind::ObjectCombine],
        MachinePassKind::ObjOutParam => &[StepKind::ObjOutParam],
        MachinePassKind::ObjByvalAbi => &[StepKind::ObjByvalAbi],
        MachinePassKind::ObjAbiElide => &[StepKind::ObjAbiElide],
        MachinePassKind::ObjLoadStore => &[StepKind::ObjLoadStore],
        MachinePassKind::ObjLower => &[StepKind::ObjLower],
        MachinePassKind::ExpandAbi => &[StepKind::ExpandAbi],
        MachinePassKind::EvmLegalize => &[StepKind::EvmLegalize],
        MachinePassKind::EvmLegalizeAdce => &[StepKind::EvmLegalizeAdce],
        MachinePassKind::EvmLegalizeCfgCleanup => &[StepKind::EvmLegalizeCfgCleanup],
        MachinePassKind::PostEvmLegalizeCfgCleanup => &[StepKind::PostEvmLegalizeCfgCleanup],
        MachinePassKind::AggregateCombine => &[StepKind::AggregateCombine],
        MachinePassKind::AggregateScalarize => &[StepKind::AggregateScalarize],
        MachinePassKind::UniformConstArg => &[StepKind::UniformConstArg],
        MachinePassKind::DeadArgElim => &[StepKind::DeadArgElim],
        MachinePassKind::ForwardedRetElim => &[StepKind::ForwardedRetElim],
        MachinePassKind::DeadRetElim => &[StepKind::DeadRetElim],
        MachinePassKind::LoadStore => &[StepKind::LoadStore],
        MachinePassKind::CheckedArithElim => &[StepKind::CheckedArithElim],
        MachinePassKind::MergeIndexChecks => &[StepKind::MergeIndexChecks],
        MachinePassKind::RangeBranchSimplify => &[StepKind::RangeBranchSimplify],
        MachinePassKind::LoopStrengthReduce => &[StepKind::LoopStrengthReduce],
        MachinePassKind::LegalizeEdgeSplit => &[StepKind::LegalizeEdgeSplit],
        MachinePassKind::MemLegalize => &[StepKind::MemLegalize],
        MachinePassKind::ReuseTerminalWordBuffers => &[StepKind::ReuseTerminalWordBuffers],
        MachinePassKind::FoldFresh => &[StepKind::FoldFresh],
        MachinePassKind::KeccakWords => &[StepKind::KeccakWords],
        MachinePassKind::PromoteMallocs => &[StepKind::PromoteMallocs],
        MachinePassKind::UnitErasure => &[StepKind::UnitErasure],
        MachinePassKind::EdgeSplit => &[StepKind::EdgeSplit],
        MachinePassKind::Adce
        | MachinePassKind::LowerSwitches
        | MachinePassKind::BranchConditions
        | MachinePassKind::CoalesceCopies
        | MachinePassKind::Inline
        | MachinePassKind::DeadFuncElim
        | MachinePassKind::PromoteObjectArgs
        | MachinePassKind::ObjectLoadStore
        | MachinePassKind::JumpThread
        | MachinePassKind::LoopRotate
        | MachinePassKind::LoopUnrollSmall
        | MachinePassKind::CodeSink
        | MachinePassKind::BitScan => panic!("not a pass of `pre_machine_steps`"),
    };
    PrePass { kind, steps, when }
}

use MachinePassKind as K;
use When::{Always, Cleaning, PayloadsReused, RetsRemoved, Specialized, Unoptimized};

/// The passes of `pre_machine_steps`, in the order they run.
const PRE_PASSES: [PrePass; 71] = [
    // The specialization of constant references, and what it leaves to clean.
    pass(K::ConstrefSpecialize, Cleaning),
    pass(K::DeadArgElim, Specialized),
    pass(K::PruneFuncs, Specialized),
    pass(K::Sccp, Specialized),
    pass(K::CfgCleanup, Specialized),
    pass(K::PruneFuncs, Specialized),
    pass(K::ConstData, Always),
    pass(K::ObjectCombine, Always),
    pass(K::ObjOutParam, Always),
    pass(K::ObjByvalAbi, Always),
    pass(K::ObjAbiElide, Always),
    pass(K::ObjLoadStore, Always),
    pass(K::ObjLower, Always),
    pass(K::ExpandAbi, Always),
    pass(K::PruneFuncs, Always),
    pass(K::EvmLegalize, Always),
    pass(K::EvmLegalizeAdce, Always),
    pass(K::EvmLegalizeCfgCleanup, Always),
    pass(K::PostEvmLegalizeCfgCleanup, Unoptimized),
    // The cleanup of the aggregates: two rounds of passes around the passes
    // over the signatures, and a last round.
    pass(K::CfgCleanup, Cleaning),
    pass(K::AggregateCombine, Cleaning),
    pass(K::AggregateScalarize, Cleaning),
    pass(K::CfgCleanup, Cleaning),
    pass(K::ScalarCanonicalize, Cleaning),
    pass(K::KnownBitsSimplify, Cleaning),
    pass(K::Sccp, Cleaning),
    pass(K::CfgCleanup, Cleaning),
    pass(K::UniformConstArg, Cleaning),
    pass(K::DeadArgElim, Cleaning),
    pass(K::ForwardedRetElim, Cleaning),
    pass(K::DeadRetElim, Cleaning),
    pass(K::DeadArgElim, RetsRemoved),
    pass(K::CfgCleanup, Cleaning),
    pass(K::BranchCanonicalize, Cleaning),
    pass(K::LoadStore, Cleaning),
    pass(K::ScalarCanonicalize, Cleaning),
    pass(K::KnownBitsSimplify, Cleaning),
    pass(K::Sccp, Cleaning),
    pass(K::BranchCanonicalize, Cleaning),
    pass(K::CfgCleanup, Cleaning),
    pass(K::PostValidatePrune, Always),
    pass(K::LegalizeEdgeSplit, Always),
    pass(K::MemLegalize, Always),
    pass(K::MemCleanup, Always),
    // The raw memory cleanup: two rounds of passes, the passes over the slots
    // of each function, and a round after the reuse of terminal word buffers.
    pass(K::CfgCleanup, Cleaning),
    pass(K::BranchCanonicalize, Cleaning),
    pass(K::ScalarCanonicalize, Cleaning),
    pass(K::Gvn, Cleaning),
    pass(K::Licm, Cleaning),
    pass(K::CfgCleanup, Cleaning),
    pass(K::BranchCanonicalize, Cleaning),
    pass(K::LoadStore, Cleaning),
    pass(K::CheckedArithElim, Cleaning),
    pass(K::MergeIndexChecks, Cleaning),
    pass(K::RangeBranchSimplify, Cleaning),
    pass(K::Sccp, Cleaning),
    pass(K::LoopStrengthReduce, Cleaning),
    pass(K::ScalarCanonicalize, Cleaning),
    pass(K::LoadStore, Cleaning),
    pass(K::Sccp, Cleaning),
    pass(K::BranchCanonicalize, Cleaning),
    pass(K::CfgCleanup, Cleaning),
    pass(K::DeadAllocaTrees, Cleaning),
    pass(K::ReuseTerminalWordBuffers, Cleaning),
    pass(K::Sccp, PayloadsReused),
    pass(K::LoadStore, PayloadsReused),
    pass(K::FoldFresh, Always),
    pass(K::KeccakWords, Always),
    pass(K::PromoteMallocs, Always),
    pass(K::UnitErasure, Always),
    pass(K::EdgeSplit, Always),
];

/// The passes of `pre_machine_steps` that were once one pass each, as ranges of
/// `PRE_PASSES` and the pass that stands for them where a test lists the
/// functions the passes list, in `changes`: the specialization of constant
/// references and the passes that follow it, the cleanup of the aggregates
/// and the raw memory cleanup.
const GROUPS: [(Range<usize>, MachinePassKind); 3] = [
    (
        CONSTREF.start..CONSTREF.end,
        MachinePassKind::ConstrefSpecialize,
    ),
    (AGGREGATE.start..AGGREGATE.end, AGGREGATE_CLEANUP),
    (RAW.start..RAW.end, RAW_MEMORY_CLEANUP),
];
/// The places of the groups in `PRE_PASSES`.
const CONSTREF: Range<usize> = 0..6;
const AGGREGATE: Range<usize> = 19..40;
const RAW: Range<usize> = 44..66;
const AGGREGATE_CLEANUP: MachinePassKind = MachinePassKind::AggregateCombine;
const RAW_MEMORY_CLEANUP: MachinePassKind = MachinePassKind::DeadAllocaTrees;

/// The passes that read the function behavior of the module.
fn reads_behavior(kind: MachinePassKind) -> bool {
    matches!(
        kind,
        MachinePassKind::CfgCleanup
            | MachinePassKind::ScalarCanonicalize
            | MachinePassKind::Sccp
            | MachinePassKind::Gvn
            | MachinePassKind::Adce
            | MachinePassKind::EvmLegalizeCfgCleanup
            | MachinePassKind::PostEvmLegalizeCfgCleanup
            | MachinePassKind::MemCleanup
            | MachinePassKind::DeadAllocaTrees
            | MachinePassKind::DeadArgElim
            | MachinePassKind::Licm
            | MachinePassKind::LoadStore
    )
}

fn compile(source: &str, opt: OptLevel, record: bool) -> Option<Vec<ObjectArtifact>> {
    EvmCompile::new(parse_module(source).expect("fixture parses").module)
        .with_profile(opt.profile())
        .with_lowering_record(record)
        .compile()
        .ok()
}

/// The text of each function of a module's text, by name.
fn func_texts(module: &str) -> BTreeMap<&str, String> {
    let mut funcs = BTreeMap::new();
    let mut current: Option<(&str, String)> = None;
    for line in module.split_inclusive('\n') {
        if line.starts_with("func ") {
            let name = line.split_once('%').unwrap().1.split('(').next().unwrap();
            current = Some((name, String::new()));
        }
        if let Some((name, text)) = &mut current {
            text.push_str(line);
            if line == "}\n" {
                funcs.insert(*name, std::mem::take(text));
                current = None;
            }
        }
    }
    funcs
}

/// The instruction lines of each block of a function's text, with the block.
fn block_lines(text: &str) -> Vec<(u32, Vec<&str>)> {
    let mut blocks: Vec<(u32, Vec<&str>)> = Vec::new();
    for line in text.lines() {
        if let Some(block) = line
            .strip_prefix("    block")
            .and_then(|rest| rest.strip_suffix(':'))
        {
            blocks.push((block.parse().unwrap(), Vec::new()));
        } else if let Some(inst) = line.strip_prefix("        ") {
            blocks.last_mut().unwrap().1.push(inst);
        }
    }
    blocks
}

/// The values an instruction line defines.
fn defined_values(line: &str) -> Vec<u32> {
    let defs = match line.split_once(" = ") {
        Some((defs, _)) if defs.starts_with('v') || defs.starts_with("(v") => defs,
        _ => return Vec::new(),
    };
    defs.trim_matches(|c| c == '(' || c == ')')
        .split(", ")
        .map(|def| def[1..].split('.').next().unwrap().parse().unwrap())
        .collect()
}

/// Each snapshot has one instruction id per instruction line and names no
/// instruction twice, and every value of the function is defined by one
/// instruction in all of them (`defs`).
fn check_snap(snap: &FuncSnap, defs: &mut BTreeMap<u32, u32>) {
    let blocks = block_lines(&snap.text);
    assert_eq!(blocks.len(), snap.insts.len(), "{}: blocks", snap.func);
    let mut seen = BTreeMap::new();
    for ((block, lines), insts) in blocks.iter().zip(&snap.insts) {
        assert_eq!(
            lines.len(),
            insts.len(),
            "{}: block{block} has {} lines and {} instructions",
            snap.func,
            lines.len(),
            insts.len()
        );
        for (line, inst) in lines.iter().zip(insts) {
            let inst = inst.as_u32();
            assert!(
                seen.insert(inst, *line).is_none(),
                "{}: inst {inst} is printed twice",
                snap.func
            );
            for value in defined_values(line) {
                let def = *defs.entry(value).or_insert(inst);
                assert_eq!(
                    def, inst,
                    "{}: v{value} is defined by inst {def} and by inst {inst}",
                    snap.func
                );
            }
        }
    }
}

/// The arguments of a function's text and the values its instruction lines
/// define.
fn func_values(text: &str) -> BTreeSet<u32> {
    let header = text.lines().next().unwrap();
    let args = header.split_once('(').unwrap().1.split(')').next().unwrap();
    // An argument's type may hold spaces, as `*[i256; 8]` does.
    let args = args
        .split(", ")
        .filter_map(|arg| arg.strip_prefix('v')?.split('.').next()?.parse().ok());
    block_lines(text)
        .iter()
        .flat_map(|(_, lines)| lines.iter().flat_map(|line| defined_values(line)))
        .chain(args)
        .collect()
}

/// The number of destinations of each block's terminator in a function's
/// text.
fn block_dests(text: &str) -> BTreeMap<u32, u32> {
    block_lines(text)
        .iter()
        .map(|(block, lines)| {
            let term = lines.last().unwrap();
            let dests = term
                .split([' ', ';', ')'])
                .filter(|word| word.starts_with("block"));
            (*block, dests.count() as u32)
        })
        .collect()
}

/// Every value a `GvnRewrite` step removes was replaced by the facts' account: by the
/// representative of its class, or by a phi the step inserted.
fn check_gvn_replaced(input: &FuncSnap, output: &FuncSnap, facts: &StepFacts) {
    let name = input.func.as_str();
    let gvn = facts.gvn.as_ref().expect("a rewrite lists the GVN facts");
    let replaced: BTreeSet<_> = gvn
        .class
        .iter()
        .map(|(value, _)| value)
        .chain(gvn.value_phis.iter().map(|(value, _)| value))
        .map(|value| value.as_u32())
        .collect();
    let kept = func_values(&output.text);
    for value in func_values(&input.text).difference(&kept) {
        assert!(
            replaced.contains(value),
            "{name}: GVN removes v{value}, which neither `class` nor `value_phis` lists"
        );
    }
}

/// The instructions of block `block` in the text of `snap`.
fn block_insts(snap: &FuncSnap, block: u32) -> Option<&[InstId]> {
    let at = block_lines(&snap.text)
        .iter()
        .position(|(id, _)| *id == block)?;
    Some(&snap.insts[at])
}

/// The facts of a step name values, edges and instructions of its input,
/// or for value phis of its output, and its known bits are no more than the
/// analysis finds of the input, parsed in the section's machine IR
/// (`machine`) in place of the function's final text (`last`).
fn check_facts(input: &FuncSnap, output: &FuncSnap, facts: &StepFacts, machine: &str, last: &str) {
    let name = input.func.as_str();
    let values = func_values(&input.text);
    let gvn = facts.gvn.iter();
    let operands = gvn
        .clone()
        .flat_map(|gvn| {
            let preds = gvn.preds.iter().flat_map(|(_, _, lhs, rhs)| [lhs, rhs]);
            gvn.class.iter().map(|(_, rep)| rep).chain(preds)
        })
        .filter_map(|operand| match operand {
            GvnOperand::Value(value) => Some(value),
            GvnOperand::Imm(_) => None,
        });
    let classes = gvn
        .clone()
        .flat_map(|gvn| gvn.class.iter().map(|(value, _)| value));
    for value in operands.chain(classes) {
        assert!(
            values.contains(&value.as_u32()),
            "{name}: a GVN fact of v{} not in the step input",
            value.as_u32()
        );
    }
    let output_blocks = block_lines(&output.text);
    let insts: BTreeSet<_> = input.insts.iter().flatten().collect();
    for inserted in gvn.clone().flat_map(|gvn| &gvn.phis) {
        let phi = format!("v{}.", inserted.phi.as_u32());
        assert!(
            output_blocks
                .iter()
                .any(|(id, lines)| *id == inserted.block.0
                    && lines
                        .iter()
                        .any(|line| line.starts_with(&phi) && line.contains(" = phi "))),
            "{name}: no inserted phi {phi} in block{}",
            inserted.block.0
        );
        let mut terms: Vec<_> = inserted.term.iter().collect();
        while let Some(term) = terms.pop() {
            match term {
                GvnTerm::Value(value) => assert!(values.contains(&value.as_u32())),
                GvnTerm::Imm(_) => {}
                GvnTerm::Inst { inst, args } => {
                    assert!(insts.contains(inst));
                    terms.extend(args);
                }
            }
        }
    }
    for &(value, phi) in gvn.clone().flat_map(|gvn| &gvn.value_phis) {
        assert!(values.contains(&value.as_u32()));
        assert!(
            gvn.clone()
                .any(|gvn| gvn.phis.iter().any(|inserted| inserted.phi == phi))
        );
    }
    let demanded = facts.demanded_bits.iter().flatten();
    let consts = facts.sccp.iter().flat_map(|sccp| &sccp.consts);
    for value in facts
        .known_bits
        .iter()
        .map(|(value, ..)| value)
        .chain(demanded.map(|(value, _)| value))
        .chain(consts.map(|(value, _)| value))
    {
        assert!(
            values.contains(&value.as_u32()),
            "{name}: a fact of v{} not defined in the step input",
            value.as_u32()
        );
    }
    let dests = block_dests(&input.text);
    if let Some(ranges) = &facts.ranges {
        let mut entry_values = ranges
            .entry
            .iter()
            .flat_map(|(_, env)| env.iter().map(|range| range.value));
        assert!(
            entry_values.all(|value| values.contains(&value.as_u32())),
            "{name}: a range fact of a value not in the step input"
        );
        let blocks: BTreeSet<_> = ranges
            .unreachable
            .iter()
            .chain(ranges.entry.iter().map(|(block, _)| block))
            .map(|block| block.0)
            .collect();
        assert!(
            blocks.iter().eq(dests.keys()),
            "{name}: range facts are not of the blocks of the step input"
        );
        let insts: BTreeSet<_> = input.insts.iter().flatten().collect();
        assert!(ranges.guarded_subs.iter().all(|inst| insts.contains(inst)));
        assert!(
            ranges.induction_starts.iter().all(
                |(iv, start)| values.contains(&iv.as_u32()) && values.contains(&start.as_u32())
            ),
            "{name}: an induction start of a value not in the step input"
        );
    }
    // The statements `Licm` moved are in the preheader after the step, and in
    // the block listed, or the preheader an inner loop's hoist moved them to
    // before it, in the step input.
    let mut moved_to = BTreeMap::new();
    for hoist in &facts.hoists {
        let (header, preheader) = (hoist.header.0, hoist.preheader.0);
        assert!(dests.contains_key(&header), "{name}: no block{header}");
        assert_eq!(
            hoist.created,
            !dests.contains_key(&preheader),
            "{name}: block{preheader}"
        );
        assert!(!hoist.hoisted.is_empty(), "{name}: an empty hoist");
        let after = block_insts(output, preheader).expect("the preheader of the step output");
        for hoisted in &hoist.hoisted {
            assert!(
                insts.contains(&hoisted.inst) && after.contains(&hoisted.inst),
                "{name}: hoisted {:?} is not in block{preheader}",
                hoisted.inst
            );
            match moved_to.insert(hoisted.inst, preheader) {
                None => assert!(
                    block_insts(input, hoisted.from.0)
                        .is_some_and(|before| before.contains(&hoisted.inst)),
                    "{name}: {:?} was not in block{}",
                    hoisted.inst,
                    hoisted.from.0
                ),
                Some(before) => assert_eq!(before, hoisted.from.0, "{name}: {:?}", hoisted.inst),
            }
        }
    }
    // What `LoadStore` removed: the instructions the step output lacks, which the step input has,
    // and the values and accesses that justify it are of the input.
    if let Some(load_store) = &facts.load_store {
        let input_insts: BTreeSet<InstId> = input.insts.iter().flatten().copied().collect();
        let output_insts: BTreeSet<InstId> = output.insts.iter().flatten().copied().collect();
        let loads = load_store.forwarded.iter().map(|forwarded| forwarded.load);
        let stores = load_store.removed_stores.iter().map(|removed| removed.inst);
        let removed: BTreeSet<_> = loads
            .chain(stores)
            .chain(load_store.dead_mallocs.iter().copied())
            .collect();
        let gone: BTreeSet<_> = input_insts.difference(&output_insts).copied().collect();
        assert_eq!(removed, gone, "{name}");
        let sources = load_store
            .forwarded
            .iter()
            .map(|forwarded| (forwarded.value, forwarded.source))
            .chain(
                load_store
                    .removed_stores
                    .iter()
                    .filter_map(|removed| match removed.why {
                        StoreRemoval::Redundant { value, source } => Some((value, source)),
                        StoreRemoval::Dead => None,
                    }),
            );
        for (value, source) in sources {
            if let GvnOperand::Value(value) = value {
                assert!(
                    values.contains(&value.as_u32()),
                    "{name}: v{}",
                    value.as_u32()
                );
            }
            if let AvailSource::Store(inst) | AvailSource::Load(inst) = source {
                assert!(input_insts.contains(&inst), "{name}: {inst:?}");
            }
        }
    }
    // The recurrences `LoopStrengthReduce` made: a phi of the loop's header in the step output
    // that takes the address of the first iteration from the preheader and its sum with the step
    // from the latch, which the memory accesses of the family read, or read an offset of.
    let out_blocks = block_lines(&output.text);
    let out_lines: Vec<_> = out_blocks.iter().flat_map(|(_, lines)| lines).collect();
    let mut made = BTreeSet::new();
    for family in &facts.strength {
        let (header, latch, preheader) = (family.header.0, family.latch.0, family.preheader.0);
        assert!(
            dests.contains_key(&header) && dests.contains_key(&latch),
            "{name}"
        );
        let (phi, init, step) = (family.phi, family.init_addr, family.step_value);
        let incoming = format!(
            "(v{} block{preheader}) (v{} block{latch})",
            init.as_u32(),
            step.as_u32()
        );
        let in_header = out_blocks.iter().filter(|(block, _)| *block == header);
        assert!(
            in_header.flat_map(|(_, lines)| lines).any(|line| {
                line.starts_with(&format!("v{}.", phi.as_u32())) && line.contains(&incoming)
            }),
            "{name}: no recurrence phi v{} in block{header}",
            phi.as_u32()
        );
        let sum = out_lines
            .iter()
            .find(|line| line.starts_with(&format!("v{}.", step.as_u32())));
        assert!(
            sum.is_some_and(|line| line.contains(&format!(" v{} ", phi.as_u32()))),
            "{name}: v{} is not the sum of v{}",
            step.as_u32(),
            phi.as_u32()
        );
        assert_eq!(
            family.step_bytes,
            family.coeff_bytes * family.step,
            "{name}: v{}",
            phi.as_u32()
        );
        // A value of the step input, or of a recurrence the step made before.
        let known = |value: ValueId| values.contains(&value.as_u32()) || made.contains(&value);
        assert!(known(family.iv), "{name}: v{}", family.iv.as_u32());
        for operand in [Some(&family.init), family.base.as_ref()]
            .into_iter()
            .flatten()
        {
            if let GvnOperand::Value(value) = operand {
                assert!(known(*value), "{name}: v{}", value.as_u32());
            }
        }
        for user in &family.users {
            assert!(insts.contains(&user.inst) && known(user.old_addr), "{name}");
            let line = out_blocks
                .iter()
                .zip(&output.insts)
                .flat_map(|((_, lines), insts)| lines.iter().zip(insts))
                .find(|(_, inst)| **inst == user.inst)
                .map(|(line, _)| *line)
                .expect("a user of the output");
            let phi = format!("v{}", phi.as_u32());
            let words = |text: &str| {
                text.split([' ', ';'])
                    .map(str::to_owned)
                    .collect::<Vec<_>>()
            };
            // The address is the phi, or the phi plus or minus the offset.
            let reads = words(line).contains(&phi)
                || words(line).iter().any(|word| {
                    let def = out_lines
                        .iter()
                        .find(|def| def.starts_with(&format!("{word}.")));
                    def.is_some_and(|def| {
                        def.contains(&format!(" = add {phi} "))
                            || def.contains(&format!(" = sub {phi} "))
                    })
                });
            assert!(reads, "{name}: {line} does not read {phi}");
            assert_eq!(
                user.offset_bytes == 0,
                words(line).contains(&phi),
                "{name}: {line}"
            );
        }
        made.insert(phi);
    }
    let gvn_edges = gvn.flat_map(|gvn| {
        let preds = gvn.preds.iter().map(|&(block, slot, ..)| (block, slot));
        gvn.dead_edges.iter().copied().chain(preds)
    });
    let sccp_edges = facts
        .sccp
        .iter()
        .flat_map(|sccp| sccp.dead_edges.iter().copied());
    for (block, slot) in sccp_edges.chain(gvn_edges) {
        assert!(
            dests.get(&block.0).is_some_and(|&dests| slot < dests),
            "{name}: an edge from slot {slot} of block{}, which the step input lacks",
            block.0
        );
    }
    for finite in &facts.finite_loops {
        let blocks = block_lines(&input.text);
        let header = blocks.iter().find(|(block, _)| *block == finite.header.0);
        let iv = format!("v{}.", finite.iv.as_u32());
        assert!(
            header.is_some_and(|(_, lines)| lines
                .iter()
                .any(|line| line.starts_with(&iv) && line.contains(" = phi "))),
            "{name}: v{} is not a phi of block{}",
            finite.iv.as_u32(),
            finite.header.0
        );
        assert!(values.contains(&finite.step.as_u32()));
        // The round removed the loop: its back edge is gone from the output.
        let header = format!("block{}", finite.header.0);
        let kept = block_lines(&output.text).into_iter().any(|(block, lines)| {
            block == finite.latch.0
                && lines
                    .last()
                    .is_some_and(|term| term.split([' ', ';', ')']).any(|word| word == header))
        });
        assert!(!kept, "{name}: a listed loop keeps its back edge");
        for block in [finite.latch, finite.exit] {
            assert!(dests.contains_key(&block.0), "{name}: no block{}", block.0);
        }
    }
    if facts.known_bits.is_empty() && facts.demanded_bits.is_none() {
        return;
    }
    let parsed = parse_module(&machine.replace(last, &input.text)).expect("a step input parses");
    let func = parsed
        .module
        .funcs()
        .into_iter()
        .find(|&func| parsed.module.ctx.func_sig(func, |sig| sig.name() == name))
        .unwrap();
    let parsed_value = |value: ValueId| {
        parsed
            .debug
            .value(func, &format!("v{}", value.as_u32()))
            .unwrap()
    };
    parsed.module.func_store.view(func, |function| {
        if let Some(demanded) = &facts.demanded_bits {
            let demanded = demanded
                .iter()
                .map(|&(value, bits)| (parsed_value(value), bits))
                .collect();
            check_demanded(name, function, &demanded);
        }
        let known = KnownBitsQuery::new(function);
        for &(value, known_zero, known_one) in &facts.known_bits {
            let bits = known.for_value(function, parsed_value(value));
            assert!(
                bits.known_zero & known_zero == known_zero
                    && bits.known_one & known_one == known_one,
                "{name}: v{} is claimed {known_zero:#x}/{known_one:#x}, analysis finds {:#x}/{:#x}",
                value.as_u32(),
                bits.known_zero,
                bits.known_one
            );
        }
    });
}

/// The bits of operand `index` of `inst` its result needs when uses read
/// `demand` of the result, on `i256`.
fn operand_demand(function: &Function, inst: InstId, index: usize, demand: U256) -> U256 {
    let args = function.dfg.inst(inst).collect_values();
    let count = function.dfg.value_imm(args[0]);
    let count = count
        .map(|count| count.as_i256().to_u256())
        .filter(|_| index == 1);
    match (function.dfg.inst(inst).kind(), count) {
        (InstClassKind::Unary(UnaryInstKind::Not), _)
        | (
            InstClassKind::Binary(BinaryInstKind::And | BinaryInstKind::Or | BinaryInstKind::Xor),
            _,
        ) => demand,
        (InstClassKind::Binary(BinaryInstKind::Shl), Some(count)) if count < U256::from(256) => {
            demand >> count.as_usize()
        }
        (InstClassKind::Binary(BinaryInstKind::Shr), Some(count)) if count < U256::from(256) => {
            demand << count.as_usize()
        }
        (InstClassKind::Binary(BinaryInstKind::Shl | BinaryInstKind::Shr), Some(_)) => U256::zero(),
        (InstClassKind::Binary(BinaryInstKind::Sar), Some(count)) => {
            // The top `count` bits of the result copy the sign bit.
            let (shifted, fill) = match count.min(U256::from(256)).as_usize() {
                256 => (U256::zero(), U256::MAX),
                count => (demand << count, !(U256::MAX >> count)),
            };
            let sign = if demand & fill == U256::zero() {
                U256::zero()
            } else {
                U256::one() << 255
            };
            shifted | sign
        }
        (InstClassKind::Binary(BinaryInstKind::EvmSignExtend), Some(byte))
            if byte < U256::from(31) =>
        {
            let width = (byte.as_usize() + 1) * 8;
            let low = (U256::one() << width) - 1;
            let sign = if demand & !low == U256::zero() {
                U256::zero()
            } else {
                U256::one() << (width - 1)
            };
            (demand & low) | sign
        }
        (InstClassKind::Binary(BinaryInstKind::EvmSignExtend), Some(_)) => demand,
        _ => U256::MAX,
    }
}

/// The demanded bits of a step, missing ones none, are a post-fixpoint of
/// the backward demanded-bits condition on its input `function`: an
/// instruction used outside values demands all of its operands (`mstore8`
/// only the low byte of its value), a pure one of `i256` values what its
/// result needs of each operand, and a phi its result's demand of each
/// incoming value. A narrow value has no more bits than its type.
fn check_demanded(name: &str, function: &Function, demanded: &BTreeMap<ValueId, U256>) {
    let of = |value| demanded.get(&value).copied().unwrap_or_default();
    let needs = |inst: InstId, value: ValueId, need: U256| {
        // The bits demanded bits can name: those of the type, none for a value that is not an integer.
        let mask = match function.dfg.value_ty(value) {
            Type::I1 => U256::one(),
            Type::I8 => U256::from(u8::MAX),
            Type::I16 => U256::from(u16::MAX),
            Type::I32 => U256::from(u32::MAX),
            Type::I64 => U256::from(u64::MAX),
            Type::I128 => U256::from(u128::MAX),
            Type::I256 => U256::MAX,
            _ => U256::zero(),
        };
        let need = need & mask;
        assert!(
            function.dfg.value_is_imm(value) || of(value) & need == need,
            "{name}: inst {} needs {need:#x} of v{}, claimed {:#x}",
            inst.as_u32(),
            value.as_u32(),
            of(value)
        );
    };
    for block in function.layout.iter_block() {
        for inst in function.layout.iter_inst(block) {
            let args = function.dfg.inst(inst).collect_values();
            let results = function.dfg.inst_results(inst);
            if let Some(phi) = function.dfg.cast_phi(inst) {
                for &(incoming, _) in phi.args() {
                    needs(inst, incoming, of(results[0]));
                }
            } else if function.dfg.branch_info(inst).is_some()
                || function.dfg.inst(inst).kind() == InstClassKind::Opaque
                || !function.dfg.can_drop_if_unused(inst)
            {
                let mstore8 = function.dfg.downcast::<&EvmMstore8>(inst).is_some();
                for (index, &arg) in args.iter().enumerate() {
                    // Operand 1 of `mstore8` is the value.
                    let byte = mstore8 && index == 1;
                    needs(inst, arg, if byte { U256::from(255) } else { U256::MAX });
                }
            } else if results
                .iter()
                .chain(&args)
                .all(|&value| function.dfg.value_ty(value) == Type::I256)
            {
                // The rules of `operand_demand` are those of `i256`.
                for (result_index, &result) in results.iter().enumerate() {
                    let demand = of(result);
                    if demand.is_zero() {
                        continue;
                    }
                    for (index, &arg) in args.iter().enumerate() {
                        let need = if result_index == 0 {
                            operand_demand(function, inst, index, demand)
                        } else {
                            U256::MAX
                        };
                        needs(inst, arg, need);
                    }
                }
            }
        }
    }
}

/// Composing `lowered` with `steps`, the functions the passes drop and add
/// and their steps, gives the functions of the module text `ir`, and the
/// declarations of the record, changed by the passes that say so, are what
/// `ir` begins with. Every snapshot passes `check_snap`, the facts of each
/// step pass `check_facts`, and the passes that read function behavior list it
/// for every function of the section. A record without declarations has
/// passes that drop and add no function.
fn check_steps(steps: &MachineSteps, ir: &str) {
    let mut current: BTreeMap<_, _> = steps
        .lowered
        .iter()
        .map(|snap| (snap.func.as_str(), snap))
        .collect();
    let mut defs: BTreeMap<_, BTreeMap<_, _>> = BTreeMap::new();
    for snap in &steps.lowered {
        check_snap(snap, defs.entry(snap.func.as_str()).or_default());
    }
    let machine = func_texts(ir);
    let mut decls = steps.decls.as_deref();
    if let Some(decls) = decls {
        assert!(decls.starts_with("target = "), "{decls}");
    }
    for pass in &steps.passes {
        // A pass lists the function behavior it reads, if it runs.
        assert!(
            pass.func_behavior.is_none() || reads_behavior(pass.kind),
            "{:?}",
            pass.kind
        );
        match (&pass.decls, decls) {
            (Some(new), Some(old)) => {
                assert_ne!(
                    new, old,
                    "{:?}: the declarations are listed unchanged",
                    pass.kind
                );
                decls = Some(new);
            }
            (None, _) => {}
            (Some(_), None) => panic!("{:?}: declarations in a record without", pass.kind),
        }
        assert!(
            steps.decls.is_some() || (pass.added.is_empty() && pass.removed.is_empty()),
            "{:?}: the functions of a record without declarations change",
            pass.kind
        );
        if let Some(summaries) = &pass.func_behavior {
            let listed: BTreeSet<_> = summaries
                .iter()
                .map(|summary| summary.func.as_str())
                .collect();
            assert!(current.keys().all(|name| listed.contains(name)));
            assert!(
                summaries
                    .iter()
                    .all(|summary| !(summary.noreturn && summary.will_return))
            );
        }
        for name in &pass.removed {
            assert!(
                current.remove(name.as_str()).is_some(),
                "{:?}: drops {name}, which the section has not",
                pass.kind
            );
        }
        for step in &pass.steps {
            assert!(!step.funcs.is_empty(), "{:?}: an empty step", pass.kind);
            for func in &step.funcs {
                let name = func.out.func.as_str();
                let input = current.get_mut(name).expect("a function of the section");
                // A step that only renumbers instructions is a change too.
                assert_ne!(
                    **input, func.out,
                    "{name}: {:?} lists it unchanged",
                    step.kind
                );
                // A function a later pass drops is not in `ir`.
                let last = machine.get(name).map_or("", String::as_str);
                check_facts(input, &func.out, &func.facts, ir, last);
                if step.kind == StepKind::GvnRewrite {
                    check_gvn_replaced(input, &func.out, &func.facts);
                }
                *input = &func.out;
                check_snap(&func.out, defs.get_mut(name).unwrap());
            }
        }
        for snap in &pass.added {
            check_snap(snap, defs.entry(snap.func.as_str()).or_default());
            assert!(
                current.insert(snap.func.as_str(), snap).is_none(),
                "{:?}: adds {}, which the section has",
                pass.kind,
                snap.func
            );
        }
    }
    if let Some(decls) = decls {
        assert!(
            ir.starts_with(decls),
            "the declarations of the steps: {decls}"
        );
    }
    assert_eq!(
        current.keys().collect::<Vec<_>>(),
        machine.keys().collect::<Vec<_>>()
    );
    for (name, snap) in current {
        assert_eq!(snap.text, machine[name], "{name}: the composed steps");
    }
}

/// The steps before and in the machine stage of each section of `artifacts`.
fn step_records(artifacts: &[ObjectArtifact]) -> Vec<(&MachineSteps, &MachineSteps)> {
    artifacts
        .iter()
        .flat_map(|artifact| artifact.sections.values())
        .map(|section| {
            let lowering = section.lowering.as_ref().unwrap();
            (&lowering.pre_machine_steps, &lowering.machine_steps)
        })
        .collect()
}

/// Whether the pass `at` of `PRE_PASSES` ran in the compilation `lowering` is
/// of.
fn ran(lowering: &SectionLowering, at: usize) -> bool {
    let steps = &lowering.pre_machine_steps;
    let cleaning = steps.profile != LateCleanupProfile::Off;
    let changed = |kinds: &[MachinePassKind]| {
        steps
            .passes
            .iter()
            .any(|pass| kinds.contains(&pass.kind) && !pass.steps.is_empty())
    };
    match PRE_PASSES[at].when {
        Always => true,
        Cleaning => cleaning,
        Unoptimized => !cleaning,
        Specialized => {
            let first = &steps.passes[0];
            cleaning && !(first.steps.is_empty() && first.added.is_empty())
        }
        RetsRemoved => {
            cleaning
                && changed(&[
                    MachinePassKind::ForwardedRetElim,
                    MachinePassKind::DeadRetElim,
                ])
        }
        PayloadsReused => cleaning && changed(&[MachinePassKind::ReuseTerminalWordBuffers]),
    }
}

/// The steps of `machine_steps` and `pre_machine_steps` compose to the
/// machine IR and to the source IR. `pre_machine_steps` is the passes of
/// `PRE_PASSES`, each of the steps that pass takes and of the function behavior
/// it reads where it runs, and `machine_steps` has no pass or step of them but
/// `EdgeSplit`.
fn check_lowering(lowering: &SectionLowering) {
    check_steps(&lowering.machine_steps, &lowering.machine_ir);
    check_steps(&lowering.pre_machine_steps, &lowering.source_ir);
    assert!(lowering.machine_steps.decls.is_none());
    assert!(lowering.pre_machine_steps.decls.is_some());
    let passes = &lowering.pre_machine_steps.passes;
    assert_eq!(
        passes.iter().map(|pass| pass.kind).collect::<Vec<_>>(),
        PRE_PASSES.map(|pass| pass.kind)
    );
    for (at, (pass, expected)) in passes.iter().zip(PRE_PASSES).enumerate() {
        let ran = ran(lowering, at);
        assert_eq!(
            pass.func_behavior.is_some(),
            reads_behavior(pass.kind) && ran,
            "{at} {:?}",
            pass.kind
        );
        assert!(ran || (pass.steps.is_empty() && pass.added.is_empty() && pass.removed.is_empty()));
        // The dead code eliminations and the passes that run rounds take a step for each.
        let rounds = matches!(
            pass.kind,
            MachinePassKind::MemCleanup
                | MachinePassKind::DeadAllocaTrees
                | MachinePassKind::EvmLegalizeAdce
                | MachinePassKind::ScalarCanonicalize
                | MachinePassKind::KnownBitsSimplify
                | MachinePassKind::Sccp
                | MachinePassKind::Gvn
                | MachinePassKind::Licm
        );
        assert!(pass.steps.len() <= 1 || rounds, "{at} {:?}", pass.kind);
        assert!(!expected.steps.is_empty() || pass.steps.is_empty());
        assert!(!expected.steps.is_empty() || pass.added.is_empty());
        for step in &pass.steps {
            assert!(expected.steps.contains(&step.kind), "{at} {:?}", pass.kind);
            // The steps of the machine kinds have the facts they have in `machine_steps`,
            // and the dead code eliminations the loops they prove finite.
            let dead_code = matches!(step.kind, StepKind::MemAdce | StepKind::EvmLegalizeAdce);
            let machine = matches!(
                step.kind,
                StepKind::KnownBitsSimplify
                    | StepKind::SccpPrune
                    | StepKind::SccpFold
                    | StepKind::Adce
                    | StepKind::GvnPrune
                    | StepKind::GvnRewrite
            );
            for func in &step.funcs {
                let mut facts = StepFacts {
                    finite_loops: Vec::new(),
                    ..func.facts.clone()
                };
                // A decided branch rests on the ranges of the function.
                if step.kind == StepKind::RangeBranchSimplify {
                    assert!(facts.ranges.take().is_some(), "{at} {:?}", step.kind);
                }
                // A hoisted statement is listed with its loop.
                if step.kind == StepKind::Licm {
                    assert!(
                        !mem::take(&mut facts.hoists).is_empty(),
                        "{at} {:?}",
                        step.kind
                    );
                }
                // What the memory cleanup removed is listed.
                if step.kind == StepKind::LoadStore {
                    assert!(facts.load_store.take().is_some(), "{at} {:?}", step.kind);
                }
                // An address that became a recurrence is listed with it.
                if step.kind == StepKind::LoopStrengthReduce {
                    assert!(
                        !mem::take(&mut facts.strength).is_empty(),
                        "{at} {:?}",
                        step.kind
                    );
                }
                assert!(
                    machine || facts == StepFacts::default(),
                    "{at} {:?}",
                    step.kind
                );
                assert!(
                    dead_code || machine || func.facts.finite_loops.is_empty(),
                    "{at} {:?}",
                    step.kind
                );
            }
        }
    }
    for pass in &lowering.machine_steps.passes {
        assert!(
            matches!(
                pass.kind,
                K::CfgCleanup
                    | K::BranchCanonicalize
                    | K::ScalarCanonicalize
                    | K::KnownBitsSimplify
                    | K::Sccp
                    | K::Gvn
                    | K::Adce
                    | K::LowerSwitches
                    | K::BranchConditions
                    | K::CoalesceCopies
                    | K::EdgeSplit
            ),
            "{:?} is a pass of the machine stage",
            pass.kind
        );
        for step in &pass.steps {
            assert!(
                matches!(
                    step.kind,
                    StepKind::CfgCleanup
                        | StepKind::BranchCanonicalize
                        | StepKind::ScalarCanonicalize
                        | StepKind::KnownBitsSimplify
                        | StepKind::SccpPrune
                        | StepKind::SccpFold
                        | StepKind::Adce
                        | StepKind::GvnPrune
                        | StepKind::GvnRewrite
                        | StepKind::LowerSwitches
                        | StepKind::BranchConditions
                        | StepKind::CoalesceCopies
                        | StepKind::EdgeSplit
                ),
                "{:?} is a step of the machine stage",
                step.kind
            );
        }
    }
    for pass in &lowering.machine_steps.passes {
        assert_eq!(
            pass.func_behavior.is_some(),
            reads_behavior(pass.kind),
            "{:?}",
            pass.kind
        );
    }
}

#[dir_test(dir: "$CARGO_MANIFEST_DIR/test_files/evm", glob: "*.sntn")]
fn machine_steps_compose_to_the_machine_ir(fixture: Fixture<&str>) {
    let source = fixture.content();
    if !source.contains("\nobject ") {
        return;
    }
    let one_thread = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    for opt in [OptLevel::O0, OptLevel::O1, OptLevel::Os, OptLevel::O2] {
        let Some(plain) = compile(source, opt, false) else {
            assert!(compile(source, opt, true).is_none());
            continue;
        };
        let recorded = compile(source, opt, true).expect("fixture compiles");
        for (plain, recorded) in plain.iter().zip(&recorded) {
            for ((name, plain), (_, recorded)) in plain.sections.iter().zip(&recorded.sections) {
                assert_eq!(plain.bytes, recorded.bytes, "{name:?} at {opt:?}");
                check_lowering(recorded.lowering.as_ref().unwrap());
            }
        }
        let again = one_thread
            .install(|| compile(source, opt, true))
            .expect("fixture compiles");
        assert_eq!(
            step_records(&recorded),
            step_records(&again),
            "{opt:?}: the record differs between compilations"
        );
    }
}

/// The lowering of the one section of `source`, compiled with the record, whose
/// bytes are those of the compilation without it.
fn recorded_lowering(source: &str, opt: OptLevel) -> SectionLowering {
    let (_, lowering) = recorded_lowerings(source, opt).remove(0);
    lowering
}

/// The lowering of the section `name` of `source`, as `recorded_lowering`.
fn recorded_section(source: &str, opt: OptLevel, name: &str) -> SectionLowering {
    recorded_lowerings(source, opt)
        .into_iter()
        .find(|(section, _)| section == name)
        .unwrap()
        .1
}

/// The lowering of each section of `source`, by name, as `recorded_lowering`.
fn recorded_lowerings(source: &str, opt: OptLevel) -> Vec<(String, SectionLowering)> {
    let plain = compile(source, opt, false).expect("fixture compiles");
    let recorded = compile(source, opt, true).expect("fixture compiles");
    recorded[0]
        .sections
        .iter()
        .map(|(name, section)| {
            assert_eq!(plain[0].sections[name].bytes, section.bytes, "{opt:?}");
            let lowering = section.lowering.clone().unwrap();
            check_lowering(&lowering);
            (name.0.to_string(), lowering)
        })
        .collect()
}

/// The passes of `pre_machine_steps` before the memory legalization, in the
/// view of `changes`.
const EARLY: usize = 16;

/// The passes `pass` stands for in the view of `changes`, which `GROUPS` lists
/// as one pass each, and the others as themselves: a function is in a pass once
/// for each step that lists it, and in a group once.
fn view(lowering: &SectionLowering) -> Vec<(MachinePassKind, Vec<&str>)> {
    let passes = &lowering.pre_machine_steps.passes;
    let mut view = Vec::new();
    let mut at = 0;
    while at < passes.len() {
        let group = GROUPS.iter().find(|(range, _)| range.start == at);
        let end = group.map_or(at + 1, |(range, _)| range.end);
        let mut funcs: Vec<&str> = Vec::new();
        for pass in &passes[at..end] {
            let listed = pass.steps.iter().flat_map(|step| &step.funcs);
            for func in listed.map(|func| func.out.func.as_str()) {
                if group.is_none() || !funcs.contains(&func) {
                    funcs.push(func);
                }
            }
        }
        view.push((group.map_or(passes[at].kind, |&(_, kind)| kind), funcs));
        at = end;
    }
    view
}

/// The functions each pass of `pre_machine_steps` in `which` of the view lists.
fn changes(lowering: &SectionLowering, which: Range<usize>) -> Vec<(MachinePassKind, Vec<&str>)> {
    view(lowering)[which].to_vec()
}

/// The passes of the view of `changes`.
fn view_kinds() -> Vec<MachinePassKind> {
    let mut kinds = Vec::new();
    let mut at = 0;
    while at < PRE_PASSES.len() {
        let group = GROUPS.iter().find(|(range, _)| range.start == at);
        kinds.push(group.map_or(PRE_PASSES[at].kind, |&(_, kind)| kind));
        at = group.map_or(at + 1, |(range, _)| range.end);
    }
    kinds
}

/// The functions each pass of `pre_machine_steps` from the memory legalization
/// on lists.
fn pre_changes(lowering: &SectionLowering) -> Vec<(MachinePassKind, Vec<&str>)> {
    changes(lowering, EARLY..view_kinds().len())
}

/// The functions each pass of `pre_machine_steps` before the memory
/// legalization lists.
fn early_changes(lowering: &SectionLowering) -> Vec<(MachinePassKind, Vec<&str>)> {
    changes(lowering, 0..EARLY)
}

/// `changes` of the passes in `which` of a lowering in which each of `passes`
/// lists its functions, and no other pass lists any, with a function once for
/// each step it is in.
fn changes_in<'a>(
    which: Range<usize>,
    passes: &[(MachinePassKind, &[&'a str])],
) -> Vec<(MachinePassKind, Vec<&'a str>)> {
    view_kinds()[which]
        .iter()
        .map(|&kind| {
            let funcs = passes.iter().find(|&&(pass, _)| pass == kind);
            (kind, funcs.map_or(Vec::new(), |&(_, funcs)| funcs.to_vec()))
        })
        .collect()
}

/// `pre_changes` of a lowering in which each of `passes` lists its functions,
/// and no other pass lists any.
fn changes_of<'a>(
    passes: &[(MachinePassKind, &[&'a str])],
) -> Vec<(MachinePassKind, Vec<&'a str>)> {
    changes_in(EARLY..view_kinds().len(), passes)
}

/// `early_changes` of a lowering in which each of `passes` lists its functions,
/// and no other pass lists any.
fn early_changes_of<'a>(
    passes: &[(MachinePassKind, &[&'a str])],
) -> Vec<(MachinePassKind, Vec<&'a str>)> {
    changes_in(0..EARLY, passes)
}

/// `pre_changes` of a lowering in which only `pass` lists some functions.
fn only_changes<'a>(
    pass: MachinePassKind,
    funcs: &[&'a str],
) -> Vec<(MachinePassKind, Vec<&'a str>)> {
    changes_of(&[(pass, funcs)])
}

/// The kind of each step of `pass` of `pre_machine_steps` and the functions
/// it lists, in order.
fn pass_steps(lowering: &SectionLowering, pass: MachinePassKind) -> Vec<(StepKind, Vec<&str>)> {
    let pass = lowering
        .pre_machine_steps
        .passes
        .iter()
        .find(|p| p.kind == pass)
        .unwrap();
    pass.steps
        .iter()
        .map(|step| {
            let funcs = step.funcs.iter().map(|func| func.out.func.as_str());
            (step.kind, funcs.collect())
        })
        .collect()
}

/// The steps of a pass, each of its kind and the functions it lists.
type PassSteps<'a> = Vec<(StepKind, Vec<&'a str>)>;

/// The passes of `which` that take a step, with the place of each in
/// `PRE_PASSES` and its steps.
fn taken(lowering: &SectionLowering, which: Range<usize>) -> Vec<(usize, PassSteps<'_>)> {
    which
        .map(|at| {
            let steps = lowering.pre_machine_steps.passes[at].steps.iter();
            let steps: PassSteps<'_> = steps
                .map(|step| {
                    let funcs = step.funcs.iter().map(|func| func.out.func.as_str());
                    (step.kind, funcs.collect())
                })
                .collect();
            (at, steps)
        })
        .filter(|(_, steps)| !steps.is_empty())
        .collect()
}

/// The text of `func` as the first step of `kind` that lists it leaves it.
fn step_text<'a>(lowering: &'a SectionLowering, kind: StepKind, func: &str) -> &'a str {
    lowering
        .pre_machine_steps
        .passes
        .iter()
        .flat_map(|pass| &pass.steps)
        .filter(|step| step.kind == kind)
        .flat_map(|step| &step.funcs)
        .find(|step| step.out.func == func)
        .map(|step| step.out.text.as_str())
        .unwrap()
}

/// The facts of the first step of `kind` that lists `func`.
fn step_facts<'a>(lowering: &'a SectionLowering, kind: StepKind, func: &str) -> &'a StepFacts {
    lowering
        .pre_machine_steps
        .passes
        .iter()
        .flat_map(|pass| &pass.steps)
        .filter(|step| step.kind == kind)
        .flat_map(|step| &step.funcs)
        .find(|step| step.out.func == func)
        .map(|step| &step.facts)
        .unwrap()
}

/// The text of `func` just before the pass `at` of `pre_machine_steps`: as
/// `lowered` has it, or the last step before the pass left it.
fn text_before_at<'a>(lowering: &'a SectionLowering, at: usize, func: &str) -> &'a str {
    let steps = &lowering.pre_machine_steps;
    let mut text = steps
        .lowered
        .iter()
        .chain(steps.passes.iter().flat_map(|pass| &pass.added))
        .find(|snap| snap.func == func)
        .map(|snap| snap.text.as_str());
    for pass in &steps.passes[..at] {
        let mut outs = pass.steps.iter().flat_map(|step| &step.funcs);
        if let Some(out) = outs.rfind(|step| step.out.func == func) {
            text = Some(&out.out.text);
        }
    }
    text.unwrap()
}

/// The text of `func` just before `pass` of `pre_machine_steps`, the first of
/// its kind.
fn text_before<'a>(lowering: &'a SectionLowering, pass: MachinePassKind, func: &str) -> &'a str {
    let passes = &lowering.pre_machine_steps.passes;
    let at = passes.iter().position(|p| p.kind == pass).unwrap();
    text_before_at(lowering, at, func)
}

/// The text of `func` just before `pass` of `pre_machine_steps` and after it,
/// where the pass lists `func`.
fn pass_texts<'a>(
    lowering: &'a SectionLowering,
    pass: MachinePassKind,
    func: &str,
) -> (&'a str, &'a str) {
    let steps = &lowering.pre_machine_steps;
    let recorded = steps.passes.iter().find(|p| p.kind == pass).unwrap();
    let after = recorded.steps[0]
        .funcs
        .iter()
        .find(|step| step.out.func == func)
        .unwrap();
    (text_before(lowering, pass, func), &after.out.text)
}

/// The edge `block0 -> block2` of `%f` is critical, so the split before
/// machine lowering adds a block to `%f` alone, and only `%f` is in its step.
#[test]
fn pre_machine_steps_list_the_split_function() {
    let source = r#"
target = "evm-ethereum-osaka"

func private %f(v0.i256) -> i256 {
    block0:
        v1.i1 = lt v0 2.i256;
        br v1 block1 block2;

    block1:
        jump block2;

    block2:
        v2.i256 = phi (1.i256 block0) (2.i256 block1);
        return v2;
}

func private %g(v0.i256) -> i256 {
    block0:
        v1.i256 = add v0 1.i256;
        return v1;
}

func public %entry() {
    block0:
        v0.i256 = evm_calldata_load 0.i32;
        v1.i256 = call %f v0;
        v2.i256 = call %g v1;
        mstore 0.i256 v2 i256;
        evm_return 0.i256 32.i256;
}

object @Contract {
  section runtime {
    entry %entry;
  }
}
"#;
    let lowering = recorded_lowering(source, OptLevel::O0);
    assert_eq!(
        pre_changes(&lowering),
        only_changes(MachinePassKind::EdgeSplit, &["f"])
    );
    let steps = &lowering.pre_machine_steps;
    let lowered = steps.lowered.iter().find(|snap| snap.func == "f").unwrap();
    let split = steps
        .passes
        .iter()
        .find(|pass| pass.kind == MachinePassKind::EdgeSplit)
        .unwrap();
    assert_eq!(
        split.steps[0].funcs[0].out.insts.len(),
        lowered.insts.len() + 1
    );
}

/// `%f` has a unit `phi`, `mload` and `mstore`, which only `unit_erasure`
/// removes. Its edges are not critical, so nothing else lists it.
#[test]
fn pre_machine_steps_list_the_unit_erasure() {
    let source = r#"
target = "evm-ethereum-osaka"

func private %f(v0.i256) -> i256 {
    block0:
        jump block1;

    block1:
        v1.unit = phi (zero.unit block0) (v3 block2);
        v2.i1 = lt v0 2.i256;
        br v2 block2 block3;

    block2:
        v3.unit = mload 0.i32 unit;
        jump block1;

    block3:
        mstore 0.i32 v1 unit;
        return v0;
}

func public %entry() {
    block0:
        v0.i256 = evm_calldata_load 0.i32;
        v1.i256 = call %f v0;
        mstore 0.i256 v1 i256;
        evm_return 0.i256 32.i256;
}

object @Contract {
  section runtime {
    entry %entry;
  }
}
"#;
    let lowering = recorded_lowering(source, OptLevel::O0);
    assert_eq!(
        pre_changes(&lowering),
        only_changes(MachinePassKind::UnitErasure, &["f"])
    );
    let (before, after) = pass_texts(&lowering, MachinePassKind::UnitErasure, "f");
    assert!(before.contains("v1.unit = phi "), "{before}");
    assert!(before.contains("= mload 0.i256 unit;"), "{before}");
    assert!(before.contains("mstore 0.i256 v1 unit;"), "{before}");
    assert!(!after.contains("unit"), "{after}");
}

/// `%entry` hashes words, which only `keccak_words` turns into a hash of
/// memory.
#[test]
fn pre_machine_steps_list_the_keccak_words() {
    let source = r#"
target = "evm-ethereum-osaka"

func public %entry() {
    block0:
        v0.i256 = evm_calldata_load 0.i32;
        v1.i256 = evm_keccak256_words v0 v0;
        mstore 0.i32 v1 i256;
        evm_return 0.i32 32.i32;
}

object @Contract {
  section runtime {
    entry %entry;
  }
}
"#;
    for opt in [OptLevel::O0, OptLevel::O1, OptLevel::Os, OptLevel::O2] {
        let lowering = recorded_lowering(source, opt);
        assert_eq!(
            pre_changes(&lowering),
            only_changes(MachinePassKind::KeccakWords, &["entry"]),
            "{opt:?}"
        );
        let (before, after) = pass_texts(&lowering, MachinePassKind::KeccakWords, "entry");
        assert_eq!(before.matches("evm_keccak256_words").count(), 1);
        assert!(!after.contains("evm_keccak256_words"), "{after}");
        assert!(after.contains("= alloca ") && after.contains("= evm_keccak256 "));
    }
}

/// `%entry`'s first buffer is private and runs once, so `promote_mallocs`
/// turns it into an `alloca` where the backend cleans up late, and not at O0.
#[test]
fn pre_machine_steps_list_the_promoted_malloc() {
    let source = r#"
target = "evm-ethereum-osaka"

func inline(never) private %note() {
    block0:
        evm_sstore 0.i256 1.i256;
        return;
}

func public %entry() {
    block0:
        v1.*i256 = evm_malloc 32.i256;
        mstore v1 7.i256 i256;
        call %note;
        v2.i256 = mload v1 i256;
        v3.*i256 = evm_malloc 64.i256;
        v4.i256 = ptr_to_int v3 i256;
        mstore v3 v4 i256;
        v5.i256 = mload v3 i256;
        v6.i256 = add v2 v5;
        mstore 0.i256 v6 i256;
        evm_return 0.i256 32.i256;
}

object @Promote {
  section runtime {
    entry %entry;
  }
}
"#;
    let lowering = recorded_lowering(source, OptLevel::O0);
    assert!(
        pre_changes(&lowering)
            .iter()
            .all(|(_, funcs)| funcs.is_empty())
    );
    for opt in [OptLevel::O1, OptLevel::Os, OptLevel::O2] {
        let lowering = recorded_lowering(source, opt);
        assert_eq!(
            pre_changes(&lowering),
            only_changes(MachinePassKind::PromoteMallocs, &["entry"]),
            "{opt:?}"
        );
        let (before, after) = pass_texts(&lowering, MachinePassKind::PromoteMallocs, "entry");
        assert_eq!(before.matches("= evm_malloc ").count(), 2, "{opt:?}");
        assert_eq!(after.matches("= evm_malloc ").count(), 1, "{opt:?}");
        assert!(after.contains("= alloca "), "{opt:?}");
    }
}

/// `%entry` hashes no words, which `keccak_words` folds to the digest of the
/// empty preimage in place of a buffer and a hash.
#[test]
fn pre_machine_steps_list_the_empty_keccak_words() {
    let source = r#"
target = "evm-ethereum-osaka"

func public %entry() {
    block0:
        v0.i256 = evm_keccak256_words;
        mstore 0.i32 v0 i256;
        evm_return 0.i32 32.i32;
}

object @Contract {
  section runtime {
    entry %entry;
  }
}
"#;
    let lowering = recorded_lowering(source, OptLevel::O0);
    assert_eq!(
        pre_changes(&lowering),
        only_changes(MachinePassKind::KeccakWords, &["entry"])
    );
    let (before, after) = pass_texts(&lowering, MachinePassKind::KeccakWords, "entry");
    assert!(before.contains("= evm_keccak256_words;"), "{before}");
    assert!(!after.contains("evm_keccak256_words"), "{after}");
    assert!(!after.contains("= alloca ") && !after.contains("= evm_keccak256 "));
    assert!(
        after.contains(
            "-26314937019391520585146947054695941613947897212292807772047415823230471658384.i256"
        ),
        "{after}"
    );
}

/// `%hash` hashes words and `%entry` has a private buffer that runs once, so
/// where the backend cleans up late `keccak_words` and `promote_mallocs`, which
/// run in one phase, list `%hash` and `%entry` respectively and nothing else.
#[test]
fn pre_machine_steps_split_the_keccak_words_from_the_promoted_malloc() {
    let source = r#"
target = "evm-ethereum-osaka"

func inline(never) private %hash(v0.i256) -> i256 {
    block0:
        v1.i256 = evm_keccak256_words v0 v0;
        return v1;
}

func inline(never) private %note() {
    block0:
        evm_sstore 0.i256 1.i256;
        return;
}

func public %entry() {
    block0:
        v0.i256 = evm_calldata_load 0.i32;
        v1.i256 = call %hash v0;
        v2.*i256 = evm_malloc 32.i256;
        mstore v2 v1 i256;
        call %note;
        v3.i256 = mload v2 i256;
        v4.*i256 = evm_malloc 64.i256;
        v5.i256 = ptr_to_int v4 i256;
        mstore v4 v5 i256;
        v6.i256 = mload v4 i256;
        v7.i256 = add v3 v6;
        mstore 0.i256 v7 i256;
        evm_return 0.i256 32.i256;
}

object @Both {
  section runtime {
    entry %entry;
  }
}
"#;
    for opt in [OptLevel::O1, OptLevel::Os, OptLevel::O2] {
        let lowering = recorded_lowering(source, opt);
        assert_eq!(
            pre_changes(&lowering),
            changes_of(&[
                (MachinePassKind::KeccakWords, &["hash"]),
                (MachinePassKind::PromoteMallocs, &["entry"]),
            ]),
            "{opt:?}"
        );
        let (before, after) = pass_texts(&lowering, MachinePassKind::KeccakWords, "hash");
        assert_eq!(before.matches("evm_keccak256_words").count(), 1, "{opt:?}");
        assert!(!after.contains("evm_keccak256_words"), "{opt:?}: {after}");
        let (before, after) = pass_texts(&lowering, MachinePassKind::PromoteMallocs, "entry");
        assert_eq!(before.matches("= evm_malloc ").count(), 2, "{opt:?}");
        assert_eq!(after.matches("= evm_malloc ").count(), 1, "{opt:?}");
    }
}

/// `%entry`'s aggregate `phi` takes its operands over the critical edges
/// `block0 -> block2` and `block1 -> block2`, which the legalization splits
/// before it rewrites the `phi`. The critical edge split of the pipeline's end
/// finds none left, and where the optimizer scalarizes the aggregates first
/// the legalization has no work.
#[test]
fn pre_machine_steps_list_the_legalize_edge_split() {
    let source = r#"
target = "evm-ethereum-osaka"

type @pair = {i256, i256};

func public %entry() {
    block0:
        v0.i256 = evm_calldata_load 0.i32;
        v1.@pair = agg.make @pair v0 1.i256;
        v2.@pair = agg.make @pair 2.i256 v0;
        v3.i1 = lt v0 2.i256;
        br v3 block1 block2;

    block1:
        v4.i1 = lt v0 1.i256;
        br v4 block2 block3;

    block2:
        v5.@pair = phi (v1 block0) (v2 block1);
        v6.i256 = extract_value v5 0.i8;
        mstore 0.i32 v6 i256;
        evm_return 0.i32 32.i32;

    block3:
        evm_return 0.i32 0.i32;
}

object @Edge {
  section runtime {
    entry %entry;
  }
}
"#;
    let lowering = recorded_lowering(source, OptLevel::O0);
    assert_eq!(
        pre_changes(&lowering),
        changes_of(&[
            (MachinePassKind::LegalizeEdgeSplit, &["entry"]),
            (MachinePassKind::MemLegalize, &["entry"]),
            (MachinePassKind::MemCleanup, &["entry", "entry"]),
        ])
    );
    let before = text_before(&lowering, MachinePassKind::LegalizeEdgeSplit, "entry");
    let split = step_text(&lowering, StepKind::LegalizeEdgeSplit, "entry");
    let blocks = |text: &str| text.matches("\n    block").count();
    assert_eq!(blocks(before), 4, "{before}");
    assert_eq!(blocks(split), 6, "{split}");
    assert!(before.contains("@pair = phi ") && split.contains("@pair = phi "));
    assert!(!split.contains("= alloca "), "{split}");
    for opt in [OptLevel::O1, OptLevel::Os, OptLevel::O2] {
        let lowering = recorded_lowering(source, opt);
        assert_eq!(
            pre_changes(&lowering),
            only_changes(MachinePassKind::EdgeSplit, &["entry"]),
            "{opt:?}"
        );
    }
}

/// `%entry` loads an aggregate, which only the rewrite proper turns into a
/// load of the leaf it reads. It leaves nothing for the cleanup.
#[test]
fn pre_machine_steps_list_the_aggregate_mload() {
    let source = r#"
target = "evm-ethereum-osaka"
evm_fixed_memory_limit = 0x2100

type @pair = {i256, i256};

func public %entry() {
    block0:
        v0.@pair = mload 4096.i32 @pair;
        v1.i256 = extract_value v0 1.i8;
        mstore 0.i32 v1 i256;
        evm_return 0.i32 32.i32;
}

object @Mload {
  section runtime {
    entry %entry;
  }
}
"#;
    for opt in [OptLevel::O0, OptLevel::O1, OptLevel::Os, OptLevel::O2] {
        let lowering = recorded_lowering(source, opt);
        assert_eq!(
            pre_changes(&lowering),
            only_changes(MachinePassKind::MemLegalize, &["entry"]),
            "{opt:?}"
        );
        let before = text_before(&lowering, MachinePassKind::MemLegalize, "entry");
        let after = step_text(&lowering, StepKind::MemLegalize, "entry");
        assert!(before.contains(".@pair = mload "), "{opt:?}: {before}");
        assert!(before.contains("= extract_value "), "{opt:?}: {before}");
        assert!(!after.contains(".@pair = "), "{opt:?}: {after}");
        assert!(!after.contains("= extract_value "), "{opt:?}: {after}");
        assert!(
            after.contains("= gep ") && after.contains("= mload "),
            "{after}"
        );
    }
}

/// `%entry`'s `agg.make` of `@inner` is an operand of the one of `@outer`,
/// which the aggregate `mstore` copies leaf by leaf. Rewriting leaves both
/// `agg.make`s and the slots they stored their operands in, which nothing
/// reads: `dead_slots` removes the slots and `mem_adce` the dead `agg.make`s.
#[test]
fn pre_machine_steps_list_the_dead_slots() {
    let source = r#"
target = "evm-ethereum-osaka"

type @inner = {i256, i256};
type @outer = {@inner, i256};

func public %entry() {
    block0:
        v0.i256 = evm_calldata_load 0.i32;
        v1.@inner = agg.make @inner v0 1.i256;
        v2.@outer = agg.make @outer v1 v0;
        mstore 0.i32 v2 @outer;
        evm_return 0.i32 96.i32;
}

object @Nested {
  section runtime {
    entry %entry;
  }
}
"#;
    let lowering = recorded_lowering(source, OptLevel::O0);
    assert_eq!(
        pre_changes(&lowering),
        changes_of(&[
            (MachinePassKind::MemLegalize, &["entry"]),
            (MachinePassKind::MemCleanup, &["entry", "entry"]),
        ])
    );
    assert_eq!(
        pass_steps(&lowering, MachinePassKind::MemCleanup),
        [
            (StepKind::DeadSlots, vec!["entry"]),
            (StepKind::MemAdce, vec!["entry"])
        ]
    );
    let written = step_text(&lowering, StepKind::MemLegalize, "entry");
    let swept = step_text(&lowering, StepKind::DeadSlots, "entry");
    let cleaned = step_text(&lowering, StepKind::MemAdce, "entry");
    assert_eq!(written.matches("= alloca ").count(), 2, "{written}");
    assert_eq!(swept.matches("= alloca ").count(), 0, "{swept}");
    assert_eq!(written.matches("= agg.make ").count(), 2, "{written}");
    assert_eq!(swept.matches("= agg.make ").count(), 2, "{swept}");
    assert_eq!(cleaned.matches("= agg.make ").count(), 0, "{cleaned}");
    assert_eq!(swept.matches("mstore ").count(), 3, "{swept}");
}

/// `%entry` reads a field of an `agg.make`, whose slot the read keeps. The
/// rewrite leaves the `agg.make`, which `mem_adce` alone removes.
#[test]
fn pre_machine_steps_list_the_mem_adce() {
    let source = r#"
target = "evm-ethereum-osaka"

type @pair = {i256, i256};

func public %entry() {
    block0:
        v0.i256 = evm_calldata_load 0.i32;
        v1.@pair = agg.make @pair v0 5.i256;
        v2.i256 = extract_value v1 0.i8;
        mstore 0.i32 v2 i256;
        evm_return 0.i32 32.i32;
}

object @Extract {
  section runtime {
    entry %entry;
  }
}
"#;
    let lowering = recorded_lowering(source, OptLevel::O0);
    assert_eq!(
        pre_changes(&lowering),
        changes_of(&[
            (MachinePassKind::MemLegalize, &["entry"]),
            (MachinePassKind::MemCleanup, &["entry"]),
        ])
    );
    assert_eq!(
        pass_steps(&lowering, MachinePassKind::MemCleanup),
        [(StepKind::MemAdce, vec!["entry"])]
    );
    let written = step_text(&lowering, StepKind::MemLegalize, "entry");
    let cleaned = step_text(&lowering, StepKind::MemAdce, "entry");
    assert!(written.contains("= agg.make "), "{written}");
    assert!(!cleaned.contains("= agg.make "), "{cleaned}");
    assert_eq!(
        written.matches("= alloca ").count(),
        cleaned.matches("= alloca ").count()
    );
}

/// `%entry` loads an aggregate in `block0` and reads a field of it in `block1`,
/// which ends in a `jump` to the `phi` of `block2`. The rewrite turns the
/// `mload` into a load of the leaf in `block0`, which leaves `block1` a `jump`
/// alone. Nothing is dead, so of the cleanup only `mem_cfg_cleanup` lists
/// `%entry`: it removes `block1` and retargets the `br` and the `phi`. The
/// split at the pipeline's end finds the edge `block0 -> block2` critical.
#[test]
fn pre_machine_steps_list_the_mem_cfg_cleanup() {
    let source = r#"
target = "evm-ethereum-osaka"
evm_fixed_memory_limit = 0x2100

type @pair = {i256, i256};

func public %entry() {
    block0:
        v0.@pair = mload 4096.i32 @pair;
        v1.i256 = evm_calldata_load 0.i32;
        v2.i1 = lt v1 2.i256;
        br v2 block1 block3;

    block1:
        v3.i256 = extract_value v0 1.i8;
        jump block2;

    block2:
        v4.i256 = phi (v3 block1) (7.i256 block3);
        mstore 0.i32 v4 i256;
        evm_return 0.i32 32.i32;

    block3:
        mstore 32.i32 7.i256 i256;
        jump block2;
}

object @Tunnel {
  section runtime {
    entry %entry;
  }
}
"#;
    for opt in [OptLevel::O0, OptLevel::O1, OptLevel::Os, OptLevel::O2] {
        let lowering = recorded_lowering(source, opt);
        assert_eq!(
            pre_changes(&lowering),
            changes_of(&[
                (MachinePassKind::MemLegalize, &["entry"]),
                (MachinePassKind::MemCleanup, &["entry"]),
                (MachinePassKind::EdgeSplit, &["entry"]),
            ]),
            "{opt:?}"
        );
        assert_eq!(
            pass_steps(&lowering, MachinePassKind::MemCleanup),
            [(StepKind::MemCfgCleanup, vec!["entry"])],
            "{opt:?}"
        );
        let written = step_text(&lowering, StepKind::MemLegalize, "entry");
        let cleaned = step_text(&lowering, StepKind::MemCfgCleanup, "entry");
        assert!(
            written.contains("block1:\n        jump block2;\n"),
            "{opt:?}: {written}"
        );
        assert!(!cleaned.contains("block1"), "{opt:?}: {cleaned}");
        assert!(
            cleaned.contains(" block0) (7.i256 block3);"),
            "{opt:?}: {cleaned}"
        );
        assert_eq!(
            written.matches("\n    block").count() - 1,
            cleaned.matches("\n    block").count(),
            "{opt:?}"
        );
    }
}

/// `mem_adce` is the whole dead code removal of `AdceSolver`, which also
/// removes the blocks no live instruction needs. `%entry`'s aggregate `phi`
/// and critical edges are those of `pre_machine_steps_list_the_legalize_edge_split`,
/// and `block3`, which two critical edges lead to, has no `phi`: the
/// legalization splits those edges too, and `mem_adce` removes the blocks it
/// adds there, which hold a `jump` alone, so `mem_cfg_cleanup` has nothing left.
#[test]
fn pre_machine_steps_mem_adce_removes_the_blocks_before_a_block_without_phi() {
    let source = r#"
target = "evm-ethereum-osaka"

type @pair = {i256, i256};

func public %entry() {
    block0:
        v0.i256 = evm_calldata_load 0.i32;
        v1.@pair = agg.make @pair v0 1.i256;
        v2.@pair = agg.make @pair 2.i256 v0;
        v3.i1 = lt v0 2.i256;
        br v3 block1 block2;

    block1:
        v4.i1 = lt v0 1.i256;
        br v4 block2 block3;

    block2:
        v5.@pair = phi (v1 block0) (v2 block1);
        v6.i256 = extract_value v5 0.i8;
        v7.i1 = lt v6 5.i256;
        br v7 block3 block4;

    block3:
        mstore 0.i32 v0 i256;
        evm_return 0.i32 32.i32;

    block4:
        evm_return 0.i32 0.i32;
}

object @Forwarding {
  section runtime {
    entry %entry;
  }
}
"#;
    let lowering = recorded_lowering(source, OptLevel::O0);
    assert_eq!(
        pass_steps(&lowering, MachinePassKind::MemCleanup),
        [
            (StepKind::DeadSlots, vec!["entry"]),
            (StepKind::MemAdce, vec!["entry"]),
        ]
    );
    let blocks = |text: &str| text.matches("\n    block").count();
    let swept = step_text(&lowering, StepKind::DeadSlots, "entry");
    let cleaned = step_text(&lowering, StepKind::MemAdce, "entry");
    assert_eq!(blocks(swept), 9, "{swept}");
    assert_eq!(blocks(cleaned), 7, "{cleaned}");
    assert!(swept.contains("= agg.make ") && !cleaned.contains("= agg.make "));
}

/// A round of the cleanup takes its three steps in order. `%entry` stores a
/// nested `agg.make`, whose slots only `dead_slots` removes before `mem_adce`
/// removes the `agg.make`s, and reads a field of an aggregate `mload` in
/// `block1`, which the rewrite leaves a `jump` to a `phi` that `mem_adce`
/// keeps and `mem_cfg_cleanup` removes.
#[test]
fn pre_machine_steps_take_the_cleanup_steps_in_order() {
    let source = r#"
target = "evm-ethereum-osaka"
evm_fixed_memory_limit = 0x2100

type @inner = {i256, i256};
type @outer = {@inner, i256};
type @pair = {i256, i256};

func public %entry() {
    block0:
        v0.i256 = evm_calldata_load 0.i32;
        v1.@inner = agg.make @inner v0 1.i256;
        v2.@outer = agg.make @outer v1 v0;
        mstore 160.i32 v2 @outer;
        v3.@pair = mload 4096.i32 @pair;
        v4.i1 = lt v0 2.i256;
        br v4 block1 block3;

    block1:
        v5.i256 = extract_value v3 1.i8;
        jump block2;

    block2:
        v6.i256 = phi (v5 block1) (7.i256 block3);
        mstore 0.i32 v6 i256;
        evm_return 0.i32 32.i32;

    block3:
        mstore 32.i32 7.i256 i256;
        jump block2;
}

object @Round {
  section runtime {
    entry %entry;
  }
}
"#;
    let lowering = recorded_lowering(source, OptLevel::O0);
    assert_eq!(
        pass_steps(&lowering, MachinePassKind::MemCleanup),
        [
            (StepKind::DeadSlots, vec!["entry"]),
            (StepKind::MemAdce, vec!["entry"]),
            (StepKind::MemCfgCleanup, vec!["entry"]),
        ]
    );
    let blocks = |text: &str| text.matches("\n    block").count();
    let swept = step_text(&lowering, StepKind::DeadSlots, "entry");
    let cleaned = step_text(&lowering, StepKind::MemAdce, "entry");
    let tidied = step_text(&lowering, StepKind::MemCfgCleanup, "entry");
    assert!(swept.contains("= agg.make ") && !cleaned.contains("= agg.make "));
    assert_eq!(blocks(swept), blocks(cleaned), "{cleaned}");
    assert_eq!(blocks(cleaned), blocks(tidied) + 1, "{tidied}");
}

/// The source of the fixture `name` of the EVM test files.
fn fixture(name: &str) -> String {
    let path = format!("{}/test_files/evm/{name}.sntn", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(path).unwrap()
}

/// The lowering of `source` at `opt`, in which the passes before the memory
/// legalization list exactly the functions of `passes`.
fn early_lowering(
    source: &str,
    opt: OptLevel,
    passes: &[(MachinePassKind, &[&str])],
) -> SectionLowering {
    let lowering = recorded_lowering(source, opt);
    assert_eq!(
        early_changes(&lowering),
        early_changes_of(passes),
        "{opt:?}"
    );
    lowering
}

/// The pass `kind` of `pre_machine_steps`.
fn pass_of(lowering: &SectionLowering, kind: MachinePassKind) -> &MachinePass {
    let passes = &lowering.pre_machine_steps.passes;
    passes.iter().find(|pass| pass.kind == kind).unwrap()
}

/// `%load` takes a constant reference that `%entry` passes, so the
/// specialization clones it where the optimizer runs, and leaves `%load` for
/// the clone: the pass adds and drops a function. The constant data moves into
/// the code, which adds a global to the declarations.
#[test]
fn pre_machine_steps_list_the_constref_specialize() {
    let source = r#"
target = "evm-ethereum-osaka"

global private const [i256; 4] $sevens = [7, 7, 7, 7];

func public %entry() {
    block0:
        v0.i256 = evm_calldata_load 0.i32;
        v1.constref<[i256; 4]> = const.ref $sevens;
        v2.i256 = call %load v1 v0;
        mstore 0.i32 v2 i256;
        evm_return 0.i8 32.i8;
}

func inline(never) private %load(v0.constref<[i256; 4]>, v1.i256) -> i256 {
    block0:
        v2.constref<i256> = const.index v0 v1;
        v3.i256 = const.load v2;
        return v3;
}

object @Contract {
  section runtime {
    entry %entry;
  }
}
"#;
    let lowering = recorded_lowering(source, OptLevel::O0);
    assert_eq!(taken(&lowering, CONSTREF), []);
    assert_eq!(
        early_changes(&lowering),
        early_changes_of(&[
            (MachinePassKind::ConstData, &["entry", "load"]),
            (MachinePassKind::EvmLegalize, &["entry"]),
        ])
    );
    let start = lowering.pre_machine_steps.decls.as_deref().unwrap();
    let decls = pass_of(&lowering, MachinePassKind::ConstData)
        .decls
        .as_deref();
    assert!(!start.contains("sonatina_const_words"), "{start}");
    assert!(decls.unwrap().contains("sonatina_const_words"), "{decls:?}");
    // The clone is the specialization's, the call it makes `%load` dead for the
    // prune, and the cleanups of the clone are theirs.
    let clone = "load__constref_a0_g0";
    for opt in [OptLevel::O1, OptLevel::Os, OptLevel::O2] {
        let lowering = recorded_lowering(source, opt);
        assert_eq!(
            taken(&lowering, CONSTREF),
            [
                (0, vec![(StepKind::ConstrefSpecialize, vec!["entry"])]),
                (1, vec![(StepKind::DeadArgElim, vec!["entry", clone])]),
                (
                    3,
                    vec![
                        (StepKind::SccpFold, vec![clone]),
                        (StepKind::Adce, vec!["entry", clone]),
                    ]
                ),
            ],
            "{opt:?}"
        );
        let passes = &lowering.pre_machine_steps.passes;
        let added: Vec<_> = passes[0]
            .added
            .iter()
            .map(|snap| snap.func.as_str())
            .collect();
        assert_eq!(added, [clone], "{opt:?}");
        assert!(passes[0].added[0].text.contains("%load__constref_a0_g0("));
        assert_eq!(passes[0].removed, ([] as [&str; 0]), "{opt:?}");
        assert!(passes[0].decls.is_none(), "{opt:?}");
        // The first prune drops `%load`, which nothing calls now.
        assert_eq!(passes[2].removed, ["load"], "{opt:?}");
        assert!(passes[5].removed.is_empty(), "{opt:?}");
        // The passes that follow the clone read the behavior of the section.
        for at in [1, 3, 4] {
            assert!(passes[at].func_behavior.is_some(), "{opt:?}: {at}");
        }
        assert_eq!(
            early_changes(&lowering),
            early_changes_of(&[
                (MachinePassKind::ConstrefSpecialize, &["entry", clone]),
                (MachinePassKind::EvmLegalize, &["entry"]),
                (AGGREGATE_CLEANUP, &["entry", clone]),
            ]),
            "{opt:?}"
        );
    }
}

/// The constant data of a loaded array is a global of the section's code.
#[test]
fn pre_machine_steps_list_the_const_data() {
    let source = fixture("const_array_dynamic_dense_load");
    let lowering = early_lowering(
        &source,
        OptLevel::O0,
        &[
            (MachinePassKind::ConstData, &["load_dense"]),
            (MachinePassKind::EvmLegalize, &["entry"]),
        ],
    );
    let decls = pass_of(&lowering, MachinePassKind::ConstData)
        .decls
        .as_deref();
    assert!(decls.unwrap().contains("global private const"), "{decls:?}");
    for opt in [OptLevel::O1, OptLevel::Os, OptLevel::O2] {
        early_lowering(
            &source,
            opt,
            &[
                (MachinePassKind::ConstData, &["entry"]),
                (MachinePassKind::EvmLegalize, &["entry"]),
                (AGGREGATE_CLEANUP, &["entry"]),
            ],
        );
    }
}

/// `%choose_pair` returns an object reference, which becomes an out parameter.
#[test]
fn pre_machine_steps_list_the_obj_out_param() {
    let source = fixture("fresh_equivalent_out_param_scalarizes");
    early_lowering(
        &source,
        OptLevel::O0,
        &[
            (MachinePassKind::ObjOutParam, &["choose_pair", "entry"]),
            (MachinePassKind::ObjLower, &["choose_pair", "entry"]),
            (MachinePassKind::EvmLegalize, &["entry", "choose_pair"]),
            (MachinePassKind::EvmLegalizeAdce, &["choose_pair"]),
        ],
    );
}

/// `%mk` returns an aggregate of five words and `%pass` takes and returns
/// one, which become objects. Where the optimizer runs, `%entry` has the
/// result of `%mk` written where `%pass` reads it.
#[test]
fn pre_machine_steps_list_the_obj_byval_abi() {
    let source = r#"
target = "evm-ethereum-osaka"

type @big = {i256, i256, i256, i256, i256};

func public %entry() {
    block0:
        v0.i256 = evm_calldata_load 0.i32;
        v1.@big = call %mk v0;
        v2.@big = call %pass v1;
        v3.i256 = extract_value v2 3.i8;
        mstore 0.i32 v3 i256;
        evm_return 0.i8 32.i8;
}

func inline(never) private %mk(v0.i256) -> @big {
    block0:
        v1.@big = agg.make @big v0 1.i256 v0 2.i256 v0;
        return v1;
}

func inline(never) private %pass(v0.@big) -> @big {
    block0:
        v1.i256 = extract_value v0 0.i8;
        v2.@big = insert_value v0 3.i8 v1;
        return v2;
}

object @Contract {
  section runtime {
    entry %entry;
  }
}
"#;
    let byval = (MachinePassKind::ObjByvalAbi, &["entry", "mk", "pass"][..]);
    let lower = (MachinePassKind::ObjLower, &["entry", "mk", "pass"][..]);
    let legalize = (MachinePassKind::EvmLegalize, &["entry", "pass"][..]);
    early_lowering(source, OptLevel::O0, &[byval, lower, legalize]);
    for opt in [OptLevel::O1, OptLevel::Os, OptLevel::O2] {
        early_lowering(
            source,
            opt,
            &[
                byval,
                (MachinePassKind::ObjAbiElide, &["entry"]),
                lower,
                legalize,
                (MachinePassKind::EvmLegalizeAdce, &["entry"]),
            ],
        );
    }
}

/// The object cleanup of the pipeline finds a copy to forward in the runtime
/// section of this large fixture, where the optimizer runs.
#[test]
fn pre_machine_steps_list_the_obj_load_store() {
    let source = fixture("fe_poseidon_bench_full_opt2");
    let lowering = recorded_section(&source, OptLevel::O1, "runtime");
    let steps = pass_steps(&lowering, MachinePassKind::ObjLoadStore);
    assert_eq!(steps.len(), 1);
    assert_eq!(steps[0].0, StepKind::ObjLoadStore);
    assert_eq!(steps[0].1.len(), 1);
}

/// Objects and enums become memory and the types that name them change.
#[test]
fn pre_machine_steps_list_the_obj_lower() {
    let source = fixture("tuple_enum_field_from_pair_regression");
    let lowering = early_lowering(
        &source,
        OptLevel::O0,
        &[
            (MachinePassKind::ObjLower, &["pair", "code", "run"]),
            (MachinePassKind::ExpandAbi, &["pair", "code", "run"]),
            (
                MachinePassKind::EvmLegalize,
                &["entry", "run", "pair", "code"],
            ),
        ],
    );
    for kind in [MachinePassKind::ObjLower, MachinePassKind::EvmLegalize] {
        assert!(pass_of(&lowering, kind).decls.is_some(), "{kind:?}");
    }
    let start = lowering.pre_machine_steps.decls.as_deref().unwrap();
    assert!(start.contains("enum "), "{start}");
    for opt in [OptLevel::O1, OptLevel::Os, OptLevel::O2] {
        early_lowering(
            &source,
            opt,
            &[
                (MachinePassKind::ObjLower, &["entry"]),
                (MachinePassKind::EvmLegalize, &["entry"]),
                (AGGREGATE_CLEANUP, &["entry"]),
            ],
        );
    }
}

/// The aggregate arguments and results of the private functions become
/// their words.
#[test]
fn pre_machine_steps_list_the_expand_abi() {
    let source = fixture("undef_unit_operands");
    early_lowering(
        &source,
        OptLevel::O0,
        &[
            (MachinePassKind::ExpandAbi, &["second", "forward", "entry"]),
            (MachinePassKind::EvmLegalize, &["entry"]),
        ],
    );
}

/// The legalization widens the narrow integers of `%entry`.
#[test]
fn pre_machine_steps_list_the_evm_legalize() {
    let source = fixture("word_byte_trunc");
    let lowering = early_lowering(
        &source,
        OptLevel::O0,
        &[(MachinePassKind::EvmLegalize, &["entry"])],
    );
    let (before, after) = pass_texts(&lowering, MachinePassKind::EvmLegalize, "entry");
    assert!(before.contains(".i8 = trunc "), "{before}");
    assert!(!after.contains(".i8"), "{after}");
    for opt in [OptLevel::O1, OptLevel::Os, OptLevel::O2] {
        early_lowering(
            &source,
            opt,
            &[
                (MachinePassKind::EvmLegalize, &["entry"]),
                (AGGREGATE_CLEANUP, &["entry"]),
            ],
        );
    }
}

/// An aggregate that only the legalization leaves unused is removed by its
/// dead code elimination.
#[test]
fn pre_machine_steps_list_the_evm_legalize_adce() {
    let source = fixture("aggregate_loop_carried_pair_insert_regression");
    let lowering = early_lowering(
        &source,
        OptLevel::O0,
        &[
            (MachinePassKind::EvmLegalize, &["entry"]),
            (MachinePassKind::EvmLegalizeAdce, &["entry"]),
        ],
    );
    let (before, after) = pass_texts(&lowering, MachinePassKind::EvmLegalizeAdce, "entry");
    assert!(after.len() < before.len(), "{before}{after}");
}

/// The cleanup after the dead code elimination of the legalization merges the
/// blocks of `%prefer_backedge_layout`, and reads the behavior of the module.
#[test]
fn pre_machine_steps_list_the_evm_legalize_cfg_cleanup() {
    let source = fixture("backedge_prefer");
    let lowering = early_lowering(
        &source,
        OptLevel::O0,
        &[
            (
                MachinePassKind::EvmLegalize,
                &["entry", "prefer_backedge_layout"],
            ),
            (
                MachinePassKind::EvmLegalizeAdce,
                &["prefer_backedge_layout"],
            ),
            (
                MachinePassKind::EvmLegalizeCfgCleanup,
                &["prefer_backedge_layout"],
            ),
        ],
    );
    let behavior = pass_of(&lowering, MachinePassKind::EvmLegalizeCfgCleanup)
        .func_behavior
        .as_ref()
        .unwrap();
    assert_eq!(behavior.len(), 2);
    let (before, after) = pass_texts(
        &lowering,
        MachinePassKind::EvmLegalizeCfgCleanup,
        "prefer_backedge_layout",
    );
    assert!(
        after.matches("\n    block").count() < before.matches("\n    block").count(),
        "{before}{after}"
    );
}

/// `%emit` never returns, so the cleanup after the legalization trims what
/// follows its call, which only `-O0` runs.
#[test]
fn pre_machine_steps_list_the_post_evm_legalize_cfg_cleanup() {
    let source = fixture("transient_malloc_halting_raw_alloc");
    let lowering = early_lowering(
        &source,
        OptLevel::O0,
        &[
            (MachinePassKind::EvmLegalize, &["entry", "emit"]),
            (MachinePassKind::PostEvmLegalizeCfgCleanup, &["entry"]),
        ],
    );
    let behavior = pass_of(&lowering, MachinePassKind::PostEvmLegalizeCfgCleanup)
        .func_behavior
        .as_ref()
        .unwrap();
    let emit = behavior
        .iter()
        .find(|summary| summary.func == "emit")
        .unwrap();
    assert!(emit.noreturn);
    let (before, after) = pass_texts(
        &lowering,
        MachinePassKind::PostEvmLegalizeCfgCleanup,
        "entry",
    );
    assert!(!before.contains("unreachable"), "{before}");
    assert!(after.contains("unreachable"), "{after}");
    for opt in [OptLevel::O1, OptLevel::Os, OptLevel::O2] {
        let lowering = recorded_lowering(&source, opt);
        let pass = pass_of(&lowering, MachinePassKind::PostEvmLegalizeCfgCleanup);
        assert!(pass.steps.is_empty(), "{opt:?}");
    }
}

/// The optimizing levels clean up the aggregates after the legalization, in the
/// passes of `AGGREGATE`; the `-O0` level runs none of them.
#[test]
fn pre_machine_steps_list_the_aggregate_cleanup() {
    let source = fixture("word_byte_trunc");
    for opt in [OptLevel::O1, OptLevel::Os, OptLevel::O2] {
        let lowering = recorded_lowering(&source, opt);
        assert_eq!(
            taken(&lowering, AGGREGATE),
            [
                (23, vec![(StepKind::ScalarCanonicalize, vec!["entry"])]),
                (24, vec![(StepKind::KnownBitsSimplify, vec!["entry"])]),
            ],
            "{opt:?}"
        );
    }
    let lowering = recorded_lowering(&source, OptLevel::O0);
    assert_eq!(taken(&lowering, AGGREGATE), []);
    assert!(
        lowering.pre_machine_steps.passes[AGGREGATE]
            .iter()
            .all(|pass| pass.func_behavior.is_none())
    );
}

/// Each pass of the cleanups lists a function in the fixture of the table, which
/// the optimizing levels run: the steps are of the kinds the pass takes, and the
/// pass has the function behavior it reads.
#[test]
fn pre_machine_steps_list_each_pass_of_the_cleanups() {
    for (at, fixture_name) in [
        (20, "aggregate_argument_reference_effects"),
        (21, "aggregate_argument_reference_effects"),
        (22, "chz_castling_rights_gvn_regression"),
        (23, "chz_castling_rights_gvn_regression"),
        (24, "alloca_loop_prior_execution_live"),
        (25, "aggregate_return_object_reference_alias"),
        (27, "coin"),
        (28, "aggregate_argument_reference_effects"),
        (30, "aggregate_return_object_reference_alias"),
        (33, "chz_castling_rights_gvn_regression"),
        (34, "chz_castling_rights_gvn_regression"),
        (36, "fe_deposit_contract_unoptimized"),
        (37, "coin"),
        (47, "aggregate_legalize_dynamic_array_index"),
        (48, "fe_commutative_branch_array5_loop_regression"),
        (51, "bool_word_copy"),
        (
            54,
            "fe_enum_state_machine_test_order_initial_state_unoptimized",
        ),
        (55, "agg_make"),
        (56, "array_iter_reverse"),
        (57, "lsr_reverse_sum"),
        (59, "array_iter_reverse"),
        (63, "fe_deposit_contract_unoptimized"),
        (64, "fe_deposit_contract_unoptimized"),
        (65, "fe_wide_abi32_sum"),
    ] {
        let source = fixture(fixture_name);
        let mut listed = false;
        let artifacts = compile(&source, OptLevel::O1, true).expect("fixture compiles");
        for section in artifacts
            .iter()
            .flat_map(|artifact| artifact.sections.values())
        {
            let lowering = section.lowering.as_ref().expect("a lowering record");
            let pass = &lowering.pre_machine_steps.passes[at];
            assert_eq!(pass.kind, PRE_PASSES[at].kind, "{fixture_name}: {at}");
            listed |= !pass.steps.is_empty();
            for step in &pass.steps {
                assert!(
                    PRE_PASSES[at].steps.contains(&step.kind),
                    "{fixture_name}: {at} {:?}",
                    step.kind
                );
            }
            assert_eq!(
                pass.func_behavior.is_some(),
                reads_behavior(pass.kind) && ran(lowering, at),
                "{fixture_name}: {at} {:?}",
                pass.kind
            );
        }
        assert!(listed, "{fixture_name}: no section lists {at}");
    }
}

/// `%advance` returns its first argument unchanged and `%entry` adds its two
/// results, so the elimination of forwarded return lanes drops the lane and the
/// one of dead arguments runs again on the signature it leaves.
#[test]
fn pre_machine_steps_list_the_return_lane_eliminations() {
    let source = r#"
target = "evm-ethereum-osaka"

func inline(never) private %advance(v0.i256, v1.i256) -> (i256, i256) {
    block0:
        v2.i256 = add v1 1.i256;
        return (v0, v2);
}

func public %entry() {
    block0:
        v0.i256 = evm_calldata_load 0.i32;
        v1.i256 = evm_calldata_load 32.i32;
        (v2.i256, v3.i256) = call %advance v0 v1;
        v4.i256 = add v2 v3;
        mstore 0.i32 v4 i256;
        evm_return 0.i8 32.i8;
}

object @Contract {
  section runtime {
    entry %entry;
  }
}
"#;
    for opt in [OptLevel::O1, OptLevel::Os, OptLevel::O2] {
        let lowering = recorded_lowering(source, opt);
        assert_eq!(
            taken(&lowering, AGGREGATE),
            [
                (
                    29,
                    vec![(StepKind::ForwardedRetElim, vec!["entry", "advance"])]
                ),
                (31, vec![(StepKind::DeadArgElim, vec!["entry", "advance"])]),
            ],
            "{opt:?}"
        );
        // The elimination of dead arguments reads the behavior of the module, and
        // the one of return lanes none.
        let passes = &lowering.pre_machine_steps.passes;
        assert!(passes[28].func_behavior.is_some() && passes[31].func_behavior.is_some());
        assert!(passes[29].func_behavior.is_none() && passes[30].func_behavior.is_none());
    }
    let lowering = recorded_lowering(source, OptLevel::O0);
    assert_eq!(taken(&lowering, AGGREGATE), []);
}

/// A word a halting terminal carries is no escape for the allocations of the
/// function: the second allocation is used only in a hash, so it moves to the
/// frame. The first allocation's address is returned as a number in one source
/// and not in the other. Where it is, that use is one the promotion does not
/// know, so the allocation stays on the heap and the number returned is a heap
/// address (a frame address would be no other semantics, as the run chooses
/// addresses); where it is not, the allocation is dead and goes. The source IR
/// of both verifies.
#[test]
fn pre_machine_steps_keep_the_allocation_whose_address_a_word_returns() {
    let body = |address: &str| {
        format!(
            r#"
target = "evm-ethereum-osaka"

func public %entry() {{
    block0:
        v0.i256 = evm_calldata_load 0.i32;
        v1.*i8 = evm_malloc 32.i256;
        v2.i256 = ptr_to_int v1 i256;
        mstore v2 v0 i256;
        v3.*i8 = evm_malloc 32.i256;
        v4.i256 = ptr_to_int v3 i256;
        mstore v4 v0 i256;
        v5.i256 = evm_keccak256 v4 32.i256;
        evm_sstore 1.i256 v5;
        {address}
}}

object @Contract {{
  section runtime {{
    entry %entry;
  }}
}}
"#
        )
    };
    for opt in [OptLevel::O1, OptLevel::Os, OptLevel::O2] {
        // `v2` is the address of the first allocation: it is returned, or it is not.
        let returned = recorded_lowering(&body("evm_return_word v2;"), opt).source_ir;
        let private = recorded_lowering(&body("evm_return_word v0;"), opt).source_ir;
        for (ir, mallocs, allocas) in [(&returned, 1, 1), (&private, 0, 1)] {
            assert_eq!(
                ir.matches("= evm_malloc ").count(),
                mallocs,
                "{opt:?}: {ir}"
            );
            assert_eq!(ir.matches("= alloca ").count(), allocas, "{opt:?}: {ir}");
            let parsed = parse_module(ir).expect("the source IR parses");
            let report = verify_module(
                &parsed.module,
                &VerifierConfig::for_level(VerificationLevel::Full),
            );
            assert!(!report.has_errors(), "{opt:?}: {report}");
        }
        assert!(
            returned.contains("evm_return_word v"),
            "{opt:?}: {returned}"
        );
    }
}

/// `%entry` returns a word it stored in an allocation of 32 bytes: the raw
/// memory cleanup returns the word by `evm_return_word` instead, and leaves the
/// allocation and the address cast of it, which nothing uses now, to the two
/// passes after: the cast goes with the dead code, the allocation with the
/// load-store pass.
#[test]
fn pre_machine_steps_list_the_reuse_of_terminal_word_buffers() {
    let source = r#"
target = "evm-ethereum-osaka"

func public %entry() {
    block0:
        v0.i256 = evm_calldata_load 0.i32;
        v1.*i8 = evm_malloc 32.i256;
        v2.i256 = ptr_to_int v1 i256;
        mstore v2 v0 i256;
        evm_return v2 32.i256;
}

object @Contract {
  section runtime {
    entry %entry;
  }
}
"#;
    for opt in [OptLevel::O1, OptLevel::Os, OptLevel::O2] {
        let lowering = recorded_lowering(source, opt);
        assert_eq!(
            taken(&lowering, RAW),
            [
                (
                    63,
                    vec![(StepKind::ReuseTerminalWordBuffers, vec!["entry"])]
                ),
                (64, vec![(StepKind::Adce, vec!["entry"])]),
                (65, vec![(StepKind::LoadStore, vec!["entry"])]),
            ],
            "{opt:?}"
        );
        let before = text_before_at(&lowering, 63, "entry");
        let after = step_text(&lowering, StepKind::ReuseTerminalWordBuffers, "entry");
        let cast = "ptr_to_int v1 i256";
        assert!(
            before.contains("evm_malloc 32") && before.contains(cast),
            "{before}"
        );
        assert!(before.contains("mstore v2 v0 i256;"), "{before}");
        assert!(before.contains("evm_return v2 32.i256;"), "{before}");
        assert!(
            after.contains("evm_malloc 32") && after.contains(cast),
            "{after}"
        );
        assert!(after.contains("evm_return_word v0;"), "{after}");
        assert!(
            !after.contains("mstore") && !after.contains("evm_return v"),
            "{after}"
        );
        let passes = &lowering.pre_machine_steps.passes;
        assert!(!text_before_at(&lowering, 65, "entry").contains(cast));
        assert!(text_before_at(&lowering, 65, "entry").contains("evm_malloc 32"));
        assert!(!lowering.source_ir.contains("evm_malloc"));
        // The passes that read the behavior of the module list it.
        assert!(passes[64].func_behavior.is_some() && passes[65].func_behavior.is_some());
        assert!(passes[63].func_behavior.is_none());
    }
    // `-O0` does not reuse the buffer.
    let lowering = recorded_lowering(source, OptLevel::O0);
    assert_eq!(taken(&lowering, RAW), []);
    assert!(lowering.source_ir.contains("evm_malloc"));
}

/// The dead code elimination of the legalization removes a loop that nothing
/// reads, as it may where it proves the loop finite (a counter that steps by
/// one up to a constant), and the step says that it did: its facts name the
/// loop. It does so at `-O0`, where the module is not optimized before.
#[test]
fn pre_machine_steps_evm_legalize_adce_removes_a_finite_loop() {
    let source = r#"
target = "evm-ethereum-osaka"

func public %entry() {
    block0:
        v0.i256 = evm_calldata_load 0.i32;
        jump block1;

    block1:
        v1.i256 = phi (0.i256 block0) (v2 block1);
        v2.i256 = add v1 1.i256;
        v3.i1 = lt v2 10.i256;
        br v3 block1 block2;

    block2:
        mstore 0.i32 v0 i256;
        evm_return 0.i32 32.i32;
}

object @Loop {
  section runtime {
    entry %entry;
  }
}
"#;
    let lowering = early_lowering(
        source,
        OptLevel::O0,
        &[
            (MachinePassKind::EvmLegalize, &["entry"]),
            (MachinePassKind::EvmLegalizeAdce, &["entry"]),
            (MachinePassKind::EvmLegalizeCfgCleanup, &["entry"]),
        ],
    );
    let (before, after) = pass_texts(&lowering, MachinePassKind::EvmLegalizeAdce, "entry");
    assert!(
        before.contains("= phi ") && before.contains("br v"),
        "{before}"
    );
    assert!(
        !after.contains("= phi ") && !after.contains("br v"),
        "{after}"
    );
    let step = &pass_of(&lowering, MachinePassKind::EvmLegalizeAdce).steps[0];
    let [func] = &step.funcs[..] else {
        panic!("one function");
    };
    let [finite] = &func.facts.finite_loops[..] else {
        panic!("{:?}", func.facts);
    };
    assert_eq!((finite.header.0, finite.latch.0, finite.exit.0), (1, 1, 1));
}

/// The loop of `%entry` is one the dead code elimination proves finite, but its
/// counter is read after it, so the loop stays; the step of the legalization
/// that removes the dead sum next to it lists no loop.
#[test]
fn pre_machine_steps_list_no_finite_loop_that_stays() {
    let source = r#"
target = "evm-ethereum-osaka"

func public %entry() {
    block0:
        v0.i256 = evm_calldata_load 0.i32;
        v9.i256 = add v0 3.i256;
        jump block1;

    block1:
        v1.i256 = phi (0.i256 block0) (v2 block1);
        v2.i256 = add v1 1.i256;
        v3.i1 = lt v2 10.i256;
        br v3 block1 block2;

    block2:
        mstore 0.i32 v2 i256;
        evm_return 0.i32 32.i32;
}

object @Loop {
  section runtime {
    entry %entry;
  }
}
"#;
    let lowering = recorded_lowering(source, OptLevel::O0);
    let (before, after) = pass_texts(&lowering, MachinePassKind::EvmLegalizeAdce, "entry");
    assert!(
        before.contains("add v0 3.i256") && !after.contains("add v0 3.i256"),
        "{before}"
    );
    assert!(
        after.contains("= phi ") && after.contains("br v"),
        "{after}"
    );
    let step = &pass_of(&lowering, MachinePassKind::EvmLegalizeAdce).steps[0];
    assert!(step.funcs[0].facts.finite_loops.is_empty());
}

/// A branch whose arms are both dead is made a jump by one round of the dead
/// code elimination, which leaves the comparison it tested dead for the next:
/// each round is a step of its own.
#[test]
fn pre_machine_steps_take_a_step_for_each_round_of_the_dead_code_elimination() {
    let source = r#"
target = "evm-ethereum-osaka"

func public %entry() {
    block0:
        v0.i256 = evm_calldata_load 0.i32;
        v1.i1 = lt v0 5.i256;
        br v1 block1 block2;

    block1:
        v2.i256 = add v0 1.i256;
        jump block3;

    block2:
        v3.i256 = add v0 2.i256;
        jump block3;

    block3:
        mstore 0.i32 v0 i256;
        evm_return 0.i32 32.i32;
}

object @Rounds {
  section runtime {
    entry %entry;
  }
}
"#;
    let lowering = recorded_lowering(source, OptLevel::O0);
    assert_eq!(
        pass_steps(&lowering, MachinePassKind::EvmLegalizeAdce),
        [
            (StepKind::EvmLegalizeAdce, vec!["entry"]),
            (StepKind::EvmLegalizeAdce, vec!["entry"]),
        ]
    );
    let steps = &pass_of(&lowering, MachinePassKind::EvmLegalizeAdce).steps;
    let text = |round: usize| steps[round].funcs[0].out.text.as_str();
    let (before, first, second) = (
        text_before(&lowering, MachinePassKind::EvmLegalizeAdce, "entry"),
        text(0),
        text(1),
    );
    assert!(
        before.contains("br v") && before.contains(" = lt "),
        "{before}"
    );
    assert!(
        !first.contains("br v") && first.contains(" = lt "),
        "{first}"
    );
    assert!(!second.contains(" = lt "), "{second}");
}

/// The cleanup after the legalization is a pass of `-O0` alone: it reads the
/// behavior of the module there, and where it does not run it reads none.
#[test]
fn pre_machine_steps_read_the_behavior_for_the_cleanups_that_ran() {
    let source = fixture("transient_malloc_halting_raw_alloc");
    let lowering = recorded_lowering(&source, OptLevel::O0);
    let pass = pass_of(&lowering, MachinePassKind::PostEvmLegalizeCfgCleanup);
    assert!(!pass.steps.is_empty() && pass.func_behavior.is_some());
    for opt in [OptLevel::O1, OptLevel::Os, OptLevel::O2] {
        let lowering = recorded_lowering(&source, opt);
        let pass = pass_of(&lowering, MachinePassKind::PostEvmLegalizeCfgCleanup);
        assert!(
            pass.steps.is_empty() && pass.func_behavior.is_none(),
            "{opt:?}"
        );
        let cleanup = pass_of(&lowering, MachinePassKind::EvmLegalizeCfgCleanup);
        assert!(cleanup.func_behavior.is_some(), "{opt:?}");
    }
}

/// The cleanup of the memory legalization reads the behavior of the module too:
/// `mem_cleanup` lists it for every function, as the passes before it do.
#[test]
fn pre_machine_steps_read_the_behavior_for_the_memory_cleanup() {
    let source = fixture("aggregate_legalize_dynamic_array_index");
    for opt in [OptLevel::O0, OptLevel::O1] {
        let lowering = recorded_lowering(&source, opt);
        let pass = pass_of(&lowering, MachinePassKind::MemCleanup);
        assert!(!pass.steps.is_empty(), "{opt:?}");
        let behavior = pass.func_behavior.as_ref().expect("a list");
        let listed: Vec<_> = behavior.iter().map(|b| b.func.as_str()).collect();
        for snap in &lowering.pre_machine_steps.lowered {
            assert!(
                listed.contains(&snap.func.as_str()),
                "{opt:?}: {}",
                snap.func
            );
        }
        for kind in [
            MachinePassKind::LegalizeEdgeSplit,
            MachinePassKind::MemLegalize,
        ] {
            assert!(pass_of(&lowering, kind).func_behavior.is_none());
        }
    }
}

/// `%abort` never returns, so the cleanup after the legalization drops the
/// call to `%other` that follows it, which leaves `%other` unreachable: the
/// prune before the validation drops it.
#[test]
fn pre_machine_steps_list_the_post_validate_prune() {
    let source = r#"
target = "evm-ethereum-osaka"

func public %entry() {
    block0:
        call %abort;
        call %other;
        evm_return 0.i8 0.i8;
}

func private %abort() {
    block0:
        evm_revert 0.i8 0.i8;
}

func private %other() {
    block0:
        mstore 0.i32 1.i256 i256;
        return;
}

object @Contract {
  section runtime {
    entry %entry;
  }
}
"#;
    let lowering = early_lowering(
        source,
        OptLevel::O0,
        &[
            (MachinePassKind::EvmLegalize, &["entry", "abort", "other"]),
            (MachinePassKind::PostEvmLegalizeCfgCleanup, &["entry"]),
        ],
    );
    let prune = pass_of(&lowering, MachinePassKind::PostValidatePrune);
    assert_eq!(prune.removed, ["other"]);
    assert!(prune.steps.is_empty() && prune.added.is_empty() && prune.decls.is_none());
    let passes = &lowering.pre_machine_steps.passes;
    assert!(
        passes
            .iter()
            .all(|pass| pass.removed.is_empty() || pass.kind == prune.kind)
    );
}

/// `%entry` sums a local array in a loop, whose strength reduction is in the
/// raw memory cleanup, so only it lists `%entry` where it runs, and not at
/// O0, where the cleanup is skipped. The split at the pipeline's end lists
/// `%entry` at all levels, for the loop's critical edge.
#[test]
fn pre_machine_steps_list_the_raw_memory_cleanup() {
    let source = r#"
target = "evm-ethereum-osaka"

func public %entry() {
    block0:
        v0.i256 = evm_calldata_load 0.i32;
        v1.*[i256; 8] = alloca [i256; 8];
        v2.*i256 = bitcast v1 *i256;
        mstore v2 v0 i256;
        v3.*i256 = gep v1 0.i256 1.i256;
        mstore v3 2.i256 i256;
        v4.*i256 = gep v1 0.i256 2.i256;
        mstore v4 3.i256 i256;
        v5.*i256 = gep v1 0.i256 3.i256;
        mstore v5 4.i256 i256;
        jump block1;

    block1:
        v10.i256 = phi (0.i256 block0) (v14 block1);
        v11.i256 = phi (0.i256 block0) (v12 block1);
        v13.*i256 = gep v1 0.i256 v11;
        v15.i256 = mload v13 i256;
        v14.i256 = add v10 v15;
        v12.i256 = add v11 1.i256;
        v16.i1 = lt v12 4.i256;
        br v16 block1 block2;

    block2:
        mstore 0.i32 v14 i256;
        evm_return 0.i32 32.i32;
}

object @RawLoop {
  section runtime {
    entry %entry;
  }
}
"#;
    let lowering = recorded_lowering(source, OptLevel::O0);
    assert_eq!(
        pre_changes(&lowering),
        only_changes(MachinePassKind::EdgeSplit, &["entry"])
    );
    for opt in [OptLevel::O1, OptLevel::Os, OptLevel::O2] {
        let lowering = recorded_lowering(source, opt);
        assert_eq!(
            pre_changes(&lowering),
            changes_of(&[
                (RAW_MEMORY_CLEANUP, &["entry"]),
                (MachinePassKind::EdgeSplit, &["entry"]),
            ]),
            "{opt:?}"
        );
        let before = text_before(&lowering, MachinePassKind::LoopStrengthReduce, "entry");
        let after = step_text(&lowering, StepKind::LoopStrengthReduce, "entry");
        assert_eq!(before.matches("= phi ").count(), 2, "{opt:?}: {before}");
        assert_eq!(after.matches("= phi ").count(), 3, "{opt:?}: {after}");
        assert!(after.contains("= ptr_to_int "), "{opt:?}: {after}");
    }
}

/// `check_demanded` on the function `machine_steps_record_demanded_bits_of_dropped_mask`
/// records a demand round of, with the demanded bits of `v0`, `v1` and `v2`.
fn check_masked_byte_store(demanded: [u64; 3]) {
    let parsed = parse_module(
        r#"
target = "evm-ethereum-osaka"

func public %f(v0.i256, v1.i256) {
    block0:
        v2.i256 = and v1 255.i256;
        evm_mstore8 v0 v2;
        return;
}
"#,
    )
    .unwrap();
    let func = parsed.module.funcs()[0];
    let demanded = demanded
        .iter()
        .enumerate()
        .map(|(value, &bits)| {
            let bits = if bits == u64::MAX {
                U256::MAX
            } else {
                U256::from(bits)
            };
            (
                parsed.debug.value(func, &format!("v{value}")).unwrap(),
                bits,
            )
        })
        .collect();
    parsed
        .module
        .func_store
        .view(func, |function| check_demanded("f", function, &demanded));
}

#[test]
fn demanded_bits_of_a_masked_byte_store_are_a_post_fixpoint() {
    check_masked_byte_store([u64::MAX, 255, 255]);
}

/// The record omitted the arguments, which read as demanding nothing.
#[test]
#[should_panic(expected = "needs 0xff")]
fn demanded_bits_without_the_arguments_are_not() {
    check_masked_byte_store([0, 0, 255]);
}

/// `%revert__Error..` checks that 32 bytes after the pointer to a 32-byte
/// `evm_malloc` do not wrap, which range analysis decides: `range_branch_simplify`
/// makes the `br` a `jump`, drops the revert block, and lists the ranges of the
/// function before, with a fact for each of its blocks.
#[test]
fn pre_machine_steps_record_the_ranges_of_a_range_branch() {
    let source = fixture("fe_result_and_then_chain_while_loop_struct_repro_unoptimized");
    let name = "revert__Error_hdf7f09d2a5744fe8__3dc0663d0c43952";
    for opt in [OptLevel::O1, OptLevel::Os, OptLevel::O2] {
        let lowering = recorded_lowering(&source, opt);
        assert_eq!(
            pass_steps(&lowering, MachinePassKind::RangeBranchSimplify),
            [(StepKind::RangeBranchSimplify, vec![name])],
            "{opt:?}"
        );
        let (before, after) = pass_texts(&lowering, MachinePassKind::RangeBranchSimplify, name);
        let blocks = block_lines(before).len();
        assert_eq!(blocks, 6, "{opt:?}: {before}");
        assert_eq!(
            before.matches(" br ").count(),
            after.matches(" br ").count() + 1
        );
        let facts = step_facts(&lowering, StepKind::RangeBranchSimplify, name);
        let ranges = facts.ranges.as_ref().unwrap();
        assert_eq!(
            ranges.entry.len() + ranges.unreachable.len(),
            blocks,
            "{opt:?}"
        );
        assert_eq!(ranges.guarded_subs, [], "{opt:?}");
        assert_eq!(facts.known_bits, [], "{opt:?}");
    }
}

/// `%entry` reads five-element arrays by `gep`s with constant indices in the
/// blocks of a loop, whose entry block is the preheader: `licm` moves the
/// `gep`s there and lists them with the blocks they were in, and the
/// `cfg_cleanup` after it lists no hoist.
#[test]
fn pre_machine_steps_record_the_statements_licm_hoists() {
    let source = fixture("fe_commutative_branch_array5_loop_regression");
    for opt in [OptLevel::O1, OptLevel::Os, OptLevel::O2] {
        let lowering = recorded_lowering(&source, opt);
        let hoists = &step_facts(&lowering, StepKind::Licm, "entry").hoists;
        assert_eq!(hoists.len(), 1, "{opt:?}: {hoists:?}");
        let hoist = &hoists[0];
        assert_eq!(
            (hoist.header.0, hoist.preheader.0, hoist.created),
            (4, 0, false)
        );
        // The `gep`s of the two arms of the loop.
        let from: BTreeSet<_> = hoist.hoisted.iter().map(|hoisted| hoisted.from.0).collect();
        assert_eq!(from, BTreeSet::from([5, 7, 8]), "{opt:?}");
        assert!(
            hoist
                .hoisted
                .iter()
                .all(|hoisted| hoisted.why == HoistReason::Speculable)
        );
        let (before, after) = pass_texts(&lowering, MachinePassKind::Licm, "entry");
        let after_lines = block_lines(after);
        let (_, preheader) = after_lines.iter().find(|(block, _)| *block == 0).unwrap();
        let hoisted = hoist.hoisted.len();
        assert!(hoisted > 0 && preheader.len() > hoisted);
        assert_eq!(
            after.matches(" = gep ").count(),
            before.matches(" = gep ").count(),
            "{opt:?}"
        );
        let cleanups = pass_of(&lowering, MachinePassKind::Licm).steps.iter();
        for step in cleanups.filter(|step| step.kind == StepKind::CfgCleanup) {
            assert!(step.funcs.iter().all(|func| func.facts.hoists.is_empty()));
        }
    }
}

/// `%entry` sums the last four words of an eight-word array in a loop whose index falls: the
/// address is `base + 224 - 32 * i` for the induction variable `i`, which `loop_strength_reduce`
/// replaces with a phi that starts at the address of the last word and steps back 32 bytes.
#[test]
fn pre_machine_steps_record_the_strength_reduced_address() {
    let source = fixture("lsr_reverse_sum");
    for opt in [OptLevel::O1, OptLevel::Os, OptLevel::O2] {
        let lowering = recorded_lowering(&source, opt);
        let strength = &step_facts(&lowering, StepKind::LoopStrengthReduce, "entry").strength;
        let [family] = &strength[..] else {
            panic!("{opt:?}: {strength:?}")
        };
        assert_eq!(
            (
                family.step,
                family.coeff_bytes,
                family.const_bytes,
                family.step_bytes
            ),
            (1, -32, 224, -32),
            "{opt:?}"
        );
        assert_eq!(
            family.init,
            GvnOperand::Imm(Immediate::zero(Type::I256)),
            "{opt:?}"
        );
        assert!(matches!(family.base, Some(GvnOperand::Value(_))), "{opt:?}");
        assert_eq!(family.users.len(), 1, "{opt:?}");
        assert_eq!(family.users[0].offset_bytes, 0, "{opt:?}");
        let (before, after) = pass_texts(&lowering, MachinePassKind::LoopStrengthReduce, "entry");
        assert_eq!(
            after.matches(" = phi ").count(),
            before.matches(" = phi ").count() + 1
        );
    }
}

/// The facts of the first step of the pass `at` of `pre_machine_steps` that lists `func`.
fn facts_at<'a>(lowering: &'a SectionLowering, at: usize, func: &str) -> &'a StepFacts {
    let steps = &lowering.pre_machine_steps.passes[at].steps;
    let step = steps.iter().flat_map(|step| &step.funcs);
    &step
        .into_iter()
        .find(|step| step.out.func == func)
        .unwrap()
        .facts
}

/// `%entry` stores constants to two arrays and reads them back in the arms of a loop: the
/// raw memory cleanup replaces each load with the constant its store wrote, and the stores,
/// which nothing reads then, go. The step lists each load with its store, and each store as
/// dead.
#[test]
fn pre_machine_steps_record_what_load_store_removes() {
    let source = fixture("fe_commutative_branch_array5_loop_regression");
    for opt in [OptLevel::O1, OptLevel::Os, OptLevel::O2] {
        let lowering = recorded_lowering(&source, opt);
        let facts = facts_at(&lowering, 51, "entry")
            .load_store
            .as_ref()
            .unwrap();
        assert_eq!(facts.dead_mallocs, [], "{opt:?}");
        assert_eq!(facts.forwarded.len(), 10, "{opt:?}");
        let dead: BTreeSet<_> = facts
            .removed_stores
            .iter()
            .inspect(|removed| assert_eq!(removed.why, StoreRemoval::Dead, "{opt:?}"))
            .map(|removed| removed.inst)
            .collect();
        for forwarded in &facts.forwarded {
            assert!(matches!(forwarded.value, GvnOperand::Imm(_)), "{opt:?}");
            let AvailSource::Store(store) = forwarded.source else {
                panic!("{opt:?}: {forwarded:?}")
            };
            assert!(dead.contains(&store), "{opt:?}: {forwarded:?}");
        }
    }
}

/// `%main_root` of the regression forwards one load from the entry of its block, and others
/// from the stores before them, in the first memory cleanup.
#[test]
fn pre_machine_steps_record_where_load_store_found_the_value() {
    let source = fixture("chz_castling_rights_gvn_regression");
    for opt in [OptLevel::O1, OptLevel::Os, OptLevel::O2] {
        let lowering = recorded_lowering(&source, opt);
        let facts = facts_at(&lowering, 34, "main_root")
            .load_store
            .as_ref()
            .unwrap();
        let sources: BTreeSet<_> = facts
            .forwarded
            .iter()
            .map(|forwarded| match forwarded.source {
                AvailSource::Store(_) => "store",
                AvailSource::Load(_) => "load",
                AvailSource::Entry => "entry",
            })
            .collect();
        assert_eq!(sources, BTreeSet::from(["entry", "store"]), "{opt:?}");
    }
}

/// A function whose `v2` a step removed, and the step: `v2` was `v1 + 0`, so `v1` replaced it.
fn removed_sum(gvn: GvnFacts) -> (FuncSnap, FuncSnap, StepFacts) {
    let snap = |text: &str| FuncSnap {
        func: "f".to_string(),
        func_ref: FuncRef::from_u32(0),
        text: text.to_string(),
        insts: Vec::new(),
    };
    let input = "func public %f(v0.i256) -> i256 {\n    block0:\n        v1.i256 = add v0 1.i256;\n        v2.i256 = add v1 0.i256;\n        return v2;\n}\n";
    let output = "func public %f(v0.i256) -> i256 {\n    block0:\n        v1.i256 = add v0 1.i256;\n        return v1;\n}\n";
    let facts = StepFacts {
        gvn: Some(gvn),
        ..StepFacts::default()
    };
    (snap(input), snap(output), facts)
}

#[test]
fn a_removed_value_in_the_class_facts_is_replaced() {
    let class = vec![(
        ValueId::from_u32(2),
        GvnOperand::Value(ValueId::from_u32(1)),
    )];
    let (input, output, facts) = removed_sum(GvnFacts {
        class,
        ..GvnFacts::default()
    });
    check_gvn_replaced(&input, &output, &facts);
}

#[test]
fn a_removed_value_in_the_phi_facts_is_replaced() {
    let (input, output, facts) = removed_sum(GvnFacts {
        value_phis: vec![(ValueId::from_u32(2), ValueId::from_u32(9))],
        ..GvnFacts::default()
    });
    check_gvn_replaced(&input, &output, &facts);
}

#[test]
#[should_panic(expected = "GVN removes v2")]
fn a_removed_value_the_facts_do_not_list_is_not_replaced() {
    let (input, output, facts) = removed_sum(GvnFacts::default());
    check_gvn_replaced(&input, &output, &facts);
}
