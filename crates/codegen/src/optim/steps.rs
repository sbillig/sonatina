//! The steps a pass reports while it transforms a function, for the record
//! of the machine stage (`object::lowering::MachineSteps`) and of the module
//! optimizer (`object::module_steps::ModuleSteps`).

use std::{collections::BTreeMap, mem};

use rustc_hash::FxHashSet;
use sonatina_ir::{
    Function, Module,
    ir_writer::{FuncWriter, ModuleWriter},
    module::FuncRef,
};

use super::pipeline::Pass;
use crate::{
    analysis::func_behavior,
    isa::evm::LateCleanupProfile,
    object::{
        lowering::{
            FuncSnap, FuncStep, FuncSummary, MachinePass, MachinePassKind, MachineStep,
            MachineSteps, StepFacts, StepKind,
        },
        module_steps::{
            InlineShape, InlineSite, ModuleFuncStep, ModulePass, ModuleStep, ModuleSteps,
            line_edits, rebuild,
        },
    },
};

impl FuncSnap {
    pub(crate) fn capture(func_ref: FuncRef, func: &Function) -> Self {
        Self {
            func: func.ctx().func_sig(func_ref, |sig| sig.name().to_string()),
            func_ref,
            text: FuncWriter::new(func_ref, func).dump_string(),
            insts: func
                .layout
                .iter_block()
                .map(|block| func.layout.iter_inst(block).collect())
                .collect(),
        }
    }
}

/// The steps of one function in the pass, or in the passes that run on it one
/// after another, that a recorder is told to expect.
pub(crate) struct StepLog {
    /// The function as the last step left it.
    pub(crate) snap: FuncSnap,
    /// The steps of the passes that ended (`next_pass`), in order.
    finished: Vec<Vec<LoggedStep>>,
    /// The steps of the pass running.
    pub(crate) steps: Vec<LoggedStep>,
}

/// A step as `(kind, phase, round, step)`, with `step` only if it changed
/// the function.
type LoggedStep = (StepKind, usize, usize, Option<FuncStep>);

impl StepLog {
    pub(crate) fn new(snap: FuncSnap) -> Self {
        Self {
            snap,
            finished: Vec::new(),
            steps: Vec::new(),
        }
    }

    /// Records, if `log` records, a step of `kind` that left `func` as it
    /// is, relying on `facts`.
    ///
    /// `phase` numbers the steps of a pass in the order a pass may take them,
    /// so a function that skips some still lines up with the others; the
    /// steps of a phase in a row are its rounds.
    pub(crate) fn step(
        log: &mut Option<&mut Self>,
        phase: usize,
        kind: StepKind,
        func: &Function,
        facts: Option<StepFacts>,
    ) {
        let Some(log) = log else {
            return;
        };
        let round = match log.steps.last() {
            Some(&(_, last, round, _)) if last == phase => round + 1,
            _ => 0,
        };
        let out = FuncSnap::capture(log.snap.func_ref, func);
        let step = (out != log.snap).then(|| {
            log.snap = out.clone();
            FuncStep {
                out,
                facts: facts.unwrap_or_default(),
            }
        });
        log.steps.push((kind, phase, round, step));
    }

    /// Ends, if `log` records, the pass the steps so far belong to: the next
    /// step belongs to the next of the passes the recorder expects.
    pub(crate) fn next_pass(log: &mut Option<&mut Self>) {
        if let Some(log) = log {
            log.finished.push(mem::take(&mut log.steps));
        }
    }
}

/// The declarations of `module` as the module writer writes them: what the
/// functions of a section are read with. Reads the module only.
pub(crate) fn decls_text(module: &Module) -> String {
    ModuleWriter::new(module).decls_string()
}

/// Whether passes of `kind` read the function behavior of the module.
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

/// The record of the module optimizer, made of each pass as it ends.
struct ModuleRecord {
    /// Each function's text as the passes so far leave it, in the module's
    /// order.
    texts: Vec<(String, String)>,
    passes: Vec<ModulePass>,
    /// The call of each inline step of the running pass.
    sites: Vec<InlineSite>,
}

impl ModuleRecord {
    fn text(&self, name: &str) -> &str {
        self.texts
            .iter()
            .find(|(func, _)| func == name)
            .map(|(_, text)| text.as_str())
            .expect("the record follows the function")
    }

    /// Adds `pass`: each change of a function as line edits against its text
    /// before, but each inline step as its call, if the caller's text after it
    /// is what `rebuild` makes; an inline step it does not make is an
    /// `InlineDiff`.
    fn push(&mut self, pass: MachinePass) {
        let mut sites = mem::take(&mut self.sites).into_iter();
        let mut steps = Vec::with_capacity(pass.steps.len());
        for step in pass.steps {
            let inline = matches!(step.kind, StepKind::InlineTrivial | StepKind::InlineFull);
            let mut kind = step.kind;
            let mut funcs = Vec::with_capacity(step.funcs.len());
            for FuncStep { out, facts } in step.funcs {
                let site = inline.then(|| sites.next().expect("each inline step has its call"));
                let before = self.text(&out.func);
                let rebuilt = site.as_ref().is_some_and(|site| {
                    self.texts.iter().any(|(func, callee)| {
                        *func == site.callee
                            && rebuild(before, callee, site).is_ok_and(|text| text == out.text)
                    })
                });
                if inline && !rebuilt {
                    kind = StepKind::InlineDiff;
                }
                let edits = if rebuilt {
                    Vec::new()
                } else {
                    line_edits(before, &out.text)
                };
                let (_, text) = self
                    .texts
                    .iter_mut()
                    .find(|(func, _)| *func == out.func)
                    .expect("the record follows the function");
                *text = out.text;
                funcs.push(ModuleFuncStep {
                    func: out.func,
                    edits,
                    inline: site,
                    facts,
                });
            }
            steps.push(ModuleStep { kind, funcs });
        }
        self.texts.retain(|(func, _)| !pass.removed.contains(func));
        let added: Vec<_> = pass
            .added
            .into_iter()
            .map(|snap| (snap.func, snap.text))
            .collect();
        self.texts.extend(added.iter().cloned());
        self.passes.push(ModulePass {
            kind: pass.kind,
            decls: pass.decls,
            added,
            removed: pass.removed,
            steps,
        });
    }
}

/// Records the passes over a section's functions (`MachineSteps`), or over a
/// module (`ModuleSteps`), as they run.
pub(crate) struct StepRecorder {
    lowered: Vec<FuncSnap>,
    /// The declarations `lowered` is read with, if the record has them, and the
    /// declarations as the last pass left them.
    start_decls: Option<String>,
    decls: Option<String>,
    passes: Vec<MachinePass>,
    /// Each function as the last pass left it, in the section's order.
    current: Vec<FuncSnap>,
    /// The passes running, in order, each with the function behavior it reads.
    running: Option<Vec<(MachinePassKind, Option<Vec<FuncSummary>>)>>,
    /// The pass of a module recorded by its result.
    running_module: Option<MachinePassKind>,
    /// The steps the running module pass took one function at a time.
    module_pass_steps: Vec<MachineStep>,
    /// For the record of the module optimizer, which takes the passes as they
    /// end, and whose passes list no function behavior.
    module: Option<ModuleRecord>,
}

impl StepRecorder {
    /// Starts the record of `funcs` of `module` as they are.
    pub(crate) fn new(module: &Module, funcs: &[FuncRef]) -> Self {
        let lowered: Vec<_> = funcs
            .iter()
            .map(|&func| {
                module
                    .func_store
                    .view(func, |function| FuncSnap::capture(func, function))
            })
            .collect();
        Self {
            current: lowered.clone(),
            lowered,
            start_decls: None,
            decls: None,
            passes: Vec::new(),
            running: None,
            running_module: None,
            module_pass_steps: Vec::new(),
            module: None,
        }
    }

    /// `new`, which also records the declarations of `module`, and the
    /// changes of passes to the set of its functions.
    pub(crate) fn new_with_decls(module: &Module, funcs: &[FuncRef]) -> Self {
        let decls = decls_text(module);
        Self {
            start_decls: Some(decls.clone()),
            decls: Some(decls),
            ..Self::new(module, funcs)
        }
    }

    /// Starts the record of the module optimizer on `module` as it is, which
    /// follows all its functions and its declarations.
    pub(crate) fn for_module(module: &Module) -> Self {
        let recorder = Self::new_with_decls(module, &module.funcs());
        let texts = recorder
            .current
            .iter()
            .map(|snap| (snap.func.clone(), snap.text.clone()))
            .collect();
        Self {
            lowered: Vec::new(),
            module: Some(ModuleRecord {
                texts,
                passes: Vec::new(),
                sites: Vec::new(),
            }),
            ..recorder
        }
    }

    pub(crate) fn finish_module(self) -> ModuleSteps {
        ModuleSteps {
            passes: self
                .module
                .expect("a record of the module optimizer")
                .passes,
        }
    }

    /// Adds `pass` to the record.
    fn push(&mut self, pass: MachinePass) {
        match &mut self.module {
            Some(module) => module.push(pass),
            None => self.passes.push(pass),
        }
    }

    pub(crate) fn finish(self, profile: LateCleanupProfile) -> MachineSteps {
        MachineSteps {
            profile,
            lowered: self.lowered,
            decls: self.start_decls,
            passes: self.passes,
        }
    }

    /// Checks, in a debug build, that the module is as the last pass left it:
    /// its functions, and for a record with declarations the set of them, which
    /// no function may join or leave outside the recorded passes, and its
    /// declarations.
    fn assert_unchanged(&self, module: &Module, what: &str) {
        debug_assert!(
            self.decls.is_none() || {
                let mut known: Vec<_> = self.current.iter().map(|snap| snap.func_ref).collect();
                known.sort_unstable();
                module.func_store.funcs() == known
            },
            "{what}: a function joined or left the module outside the recorded passes"
        );
        debug_assert!(
            self.current.iter().all(|snap| {
                module.func_store.view(snap.func_ref, |function| {
                    FuncSnap::capture(snap.func_ref, function) == *snap
                })
            }),
            "{what}: a function changed outside the recorded passes"
        );
        debug_assert!(
            self.decls
                .as_ref()
                .is_none_or(|decls| *decls == decls_text(module)),
            "{what}: the declarations changed outside the recorded passes"
        );
    }

    /// The declarations after the passes just recorded, if they differ from
    /// the last recorded.
    fn changed_decls(&mut self, module: &Module) -> Option<String> {
        let decls = self.decls.as_mut()?;
        let now = decls_text(module);
        (now != *decls).then(|| {
            decls.clone_from(&now);
            now
        })
    }

    /// Starts the passes `kinds` over `module`: the log of each function, in
    /// the section's order. Nothing else changes a function between passes,
    /// or a step would take the change for its own.
    pub(crate) fn begin_passes(
        &mut self,
        module: &Module,
        kinds: &[MachinePassKind],
    ) -> Vec<StepLog> {
        self.assert_unchanged(module, &format!("{kinds:?}"));
        // The passes that read function effects, of calls in particular.
        self.running = Some(
            kinds
                .iter()
                .map(|&kind| {
                    (
                        kind,
                        (self.module.is_none() && reads_behavior(kind))
                            .then(|| func_behavior::export(module)),
                    )
                })
                .collect(),
        );
        mem::take(&mut self.current)
            .into_iter()
            .map(StepLog::new)
            .collect()
    }

    /// Ends the running passes with the logs of the functions, in the
    /// section's order: the steps of a phase and round of every function
    /// are one step. Any change of the declarations of `module` since the
    /// passes began is recorded with the first of them.
    pub(crate) fn end_passes(&mut self, module: &Module, logs: Vec<StepLog>) {
        let running = self.running.take().expect("passes are running");
        let mut steps = BTreeMap::<_, MachineStep>::new();
        for log in logs {
            for (pass, logged) in log.finished.into_iter().chain([log.steps]).enumerate() {
                for (step_kind, phase, round, step) in logged {
                    let merged = steps
                        .entry((pass, phase, round))
                        .or_insert_with(|| MachineStep {
                            kind: step_kind,
                            funcs: Vec::new(),
                        });
                    assert_eq!(
                        merged.kind, step_kind,
                        "{:?}: functions disagree on the kind of a step",
                        running[pass].0
                    );
                    merged.funcs.extend(step);
                }
            }
            self.current.push(log.snap);
        }
        let mut passes: Vec<_> = running
            .into_iter()
            .map(|(kind, func_behavior)| MachinePass {
                kind,
                func_behavior,
                decls: None,
                added: Vec::new(),
                removed: Vec::new(),
                steps: Vec::new(),
            })
            .collect();
        passes[0].decls = self.changed_decls(module);
        for ((pass, ..), step) in steps {
            if !step.funcs.is_empty() {
                passes[pass].steps.push(step);
            }
        }
        for pass in passes {
            self.push(pass);
        }
    }

    /// Records the pass `kind` as one that did not run: it has no step, and
    /// lists no function behavior, which it read none of.
    pub(crate) fn record_empty_pass(&mut self, module: &Module, kind: MachinePassKind) {
        self.assert_unchanged(module, &format!("{kind:?}"));
        self.push(MachinePass {
            kind,
            func_behavior: None,
            decls: None,
            added: Vec::new(),
            removed: Vec::new(),
            steps: Vec::new(),
        });
    }

    /// Starts the pass `kind`, which `end_module_pass` records by what it
    /// changed of the module, whichever of its functions it adds, drops or
    /// changes, and its declarations.
    pub(crate) fn begin_module_pass(&mut self, module: &Module, kind: MachinePassKind) {
        self.assert_unchanged(module, &format!("{kind:?}"));
        self.running_module = Some(kind);
    }

    /// Records, in the module pass running, the step that inlined `site` into
    /// `func` of `module`, changing it alone.
    pub(crate) fn inline_step(&mut self, module: &Module, func: FuncRef, site: InlineSite) {
        let pass = self.running_module.expect("a module pass is running");
        let kind = match site.shape {
            InlineShape::Full => StepKind::InlineFull,
            _ => StepKind::InlineTrivial,
        };
        let snap = self
            .current
            .iter_mut()
            .find(|snap| snap.func_ref == func)
            .expect("the record follows the function");
        let out = module
            .func_store
            .view(func, |function| FuncSnap::capture(func, function));
        assert!(out != *snap, "{pass:?}: a {kind:?} step changed nothing");
        snap.clone_from(&out);
        self.module_pass_steps.push(MachineStep {
            kind,
            funcs: vec![FuncStep {
                out,
                facts: StepFacts::default(),
            }],
        });
        self.module
            .as_mut()
            .expect("inline steps are of the module optimizer")
            .sites
            .push(site);
    }

    /// Ends the pass `begin_module_pass` started: its steps are those
    /// `inline_step` recorded, and then a step of kind `step`, if it has
    /// one, that lists the other functions it changed, in the section's
    /// order; the pass lists the functions it added, as they are now, and the
    /// names of those it dropped. `order` is the functions of `module` in the
    /// order the next passes keep them in.
    pub(crate) fn end_module_pass(
        &mut self,
        module: &Module,
        step: Option<StepKind>,
        order: Option<&[FuncRef]>,
    ) {
        let kind = self
            .running_module
            .take()
            .expect("a module pass is running");
        // A record with declarations follows the set of functions of the
        // module; the others have the functions they began with.
        let follows = self.decls.is_some();
        let present: FxHashSet<_> = module.func_store.funcs().into_iter().collect();
        let known: FxHashSet<_> = self.current.iter().map(|snap| snap.func_ref).collect();
        let mut removed = Vec::new();
        let mut changed = Vec::new();
        let mut next = Vec::new();
        for snap in mem::take(&mut self.current) {
            if follows && !present.contains(&snap.func_ref) {
                removed.push(snap.func);
                continue;
            }
            let out = module.func_store.view(snap.func_ref, |function| {
                FuncSnap::capture(snap.func_ref, function)
            });
            if out != snap {
                changed.push(FuncStep {
                    out: out.clone(),
                    facts: StepFacts::default(),
                });
            }
            next.push(out);
        }
        let mut added: Vec<_> = present
            .difference(&known)
            .copied()
            .filter(|_| follows)
            .collect();
        added.sort_unstable();
        let added: Vec<_> = added
            .into_iter()
            .map(|func| {
                module
                    .func_store
                    .view(func, |function| FuncSnap::capture(func, function))
            })
            .collect();
        next.extend(added.iter().cloned());
        if let Some(order) = order {
            assert_eq!(order.len(), next.len(), "{kind:?}: the functions kept");
            let rank: BTreeMap<_, _> = order.iter().enumerate().map(|(i, &f)| (f, i)).collect();
            next.sort_by_key(|snap| rank[&snap.func_ref]);
        }
        self.current = next;
        assert!(
            step.is_some() || changed.is_empty(),
            "{kind:?}: a pass without a step changed a function"
        );
        let decls = self.changed_decls(module);
        let mut steps = mem::take(&mut self.module_pass_steps);
        steps.extend(
            step.filter(|_| !changed.is_empty())
                .map(|kind| MachineStep {
                    kind,
                    funcs: changed,
                }),
        );
        let func_behavior =
            (self.module.is_none() && reads_behavior(kind)).then(|| func_behavior::export(module));
        self.push(MachinePass {
            kind,
            func_behavior,
            decls,
            added,
            removed,
            steps,
        });
    }

    /// Runs `run`, which changes functions of `module`, recorded, if
    /// `recorder` records, as the pass `kind` of one step of kind `step`.
    pub(crate) fn run_module_pass<R>(
        recorder: Option<&mut Self>,
        module: &Module,
        (kind, step): (MachinePassKind, StepKind),
        run: impl FnOnce() -> R,
    ) -> R {
        let Some(recorder) = recorder else {
            return run();
        };
        recorder.begin_module_pass(module, kind);
        let result = run();
        recorder.end_module_pass(module, Some(step), None);
        result
    }

    /// Runs `run` on each of `funcs` of `module` in turn, which takes the
    /// passes `kinds` one after another on the function and reports their
    /// steps to the log it is given, if `recorder` records. The record is as
    /// if each pass ran on all of `funcs` before the next: the passes of a
    /// function must not depend on the others.
    pub(crate) fn run_passes(
        recorder: Option<&mut Self>,
        module: &Module,
        funcs: &[FuncRef],
        kinds: &[MachinePassKind],
        mut run: impl FnMut(FuncRef, &mut Function, Option<&mut StepLog>),
    ) {
        let Some(recorder) = recorder else {
            for &func in funcs {
                module
                    .func_store
                    .modify(func, |function| run(func, function, None));
            }
            return;
        };
        let mut logs = recorder.begin_passes(module, kinds);
        for (&func, log) in funcs.iter().zip(&mut logs) {
            debug_assert_eq!(func, log.snap.func_ref, "the logs follow the functions");
            module
                .func_store
                .modify(func, |function| run(func, function, Some(log)));
        }
        recorder.end_passes(module, logs);
    }

    /// Runs `run` on each of `funcs` of `module` in turn, recorded, if
    /// `recorder` records, as the pass `kind` of one step of kind `step`.
    pub(crate) fn run_pass(
        recorder: Option<&mut Self>,
        module: &Module,
        funcs: &[FuncRef],
        kind: (MachinePassKind, StepKind),
        mut run: impl FnMut(&mut Function),
    ) {
        Self::run_module_pass(recorder, module, kind, || {
            for &func in funcs {
                module.func_store.modify(func, &mut run);
            }
        });
    }
}

impl From<Pass> for MachinePassKind {
    fn from(pass: Pass) -> Self {
        match pass {
            Pass::CfgCleanup => Self::CfgCleanup,
            Pass::BranchCanonicalize => Self::BranchCanonicalize,
            Pass::ScalarCanonicalize => Self::ScalarCanonicalize,
            Pass::KnownBitsSimplify => Self::KnownBitsSimplify,
            Pass::Sccp => Self::Sccp,
            Pass::Gvn => Self::Gvn,
            Pass::Adce => Self::Adce,
            Pass::AggregateCombine => Self::AggregateCombine,
            Pass::AggregateScalarize => Self::AggregateScalarize,
            Pass::Licm => Self::Licm,
            Pass::LoadStore => Self::LoadStore,
            Pass::CheckedArithElim => Self::CheckedArithElim,
            Pass::MergeIndexChecks => Self::MergeIndexChecks,
            Pass::RangeBranchSimplify => Self::RangeBranchSimplify,
            Pass::LoopStrengthReduce => Self::LoopStrengthReduce,
            Pass::ObjectLoadStore => Self::ObjectLoadStore,
            Pass::JumpThread => Self::JumpThread,
            Pass::LoopRotate => Self::LoopRotate,
            Pass::LoopUnrollSmall => Self::LoopUnrollSmall,
            Pass::CodeSink => Self::CodeSink,
            Pass::BitScan => Self::BitScan,
            _ => unreachable!("{pass:?} reports no steps"),
        }
    }
}

#[cfg(test)]
mod tests {
    use sonatina_parser::parse_module;

    use super::StepRecorder;
    use crate::{
        isa::evm::LateCleanupProfile,
        object::lowering::{MachinePassKind, StepKind},
        optim::pipeline::{Pass, PassOptions, run_function_pass_round},
        transform::aggregate::cleanup_dead_aggregate_alloca_trees,
    };

    /// SCCP returns right after its first cleanup for `%g`, which has no
    /// body, and then `Pass::Sccp` cleans up: `%f`'s prune, and its cleanup
    /// merging the blocks the prune left, still line up with nothing of
    /// `%g`'s.
    #[test]
    fn steps_of_a_function_that_skips_phases_line_up_by_phase() {
        let parsed = parse_module(
            r#"
target = "evm-ethereum-osaka"

declare external %g();

func public %f(v0.i256) -> i256 {
    block0:
        br 1.i1 block1 block2;

    block1:
        return v0;

    block2:
        return 0.i256;
}
"#,
        )
        .unwrap();
        let funcs = parsed.module.funcs();
        let mut recorder = StepRecorder::new(&parsed.module, &funcs);
        run_function_pass_round(
            &parsed.module,
            &[Pass::Sccp],
            &mut true,
            Some(&funcs),
            Some(&mut recorder),
            PassOptions::default(),
        );
        let steps = recorder.finish(LateCleanupProfile::Speed);
        let kinds: Vec<_> = steps.passes[0].steps.iter().map(|step| step.kind).collect();
        assert_eq!(kinds, [StepKind::SccpPrune, StepKind::CfgCleanup]);
    }

    /// The passes of the rounds of the cleanups of the EVM pipeline that took no
    /// steps in the machine stage, and those of the module optimizer's rounds
    /// only, record a step of the kind of the pass on the module of the
    /// fixture the pass is tested with, where it changes something.
    #[test]
    fn the_passes_of_the_cleanups_record_a_step_of_their_kind() {
        macro_rules! fixture {
            ($path:literal) => {
                include_str!(concat!("../../../filecheck/fixtures/", $path))
            };
        }
        for (pass, kinds, source) in [
            (
                Pass::AggregateCombine,
                &[StepKind::AggregateCombine][..],
                fixture!("aggregate_combine/basic.sntn"),
            ),
            (
                Pass::AggregateScalarize,
                &[StepKind::AggregateScalarize],
                fixture!("aggregate_scalarize/basic.sntn"),
            ),
            (
                Pass::LoadStore,
                &[StepKind::LoadStore],
                fixture!("load_store/surface_behavior.sntn"),
            ),
            (
                Pass::Licm,
                &[StepKind::Licm, StepKind::CfgCleanup],
                fixture!("licm/basic.sntn"),
            ),
            (
                Pass::CheckedArithElim,
                &[StepKind::CheckedArithElim],
                fixture!("checked_arith_elim/checked_ops.sntn"),
            ),
            (
                Pass::MergeIndexChecks,
                &[StepKind::MergeIndexChecks],
                fixture!("merge_index_checks/consecutive_indexes.sntn"),
            ),
            (
                Pass::RangeBranchSimplify,
                &[StepKind::RangeBranchSimplify],
                fixture!("range_branch_simplify/basic.sntn"),
            ),
            (
                Pass::LoopStrengthReduce,
                &[StepKind::LoopStrengthReduce],
                fixture!("loop_strength_reduce/forward_gep.sntn"),
            ),
            (
                Pass::JumpThread,
                &[StepKind::JumpThread],
                fixture!("jump_thread/basic.sntn"),
            ),
            (
                Pass::LoopRotate,
                &[StepKind::LoopRotate],
                fixture!("loop_rotate/basic.sntn"),
            ),
            (
                Pass::LoopUnrollSmall,
                &[StepKind::LoopUnrollSmall],
                fixture!("loop_unroll_small/basic.sntn"),
            ),
            (
                Pass::CodeSink,
                &[StepKind::CodeSink],
                fixture!("code_sink/basic.sntn"),
            ),
            (
                Pass::BitScan,
                &[StepKind::BitScan],
                include_str!("../../test_files/evm/msb_search.sntn"),
            ),
            (
                Pass::ObjectLoadStore,
                &[StepKind::ObjectLoadStore],
                r#"
target = "evm-ethereum-osaka"

func public %f(v0.i256) -> i256 {
    block0:
        v1.objref<i256> = obj.alloc i256;
        obj.store v1 v0;
        v2.i256 = obj.load v1;
        return v2;
}
"#,
            ),
        ] {
            let parsed = parse_module(source).unwrap();
            let funcs = parsed.module.funcs();
            let mut recorder = StepRecorder::new(&parsed.module, &funcs);
            run_function_pass_round(
                &parsed.module,
                &[pass],
                &mut true,
                Some(&funcs),
                Some(&mut recorder),
                PassOptions::default(),
            );
            let steps = recorder.finish(LateCleanupProfile::Speed);
            let recorded = &steps.passes[0];
            assert_eq!(recorded.kind, pass.into(), "{pass:?}");
            assert_eq!(
                recorded.steps.first().map(|step| step.kind),
                Some(kinds[0]),
                "{pass:?}"
            );
            for step in &recorded.steps {
                assert!(kinds.contains(&step.kind), "{pass:?}: {:?}", step.kind);
            }
        }
    }

    /// The cleanup of dead aggregate slots takes a step for each of its phases that changes
    /// something, as the cleanup of the memory legalization does: a slot nothing reads goes
    /// with its stores, and the value stored goes with the dead code.
    #[test]
    fn the_cleanup_of_dead_slots_records_its_steps() {
        let parsed = parse_module(
            r#"
target = "evm-ethereum-osaka"

func public %f(v0.i256) {
    block0:
        v1.*[i256; 2] = alloca [i256; 2];
        v2.*i256 = gep v1 0.i256 1.i256;
        v3.i256 = add v0 1.i256;
        mstore v2 v3 i256;
        evm_stop;
}
"#,
        )
        .unwrap();
        let funcs = parsed.module.funcs();
        let mut recorder = StepRecorder::new(&parsed.module, &funcs);
        StepRecorder::run_passes(
            Some(&mut recorder),
            &parsed.module,
            &funcs,
            &[MachinePassKind::DeadAllocaTrees],
            |_, function, mut steps| {
                cleanup_dead_aggregate_alloca_trees(
                    function,
                    &parsed.module.ctx,
                    steps.as_deref_mut(),
                );
            },
        );
        let steps = recorder.finish(LateCleanupProfile::Speed);
        let kinds: Vec<_> = steps.passes[0].steps.iter().map(|step| step.kind).collect();
        assert_eq!(kinds, [StepKind::DeadSlots, StepKind::MemAdce]);
        assert!(
            !steps.passes[0].steps[0].funcs[0]
                .out
                .text
                .contains("alloca")
        );
    }

    const TWO_FUNCS: &str = r#"
target = "evm-ethereum-osaka"

func private %f() {
    block0:
        return;
}

func private %g() {
    block0:
        return;
}
"#;

    /// A record that began with `%f` alone does not take `%g`, which the
    /// module has, for a function it follows.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "a function joined or left the module")]
    fn a_function_added_between_passes_is_noticed() {
        let parsed = parse_module(TWO_FUNCS).unwrap();
        let funcs = parsed.module.funcs();
        let recorder = StepRecorder::new_with_decls(&parsed.module, &funcs[..1]);
        recorder.assert_unchanged(&parsed.module, "test");
    }

    /// A function dropped between passes is noticed with a message of its own.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "a function joined or left the module")]
    fn a_function_dropped_between_passes_is_noticed() {
        let parsed = parse_module(TWO_FUNCS).unwrap();
        let funcs = parsed.module.funcs();
        let recorder = StepRecorder::new_with_decls(&parsed.module, &funcs);
        parsed.module.remove_func(funcs[1]);
        recorder.assert_unchanged(&parsed.module, "test");
    }

    /// A record of the functions it was given, as the machine stage's is, does not
    /// follow the set of functions of its module.
    #[test]
    fn a_record_without_declarations_does_not_follow_the_functions() {
        let parsed = parse_module(TWO_FUNCS).unwrap();
        let funcs = parsed.module.funcs();
        let recorder = StepRecorder::new(&parsed.module, &funcs[..1]);
        recorder.assert_unchanged(&parsed.module, "test");
    }

    /// A record that follows the functions of its module takes them all.
    #[test]
    fn a_record_with_the_functions_of_its_module_is_unchanged() {
        let parsed = parse_module(TWO_FUNCS).unwrap();
        let funcs = parsed.module.funcs();
        let recorder = StepRecorder::new_with_decls(&parsed.module, &funcs);
        recorder.assert_unchanged(&parsed.module, "test");
    }
}
