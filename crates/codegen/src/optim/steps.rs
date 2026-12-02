//! The steps a pass reports while it transforms a function, for the record
//! of the machine stage (`object::lowering::MachineSteps`).

use std::{collections::BTreeMap, mem};

use sonatina_ir::{Function, Module, ir_writer::FuncWriter, module::FuncRef};

use super::pipeline::Pass;
use crate::{
    analysis::func_behavior,
    isa::evm::LateCleanupProfile,
    object::lowering::{
        FuncSnap, FuncStep, FuncSummary, MachinePass, MachinePassKind, MachineStep, MachineSteps,
        StepFacts, StepKind,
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

/// Records the passes over a section's functions (`MachineSteps`) as they
/// run.
pub(crate) struct StepRecorder {
    lowered: Vec<FuncSnap>,
    passes: Vec<MachinePass>,
    /// Each function as the last pass left it, in the section's order.
    current: Vec<FuncSnap>,
    /// The passes running, in order, each with the function behavior it reads.
    running: Option<Vec<(MachinePassKind, Option<Vec<FuncSummary>>)>>,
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
            passes: Vec::new(),
            running: None,
        }
    }

    pub(crate) fn finish(self, profile: LateCleanupProfile) -> MachineSteps {
        MachineSteps {
            profile,
            lowered: self.lowered,
            passes: self.passes,
        }
    }

    /// Starts the passes `kinds` over `module`: the log of each function, in
    /// the section's order. Nothing else changes a function between passes,
    /// or a step would take the change for its own.
    pub(crate) fn begin_passes(
        &mut self,
        module: &Module,
        kinds: &[MachinePassKind],
    ) -> Vec<StepLog> {
        debug_assert!(
            self.current.iter().all(|snap| {
                module.func_store.view(snap.func_ref, |function| {
                    FuncSnap::capture(snap.func_ref, function) == *snap
                })
            }),
            "{kinds:?}: a function changed outside the recorded passes"
        );
        // The passes that read function effects, of calls in particular.
        let reads_behavior = |kind| {
            matches!(
                kind,
                MachinePassKind::CfgCleanup
                    | MachinePassKind::ScalarCanonicalize
                    | MachinePassKind::Sccp
                    | MachinePassKind::Gvn
                    | MachinePassKind::Adce
            )
        };
        self.running = Some(
            kinds
                .iter()
                .map(|&kind| {
                    (
                        kind,
                        reads_behavior(kind).then(|| func_behavior::export(module)),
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
    /// are one step.
    pub(crate) fn end_passes(&mut self, logs: Vec<StepLog>) {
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
                steps: Vec::new(),
            })
            .collect();
        for ((pass, ..), step) in steps {
            if !step.funcs.is_empty() {
                passes[pass].steps.push(step);
            }
        }
        self.passes.extend(passes);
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
        let mut logs = recorder.begin_passes(module, &[kind]);
        let result = run();
        for log in &mut logs {
            module.func_store.view(log.snap.func_ref, |function| {
                StepLog::step(&mut Some(&mut *log), 0, step, function, None);
            });
        }
        recorder.end_passes(logs);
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
            module
                .func_store
                .modify(func, |function| run(func, function, Some(log)));
        }
        recorder.end_passes(logs);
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
        object::lowering::StepKind,
        optim::pipeline::{Pass, run_function_pass_round},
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
        );
        let steps = recorder.finish(LateCleanupProfile::Speed);
        let kinds: Vec<_> = steps.passes[0].steps.iter().map(|step| step.kind).collect();
        assert_eq!(kinds, [StepKind::SccpPrune, StepKind::CfgCleanup]);
    }
}
