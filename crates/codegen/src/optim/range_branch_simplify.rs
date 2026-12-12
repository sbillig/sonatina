use sonatina_ir::{BlockId, ControlFlowGraph, Function, InstId, inst::control_flow::BranchKind};

use crate::{
    cfg_edit::CfgEditor,
    domtree::DomTree,
    loop_analysis::LoopTree,
    object::lowering::RangeFacts,
    range_analysis::{ByteLenBounds, RangeAnalysis, RangeEnv},
};

pub struct RangeBranchSimplify {
    plans: Vec<RewritePlan>,
    byte_len_bounds: ByteLenBounds,
}

#[derive(Clone, Copy)]
struct RewritePlan {
    block: BlockId,
    term: InstId,
    keep_mask: [bool; 2],
}

impl Default for RangeBranchSimplify {
    fn default() -> Self {
        Self::new()
    }
}

impl RangeBranchSimplify {
    pub fn new() -> Self {
        Self {
            plans: Vec::new(),
            byte_len_bounds: ByteLenBounds::default(),
        }
    }

    /// The bounds of the byte lengths that the range analysis assumes; see
    /// [`PassOptions::byte_len_bounds`].
    pub fn with_byte_len_bounds(mut self, bounds: ByteLenBounds) -> Self {
        self.byte_len_bounds = bounds;
        self
    }

    pub fn run(
        &mut self,
        func: &mut Function,
        cfg: &ControlFlowGraph,
        dom: &DomTree,
        lpt: &LoopTree,
    ) -> bool {
        self.run_recording(func, cfg, dom, lpt, false).0
    }

    /// As `run`. If `record` and some branch is decided, also the solution of
    /// range analysis for `func` as it was before the rewrites.
    pub(crate) fn run_recording(
        &mut self,
        func: &mut Function,
        cfg: &ControlFlowGraph,
        dom: &DomTree,
        lpt: &LoopTree,
        record: bool,
    ) -> (bool, Option<RangeFacts>) {
        if !has_conditional_branch(func) {
            return (false, None);
        }

        self.plans.clear();

        let mut analysis = RangeAnalysis::new(self.byte_len_bounds);
        analysis.compute(func, cfg, dom, lpt);

        let blocks: Vec<_> = func.layout.iter_block().collect();
        for block in blocks {
            if !analysis.is_reachable(block) {
                continue;
            }

            let mut env = analysis.entry_env(block).clone();
            let insts: Vec<_> = func.layout.iter_inst(block).collect();
            for inst in insts {
                if func.dfg.is_phi(inst) {
                    continue;
                }

                if let Some(plan) = plan_branch(func, &analysis, block, &env, inst) {
                    self.plans.push(plan);
                }

                analysis.transfer_inst(func, &mut env, inst);
            }
        }

        if self.plans.is_empty() {
            return (false, None);
        }

        let facts = record.then(|| analysis.export(func));
        (apply_plans(func, &self.plans), facts)
    }
}

pub(crate) fn has_conditional_branch(func: &Function) -> bool {
    func.layout.iter_block().any(|block| {
        func.layout.last_inst_of(block).is_some_and(|term| {
            func.dfg
                .branch_info(term)
                .is_some_and(|branch| matches!(branch.branch_kind(), BranchKind::Br(_)))
        })
    })
}

fn plan_branch(
    func: &Function,
    analysis: &RangeAnalysis,
    block: BlockId,
    env: &RangeEnv,
    term: InstId,
) -> Option<RewritePlan> {
    let branch = func.dfg.branch_info(term)?;
    let BranchKind::Br(br) = branch.branch_kind() else {
        return None;
    };

    let truth = analysis.condition_truth(func, env, *br.cond())?;
    Some(RewritePlan {
        block,
        term,
        keep_mask: if truth { [true, false] } else { [false, true] },
    })
}

fn apply_plans(func: &mut Function, plans: &[RewritePlan]) -> bool {
    let mut editor = CfgEditor::new(func);
    let mut changed = false;

    for plan in plans {
        if !editor.func().layout.is_block_inserted(plan.block) {
            continue;
        }

        let Some(term) = editor.func().layout.last_inst_of(plan.block) else {
            continue;
        };
        if term != plan.term {
            continue;
        }

        let is_br = editor
            .func()
            .dfg
            .branch_info(term)
            .is_some_and(|branch| matches!(branch.branch_kind(), BranchKind::Br(_)));
        if !is_br {
            continue;
        }

        changed |= editor.retain_out_edges(plan.block, &plan.keep_mask);
    }

    if changed {
        let unreachable: Vec<_> = {
            let reachable = editor.cfg().reachable_blocks();
            editor
                .func()
                .layout
                .iter_block()
                .filter(|block| !reachable[*block])
                .collect()
        };
        changed |= editor.delete_blocks_unreachable(&unreachable);
    }

    changed
}

#[cfg(test)]
mod tests {
    use sonatina_ir::{U256, ir_writer::FuncWriter, module::FuncRef};
    use sonatina_parser::{ParsedModule, parse_module};

    use super::*;

    /// `%f` tests `32 > x + 32` after a check that `x + 32` does not wrap, which
    /// decides it.
    const CHECKED_SUM: &str = r#"
target = "evm-ethereum-osaka"

func public %f(v0.i256) -> i256 {
    block0:
        v1.i256 = add 32.i256 v0;
        v2.i1 = lt v1 32.i256;
        br v2 block1 block2;

    block1:
        evm_revert 0.i256 0.i256;

    block2:
        v3.i1 = gt 32.i256 v1;
        br v3 block1 block3;

    block3:
        return v1;
}
"#;

    fn parse(source: &str) -> (ParsedModule, FuncRef) {
        let parsed = parse_module(source).expect("module parses");
        let func_ref = parsed.module.funcs()[0];
        (parsed, func_ref)
    }

    fn run(
        parsed: &ParsedModule,
        func_ref: FuncRef,
        record: bool,
    ) -> (bool, Option<RangeFacts>, String) {
        parsed.module.func_store.modify(func_ref, |func| {
            let mut cfg = ControlFlowGraph::new();
            cfg.compute(func);
            let mut dom = DomTree::new();
            dom.compute(&cfg);
            let mut lpt = LoopTree::new();
            lpt.compute(&cfg, &dom);
            let (changed, facts) =
                RangeBranchSimplify::new().run_recording(func, &cfg, &dom, &lpt, record);
            (
                changed,
                facts,
                FuncWriter::new(func_ref, func).dump_string(),
            )
        })
    }

    #[test]
    fn records_the_ranges_of_the_function_before_the_rewrite() {
        let (parsed, func_ref) = parse(CHECKED_SUM);
        let sum = parsed.debug.value(func_ref, "v1").unwrap();
        let (changed, facts, dumped) = run(&parsed, func_ref, true);
        assert!(changed);
        assert_eq!(dumped.matches(" br ").count(), 1, "{dumped}");

        // The facts are of the function before: every block, the deleted one too.
        let ranges = facts.expect("a decided branch lists the ranges");
        assert_eq!(ranges.entry.len() + ranges.unreachable.len(), 4);
        assert!(ranges.unreachable.is_empty());
        assert!(ranges.guarded_subs.is_empty());
        // The sum is at least 32 in the block that tests it and the one after.
        let at_least = ranges.entry.iter().flat_map(|(block, env)| {
            let sums = env.iter().filter(|range| range.value == sum);
            sums.map(move |range| (block.0, range.unsigned.0))
        });
        assert!(
            at_least.eq([(2, U256::from(32u8)), (3, U256::from(32u8))]),
            "{ranges:?}"
        );
    }

    #[test]
    fn records_nothing_unless_asked() {
        let (parsed, func_ref) = parse(CHECKED_SUM);
        let (changed, facts, dumped) = run(&parsed, func_ref, false);
        assert!(changed);
        assert_eq!(facts, None);
        assert_eq!(dumped.matches(" br ").count(), 1, "{dumped}");
    }

    #[test]
    fn records_nothing_without_a_decided_branch() {
        let (parsed, func_ref) = parse(
            r#"
target = "evm-ethereum-osaka"

func public %f(v0.i256, v1.i256) -> i256 {
    block0:
        v2.i1 = lt v0 v1;
        br v2 block1 block2;

    block1:
        return v0;

    block2:
        return v1;
}
"#,
        );
        let (changed, facts, _) = run(&parsed, func_ref, true);
        assert!(!changed);
        assert_eq!(facts, None);
    }
}
