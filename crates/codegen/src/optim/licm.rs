//! Loop-invariant code motion: moves an instruction whose operands the loop
//! does not compute to the loop's preheader, which runs once each time the
//! loop is entered.
//!
//! An instruction that can be speculated moves from any block of the loop.
//! One that cannot, such as a call or an instruction that may fault, moves
//! only from where the first iteration of every entry runs it: a block that
//! dominates every block that leaves the loop or jumps back to its header,
//! and that the header reaches through no cycle, which may not terminate, and
//! no instruction that may not return, nor one before it in the block. In the
//! preheader it then runs once where it ran at least once.
//!
//! Such an instruction is undefined, not trapping, for the operands that keep
//! it from being speculated (U4 and U5 in `docs/memory.md`), so an execution
//! that reaches it with them has no required behavior, including for what it
//! ran before. It may therefore move above a store or another undefined
//! instruction of the loop. What may not return in a defined way is an
//! `unreachable`, a revert or a loop, and those keep it below them, as an
//! `enum.assert_variant` does, which refines the value a payload read is
//! proved against.

// TODO: Add control flow hoisting.
use std::{iter, mem};

use rustc_hash::{FxHashMap, FxHashSet};
use sonatina_ir::{BlockId, ControlFlowGraph, Function, InstId, ValueId};

use crate::{
    cfg_edit::CfgEditor,
    domtree::DomTree,
    loop_analysis::{Loop, LoopTree},
    object::lowering::{HoistReason, Hoisted, LoopHoist},
    transform::aggregate::ObjectMemoryAnalysis,
};

#[derive(Debug)]
pub struct LicmSolver {
    invariants: Vec<(InstId, HoistReason)>,
    hoists: Vec<LoopHoist>,
}

#[derive(Clone, Copy)]
struct LoopInvariantCtx<'a> {
    cfg: &'a ControlFlowGraph,
    domtree: &'a DomTree,
    lpt: &'a LoopTree,
    lp: Loop,
    object_memory: Option<&'a ObjectMemoryAnalysis>,
}

impl LicmSolver {
    pub fn new() -> Self {
        Self {
            invariants: Vec::default(),
            hoists: Vec::default(),
        }
    }

    pub fn clear(&mut self) {
        self.invariants.clear();
        self.hoists.clear();
    }

    /// The statements the last run moved, by loop.
    pub(crate) fn take_hoists(&mut self) -> Vec<LoopHoist> {
        mem::take(&mut self.hoists)
    }

    /// Run loop invariant code motion ont the function.
    /// This method also modifies `cfg` and `lpt` htt
    pub fn run(
        &mut self,
        func: &mut Function,
        cfg: &mut ControlFlowGraph,
        lpt: &mut LoopTree,
    ) -> bool {
        self.run_with_object_memory(func, cfg, lpt, None)
    }

    pub(crate) fn run_with_object_memory(
        &mut self,
        func: &mut Function,
        cfg: &mut ControlFlowGraph,
        lpt: &mut LoopTree,
        object_memory: Option<&ObjectMemoryAnalysis>,
    ) -> bool {
        self.clear();
        cfg.compute(func);
        let mut domtree = DomTree::new();
        domtree.compute(cfg);
        lpt.compute(cfg, &domtree);

        let mut changed = false;
        for lp in lpt.loops() {
            self.collect_invaliants(
                func,
                LoopInvariantCtx {
                    cfg,
                    domtree: &domtree,
                    lpt,
                    lp,
                    object_memory,
                },
            );

            if !self.invariants.is_empty() {
                if let Some((preheader, created)) = self.create_preheader(func, cfg, lpt, lp) {
                    let hoisted = self.hoist_invariants(func, preheader);
                    self.hoists.push(LoopHoist {
                        header: lpt.loop_header(lp),
                        preheader,
                        created,
                        hoisted,
                    });
                    changed = true;
                }
                self.invariants.clear();
            }
        }
        changed
    }

    /// Collect loop invariants int the `lp`.
    /// The found invariants are inserted to `Self::invariants`.
    fn collect_invaliants(&mut self, func: &Function, ctx: LoopInvariantCtx<'_>) {
        let mut block_in_loop_rpo: Vec<_> =
            ctx.lpt.iter_blocks_post_order(ctx.cfg, ctx.lp).collect();
        block_in_loop_rpo.reverse();

        let header = ctx.lpt.loop_header(ctx.lp);
        let order: FxHashMap<_, _> = block_in_loop_rpo
            .iter()
            .enumerate()
            .map(|(index, &block)| (block, index))
            .collect();
        // The blocks that dominate every block that leaves the loop or jumps
        // back to its header: those from the ends' nearest common dominator
        // up to the header. Found the first time an instruction needs them.
        let mut run_every_iteration: Option<FxHashSet<BlockId>> = None;
        let dominators_of_ends = || {
            let ends = block_in_loop_rpo.iter().copied().filter(|&block| {
                ctx.cfg
                    .succs_of(block)
                    .any(|&succ| succ == header || !ctx.lpt.is_in_loop(succ, ctx.lp))
            });
            iter::successors(ctx.domtree.common_dominator(ends), |&block| {
                (block != header)
                    .then(|| ctx.domtree.idom_of(block))
                    .flatten()
            })
            .collect()
        };
        // The blocks whose end an iteration may not reach: through a cycle,
        // which may not terminate, or an instruction that may not return.
        let mut may_stall = FxHashSet::default();

        let mut loop_var = FxHashSet::default();
        for &block in &block_in_loop_rpo {
            // A predecessor later in reverse post order closes a cycle.
            let mut reached = block == header
                || !ctx.cfg.preds_of(block).any(|pred| {
                    order
                        .get(pred)
                        .is_some_and(|&index| index >= order[&block] || may_stall.contains(pred))
                });
            for inst in func.layout.iter_inst(block) {
                let guaranteed = || {
                    reached
                        && run_every_iteration
                            .get_or_insert_with(dominators_of_ends)
                            .contains(&block)
                };
                if let Some(why) = self.is_invariant(func, ctx, &loop_var, inst, guaranteed) {
                    self.invariants.push((inst, why));
                } else {
                    loop_var.extend(func.dfg.inst_results(inst).iter().copied());
                }
                reached &= !func.dfg.may_transfer_control(inst);
            }
            if !reached {
                may_stall.insert(block);
            }
        }
    }

    /// Returns `true` if the inst is loop invariant.
    fn is_invariant(
        &self,
        func: &Function,
        ctx: LoopInvariantCtx<'_>,
        loop_var: &FxHashSet<ValueId>,
        inst_id: InstId,
        guaranteed: impl FnOnce() -> bool,
    ) -> Option<HoistReason> {
        let mut invariant = true;
        let inst = func.dfg.inst(inst_id);
        inst.for_each_value(&mut |value| invariant &= !loop_var.contains(&value));
        if invariant {
            self.is_safe_to_hoist(func, ctx, inst_id, guaranteed)
        } else {
            None
        }
    }

    /// Returns `true` if the `inst` is safe to hoist, given whether the first
    /// iteration of every entry runs it, which is asked only if it matters.
    fn is_safe_to_hoist(
        &self,
        func: &Function,
        ctx: LoopInvariantCtx<'_>,
        inst_id: InstId,
        guaranteed: impl FnOnce() -> bool,
    ) -> Option<HoistReason> {
        if ctx.object_memory.is_some_and(|object_memory| {
            object_memory.read_is_loop_invariant(
                func,
                ctx.cfg,
                ctx.domtree,
                ctx.lpt,
                ctx.lp,
                inst_id,
            )
        }) {
            return Some(HoistReason::ObjectRead);
        }

        if func.dfg.can_speculate(inst_id) {
            Some(HoistReason::Speculable)
        } else {
            (func.dfg.has_value_semantics(inst_id) && guaranteed())
                .then_some(HoistReason::FirstIteration)
        }
    }

    /// Returns preheader of the loop, if one can be used/created.
    /// 1. If there is natural preheader for the loop, then returns it without
    ///    any modification of function.
    /// 2. If no natural preheader for the loop, then create the preheader and
    ///    modify function layout, `cfg`, and `lpt`.
    fn create_preheader(
        &self,
        func: &mut Function,
        cfg: &mut ControlFlowGraph,
        lpt: &mut LoopTree,
        lp: Loop,
    ) -> Option<(BlockId, bool)> {
        let lp_header = lpt.loop_header(lp);
        let original_preheaders: Vec<BlockId> = cfg
            .preds_of(lp_header)
            .copied()
            .filter(|block| !lpt.is_in_loop(*block, lp))
            .collect();
        let mut editor = CfgEditor::new(func);
        let preheader = editor.create_or_reuse_loop_preheader(lp_header, &original_preheaders)?;
        *cfg = editor.into_cfg();

        let created = !original_preheaders.contains(&preheader);
        if created && let Some(parent_lp) = lpt.parent_loop(lp) {
            lpt.map_block(preheader, parent_lp);
        }

        Some((preheader, created))
    }

    /// Hoist invariants to the preheader.
    fn hoist_invariants(&self, func: &mut Function, preheader: BlockId) -> Vec<Hoisted> {
        let last_inst = func.layout.last_inst_of(preheader).unwrap();
        self.invariants
            .iter()
            .map(|&(inst, why)| {
                let from = func.layout.inst_block(inst);
                func.layout.remove_inst(inst);
                func.layout.insert_inst_before(inst, last_inst);
                Hoisted { inst, from, why }
            })
            .collect()
    }
}

impl Default for LicmSolver {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use smallvec::SmallVec;
    use sonatina_ir::{
        ControlFlowGraph, I256, Type,
        builder::test_util::*,
        inst::{
            arith::Add,
            cmp::{Lt, Slt},
            control_flow::{Br, Jump, Phi, Return},
            data::Mstore,
            evm::EvmKeccak256,
        },
        prelude::*,
    };

    use crate::{
        domtree::DomTree, loop_analysis::LoopTree, object::lowering::HoistReason,
        transform::aggregate::ObjectMemoryAnalysis,
    };

    use super::LicmSolver;

    #[test]
    fn licm_skips_entry_loop_with_phi_and_no_preheader() {
        let mb = test_module_builder();
        let (evm, mut builder) = test_func_builder(&mb, &[Type::I32], Type::Unit);
        let is = evm.inst_set();

        let b0 = builder.append_block();
        let b1 = builder.append_block();
        let b2 = builder.append_block();

        let arg0 = builder.args()[0];

        builder.switch_to_block(b0);
        let v0 = builder.insert_inst_with(|| Phi::new(is, SmallVec::new()), Type::I32);
        let c1 = builder.make_imm_value(1i32);
        let invariant = builder.insert_inst_with(|| Add::new(is, arg0, c1), Type::I32);
        builder.insert_inst_no_result_with(|| Jump::new(is, b1));

        builder.switch_to_block(b1);
        let v1 = builder.insert_inst_with(|| Add::new(is, v0, c1), Type::I32);
        let c10 = builder.make_imm_value(10i32);
        let cond = builder.insert_inst_with(|| Slt::new(is, v1, c10), Type::I1);
        builder.insert_inst_no_result_with(|| Br::new(is, cond, b0, b2));
        builder.append_phi_arg(v0, v1, b1);

        builder.switch_to_block(b2);
        builder.insert_inst_no_result_with(|| Return::new_unit(is));

        builder.seal_all();
        builder.finish();

        let module = mb.build();
        let func_ref = module.funcs()[0];
        module.func_store.modify(func_ref, |func| {
            let invariant_inst = func.dfg.value_inst(invariant).unwrap();
            assert_eq!(func.layout.entry_block(), Some(b0));
            assert_eq!(func.layout.inst_block(invariant_inst), b0);
            assert_eq!(func.layout.iter_block().count(), 3);

            let mut cfg = ControlFlowGraph::default();
            cfg.compute(func);
            let mut domtree = DomTree::default();
            domtree.compute(&cfg);
            let mut lpt = LoopTree::default();
            lpt.compute(&cfg, &domtree);

            let mut solver = LicmSolver::new();
            solver.run(func, &mut cfg, &mut lpt);

            assert_eq!(func.layout.entry_block(), Some(b0));
            assert_eq!(func.layout.inst_block(invariant_inst), b0);
            assert_eq!(func.layout.iter_block().count(), 3);
        });
    }

    #[test]
    fn licm_does_not_hoist_keccak256_across_memory_writes() {
        // Regression: `evm_keccak256` reads linear memory and must not be treated as a pure op.
        //
        // If `evm_keccak256` is considered pure, LICM may hoist it out of loops where the
        // pointer/length are loop-invariant, even though the hashed bytes are written inside
        // the loop (e.g. `mstore` + `keccak256(ptr, 64)` in Merkle hashing code).
        let mb = test_module_builder();
        let (evm, mut builder) = test_func_builder(&mb, &[], Type::Unit);
        let is = evm.inst_set();

        let preheader = builder.append_block();
        let header = builder.append_block();
        let body = builder.append_block();
        let exit = builder.append_block();

        builder.switch_to_block(preheader);
        let ptr = builder.make_imm_value(I256::from(0x2000u64));
        let len = builder.make_imm_value(I256::from(64u64));
        builder.insert_inst_no_result_with(|| Jump::new(is, header));

        builder.switch_to_block(header);
        let idx = builder.insert_inst_with(|| Phi::new(is, SmallVec::new()), Type::I256);
        let limit = builder.make_imm_value(I256::from(2u64));
        let cond = builder.insert_inst_with(|| Lt::new(is, idx, limit), Type::I1);
        builder.insert_inst_no_result_with(|| Br::new(is, cond, body, exit));

        builder.switch_to_block(body);
        // A trivially loop-invariant pure op: should hoist.
        let pure_invariant = builder.insert_inst_with(|| Add::new(is, ptr, len), Type::I256);
        // A loop write to memory that `keccak256(ptr, len)` depends on.
        builder.insert_inst_no_result_with(|| Mstore::new(is, ptr, idx, Type::I256));
        // Must remain in the loop body (not safe to hoist).
        let keccak = builder.insert_inst_with(|| EvmKeccak256::new(is, ptr, len), Type::I256);

        let one = builder.make_imm_value(I256::from(1u64));
        let idx_next = builder.insert_inst_with(|| Add::new(is, idx, one), Type::I256);
        builder.insert_inst_no_result_with(|| Jump::new(is, header));
        builder.append_phi_arg(idx, idx_next, body);

        builder.switch_to_block(exit);
        builder.insert_inst_no_result_with(|| Return::new_unit(is));

        builder.seal_all();
        builder.finish();

        let module = mb.build();
        let func_ref = module.funcs()[0];
        module.func_store.modify(func_ref, |func| {
            let pure_invariant_inst = func.dfg.value_inst(pure_invariant).unwrap();
            let keccak_inst = func.dfg.value_inst(keccak).unwrap();
            assert_eq!(func.layout.inst_block(pure_invariant_inst), body);
            assert_eq!(func.layout.inst_block(keccak_inst), body);

            let mut cfg = ControlFlowGraph::default();
            cfg.compute(func);
            let mut domtree = DomTree::default();
            domtree.compute(&cfg);
            let mut lpt = LoopTree::default();
            lpt.compute(&cfg, &domtree);

            LicmSolver::new().run(func, &mut cfg, &mut lpt);

            // Sanity: LICM runs and hoists pure invariants.
            assert_eq!(func.layout.inst_block(pure_invariant_inst), preheader);
            // Regression: keccak must not be hoisted out of the loop.
            assert_eq!(func.layout.inst_block(keccak_inst), body);
        });
    }

    /// A loop's header, its preheader, whether the preheader is new, and what
    /// moved to it as `(value name, block it was in, reason)`.
    type LoopMoved = (u32, u32, bool, Vec<(String, u32, HoistReason)>);

    /// Runs `LicmSolver` on `%f` of `source` and returns, by loop, what it moved.
    fn hoists_of(source: &str, names: &[&str], with_object_memory: bool) -> Vec<LoopMoved> {
        let parsed = sonatina_parser::parse_module(source).expect("module parses");
        let func_ref = parsed.module.funcs()[0];
        parsed.module.func_store.modify(func_ref, |func| {
            let by_inst: Vec<_> = names
                .iter()
                .map(|name| {
                    let value = parsed.debug.value(func_ref, name).unwrap();
                    (func.dfg.value_inst(value).unwrap(), name.to_string())
                })
                .collect();
            let mut object_memory = ObjectMemoryAnalysis::default();
            object_memory.compute(func, None, None);
            let mut cfg = ControlFlowGraph::default();
            cfg.compute(func);
            let mut lpt = LoopTree::default();
            let mut solver = LicmSolver::new();
            solver.run_with_object_memory(
                func,
                &mut cfg,
                &mut lpt,
                with_object_memory.then_some(&object_memory),
            );
            solver
                .take_hoists()
                .into_iter()
                .map(|hoist| {
                    let hoisted = hoist.hoisted.iter().map(|hoisted| {
                        let name = &by_inst
                            .iter()
                            .find(|(inst, _)| *inst == hoisted.inst)
                            .unwrap()
                            .1;
                        (name.clone(), hoisted.from.0, hoisted.why)
                    });
                    for hoisted in &hoist.hoisted {
                        assert_eq!(func.layout.inst_block(hoisted.inst), hoist.preheader);
                    }
                    (
                        hoist.header.0,
                        hoist.preheader.0,
                        hoist.created,
                        hoisted.collect(),
                    )
                })
                .collect()
        })
    }

    #[test]
    fn records_the_statements_moved_to_an_existing_preheader() {
        let source = r#"
target = "evm-ethereum-osaka"

func public %f(v0.i256, v1.i256) -> i256 {
    block0:
        jump block1;

    block1:
        v2.i256 = phi (0.i256 block0) (v5 block1);
        v3.i256 = add v0 v1;
        v4.i256 = add v2 v3;
        v5.i256 = add v4 1.i256;
        v6.i1 = lt v5 10.i256;
        br v6 block1 block2;

    block2:
        return v4;
}
"#;
        assert_eq!(
            hoists_of(source, &["v3"], false),
            [(
                1,
                0,
                false,
                vec![("v3".to_string(), 1, HoistReason::Speculable)]
            )]
        );
    }

    #[test]
    fn records_the_preheader_a_hoist_makes() {
        let source = r#"
target = "evm-ethereum-osaka"

func public %f(v0.i256, v1.i256) -> i256 {
    block0:
        v7.i1 = lt v0 v1;
        br v7 block1 block2;

    block1:
        jump block3;

    block2:
        jump block3;

    block3:
        v2.i256 = phi (0.i256 block1) (1.i256 block2) (v5 block3);
        v3.i256 = add v0 v1;
        v4.i256 = add v2 v3;
        v5.i256 = add v4 1.i256;
        v6.i1 = lt v5 10.i256;
        br v6 block3 block4;

    block4:
        return v4;
}
"#;
        let hoists = hoists_of(source, &["v3"], false);
        assert_eq!(hoists.len(), 1);
        let (header, preheader, created, moved) = &hoists[0];
        assert_eq!((*header, *created), (3, true));
        assert!(*preheader > 4);
        assert_eq!(moved, &[("v3".to_string(), 3, HoistReason::Speculable)]);
    }

    /// A `trunc_nuw` is not speculated: it moves only from a block the first
    /// iteration reaches, and not from one it may skip.
    #[test]
    fn records_a_statement_moved_only_for_the_first_iteration() {
        let header = r#"
target = "evm-ethereum-osaka"

func public %f(v0.i256, v1.i1) -> i1 {
    block0:
        jump block1;

    block1:
        v2.i256 = phi (0.i256 block0) (v5 block1);
        v3.i1 = trunc_nuw v0 i1;
        v5.i256 = add v2 1.i256;
        v6.i1 = lt v5 10.i256;
        br v6 block1 block2;

    block2:
        return v3;
}
"#;
        assert_eq!(
            hoists_of(header, &["v3"], false),
            [(
                1,
                0,
                false,
                vec![("v3".to_string(), 1, HoistReason::FirstIteration)]
            )]
        );

        let skipped = r#"
target = "evm-ethereum-osaka"

func public %f(v0.i256, v1.i1) -> i1 {
    block0:
        jump block1;

    block1:
        v2.i256 = phi (0.i256 block0) (v5 block3);
        br v1 block2 block3;

    block2:
        v3.i1 = trunc_nuw v0 i1;
        jump block3;

    block3:
        v5.i256 = add v2 1.i256;
        v6.i1 = lt v5 10.i256;
        br v6 block1 block4;

    block4:
        return v1;
}
"#;
        assert_eq!(hoists_of(skipped, &["v3"], false), []);
    }

    /// A read of an object that no write in the loop reaches moves with a
    /// reason of its own, and what uses it after it.
    #[test]
    fn records_an_object_read_moved_out_of_a_loop() {
        let source = r#"
target = "evm-ethereum-london"

func private %f(v0.i256, v1.i1) -> i256 {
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
        let moved = vec![
            ("v3".to_string(), 2, HoistReason::ObjectRead),
            ("v4".to_string(), 2, HoistReason::Speculable),
        ];
        assert_eq!(
            hoists_of(source, &["v3", "v4"], true),
            [(1, 0, false, moved)]
        );
        // Without the analysis the read stays.
        assert_eq!(hoists_of(source, &["v3", "v4"], false), []);
    }
}
