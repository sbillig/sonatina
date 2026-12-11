//! A compile's profile: what the module optimizer and the EVM backend run,
//! as one value.

use crate::{
    compile::OptLevel,
    isa::evm::{ImmediateMaterializationMode, LateCleanupProfile},
    optim::{Pass, PassOptions, Pipeline, Step},
    stackalloc::StackifySearchProfile,
};

/// What a compile runs. [`OptLevel::profile`] gives each level's profile,
/// [`Profile::verified`] the verified profile.
///
/// The module schedule and every switch drive the EVM backend; the native
/// backends read only `level` and schedule with [`Pipeline::native`].
#[derive(Debug, Clone)]
pub struct Profile {
    /// `O0`, `O1`, `Os` or `O2` for a level's profile, `verified` for the
    /// verified profile.
    pub name: &'static str,
    pub level: OptLevel,
    /// The module optimizer's schedule.
    pub module: Pipeline,
    /// What the function passes may assume and forward, in the module
    /// schedule and in the EVM backend's rounds.
    pub passes: PassOptions,
    /// What the late cleanup tunes for: the machine round's switch and
    /// branch lowering, block layout and merging, and section outlining.
    pub late_cleanup: LateCleanupProfile,
    pub stackify_search: StackifySearchProfile,
    pub immediates: ImmediateMaterializationMode,
    /// Specialize private functions to the constant references their callers
    /// pass, before constant data lowering.
    pub constref_specialization: bool,
    /// Combine aggregate operations before the object ABI lowering.
    pub object_combine: bool,
    /// Elide object copies and forward object loads and stores while
    /// lowering the object ABI to memory.
    pub object_abi_cleanup: bool,
    /// The aggregate, scalar and signature cleanup after type lowering.
    pub aggregate_cleanup: bool,
    /// One CFG cleanup round after EVM legalization, for output the optional
    /// cleanups do not clean.
    pub post_legalize_cfg_cleanup: bool,
    /// The cleanup rounds after memory legalization.
    pub raw_memory_cleanup: bool,
    /// Promote local mallocs to stack objects.
    pub malloc_promotion: bool,
    /// Restore the free pointer on the internal returns of functions whose
    /// allocations do not outlive them.
    pub free_ptr_restore: bool,
    /// The machine IR's pass round.
    pub machine_round: bool,
    /// Lay blocks out so that jumps fall through.
    pub fallthrough_layout: bool,
    /// Merge equal machine blocks.
    pub late_block_merge: bool,
    /// Outline shared terminal sequences into section helpers and merge equal
    /// private functions.
    pub section_merge: bool,
}

impl Profile {
    /// The verified profile at `level`: the level's profile without the
    /// module passes that have no checker and that no accepted contract
    /// needs, `bit_scan`, `code_sink`, `loop_unroll_small`,
    /// `merge_index_checks` and `promote_object_args`, and with the function
    /// passes held to what the proofs check: the range analysis assumes no
    /// more of a byte length than the proofs do, calldata and code below
    /// `2**64` bytes (`CalldataFits`, `CodeFits`) and nothing of the return
    /// data, another account's code and the memory size,
    /// `object_load_store` and `aggregate_scalarize` read no module facts,
    /// `sccp` removes no call, `gvn` merges no call and no object read, and
    /// no pass takes a parameter for `noalias`.
    ///
    /// A pass whose checker runs only on the EVM section pipeline leaves the
    /// module schedule by joining the passes of the `retain` below.
    pub fn verified(level: OptLevel) -> Self {
        let mut profile = level.profile();
        profile.name = "verified";
        profile.passes = PassOptions {
            return_data_size_bound: false,
            calldata_size_bound: Some(u64::MAX),
            code_size_bound: Some(u64::MAX),
            ext_code_size_bound: None,
            msize_bound: None,
            object_module_facts: false,
            scalarize_module_facts: false,
            sccp_removes_dead_calls: false,
            gvn_merges_calls: false,
            gvn_merges_object_reads: false,
            object_noalias_roots: false,
        };
        profile.module.retain(
            |step| !matches!(step, Step::PromoteObjectArgs),
            |pass| {
                !matches!(
                    pass,
                    Pass::BitScan
                        | Pass::CodeSink
                        | Pass::LoopUnrollSmall
                        | Pass::MergeIndexChecks
                        | Pass::LoadStore
                        | Pass::Licm
                        | Pass::ScalarCanonicalize
                )
            },
        );
        profile
    }
}

impl Default for Profile {
    fn default() -> Self {
        OptLevel::default().profile()
    }
}

impl OptLevel {
    /// The level's profile.
    pub fn profile(self) -> Profile {
        let (name, module, late_cleanup, stackify_search, immediates) = match self {
            OptLevel::O0 => (
                "O0",
                Pipeline::none(),
                LateCleanupProfile::Off,
                StackifySearchProfile::Fast,
                ImmediateMaterializationMode::Gas,
            ),
            OptLevel::O1 => (
                "O1",
                Pipeline::speed(),
                LateCleanupProfile::Speed,
                StackifySearchProfile::GreedyWide,
                ImmediateMaterializationMode::Gas,
            ),
            OptLevel::Os => (
                "Os",
                Pipeline::size(),
                LateCleanupProfile::Size,
                StackifySearchProfile::Exact,
                ImmediateMaterializationMode::Size,
            ),
            OptLevel::O2 => (
                "O2",
                Pipeline::speed(),
                LateCleanupProfile::Speed,
                StackifySearchProfile::Exact,
                ImmediateMaterializationMode::Balanced,
            ),
        };
        let optimized = self != OptLevel::O0;
        Profile {
            name,
            level: self,
            module,
            passes: PassOptions::default(),
            late_cleanup,
            stackify_search,
            immediates,
            constref_specialization: optimized,
            object_combine: optimized,
            object_abi_cleanup: optimized,
            aggregate_cleanup: optimized,
            post_legalize_cfg_cleanup: !optimized,
            raw_memory_cleanup: optimized,
            malloc_promotion: optimized,
            free_ptr_restore: optimized,
            machine_round: optimized,
            fallthrough_layout: optimized,
            late_block_merge: optimized,
            section_merge: optimized,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        compile::OptLevel,
        optim::{Pass, PassOptions, Step},
    };

    use super::Profile;

    /// The passes of each step, `None` for a module step.
    fn schedule(profile: &Profile) -> Vec<(&'static str, Option<Vec<Pass>>)> {
        profile
            .module
            .steps()
            .iter()
            .map(|step| match step {
                Step::FuncPasses(passes) => (step.as_str(), Some(passes.clone())),
                _ => (step.as_str(), None),
            })
            .collect()
    }

    #[test]
    fn verified_profile_drops_unchecked_module_passes() {
        for level in [OptLevel::O1, OptLevel::Os] {
            let unchecked = |pass: &Pass| {
                matches!(
                    pass,
                    Pass::BitScan
                        | Pass::CodeSink
                        | Pass::LoopUnrollSmall
                        | Pass::MergeIndexChecks
                        | Pass::LoadStore
                        | Pass::Licm
                        | Pass::ScalarCanonicalize
                )
            };
            let expected: Vec<_> = schedule(&level.profile())
                .into_iter()
                .filter(|(step, _)| *step != "promote_object_args")
                .map(|(step, passes)| {
                    let passes = passes
                        .map(|passes| passes.into_iter().filter(|pass| !unchecked(pass)).collect());
                    (step, passes)
                })
                .collect();
            let verified = Profile::verified(level);
            assert_eq!(schedule(&verified), expected, "{level:?}");
            // The level's schedule has each of them.
            let level_passes: Vec<_> = schedule(&level.profile())
                .into_iter()
                .flat_map(|(_, passes)| passes.unwrap_or_default())
                .collect();
            for pass in [
                Pass::BitScan,
                Pass::CodeSink,
                Pass::LoopUnrollSmall,
                Pass::MergeIndexChecks,
            ] {
                assert!(level_passes.contains(&pass), "{level:?} runs {pass:?}");
            }
            assert_eq!(verified.name, "verified");
            assert_eq!(
                format!(
                    "{:?}",
                    Profile {
                        name: "verified",
                        module: verified.module.clone(),
                        passes: PassOptions {
                            return_data_size_bound: false,
                            calldata_size_bound: Some(u64::MAX),
                            code_size_bound: Some(u64::MAX),
                            ext_code_size_bound: None,
                            msize_bound: None,
                            object_module_facts: false,
                            scalarize_module_facts: false,
                            sccp_removes_dead_calls: false,
                            gvn_merges_calls: false,
                            gvn_merges_object_reads: false,
                            object_noalias_roots: false,
                        },
                        ..level.profile()
                    }
                ),
                format!("{verified:?}")
            );
        }
    }
}
