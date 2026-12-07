//! A compile's profile: what the module optimizer and the EVM backend run,
//! as one value.

use crate::{
    compile::OptLevel,
    isa::evm::{ImmediateMaterializationMode, LateCleanupProfile},
    optim::Pipeline,
    stackalloc::StackifySearchProfile,
};

/// What a compile runs. [`OptLevel::profile`] gives each level's profile.
///
/// The module schedule and every switch drive the EVM backend; the native
/// backends read only `level` and schedule with [`Pipeline::native`].
#[derive(Debug, Clone)]
pub struct Profile {
    /// `O0`, `O1`, `Os` or `O2` for a level's profile.
    pub name: &'static str,
    pub level: OptLevel,
    /// The module optimizer's schedule.
    pub module: Pipeline,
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
