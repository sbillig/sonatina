use sonatina_ir::{Module, isa::evm::Evm, module::FuncRef};
use sonatina_triple::{Architecture, EvmVersion, OperatingSystem, TargetTriple, Vendor};

use crate::{
    compile::OptLevel, machinst::lower::SectionWorkModule, profile::Profile,
    stackalloc::StackifySearchProfile,
};

use super::{EvmBackend, EvmPreparedSection, ImmediateMaterializationMode, LateCleanupProfile};

/// The target triple the EVM tests all build against.
pub fn osaka_triple() -> TargetTriple {
    TargetTriple::new(
        Architecture::Evm,
        Vendor::Ethereum,
        OperatingSystem::Evm(EvmVersion::Osaka),
    )
}

/// An [`EvmBackend`] for [`osaka_triple`].
pub fn osaka_backend() -> EvmBackend {
    EvmBackend::new(Evm::new(osaka_triple()))
}

/// The profile of the level whose late cleanup is `late_cleanup`, with the
/// exact stackify search and gas-priced immediates, as [`EvmBackend::new`]
/// has them.
pub fn late_cleanup_profile(late_cleanup: LateCleanupProfile) -> Profile {
    let level = match late_cleanup {
        LateCleanupProfile::Off => OptLevel::O0,
        LateCleanupProfile::Speed => OptLevel::O1,
        LateCleanupProfile::Size => OptLevel::Os,
    };
    Profile {
        stackify_search: StackifySearchProfile::Exact,
        immediates: ImmediateMaterializationMode::Gas,
        ..level.profile()
    }
}

pub fn prepare_root(
    module: &Module,
    backend: &EvmBackend,
    entry: FuncRef,
) -> Result<EvmPreparedSection, String> {
    backend.prepare_section(SectionWorkModule::from_roots(module, entry, &[], &[]))
}
