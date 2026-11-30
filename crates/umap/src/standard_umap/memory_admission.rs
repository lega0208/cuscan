//! UMAP memory admission and test observation seam.

use super::{Result, UmapError, backend_choice::map_backend_error};
use burn::tensor::Device;
#[cfg(test)]
use cuscan_common::BackendError;
use cuscan_common::memory::{HostRead, MemoryObservation, Reclaim, admit_with, observe};

#[cfg(test)]
type Observer = Box<
    dyn FnMut(
        &Device,
        &'static str,
        bool,
        HostRead,
    ) -> Option<std::result::Result<MemoryObservation, BackendError>>,
>;
/// `(stage, lazy_reclaims, ok)` for each admission.
#[cfg(test)]
pub(super) type AdmissionLog = Vec<(&'static str, u8, bool)>;
#[cfg(test)]
thread_local! {
    pub(super) static OBSERVER: std::cell::RefCell<Option<Observer>> = const { std::cell::RefCell::new(None) };
    pub(super) static OUTCOMES: std::cell::RefCell<Option<AdmissionLog>> = const { std::cell::RefCell::new(None) };
}

pub(super) fn admit<T, E>(
    device: &Device,
    stage: &'static str,
    policy: Reclaim,
    host: HostRead,
    check: impl FnMut(&MemoryObservation) -> std::result::Result<T, E>,
    is_rejection: impl Fn(&E) -> bool,
    map_check: impl FnOnce(E) -> UmapError,
) -> Result<T> {
    #[cfg(not(any(test, feature = "tracing")))]
    let _ = stage;
    let outcome = admit_with(
        policy,
        |reclaim| {
            #[cfg(test)]
            if let Some(result) = OBSERVER.with(|slot| {
                slot.borrow_mut()
                    .as_mut()
                    .and_then(|script| script(device, stage, reclaim, host))
            }) {
                return result;
            }
            observe(device, reclaim, host)
        },
        check,
        is_rejection,
    );
    #[cfg(any(test, feature = "tracing"))]
    let ok = matches!(&outcome.result, Ok(Ok(_)));
    #[cfg(test)]
    OUTCOMES.with(|slot| {
        if let Some(log) = slot.borrow_mut().as_mut() {
            log.push((stage, outcome.lazy_reclaims, ok));
        }
    });
    #[cfg(feature = "tracing")]
    tracing::info!(target: "umap::memory_admission", stage, policy = ?policy, lazy_reclaims = outcome.lazy_reclaims, ok);
    outcome
        .result
        .map_err(map_backend_error)?
        .map_err(map_check)
}
