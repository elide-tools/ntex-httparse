//! Escalate long fields without feature-selection overhead on the common short-field path.
use std::sync::atomic::{AtomicU8, Ordering};

/// Fields shorter than this stay on the AVX2 scanners.
pub(super) const MIN: usize = 64;

static FEATURE: AtomicU8 = AtomicU8::new(0);
const NONE: u8 = 1;
const BW: u8 = 2;
const VBMI: u8 = 3;

#[inline]
fn feature() -> u8 {
    let found = FEATURE.load(Ordering::Relaxed);
    if found != 0 {
        return found;
    }
    let found = if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
        if is_x86_feature_detected!("avx512vbmi") {
            VBMI
        } else {
            BW
        }
    } else {
        NONE
    };
    FEATURE.store(found, Ordering::Relaxed);
    found
}

#[inline]
pub(super) fn match_uri(src: &[u8]) -> Option<usize> {
    // SAFETY: CPU/OS feature detection guards the target-feature function.
    (src.len() >= MIN && feature() != NONE).then(|| unsafe { super::avx512::match_uri(src) })
}

#[inline]
pub(super) fn match_uri_ascii(
    src: &[u8],
    base_pos: usize,
    query: &mut Option<usize>,
) -> Option<usize> {
    // SAFETY: CPU/OS feature detection guards the target-feature function.
    (src.len() >= MIN && feature() != NONE)
        .then(|| unsafe { super::avx512::match_uri_ascii(src, base_pos, query) })
}

#[inline]
pub(super) fn match_header_value(src: &[u8]) -> Option<usize> {
    // SAFETY: CPU/OS feature detection guards the target-feature function.
    (src.len() >= MIN && feature() != NONE)
        .then(|| unsafe { super::avx512::match_header_value(src) })
}

#[inline]
pub(super) fn match_header_name(src: &[u8]) -> Option<usize> {
    // SAFETY: this scanner additionally requires the detected VBMI byte permutations.
    (src.len() >= MIN && feature() == VBMI)
        .then(|| unsafe { super::avx512::match_header_name(src) })
}
