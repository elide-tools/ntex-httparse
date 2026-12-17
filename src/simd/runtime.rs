use core::mem::MaybeUninit;
use core::result;

use super::avx2;
use super::sse2;
use crate::headers::{Header, HeaderMatcher, ParsedHeaders, parse_headers_with_matcher};
use crate::iter::Bytes;
use crate::{Error, State};
use std::sync::atomic::{AtomicU8, Ordering};

pub(super) const AVX2: u8 = 1;
const SSSE3: u8 = 2;
const SSE2: u8 = 3;
const NOP: u8 = 4;

#[cold]
#[inline(never)]
pub(super) fn detect_runtime_feature() -> u8 {
    if is_x86_feature_detected!("avx2") {
        AVX2
    } else if is_x86_feature_detected!("ssse3") {
        SSSE3
    } else if is_x86_feature_detected!("sse2") {
        SSE2
    } else {
        NOP
    }
}

static RUNTIME_FEATURE: AtomicU8 = AtomicU8::new(0);

#[inline]
fn get_runtime_feature() -> u8 {
    let mut feature = RUNTIME_FEATURE.load(Ordering::Relaxed);
    if feature == 0 {
        feature = detect_runtime_feature();
        RUNTIME_FEATURE.store(feature, Ordering::Relaxed);
    }

    feature
}

#[inline(always)]
pub fn match_header_name_vectored(bytes: &mut Bytes) {
    if super::swar::match_header_name_prefix::<16>(bytes) {
        // SAFETY: `match_header_name_runtime_long` checks runtime CPU features.
        let n = unsafe { match_header_name_runtime_long(bytes.as_ref()) };
        bytes.advance(n);
    }
}

#[inline(never)]
unsafe fn match_header_name_runtime_long(src: &[u8]) -> usize {
    // SAFETY: calls are guarded by a runtime feature check.
    unsafe {
        match get_runtime_feature() {
            AVX2 => avx2::match_header_name_long(src),
            SSSE3 => sse2::match_header_name_long(src),
            _ /* SSE2 | NOP */ => super::swar::match_header_name_slice(src),
        }
    }
}

#[inline(always)]
pub fn match_uri_vectored(bytes: &mut Bytes) {
    let src = bytes.as_ref();
    let n = if src.len() >= 16 {
        // SAFETY: calls are guarded by a feature check.
        unsafe {
            match get_runtime_feature() {
                AVX2 if src.len() >= 32 => avx2::match_uri_long(src),
                AVX2 | SSSE3 | SSE2 => sse2::match_uri_long(src),
                _ => super::swar::match_uri_slice(src),
            }
        }
    } else {
        super::swar::match_uri_slice(src)
    };
    bytes.advance(n);
}

#[inline(always)]
pub fn match_uri_ascii_vectored(bytes: &mut Bytes, query: &mut Option<usize>) {
    let src = bytes.as_ref();
    let base_pos = bytes.cursor();
    let n = if src.len() >= 16 {
        // SAFETY: calls are guarded by a feature check.
        unsafe {
            match get_runtime_feature() {
                AVX2 if src.len() >= 32 => avx2::match_uri_ascii_long(src, base_pos, query),
                AVX2 | SSSE3 | SSE2 => sse2::match_uri_ascii_long(src, base_pos, query),
                _ => super::swar::match_uri_ascii_slice(src, base_pos, query),
            }
        }
    } else {
        super::swar::match_uri_ascii_slice(src, base_pos, query)
    };
    bytes.advance(n);
}

#[inline(always)]
pub fn match_header_value_vectored(bytes: &mut Bytes) {
    // SAFETY: `match_header_value_runtime_long` checks runtime CPU features.
    let n = unsafe {
        super::swar::match_header_value_x86_prefix(bytes.as_ref(), match_header_value_runtime_long)
    };
    bytes.advance(n);
}

#[inline(never)]
unsafe fn match_header_value_runtime_long(src: &[u8]) -> usize {
    // SAFETY: calls are guarded by a runtime feature check.
    unsafe {
        match get_runtime_feature() {
            AVX2 if src.len() >= 32 => avx2::match_header_value_long(src),
            AVX2 | SSSE3 | SSE2 if src.len() >= 16 => sse2::match_header_value_long(src),
            _ => super::swar::match_header_value_swar_long(src),
        }
    }
}

struct RuntimeHeaderMatcher;

// SAFETY: `match_header_name_slice` and `match_header_value_x86_prefix` (with
// `match_header_value_runtime_long`) never return more than `src.len()`.
unsafe impl HeaderMatcher for RuntimeHeaderMatcher {
    #[inline(always)]
    unsafe fn new() -> Self {
        Self
    }

    #[inline(always)]
    unsafe fn match_name(&self, src: &[u8]) -> usize {
        super::swar::match_header_name_slice(src)
    }

    #[inline(always)]
    unsafe fn match_value(&self, src: &[u8]) -> usize {
        super::swar::match_header_value_x86_prefix(src, match_header_value_runtime_long)
    }
}

#[inline]
pub(crate) fn parse_headers_block<'h>(
    src: &[u8],
    out: &'h mut [MaybeUninit<Header>],
    hdr: &mut Header,
    st: &mut State,
) -> result::Result<ParsedHeaders<'h>, Error> {
    // SAFETY: SIMD instructions are only entered inside `match_header_value_runtime_long`
    // after `get_runtime_feature()` checks CPU support.
    unsafe { parse_headers_with_matcher::<RuntimeHeaderMatcher>(src, out, hdr, st) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// STATEMENT: Runtime feature detection matches `is_x86_feature_detected!`
    /// priority (`AVX2` -> `SSSE3` -> `SSE2` -> `NOP`) and value dispatch
    /// agrees with `HEADER_VALUE_MAP` across `< 16`, `16..=31`, and `>= 32`
    /// byte lengths.
    ///
    /// HOW:
    /// - Assert `detect_runtime_feature()` equals the highest detected tier.
    /// - Scan lengths spanning `< 16`, `16..=31`, and `>= 32` through both
    ///   `match_header_value_vectored` and `match_header_value_runtime_long`
    ///   with every byte `0..=255` at boundary offsets.
    #[test]
    fn runtime_detect_and_value_dispatch() {
        let expected = if is_x86_feature_detected!("avx2") {
            AVX2
        } else if is_x86_feature_detected!("ssse3") {
            SSSE3
        } else if is_x86_feature_detected!("sse2") {
            SSE2
        } else {
            NOP
        };
        assert_eq!(detect_runtime_feature(), expected);

        for len in [1, 15, 16, 17, 23, 31, 32, 33, 48] {
            for pos in [0, len / 2, len - 1] {
                for (b, allowed) in crate::utils::HEADER_VALUE_MAP.iter().copied().enumerate() {
                    let mut buf = vec![b'a'; len];
                    buf[pos] = b as u8;
                    let want = if allowed { len } else { pos };

                    let mut st = State::default();
                    let mut bytes = Bytes::new(&buf, &mut st);
                    match_header_value_vectored(&mut bytes);
                    assert_eq!(
                        bytes.cursor(),
                        want,
                        "vectored len={len} pos={pos} byte={b:#04x}"
                    );

                    #[allow(clippy::undocumented_unsafe_blocks)]
                    let long = unsafe { match_header_value_runtime_long(&buf) };
                    assert_eq!(long, want, "long len={len} pos={pos} byte={b:#04x}");
                }
            }
        }
    }
}
