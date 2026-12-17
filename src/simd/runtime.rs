use core::mem::MaybeUninit;
use core::result;

use super::avx2;
use super::sse42;
use crate::headers::{Header, HeaderMatcher, ParsedHeaders, parse_headers_with_matcher};
use crate::iter::Bytes;
use crate::{Error, State};
use std::sync::atomic::{AtomicU8, Ordering};

const AVX2: u8 = 1;
const SSE42: u8 = 2;
const NOP: u8 = 3;

fn detect_runtime_feature() -> u8 {
    if is_x86_feature_detected!("avx2") {
        AVX2
    } else if is_x86_feature_detected!("sse4.2") {
        SSE42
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

#[inline]
pub fn match_header_name_vectored(bytes: &mut Bytes) {
    if !super::swar::match_header_name_prefix::<16>(bytes) {
        return;
    }
    // SAFETY: calls are guarded by a feature check
    unsafe {
        match get_runtime_feature() {
            AVX2 => avx2::match_header_name_vectored(bytes),
            SSE42 => sse42::match_header_name_vectored(bytes),
            _ /* NOP */ => super::swar::match_header_name_vectored(bytes),
        }
    }
}

pub fn match_uri_vectored(bytes: &mut Bytes) {
    // SAFETY: calls are guarded by a feature check
    unsafe {
        match get_runtime_feature() {
            AVX2 => avx2::match_uri_vectored(bytes),
            SSE42 => sse42::match_uri_vectored(bytes),
            _ /* NOP */ => super::swar::match_uri_vectored(bytes),
        }
    }
}

pub fn match_uri_ascii_vectored(bytes: &mut Bytes, query: &mut Option<usize>) {
    // SAFETY: calls are guarded by a feature check
    unsafe {
        match get_runtime_feature() {
            AVX2 => avx2::match_uri_ascii_vectored(bytes, query),
            SSE42 => sse42::match_uri_ascii_vectored(bytes, query),
            _ /* NOP */ => super::swar::match_uri_ascii_vectored(bytes, query),
        }
    }
}

pub fn match_header_value_vectored(bytes: &mut Bytes) {
    // SAFETY: calls are guarded by a feature check
    unsafe {
        match get_runtime_feature() {
            AVX2 if bytes.peek_ahead(31).is_some() => avx2::match_header_value_vectored(bytes),
            SSE42 => sse42::match_header_value_vectored(bytes),
            _ => super::swar::match_header_value_vectored(bytes),
        }
    }
}

#[inline(never)]
unsafe fn match_header_value_runtime_long(src: &[u8]) -> usize {
    // SAFETY: calls are guarded by a runtime feature check.
    unsafe {
        match get_runtime_feature() {
            AVX2 if src.len() >= 32 => avx2::match_header_value_long(src),
            SSE42 if src.len() >= 16 => sse42::match_header_value_long(src),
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
