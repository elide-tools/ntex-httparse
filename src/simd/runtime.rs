use core::mem::MaybeUninit;
use core::result;

use super::avx2;
use super::sse2;
use crate::headers::{Header, ParsedHeaders};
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
                AVX2 => avx2::match_uri_long(src),
                SSSE3 | SSE2 => sse2::match_uri_long(src),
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
                AVX2 => avx2::match_uri_ascii_long(src, base_pos, query),
                SSSE3 | SSE2 => sse2::match_uri_ascii_long(src, base_pos, query),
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
            AVX2 if src.len() >= 16 => avx2::match_header_value_long(src),
            SSSE3 | SSE2 if src.len() >= 16 => sse2::match_header_value_long(src),
            _ => super::swar::match_header_value_swar_long(src),
        }
    }
}

#[inline]
pub(crate) fn parse_headers_block<'h>(
    src: &[u8],
    out: &'h mut [MaybeUninit<Header>],
    hdr: &mut Header,
    st: &mut State,
) -> result::Result<ParsedHeaders<'h>, Error> {
    // Keep very short blocks in SWAR (< 18 bytes) and SSE2 (18..34 bytes) to
    // avoid wider SIMD setup when a 16- or 32-byte value scan is rarely reached.
    if src.len() < 18 {
        return super::swar::parse_headers_block(src, out, hdr, st);
    }
    // SAFETY: calls are guarded by compile-time or runtime feature checks.
    unsafe {
        #[cfg(target_feature = "sse2")]
        {
            if src.len() < 34 {
                return sse2::parse_headers_block(src, out, hdr, st);
            }
            match get_runtime_feature() {
                AVX2 => avx2::parse_headers_block(src, out, hdr, st),
                _ => sse2::parse_headers_block(src, out, hdr, st),
            }
        }
        #[cfg(not(target_feature = "sse2"))]
        {
            match get_runtime_feature() {
                AVX2 if src.len() >= 34 => avx2::parse_headers_block(src, out, hdr, st),
                AVX2 | SSSE3 | SSE2 => sse2::parse_headers_block(src, out, hdr, st),
                _ => super::swar::parse_headers_block(src, out, hdr, st),
            }
        }
    }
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

    /// STATEMENT: `runtime::parse_headers_block` matches
    /// `swar::parse_headers_block` across every length threshold (`< 18` SWAR,
    /// `18..34` SSE2, and `>= 34` AVX2/SSE2), `HeadersStatus::Full`, and
    /// chunked `HeadersStatus::Partial` resumes crossing dispatch thresholds.
    ///
    /// HOW:
    /// - Parse single-header blocks with total lengths spanning `0..=80` plus
    ///   `>= 512` through both `runtime::parse_headers_block` and
    ///   `swar::parse_headers_block` and assert identical results.
    /// - Stream a multi-header block across chunk sizes `1`, `7`, `17`, `18`,
    ///   `33`, `34`, and `64` and assert exact parity with SWAR.
    #[test]
    fn runtime_parse_headers_block_matches_swar_across_thresholds() {
        for val_len in (0..=80).chain([512, 560]) {
            let mut raw = Vec::with_capacity(val_len + 8);
            raw.extend_from_slice(b"a: ");
            raw.extend(core::iter::repeat_n(b'v', val_len));
            raw.extend_from_slice(b"\r\n\r\n");

            let mut out_rt = [MaybeUninit::uninit(); 4];
            let mut hdr_rt = Header::default();
            let mut st_rt = State::default();
            let p_rt = parse_headers_block(&raw, &mut out_rt, &mut hdr_rt, &mut st_rt).unwrap();

            let mut out_sw = [MaybeUninit::uninit(); 4];
            let mut hdr_sw = Header::default();
            let mut st_sw = State::default();
            let p_sw =
                super::super::swar::parse_headers_block(&raw, &mut out_sw, &mut hdr_sw, &mut st_sw)
                    .unwrap();

            assert_eq!(p_rt.status, p_sw.status, "val_len={val_len}");
            assert_eq!(p_rt.consumed, p_sw.consumed, "val_len={val_len}");
            assert_eq!(p_rt.headers, p_sw.headers, "val_len={val_len}");
        }

        let block = concat!(
            "Host: example.com\r\n",
            "X-Long-Header-Name-Beyond-16: value\twith\ttabs \r\n",
            "X-Short: ok\n",
            "X-Wide: 0123456789abcdef0123456789abcdef0123456789abcdef\r\n",
            "\r\n",
        )
        .as_bytes();

        for step in [1usize, 7, 17, 18, 33, 34, 64] {
            let mut hdr_rt = Header::default();
            let mut st_rt = State::default();
            let mut hdr_sw = Header::default();
            let mut st_sw = State::default();
            let mut rt_off = 0;
            let mut sw_off = 0;
            let mut end = step.min(block.len());
            loop {
                let mut out_rt = [MaybeUninit::uninit(); 2];
                let mut out_sw = [MaybeUninit::uninit(); 2];
                let p_rt =
                    parse_headers_block(&block[rt_off..end], &mut out_rt, &mut hdr_rt, &mut st_rt)
                        .unwrap();
                let p_sw = super::super::swar::parse_headers_block(
                    &block[sw_off..end],
                    &mut out_sw,
                    &mut hdr_sw,
                    &mut st_sw,
                )
                .unwrap();
                assert_eq!(p_rt.status, p_sw.status, "step={step} end={end}");
                assert_eq!(p_rt.consumed, p_sw.consumed, "step={step} end={end}");
                assert_eq!(p_rt.headers, p_sw.headers, "step={step} end={end}");
                rt_off += p_rt.consumed;
                sw_off += p_sw.consumed;
                if p_rt.status == crate::HeadersStatus::Complete {
                    break;
                }
                if p_rt.status == crate::HeadersStatus::Partial {
                    assert!(end < block.len(), "unexpected Partial at EOF");
                    end = (end + step).min(block.len());
                }
            }
            assert_eq!(rt_off, block.len());
        }
    }
}
