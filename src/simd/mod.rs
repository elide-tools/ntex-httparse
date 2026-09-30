#![allow(
    unsafe_op_in_unsafe_fn,
    clippy::inline_always,
    clippy::wildcard_imports,
    clippy::items_after_statements,
    clippy::cast_possible_truncation,
    clippy::cast_ptr_alignment,
    clippy::cast_sign_loss,
    clippy::ptr_as_ptr
)]
mod swar;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[allow(dead_code)]
#[inline(always)]
pub(crate) const fn is_header_value_byte(b: u8) -> bool {
    (b >= 0x20 && b != 0x7f) || b == b'\t'
}

#[cfg(all(
    not(any(httparse_disable_simd, miri)),
    any(feature = "std", target_feature = "sse2", target_feature = "avx2"),
    any(target_arch = "x86", target_arch = "x86_64"),
))]
#[inline(always)]
pub(crate) const fn is_uri_byte(b: u8) -> bool {
    b >= 0x21 && b != 0x7f
}

#[cfg(all(
    not(any(httparse_disable_simd, miri)),
    any(feature = "std", target_feature = "sse2", target_feature = "avx2"),
    any(target_arch = "x86", target_arch = "x86_64"),
))]
#[inline(always)]
pub(crate) const fn is_uri_ascii_byte(b: u8) -> bool {
    b.wrapping_sub(0x21) < 0x5e
}

/// Decodes a combined `invalid | q` bitmask from a SIMD ASCII-URI scan block.
///
/// `?` (`0x3F`) is strictly within `%x21-%x7E`, so `invalid` and `q` are
/// disjoint and `stop ^ qmask` is the invalid-byte mask. Returns `Some(n)` if
/// an invalid byte was found (recording any earlier `?` relative to
/// `base_pos`), or `None` if only `?` was seen (recording `*query`).
#[cfg(all(
    not(any(httparse_disable_simd, miri)),
    any(feature = "std", target_feature = "sse2", target_feature = "avx2"),
    any(target_arch = "x86", target_arch = "x86_64"),
))]
#[inline(always)]
pub(crate) fn handle_uri_ascii_stop(
    base_pos: usize,
    query: &mut Option<usize>,
    offset: usize,
    stop: u32,
    qmask: u32,
) -> Option<usize> {
    let inv = stop ^ qmask;
    if inv == 0 {
        *query = Some(base_pos + offset + qmask.trailing_zeros() as usize);
        return None;
    }
    let advance = inv.trailing_zeros() as usize;
    if qmask != 0 {
        let qpos = qmask.trailing_zeros() as usize;
        if qpos < advance {
            *query = Some(base_pos + offset + qpos);
        }
    }
    Some(offset + advance)
}

#[cfg(any(
    httparse_disable_simd,
    miri,
    not(any(
        target_arch = "x86",
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon",)
    )),
    all(
        not(feature = "std"),
        not(any(target_feature = "sse2", target_feature = "avx2",)),
        any(target_arch = "x86", target_arch = "x86_64",),
    )
))]
pub use self::swar::*;

#[cfg(all(
    not(any(httparse_disable_simd, miri)),
    any(feature = "std", target_feature = "sse2", target_feature = "avx2"),
    any(target_arch = "x86", target_arch = "x86_64"),
))]
mod sse2;

#[cfg(all(
    not(any(httparse_disable_simd, miri)),
    any(target_feature = "avx2", feature = "std",),
    any(target_arch = "x86", target_arch = "x86_64",),
))]
mod avx2;

#[cfg(all(
    not(any(httparse_disable_simd, miri)),
    feature = "std",
    not(target_feature = "avx2"),
    any(target_arch = "x86", target_arch = "x86_64",),
))]
mod runtime;

#[cfg(all(
    not(any(httparse_disable_simd, miri)),
    feature = "std",
    not(target_feature = "avx2"),
    any(target_arch = "x86", target_arch = "x86_64",),
))]
pub use self::runtime::*;

#[cfg(all(
    not(any(httparse_disable_simd, miri)),
    not(feature = "std"),
    target_feature = "sse2",
    not(target_feature = "avx2"),
    any(target_arch = "x86", target_arch = "x86_64",),
))]
mod sse2_compile_time {
    #[inline(always)]
    pub fn match_header_name_vectored(b: &mut crate::iter::Bytes<'_, '_>) {
        #[cfg(target_feature = "ssse3")]
        {
            if super::swar::match_header_name_prefix::<16>(b) {
                // SAFETY: `ssse3` target feature is enabled at compile time.
                let n = unsafe { super::sse2::match_header_name_long(b.as_ref()) };
                b.advance(n);
            }
        }
        #[cfg(not(target_feature = "ssse3"))]
        {
            super::swar::match_header_name_vectored(b);
        }
    }

    #[inline(always)]
    pub fn match_uri_vectored(b: &mut crate::iter::Bytes<'_, '_>) {
        let src = b.as_ref();
        let n = if src.len() >= 16 {
            // SAFETY: `sse2` target feature is enabled at compile time.
            unsafe { super::sse2::match_uri_long(src) }
        } else {
            super::swar::match_uri_slice(src)
        };
        b.advance(n);
    }

    #[inline(always)]
    pub fn match_uri_ascii_vectored(b: &mut crate::iter::Bytes<'_, '_>, query: &mut Option<usize>) {
        let src = b.as_ref();
        let n = if src.len() >= 16 {
            // SAFETY: `sse2` target feature is enabled at compile time.
            unsafe { super::sse2::match_uri_ascii_long(src, b.cursor(), query) }
        } else {
            super::swar::match_uri_ascii_slice(src, b.cursor(), query)
        };
        b.advance(n);
    }

    #[inline(always)]
    pub fn match_header_value_vectored(b: &mut crate::iter::Bytes<'_, '_>) {
        // SAFETY: `sse2` target feature is enabled at compile time.
        let n = unsafe {
            super::swar::match_header_value_x86_prefix(
                b.as_ref(),
                super::sse2::match_header_value_long,
            )
        };
        b.advance(n);
    }

    #[inline(always)]
    pub(crate) fn parse_headers_block<'h>(
        src: &[u8],
        out: &'h mut [core::mem::MaybeUninit<crate::Header>],
        hdr: &mut crate::Header,
        st: &mut crate::State,
    ) -> core::result::Result<crate::ParsedHeaders<'h>, crate::Error> {
        if src.len() < 18 {
            return super::swar::parse_headers_block(src, out, hdr, st);
        }
        // SAFETY: `sse2` target feature is enabled at compile time.
        unsafe { super::sse2::parse_headers_block(src, out, hdr, st) }
    }
}

#[cfg(all(
    not(any(httparse_disable_simd, miri)),
    not(feature = "std"),
    target_feature = "sse2",
    not(target_feature = "avx2"),
    any(target_arch = "x86", target_arch = "x86_64",),
))]
pub use self::sse2_compile_time::*;

#[cfg(all(
    not(any(httparse_disable_simd, miri)),
    target_feature = "avx2",
    any(target_arch = "x86", target_arch = "x86_64",),
))]
mod avx2_compile_time {
    #[inline(always)]
    pub fn match_header_name_vectored(b: &mut crate::iter::Bytes<'_, '_>) {
        if super::swar::match_header_name_prefix::<16>(b) {
            // SAFETY: `avx2` target feature is enabled at compile time.
            let n = unsafe { super::avx2::match_header_name_long(b.as_ref()) };
            b.advance(n);
        }
    }

    #[inline(always)]
    pub fn match_uri_vectored(b: &mut crate::iter::Bytes<'_, '_>) {
        let src = b.as_ref();
        let n = if src.len() >= 16 {
            // SAFETY: `avx2` target feature is enabled at compile time.
            unsafe { super::avx2::match_uri_long(src) }
        } else {
            super::swar::match_uri_slice(src)
        };
        b.advance(n);
    }

    #[inline(always)]
    pub fn match_uri_ascii_vectored(b: &mut crate::iter::Bytes<'_, '_>, query: &mut Option<usize>) {
        let src = b.as_ref();
        let n = if src.len() >= 16 {
            // SAFETY: `avx2` target feature is enabled at compile time.
            unsafe { super::avx2::match_uri_ascii_long(src, b.cursor(), query) }
        } else {
            super::swar::match_uri_ascii_slice(src, b.cursor(), query)
        };
        b.advance(n);
    }

    #[inline(always)]
    pub fn match_header_value_vectored(b: &mut crate::iter::Bytes<'_, '_>) {
        // SAFETY: `avx2` target feature is enabled at compile time.
        let n = unsafe {
            super::swar::match_header_value_x86_prefix(
                b.as_ref(),
                super::avx2::match_header_value_long,
            )
        };
        b.advance(n);
    }

    #[inline(always)]
    pub(crate) fn parse_headers_block<'h>(
        src: &[u8],
        out: &'h mut [core::mem::MaybeUninit<crate::Header>],
        hdr: &mut crate::Header,
        st: &mut crate::State,
    ) -> core::result::Result<crate::ParsedHeaders<'h>, crate::Error> {
        if src.len() < 18 {
            return super::swar::parse_headers_block(src, out, hdr, st);
        }
        if src.len() < 34 {
            // SAFETY: `avx2` implies `sse2`.
            return unsafe { super::sse2::parse_headers_block(src, out, hdr, st) };
        }
        // SAFETY: `avx2` target feature is enabled at compile time.
        unsafe { super::avx2::parse_headers_block(src, out, hdr, st) }
    }
}

#[cfg(all(
    not(any(httparse_disable_simd, miri)),
    target_feature = "avx2",
    any(target_arch = "x86", target_arch = "x86_64",),
))]
pub use self::avx2_compile_time::*;

#[cfg(all(
    not(any(httparse_disable_simd, miri)),
    target_arch = "aarch64",
    target_feature = "neon",
))]
mod neon;

#[cfg(all(
    not(any(httparse_disable_simd, miri)),
    target_arch = "aarch64",
    target_feature = "neon",
))]
pub use self::neon::*;

#[cfg(test)]
mod tests {
    use crate::iter::Bytes;

    fn stops_at(b: u8) -> bool {
        !(0x21..=0x7e).contains(&b)
    }

    /// Runs `f` over `_` filled buffers with `byte` at every position and
    /// checks stop position and `?` query detection, including `?` before/after
    /// a stop byte, duplicate `?`, and pre-populated `query`.
    fn check(name: &str, f: &dyn Fn(&mut Bytes<'_, '_>, &mut Option<usize>)) {
        for len in [1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 40, 70] {
            for pos in 0..len {
                for byte in 0..=255u8 {
                    let mut buf = vec![b'_'; len];
                    buf[pos] = byte;
                    let mut st = crate::State::default();
                    let mut bytes = Bytes::new(&buf, &mut st);
                    let mut query = None;
                    f(&mut bytes, &mut query);
                    let expected = if stops_at(byte) { pos } else { len };
                    let expected_q = (byte == b'?').then_some(pos);
                    assert_eq!(
                        bytes.cursor(),
                        expected,
                        "{name} byte {byte:#04x} at {pos} of {len}"
                    );
                    assert_eq!(
                        query, expected_q,
                        "{name} query for byte {byte:#04x} at {pos} of {len}"
                    );
                }
            }
        }

        // `?` before/after a stop byte, duplicate `?`, and pre-set `query`.
        for len in [8, 16, 17, 24, 31, 32, 40, 70] {
            for stop_pos in [0, 1, 7, 8, 15, 16, 31, 32, len - 2, len - 1]
                .into_iter()
                .filter(|&p| p < len)
            {
                for q_pos in [0, 1, 7, 8, 15, 16, 31, 32, len - 2, len - 1]
                    .into_iter()
                    .filter(|&p| p < len)
                {
                    if q_pos == stop_pos {
                        continue;
                    }
                    for stop_byte in [b' ', 0x7f, 0x80] {
                        let mut buf = vec![b'_'; len];
                        buf[stop_pos] = stop_byte;
                        buf[q_pos] = b'?';
                        let mut st = crate::State::default();
                        let mut bytes = Bytes::new(&buf, &mut st);
                        let mut query = None;
                        f(&mut bytes, &mut query);
                        assert_eq!(bytes.cursor(), stop_pos, "{name} stop={stop_pos} q={q_pos}");
                        let expected_q = (q_pos < stop_pos).then_some(q_pos);
                        assert_eq!(query, expected_q, "{name} stop={stop_pos} q={q_pos}");
                    }
                }
            }

            // Duplicate `?`: first one wins; pre-set `query` is never overwritten.
            for first in [0, 3, 7, 15, 31].into_iter().filter(|&p| p + 2 < len) {
                for second in [first + 1, first + 2, len - 1] {
                    let mut buf = vec![b'_'; len];
                    buf[first] = b'?';
                    buf[second] = b'?';
                    let mut st = crate::State::default();
                    let mut bytes = Bytes::new(&buf, &mut st);
                    let mut query = None;
                    f(&mut bytes, &mut query);
                    assert_eq!(bytes.cursor(), len, "{name} dup len={len}");
                    assert_eq!(
                        query,
                        Some(first),
                        "{name} dup first={first} second={second}"
                    );

                    let mut st = crate::State::default();
                    let mut bytes = Bytes::new(&buf, &mut st);
                    let mut preset = Some(999);
                    f(&mut bytes, &mut preset);
                    assert_eq!(bytes.cursor(), len);
                    assert_eq!(preset, Some(999), "{name} preset query overwritten");
                }
            }
        }
    }

    /// STATEMENT: Every `match_uri_ascii_vectored` backend accepts exactly
    /// `0x21..=0x7E` and records the first `?` before the stop position in one pass.
    ///
    /// HOW:
    /// - For the SWAR backend, the selected backend, and the SSE2 and AVX2
    ///   backends when compiled in and supported, scan buffers of lengths
    ///   around the 8, 16 and 32 byte block sizes.
    /// - Put each byte value at each position and check cursor stop and `query`.
    /// - Check `?` before and after stop bytes (` `, `0x7F`, `0x80`), duplicate
    ///   `?` positions, and preservation of a pre-populated `query`.
    #[test]
    fn match_uri_ascii_vectored_backends() {
        check("swar", &|b, q| {
            super::swar::match_uri_ascii_vectored(b, q);
        });
        check("selected", &|b, q| super::match_uri_ascii_vectored(b, q));

        #[cfg(all(
            not(any(httparse_disable_simd, miri)),
            any(feature = "std", target_feature = "sse2", target_feature = "avx2"),
            any(target_arch = "x86", target_arch = "x86_64"),
        ))]
        if std::is_x86_feature_detected!("sse2") {
            #[allow(clippy::undocumented_unsafe_blocks)]
            unsafe {
                check("sse2", &|b, q| {
                    super::sse2::match_uri_ascii_vectored(b, q);
                });
            }
        }

        #[cfg(all(
            not(any(httparse_disable_simd, miri)),
            any(target_feature = "avx2", feature = "std"),
            any(target_arch = "x86", target_arch = "x86_64"),
        ))]
        if std::is_x86_feature_detected!("avx2") {
            #[allow(clippy::undocumented_unsafe_blocks)]
            unsafe {
                check("avx2", &|b, q| {
                    super::avx2::match_uri_ascii_vectored(b, q);
                });
            }
        }
    }

    fn check_scanner(
        name: &str,
        fill: u8,
        is_valid: fn(u8) -> bool,
        f: &dyn Fn(&mut Bytes<'_, '_>),
    ) {
        let probe_bytes: &[u8] = &[
            0x00, 0x08, 0x09, 0x0a, 0x0d, 0x1f, 0x20, 0x21, b':', b'?', b'A', b'z', 0x7e, 0x7f,
            0x80, 0xff,
        ];
        for len in [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65] {
            let mut buf = vec![fill; len];
            let mut st = crate::State::default();
            let mut bytes = Bytes::new(&buf, &mut st);
            f(&mut bytes);
            assert_eq!(bytes.cursor(), len, "{name} all-valid len={len}");

            for pos in 0..len {
                for &byte in probe_bytes {
                    buf.fill(fill);
                    buf[pos] = byte;
                    let mut st = crate::State::default();
                    let mut bytes = Bytes::new(&buf, &mut st);
                    f(&mut bytes);
                    let expected = if is_valid(byte) { len } else { pos };
                    assert_eq!(
                        bytes.cursor(),
                        expected,
                        "{name} byte {byte:#04x} at {pos} of {len}"
                    );
                }
            }
        }
    }

    /// STATEMENT: Every header-name, header-value, and URI SIMD scanner matches
    /// the scalar byte predicates across all block-size and overlapping-tail
    /// boundary lengths.
    ///
    /// HOW:
    /// - For the SWAR, selected, and available x86 SSE2/SSSE3/AVX2 backends,
    ///   scan valid buffers and buffers with boundary byte values placed at
    ///   every offset for lengths 0..=65 around 8, 16, 32, and 64 byte edges.
    /// - Assert each scanner advances to the first invalid byte or full length.
    #[test]
    fn match_simd_overlapping_tail_boundaries() {
        let is_name = crate::utils::is_header_name_token;
        let is_val = crate::utils::is_header_value_token;
        let is_uri = crate::utils::is_uri_token;

        check_scanner("swar::name", b'a', is_name, &|b| {
            super::swar::match_header_name_vectored(b);
        });
        check_scanner("swar::val", b'a', is_val, &|b| {
            super::swar::match_header_value_vectored(b);
        });
        check_scanner("swar::uri", b'a', is_uri, &|b| {
            super::swar::match_uri_vectored(b);
        });

        check_scanner("selected::name", b'a', is_name, &|b| {
            super::match_header_name_vectored(b);
        });
        check_scanner("selected::val", b'a', is_val, &|b| {
            super::match_header_value_vectored(b);
        });
        check_scanner("selected::uri", b'a', is_uri, &|b| {
            super::match_uri_vectored(b);
        });

        #[cfg(all(
            not(any(httparse_disable_simd, miri)),
            any(feature = "std", target_feature = "sse2", target_feature = "avx2"),
            any(target_arch = "x86", target_arch = "x86_64"),
        ))]
        if std::is_x86_feature_detected!("sse2") {
            #[allow(clippy::undocumented_unsafe_blocks)]
            unsafe {
                check_scanner("sse2::val", b'a', is_val, &|b| {
                    super::sse2::match_header_value_vectored(b);
                });
                check_scanner("sse2::uri", b'a', is_uri, &|b| {
                    super::sse2::match_uri_vectored(b);
                });
                if std::is_x86_feature_detected!("ssse3") {
                    check_scanner("ssse3::name", b'a', is_name, &|b| {
                        super::sse2::match_header_name_vectored(b);
                    });
                }
            }
        }

        #[cfg(all(
            not(any(httparse_disable_simd, miri)),
            any(target_feature = "avx2", feature = "std"),
            any(target_arch = "x86", target_arch = "x86_64"),
        ))]
        if std::is_x86_feature_detected!("avx2") {
            #[allow(clippy::undocumented_unsafe_blocks)]
            unsafe {
                check_scanner("avx2::name", b'a', is_name, &|b| {
                    super::avx2::match_header_name_vectored(b);
                });
                check_scanner("avx2::val", b'a', is_val, &|b| {
                    super::avx2::match_header_value_vectored(b);
                });
                check_scanner("avx2::uri", b'a', is_uri, &|b| {
                    super::avx2::match_uri_vectored(b);
                });
            }
        }
    }

    /// STATEMENT: With `std` enabled on `x86`/`x86_64` without compile-time AVX2
    /// (including `x86-64-v2` / `+sse4.2` builds), runtime dispatch remains
    /// active and selects AVX2 when the CPU supports it.
    ///
    /// HOW:
    /// - Compile against `super::runtime::detect_runtime_feature` whenever
    ///   `feature = "std"` and `not(target_feature = "avx2")`.
    /// - Assert it returns `AVX2` iff `std::is_x86_feature_detected!("avx2")`.
    #[cfg(all(
        not(any(httparse_disable_simd, miri)),
        feature = "std",
        not(target_feature = "avx2"),
        any(target_arch = "x86", target_arch = "x86_64"),
    ))]
    #[test]
    fn runtime_dispatch_retains_avx2_with_sse42_or_v2() {
        let detected = super::runtime::detect_runtime_feature();
        assert_eq!(
            detected == super::runtime::AVX2,
            std::is_x86_feature_detected!("avx2"),
        );
    }
}

#[cfg(all(
    not(any(httparse_disable_simd, miri)),
    feature = "std",
    any(target_arch = "x86", target_arch = "x86_64")
))]
mod avx512;
#[cfg(all(test, not(any(httparse_disable_simd, miri))))]
mod avx512_tests;
#[cfg(all(
    not(any(httparse_disable_simd, miri)),
    feature = "std",
    any(target_arch = "x86", target_arch = "x86_64")
))]
mod wide;
