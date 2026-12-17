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
        not(any(target_feature = "sse4.2", target_feature = "avx2",)),
        any(target_arch = "x86", target_arch = "x86_64",),
    )
))]
pub use self::swar::*;

#[cfg(all(
    not(any(httparse_disable_simd, miri)),
    any(feature = "std", target_feature = "sse4.2",),
    not(target_feature = "avx2"),
    any(target_arch = "x86", target_arch = "x86_64",),
))]
mod sse42;

#[cfg(all(
    not(any(httparse_disable_simd, miri)),
    any(
        target_feature = "avx2",
        all(feature = "std", not(target_feature = "sse4.2"),)
    ),
    any(target_arch = "x86", target_arch = "x86_64",),
))]
mod avx2;

#[cfg(all(
    not(any(httparse_disable_simd, miri)),
    feature = "std",
    not(any(target_feature = "sse4.2", target_feature = "avx2",)),
    any(target_arch = "x86", target_arch = "x86_64",),
))]
mod runtime;

#[cfg(all(
    not(any(httparse_disable_simd, miri)),
    feature = "std",
    not(any(target_feature = "sse4.2", target_feature = "avx2",)),
    any(target_arch = "x86", target_arch = "x86_64",),
))]
pub use self::runtime::*;

#[cfg(all(
    not(any(httparse_disable_simd, miri)),
    target_feature = "sse4.2",
    not(target_feature = "avx2"),
    any(target_arch = "x86", target_arch = "x86_64",),
))]
mod sse42_compile_time {
    #[inline(always)]
    pub fn match_header_name_vectored(b: &mut crate::iter::Bytes<'_, '_>) {
        if super::swar::match_header_name_prefix::<16>(b) {
            unsafe { super::sse42::match_header_name_vectored(b) }
        }
    }

    #[inline(always)]
    pub fn match_uri_vectored(b: &mut crate::iter::Bytes<'_, '_>) {
        unsafe { super::sse42::match_uri_vectored(b) }
    }

    #[inline(always)]
    pub fn match_uri_ascii_vectored(b: &mut crate::iter::Bytes<'_, '_>, query: &mut Option<usize>) {
        unsafe { super::sse42::match_uri_ascii_vectored(b, query) }
    }

    #[inline(always)]
    pub fn match_header_value_vectored(b: &mut crate::iter::Bytes<'_, '_>) {
        unsafe { super::sse42::match_header_value_vectored(b) }
    }

    #[inline(always)]
    pub(crate) fn parse_headers_block<'h>(
        src: &[u8],
        out: &'h mut [core::mem::MaybeUninit<crate::Header>],
        hdr: &mut crate::Header,
        st: &mut crate::State,
    ) -> core::result::Result<crate::ParsedHeaders<'h>, crate::Error> {
        unsafe { super::sse42::parse_headers_block(src, out, hdr, st) }
    }
}

#[cfg(all(
    not(any(httparse_disable_simd, miri)),
    target_feature = "sse4.2",
    not(target_feature = "avx2"),
    any(target_arch = "x86", target_arch = "x86_64",),
))]
pub use self::sse42_compile_time::*;

#[cfg(all(
    not(any(httparse_disable_simd, miri)),
    target_feature = "avx2",
    any(target_arch = "x86", target_arch = "x86_64",),
))]
mod avx2_compile_time {
    #[inline(always)]
    pub fn match_header_name_vectored(b: &mut crate::iter::Bytes<'_, '_>) {
        if super::swar::match_header_name_prefix::<16>(b) {
            unsafe { super::avx2::match_header_name_vectored(b) }
        }
    }

    #[inline(always)]
    pub fn match_uri_vectored(b: &mut crate::iter::Bytes<'_, '_>) {
        unsafe { super::avx2::match_uri_vectored(b) }
    }

    #[inline(always)]
    pub fn match_uri_ascii_vectored(b: &mut crate::iter::Bytes<'_, '_>, query: &mut Option<usize>) {
        unsafe { super::avx2::match_uri_ascii_vectored(b, query) }
    }

    #[inline(always)]
    pub fn match_header_value_vectored(b: &mut crate::iter::Bytes<'_, '_>) {
        unsafe { super::avx2::match_header_value_vectored(b) }
    }

    #[inline(always)]
    pub(crate) fn parse_headers_block<'h>(
        src: &[u8],
        out: &'h mut [core::mem::MaybeUninit<crate::Header>],
        hdr: &mut crate::Header,
        st: &mut crate::State,
    ) -> core::result::Result<crate::ParsedHeaders<'h>, crate::Error> {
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
        for len in [8, 16, 32, 40, 70] {
            for stop_pos in [0, 1, 7, 8, 15, 16, 31, 32]
                .into_iter()
                .filter(|&p| p < len)
            {
                for q_pos in [0, 1, 7, 8, 15, 16, 31, 32]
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
    /// - For the SWAR backend, the selected backend, and the SSE4.2 and AVX2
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
            any(feature = "std", target_feature = "sse4.2"),
            not(target_feature = "avx2"),
            any(target_arch = "x86", target_arch = "x86_64"),
        ))]
        if std::is_x86_feature_detected!("sse4.2") {
            #[allow(clippy::undocumented_unsafe_blocks)]
            unsafe {
                check("sse42", &|b, q| {
                    super::sse42::match_uri_ascii_vectored(b, q);
                });
            }
        }

        #[cfg(all(
            not(any(httparse_disable_simd, miri)),
            any(
                target_feature = "avx2",
                all(feature = "std", not(target_feature = "sse4.2"))
            ),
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
}
