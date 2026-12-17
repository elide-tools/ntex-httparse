#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
use core::mem::MaybeUninit;
use core::result;

use crate::headers::{Header, HeaderMatcher, ParsedHeaders, parse_headers_with_matcher};
#[cfg(test)]
use crate::iter::Bytes;
use crate::{Error, State};

/// Out-of-line 16-byte SSE2 header-value scanner for values past the inline
/// SWAR prefix. Keeps `pos += 16` independent of `tzcnt` on the loop edge and
/// covers any `< 16` byte tail with a single overlapping 16-byte load.
#[inline(never)]
#[target_feature(enable = "sse2")]
pub(crate) unsafe fn match_header_value_long(src: &[u8]) -> usize {
    let len = src.len();
    if len >= 16 {
        let ptr = src.as_ptr();
        let end = len - 16;
        let low = _mm_set1_epi8(0x20);
        let tab = _mm_set1_epi8(0x09);
        let del = _mm_set1_epi8(0x7f);

        let mut pos = 0usize;
        loop {
            let dat = _mm_loadu_si128(ptr.add(pos) as *const _);
            let ge_low = _mm_cmpeq_epi8(_mm_max_epu8(dat, low), dat);
            let is_tab = _mm_cmpeq_epi8(dat, tab);
            let is_del = _mm_cmpeq_epi8(dat, del);
            let bit = _mm_andnot_si128(is_del, _mm_or_si128(ge_low, is_tab));
            let mask = _mm_movemask_epi8(bit) as u16;
            if mask != u16::MAX {
                return pos + mask.trailing_ones() as usize;
            }
            pos += 16;
            if pos > end {
                break;
            }
        }
        if pos < len {
            if !super::is_header_value_byte(*ptr.add(pos)) {
                return pos;
            }
            let dat = _mm_loadu_si128(ptr.add(end) as *const _);
            let ge_low = _mm_cmpeq_epi8(_mm_max_epu8(dat, low), dat);
            let is_tab = _mm_cmpeq_epi8(dat, tab);
            let is_del = _mm_cmpeq_epi8(dat, del);
            let bit = _mm_andnot_si128(is_del, _mm_or_si128(ge_low, is_tab));
            let mask = _mm_movemask_epi8(bit) as u16;
            if mask != u16::MAX {
                return end + mask.trailing_ones() as usize;
            }
        }
        return len;
    }
    super::swar::match_header_value_swar_long(src)
}

#[allow(dead_code)]
pub(crate) struct Sse2HeaderMatcher;

// SAFETY: `match_header_name_slice` and `match_header_value_x86_prefix` (with
// `match_header_value_long`) never return more than `src.len()`.
unsafe impl HeaderMatcher for Sse2HeaderMatcher {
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
        super::swar::match_header_value_x86_prefix(src, match_header_value_long)
    }
}

#[allow(dead_code)]
#[inline]
#[target_feature(enable = "sse2")]
pub(crate) unsafe fn parse_headers_block<'h>(
    src: &[u8],
    out: &'h mut [MaybeUninit<Header>],
    hdr: &mut Header,
    st: &mut State,
) -> result::Result<ParsedHeaders<'h>, Error> {
    parse_headers_with_matcher::<Sse2HeaderMatcher>(src, out, hdr, st)
}

// Token chars are looked up in a nibble bitmap: the low nibble selects a
// bitmap entry, the high nibble a bit in it. `pshufb` returns 0 for indices
// with the top bit set, so bytes >= 0x80 are rejected.
#[cfg(any(feature = "std", target_feature = "ssse3", test))]
#[inline(never)]
#[target_feature(enable = "ssse3")]
pub(crate) unsafe fn match_header_name_long(src: &[u8]) -> usize {
    let len = src.len();
    if len >= 16 {
        let ptr = src.as_ptr();
        let end = len - 16;
        let bitmap = _mm_loadu_si128(crate::utils::TOKEN_NIBBLES.as_ptr() as *const _);
        let bits = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
        let mask_lo = _mm_set1_epi8(0x8f_u8.cast_signed());
        let mask_hi = _mm_set1_epi8(0x0f);

        let mut pos = 0;
        loop {
            let dat = _mm_loadu_si128(ptr.add(pos) as *const _);
            let rows = _mm_shuffle_epi8(bitmap, _mm_and_si128(dat, mask_lo));
            let hi = _mm_and_si128(_mm_srli_epi16(dat, 4), mask_hi);
            let bit = _mm_shuffle_epi8(bits, hi);
            let ok = _mm_cmpeq_epi8(_mm_and_si128(rows, bit), bit);
            let mask = _mm_movemask_epi8(ok) as u16;
            if mask != u16::MAX {
                return pos + mask.trailing_ones() as usize;
            }
            pos += 16;
            if pos > end {
                break;
            }
        }
        if pos < len {
            if !crate::utils::is_header_name_token(*ptr.add(pos)) {
                return pos;
            }
            let dat = _mm_loadu_si128(ptr.add(end) as *const _);
            let rows = _mm_shuffle_epi8(bitmap, _mm_and_si128(dat, mask_lo));
            let hi = _mm_and_si128(_mm_srli_epi16(dat, 4), mask_hi);
            let bit = _mm_shuffle_epi8(bits, hi);
            let ok = _mm_cmpeq_epi8(_mm_and_si128(rows, bit), bit);
            let mask = _mm_movemask_epi8(ok) as u16;
            if mask != u16::MAX {
                return end + mask.trailing_ones() as usize;
            }
        }
        return len;
    }
    super::swar::match_header_name_short(src)
}

#[inline(never)]
#[target_feature(enable = "sse2")]
pub(crate) unsafe fn match_uri_long(src: &[u8]) -> usize {
    let len = src.len();
    if len >= 16 {
        let ptr = src.as_ptr();
        let end = len - 16;
        let mut pos = 0;
        // %x21-%x7e %x80-%xff
        let del = _mm_set1_epi8(0x7f);
        let low = _mm_set1_epi8(0x21);

        loop {
            let dat = _mm_loadu_si128(ptr.add(pos) as *const _);
            // unsigned comparison dat >= low
            let ge_low = _mm_cmpeq_epi8(_mm_max_epu8(dat, low), dat);
            let is_del = _mm_cmpeq_epi8(dat, del);
            let bit = _mm_andnot_si128(is_del, ge_low);
            let mask = _mm_movemask_epi8(bit) as u16;
            if mask != u16::MAX {
                return pos + mask.trailing_ones() as usize;
            }
            pos += 16;
            if pos > end {
                break;
            }
        }
        if pos < len {
            if !super::is_uri_byte(*ptr.add(pos)) {
                return pos;
            }
            let dat = _mm_loadu_si128(ptr.add(end) as *const _);
            let ge_low = _mm_cmpeq_epi8(_mm_max_epu8(dat, low), dat);
            let is_del = _mm_cmpeq_epi8(dat, del);
            let bit = _mm_andnot_si128(is_del, ge_low);
            let mask = _mm_movemask_epi8(bit) as u16;
            if mask != u16::MAX {
                return end + mask.trailing_ones() as usize;
            }
        }
        return len;
    }
    super::swar::match_uri_slice(src)
}

/// Like [`match_uri_long`], but also stops at bytes `0x80..=0xFF`, and
/// records the cursor position of the first `?` in `query` if it is `None`.
#[inline(never)]
#[target_feature(enable = "sse2")]
pub(crate) unsafe fn match_uri_ascii_long(
    src: &[u8],
    base_pos: usize,
    query: &mut Option<usize>,
) -> usize {
    let len = src.len();
    if len >= 16 {
        let ptr = src.as_ptr();
        let end = len - 16;
        let mut pos = 0;
        // Shift valid %x21-%x7e to signed -128..=-35 (`0x80..=0xDD`); every
        // invalid byte maps to -34..=+127 (`> -35`).
        let shift = _mm_set1_epi8(0x5f);
        let limit = _mm_set1_epi8(-35);

        if query.is_none() {
            let q_bound = _mm_set1_epi8(b'?'.cast_signed());
            loop {
                let dat = _mm_loadu_si128(ptr.add(pos) as *const _);
                let invalid = _mm_cmpgt_epi8(_mm_add_epi8(dat, shift), limit);
                let q = _mm_cmpeq_epi8(dat, q_bound);
                let stop = _mm_movemask_epi8(_mm_or_si128(invalid, q)) as u32;

                if stop == 0 {
                    pos += 16;
                    if pos > end {
                        break;
                    }
                    continue;
                }

                let qmask = _mm_movemask_epi8(q) as u32;
                if let Some(n) = super::handle_uri_ascii_stop(base_pos, query, pos, stop, qmask) {
                    return n;
                }
                pos += 16;
                break;
            }

            if query.is_none() {
                if pos < len {
                    if !super::is_uri_ascii_byte(*ptr.add(pos)) {
                        return pos;
                    }
                    let dat = _mm_loadu_si128(ptr.add(end) as *const _);
                    let invalid = _mm_cmpgt_epi8(_mm_add_epi8(dat, shift), limit);
                    let q = _mm_cmpeq_epi8(dat, q_bound);
                    let stop = _mm_movemask_epi8(_mm_or_si128(invalid, q)) as u32;
                    if stop != 0 {
                        let qmask = _mm_movemask_epi8(q) as u32;
                        if let Some(n) =
                            super::handle_uri_ascii_stop(base_pos, query, end, stop, qmask)
                        {
                            return n;
                        }
                    }
                }
                return len;
            }
        }

        if pos <= end {
            loop {
                let dat = _mm_loadu_si128(ptr.add(pos) as *const _);
                let invalid = _mm_cmpgt_epi8(_mm_add_epi8(dat, shift), limit);
                let inv = _mm_movemask_epi8(invalid) as u32;
                if inv == 0 {
                    pos += 16;
                    if pos > end {
                        break;
                    }
                    continue;
                }
                return pos + inv.trailing_zeros() as usize;
            }
        }
        if pos < len {
            if !super::is_uri_ascii_byte(*ptr.add(pos)) {
                return pos;
            }
            let dat = _mm_loadu_si128(ptr.add(end) as *const _);
            let invalid = _mm_cmpgt_epi8(_mm_add_epi8(dat, shift), limit);
            let inv = _mm_movemask_epi8(invalid) as u32;
            if inv != 0 {
                return end + inv.trailing_zeros() as usize;
            }
        }
        return len;
    }

    super::swar::match_uri_ascii_slice(src, base_pos, query)
}

#[cfg(test)]
#[target_feature(enable = "ssse3")]
pub unsafe fn match_header_name_vectored(bytes: &mut Bytes) {
    bytes.advance(match_header_name_long(bytes.as_ref()));
}

#[cfg(test)]
#[target_feature(enable = "sse2")]
pub unsafe fn match_uri_vectored(bytes: &mut Bytes) {
    bytes.advance(match_uri_long(bytes.as_ref()));
}

#[cfg(test)]
#[target_feature(enable = "sse2")]
pub unsafe fn match_uri_ascii_vectored(bytes: &mut Bytes, query: &mut Option<usize>) {
    let n = match_uri_ascii_long(bytes.as_ref(), bytes.cursor(), query);
    bytes.advance(n);
}

#[cfg(test)]
#[target_feature(enable = "sse2")]
pub unsafe fn match_header_value_vectored(bytes: &mut Bytes) {
    bytes.advance(match_header_value_long(bytes.as_ref()));
}

/// STATEMENT: The SSE2 URI scanner accepts exactly the byte set in `URI_MAP`.
///
/// HOW:
/// - When SSE2 is supported, place every byte `0..=255` at offset 10 of a
///   16-byte `_`-filled buffer and verify `match_uri_vectored` advances 16 iff
///   `URI_MAP[b]` is true, else stops at 10.
#[test]
fn sse_code_matches_uri_chars_table() {
    if !is_x86_feature_detected!("sse2") {
        return;
    }

    #[allow(clippy::undocumented_unsafe_blocks)]
    unsafe {
        assert!(byte_is_allowed(b'_', match_uri_vectored));

        for (b, allowed) in crate::utils::URI_MAP.iter().copied().enumerate() {
            assert_eq!(
                byte_is_allowed(b as u8, match_uri_vectored),
                allowed,
                "byte_is_allowed({b:?}) should be {allowed:?}"
            );
        }
        check_multiblock(match_uri_vectored, b' ');
    }
}

/// STATEMENT: The SSE2 header-value scanner accepts exactly the byte set in
/// `HEADER_VALUE_MAP`.
///
/// HOW:
/// - When SSE2 is supported, place every byte `0..=255` at offset 10 of a
///   16-byte `_`-filled buffer and verify `match_header_value_vectored`
///   advances 16 iff `HEADER_VALUE_MAP[b]` is true, else stops at 10.
/// - Also verify stop positions across a 50-byte multi-block buffer.
#[test]
fn sse_code_matches_header_value_chars_table() {
    if !is_x86_feature_detected!("sse2") {
        return;
    }

    #[allow(clippy::undocumented_unsafe_blocks)]
    unsafe {
        assert!(byte_is_allowed(b'_', match_header_value_vectored));

        for (b, allowed) in crate::utils::HEADER_VALUE_MAP.iter().copied().enumerate() {
            assert_eq!(
                byte_is_allowed(b as u8, match_header_value_vectored),
                allowed,
                "byte_is_allowed({b:?}) should be {allowed:?}"
            );
        }
        check_multiblock(match_header_value_vectored, b'\r');
    }
}

/// STATEMENT: The SSSE3 header-name scanner accepts exactly the byte set in
/// `TOKEN_MAP`.
///
/// HOW:
/// - When SSSE3 is supported, place every byte `0..=255` at offset 10 of a
///   16-byte `_`-filled buffer and verify `match_header_name_vectored`
///   advances 16 iff `TOKEN_MAP[b]` is true, else stops at 10.
/// - Also verify stop positions across a 50-byte multi-block buffer.
#[test]
fn sse_code_matches_header_name_chars_table() {
    if !is_x86_feature_detected!("ssse3") {
        return;
    }

    #[allow(clippy::undocumented_unsafe_blocks)]
    unsafe {
        assert!(byte_is_allowed(b'_', match_header_name_vectored));

        for (b, allowed) in crate::utils::TOKEN_MAP.iter().copied().enumerate() {
            assert_eq!(
                byte_is_allowed(b as u8, match_header_name_vectored),
                allowed,
                "byte_is_allowed({b:?}) should be {allowed:?}"
            );
        }
        check_multiblock(match_header_name_vectored, b':');
    }
}

/// STATEMENT: `sse2::match_header_value_long` matches `HEADER_VALUE_MAP` across
/// short, 16-byte-aligned, and multi-block slices.
///
/// HOW:
/// - When SSE2 is supported, run `match_header_value_long` over lengths
///   spanning `< 16`, `16..=31`, and `>= 32` with every byte value at boundary
///   offsets and compare its return value against `HEADER_VALUE_MAP`.
#[test]
fn sse2_match_header_value_long_matches_table() {
    if !is_x86_feature_detected!("sse2") {
        return;
    }

    #[allow(clippy::undocumented_unsafe_blocks)]
    unsafe {
        assert_eq!(match_header_value_long(b""), 0);
        for len in [1, 15, 16, 17, 23, 31, 32, 33, 48] {
            for pos in [0, len / 2, len - 1] {
                for (b, allowed) in crate::utils::HEADER_VALUE_MAP.iter().copied().enumerate() {
                    let mut buf = vec![b'a'; len];
                    buf[pos] = b as u8;
                    let expected = if allowed { len } else { pos };
                    assert_eq!(
                        match_header_value_long(&buf),
                        expected,
                        "len={len} pos={pos} byte={b:#04x}"
                    );
                }
            }
        }
    }
}

/// STATEMENT: `sse2::parse_headers_block` produces the same parsed headers and
/// consumed byte count as `swar::parse_headers_block`.
///
/// HOW:
/// - When SSE2 is supported, parse a multi-header block containing short,
///   medium (`16..31` bytes past the prefix), and long (`>= 32` bytes past the
///   prefix) values with both `sse2::parse_headers_block` and
///   `swar::parse_headers_block` and assert identical outputs.
#[test]
fn sse2_parse_headers_block_matches_swar() {
    if !is_x86_feature_detected!("sse2") {
        return;
    }

    let raw = concat!(
        "Host: example.com\r\n",
        "X-Medium: 0123456789abcdef_0123456789abcdef\r\n",
        "X-Long: 0123456789abcdef_0123456789abcdef_0123456789abcdef_0123456789abcdef\r\n",
        "\r\n",
    )
    .as_bytes();

    let mut out_sse = [MaybeUninit::uninit(); 8];
    let mut hdr_sse = Header::default();
    let mut st_sse = State::default();
    #[allow(clippy::undocumented_unsafe_blocks)]
    let parsed_sse =
        unsafe { parse_headers_block(raw, &mut out_sse, &mut hdr_sse, &mut st_sse) }.unwrap();

    let mut out_swar = [MaybeUninit::uninit(); 8];
    let mut hdr_swar = Header::default();
    let mut st_swar = State::default();
    let parsed_swar =
        super::swar::parse_headers_block(raw, &mut out_swar, &mut hdr_swar, &mut st_swar).unwrap();

    assert_eq!(parsed_sse.consumed, parsed_swar.consumed);
    assert_eq!(parsed_sse.status, parsed_swar.status);
    assert_eq!(parsed_sse.headers, parsed_swar.headers);
}

#[allow(clippy::missing_safety_doc)]
#[cfg(test)]
unsafe fn check_multiblock(f: unsafe fn(bytes: &mut Bytes<'_, '_>), stop: u8) {
    for pos in [0, 10, 15, 16, 26, 31, 32, 47, 49] {
        let mut buf = [b'_'; 50];
        buf[pos] = stop;
        let mut st = crate::State::default();
        let mut bytes = Bytes::new(&buf, &mut st);
        f(&mut bytes);
        assert_eq!(bytes.cursor(), pos, "multiblock stop at {pos}");
    }
    let buf = [b'_'; 50];
    let mut st = crate::State::default();
    let mut bytes = Bytes::new(&buf, &mut st);
    f(&mut bytes);
    assert_eq!(bytes.cursor(), buf.len(), "multiblock all-valid");
}

#[allow(clippy::missing_safety_doc)]
#[cfg(test)]
unsafe fn byte_is_allowed(byte: u8, f: unsafe fn(bytes: &mut Bytes<'_, '_>)) -> bool {
    let mut st = crate::State::default();
    let slice = [
        b'_', b'_', b'_', b'_', b'_', b'_', b'_', b'_', b'_', b'_', byte, b'_', b'_', b'_', b'_',
        b'_',
    ];
    let mut bytes = Bytes::new(&slice, &mut st);

    f(&mut bytes);

    match bytes.cursor() - bytes.start() {
        16 => true,
        10 => false,
        _ => unreachable!(),
    }
}
