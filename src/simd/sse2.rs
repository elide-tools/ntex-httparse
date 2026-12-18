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

/// Out-of-line exact SSE2 header-value scanner invoked when the printable-ASCII
/// fast path encounters a rare valid outlier (`\t` or `0x80..=0xFF` obs-text).
#[allow(dead_code)]
#[cold]
#[inline(never)]
#[target_feature(enable = "sse2")]
unsafe fn match_header_value_outlier(src: &[u8]) -> usize {
    let len = src.len();
    let ptr = src.as_ptr();
    if len >= 16 {
        let end = len - 16;
        let low_m1 = _mm_set1_epi8(0x1f);
        let tab = _mm_set1_epi8(0x09);
        let del = _mm_set1_epi8(0x7f);

        let mut pos = 0usize;
        loop {
            let dat = _mm_loadu_si128(ptr.add(pos).cast());
            let lt_low = _mm_cmpeq_epi8(_mm_min_epu8(dat, low_m1), dat);
            let td = _mm_or_si128(_mm_cmpeq_epi8(dat, tab), _mm_cmpeq_epi8(dat, del));
            let mask = _mm_movemask_epi8(_mm_xor_si128(lt_low, td)) as u32;
            if mask != 0 {
                return pos + mask.trailing_zeros() as usize;
            }
            pos += 16;
            if pos > end {
                break;
            }
        }
        if pos < len {
            let dat = _mm_loadu_si128(ptr.add(end).cast());
            let lt_low = _mm_cmpeq_epi8(_mm_min_epu8(dat, low_m1), dat);
            let td = _mm_or_si128(_mm_cmpeq_epi8(dat, tab), _mm_cmpeq_epi8(dat, del));
            let mask = _mm_movemask_epi8(_mm_xor_si128(lt_low, td)) as u32;
            if mask != 0 {
                return end + mask.trailing_zeros() as usize;
            }
        }
        return len;
    }
    super::swar::match_header_value_swar_long(src)
}

/// Out-of-line exact SSE2 URI scanner invoked when the printable-ASCII fast
/// path encounters a valid non-ASCII byte (`0x80..=0xFF`).
#[allow(dead_code)]
#[cold]
#[inline(never)]
#[target_feature(enable = "sse2")]
unsafe fn match_uri_outlier(src: &[u8]) -> usize {
    let len = src.len();
    let ptr = src.as_ptr();
    if len >= 16 {
        let end = len - 16;
        let del = _mm_set1_epi8(0x7f);
        let low = _mm_set1_epi8(0x21);

        let mut pos = 0usize;
        loop {
            let dat = _mm_loadu_si128(ptr.add(pos).cast());
            let ge_low = _mm_cmpeq_epi8(_mm_max_epu8(dat, low), dat);
            let is_del = _mm_cmpeq_epi8(dat, del);
            let mask = _mm_movemask_epi8(_mm_andnot_si128(is_del, ge_low)) as u16;
            if mask != u16::MAX {
                return pos + mask.trailing_ones() as usize;
            }
            pos += 16;
            if pos > end {
                break;
            }
        }
        if pos < len {
            let dat = _mm_loadu_si128(ptr.add(end).cast());
            let ge_low = _mm_cmpeq_epi8(_mm_max_epu8(dat, low), dat);
            let is_del = _mm_cmpeq_epi8(dat, del);
            let mask = _mm_movemask_epi8(_mm_andnot_si128(is_del, ge_low)) as u16;
            if mask != u16::MAX {
                return end + mask.trailing_ones() as usize;
            }
        }
        return len;
    }
    super::swar::match_uri_slice(src)
}

/// Out-of-line 16-byte/32-byte SSE2 header-value scanner for values past the
/// inline SWAR prefix. Scans printable ASCII (`0x20..=0x7E`) in 2 vector ops
/// (`paddb` + `pcmpgtb`) and hands rare HTAB / obs-text outliers to
/// [`match_header_value_outlier`].
#[allow(dead_code)]
#[inline(never)]
#[target_feature(enable = "sse2")]
pub(crate) unsafe fn match_header_value_long(src: &[u8]) -> usize {
    let len = src.len();
    let ptr = src.as_ptr();
    if len < 16 {
        return super::swar::match_header_value_swar_long(src);
    }
    let bias = _mm_set1_epi8(0x60);
    let limit = _mm_set1_epi8(-34);
    let outlier = 'outlier: {
        let mut pos = 0usize;
        while pos + 32 <= len {
            let dat0 = _mm_loadu_si128(ptr.add(pos).cast());
            let dat1 = _mm_loadu_si128(ptr.add(pos + 16).cast());
            let inv0 = _mm_cmpgt_epi8(_mm_add_epi8(dat0, bias), limit);
            let inv1 = _mm_cmpgt_epi8(_mm_add_epi8(dat1, bias), limit);
            if _mm_movemask_epi8(_mm_or_si128(inv0, inv1)) != 0 {
                let m0 = _mm_movemask_epi8(inv0) as u32;
                let stop = if m0 != 0 {
                    pos + m0.trailing_zeros() as usize
                } else {
                    let m1 = _mm_movemask_epi8(inv1) as u32;
                    pos + 16 + m1.trailing_zeros() as usize
                };
                if !super::swar::is_rare_header_value_byte(*ptr.add(stop)) {
                    return stop;
                }
                break 'outlier stop;
            }
            pos += 32;
        }
        if pos + 16 <= len {
            let dat = _mm_loadu_si128(ptr.add(pos).cast());
            let mask = _mm_movemask_epi8(_mm_cmpgt_epi8(_mm_add_epi8(dat, bias), limit)) as u32;
            if mask != 0 {
                let stop = pos + mask.trailing_zeros() as usize;
                if !super::swar::is_rare_header_value_byte(*ptr.add(stop)) {
                    return stop;
                }
                break 'outlier stop;
            }
            pos += 16;
        }
        if pos < len {
            if !super::is_header_value_byte(*ptr.add(pos)) {
                return pos;
            }
            let end = len - 16;
            let dat = _mm_loadu_si128(ptr.add(end).cast());
            let mask = _mm_movemask_epi8(_mm_cmpgt_epi8(_mm_add_epi8(dat, bias), limit)) as u32;
            if mask != 0 {
                let stop = end + mask.trailing_zeros() as usize;
                if !super::swar::is_rare_header_value_byte(*ptr.add(stop)) {
                    return stop;
                }
                break 'outlier stop;
            }
        }
        return len;
    };
    outlier + match_header_value_outlier(src.get_unchecked(outlier..))
}

#[allow(dead_code)]
pub(crate) struct Sse2HeaderMatcher {
    bias: __m128i,
    limit: __m128i,
}

impl Sse2HeaderMatcher {
    #[inline(always)]
    unsafe fn non_ascii_mask_16(&self, ptr: *const u8) -> u32 {
        let dat = _mm_loadu_si128(ptr.cast());
        // Shift printable ASCII `0x20..=0x7E` to signed `-128..=-34`; every
        // byte outside (`< 0x20`, `0x7F`, `0x80..=0xFF`) maps to `> -34`.
        _mm_movemask_epi8(_mm_cmpgt_epi8(_mm_add_epi8(dat, self.bias), self.limit)) as u32
    }

    #[inline(always)]
    unsafe fn match_value_inline(&self, src: &[u8]) -> usize {
        let len = src.len();
        let ptr = src.as_ptr();
        if len >= 16 {
            let outlier = 'outlier: {
                let mask = self.non_ascii_mask_16(ptr);
                if mask != 0 {
                    let stop = mask.trailing_zeros() as usize;
                    if !super::swar::is_rare_header_value_byte(*ptr.add(stop)) {
                        return stop;
                    }
                    break 'outlier stop;
                }
                let end = len - 16;
                let mut pos = 16usize;
                while pos <= end {
                    let mask = self.non_ascii_mask_16(ptr.add(pos));
                    if mask != 0 {
                        let stop = pos + mask.trailing_zeros() as usize;
                        if !super::swar::is_rare_header_value_byte(*ptr.add(stop)) {
                            return stop;
                        }
                        break 'outlier stop;
                    }
                    pos += 16;
                }
                if pos < len {
                    let mask = self.non_ascii_mask_16(ptr.add(end));
                    if mask != 0 {
                        let stop = end + mask.trailing_zeros() as usize;
                        if !super::swar::is_rare_header_value_byte(*ptr.add(stop)) {
                            return stop;
                        }
                        break 'outlier stop;
                    }
                }
                return len;
            };
            return outlier + match_header_value_outlier(src.get_unchecked(outlier..));
        }
        let mut pos = 0usize;
        if len >= super::swar::BLOCK_SIZE {
            let (x, mask) = super::swar::header_value_word_mask(ptr);
            if mask != 0 {
                let p = super::swar::first_byte_pos(mask);
                if !super::swar::is_rare_header_value_byte((x >> (p * 8)) as u8) {
                    return p;
                }
                pos = p + 1;
            } else {
                pos = super::swar::BLOCK_SIZE;
            }
        }
        while pos < len {
            if !super::is_header_value_byte(*ptr.add(pos)) {
                return pos;
            }
            pos += 1;
        }
        len
    }
}

// SAFETY: `match_name` and `match_value_inline` never return more than `src.len()`.
unsafe impl HeaderMatcher for Sse2HeaderMatcher {
    #[inline(always)]
    unsafe fn new() -> Self {
        Self {
            bias: _mm_set1_epi8(0x60),
            limit: _mm_set1_epi8(-34),
        }
    }

    #[inline(always)]
    unsafe fn match_name(&self, src: &[u8]) -> usize {
        super::swar::match_header_name_slice(src)
    }

    #[inline(always)]
    unsafe fn match_value(&self, src: &[u8]) -> usize {
        self.match_value_inline(src)
    }
}

#[allow(dead_code)]
#[inline(never)]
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
#[allow(dead_code)]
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

#[allow(dead_code)]
#[inline(never)]
#[target_feature(enable = "sse2")]
pub(crate) unsafe fn match_uri_long(src: &[u8]) -> usize {
    let len = src.len();
    let ptr = src.as_ptr();
    if len < 16 {
        return super::swar::match_uri_slice(src);
    }
    let shift = _mm_set1_epi8(0x5f);
    let limit = _mm_set1_epi8(-35);
    let outlier = 'outlier: {
        let mut pos = 0usize;
        while pos + 32 <= len {
            let dat0 = _mm_loadu_si128(ptr.add(pos).cast());
            let dat1 = _mm_loadu_si128(ptr.add(pos + 16).cast());
            let inv0 = _mm_cmpgt_epi8(_mm_add_epi8(dat0, shift), limit);
            let inv1 = _mm_cmpgt_epi8(_mm_add_epi8(dat1, shift), limit);
            if _mm_movemask_epi8(_mm_or_si128(inv0, inv1)) != 0 {
                let m0 = _mm_movemask_epi8(inv0) as u32;
                let stop = if m0 != 0 {
                    pos + m0.trailing_zeros() as usize
                } else {
                    let m1 = _mm_movemask_epi8(inv1) as u32;
                    pos + 16 + m1.trailing_zeros() as usize
                };
                if *ptr.add(stop) < 0x80 {
                    return stop;
                }
                break 'outlier stop;
            }
            pos += 32;
        }
        if pos + 16 <= len {
            let dat = _mm_loadu_si128(ptr.add(pos).cast());
            let mask = _mm_movemask_epi8(_mm_cmpgt_epi8(_mm_add_epi8(dat, shift), limit)) as u32;
            if mask != 0 {
                let stop = pos + mask.trailing_zeros() as usize;
                if *ptr.add(stop) < 0x80 {
                    return stop;
                }
                break 'outlier stop;
            }
            pos += 16;
        }
        if pos < len {
            if !super::is_uri_byte(*ptr.add(pos)) {
                return pos;
            }
            let end = len - 16;
            let dat = _mm_loadu_si128(ptr.add(end).cast());
            let mask = _mm_movemask_epi8(_mm_cmpgt_epi8(_mm_add_epi8(dat, shift), limit)) as u32;
            if mask != 0 {
                let stop = end + mask.trailing_zeros() as usize;
                if *ptr.add(stop) < 0x80 {
                    return stop;
                }
                break 'outlier stop;
            }
        }
        return len;
    };
    outlier + match_uri_outlier(src.get_unchecked(outlier..))
}

/// Like [`match_uri_long`], but also stops at bytes `0x80..=0xFF`, and
/// records the cursor position of the first `?` in `query` if it is `None`.
#[allow(dead_code)]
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

/// STATEMENT: `Sse2HeaderMatcher::match_value` matches `HEADER_VALUE_MAP`
/// across lengths `0..=70` and every byte `0..=255`, and
/// `sse2::parse_headers_block` matches `swar::parse_headers_block` on HTAB,
/// obs-text, trailing OWS, bare LF, invalid bytes, `Full`, and byte-by-byte
/// `Partial` resume.
///
/// HOW:
/// - When SSE2 is supported, scan lengths `0..=70` with all 256 byte values
///   through `Sse2HeaderMatcher::match_value` and verify against
///   `HEADER_VALUE_MAP`.
/// - Run `sse2::parse_headers_block` vs `swar::parse_headers_block` on a block
///   containing HTAB, obs-text `0x80..=0xFF`, OWS, bare LF, and short/long
///   values for complete, `Full`, byte-by-byte `Partial`, and invalid-byte
///   cases.
#[test]
fn sse2_matcher_and_parse_headers_block_boundaries() {
    if !is_x86_feature_detected!("sse2") {
        return;
    }

    #[target_feature(enable = "sse2")]
    unsafe fn check_value(src: &[u8]) -> usize {
        let m = Sse2HeaderMatcher::new();
        m.match_value(src)
    }

    #[allow(clippy::undocumented_unsafe_blocks)]
    unsafe {
        assert_eq!(check_value(b""), 0);
        for len in 1..=70 {
            let mut positions = vec![0, len / 2, len - 1];
            for &p in &[7, 8, 15, 16, 31, 32, 47, 48] {
                if p < len && !positions.contains(&p) {
                    positions.push(p);
                }
            }
            for &pos in &positions {
                for (b, allowed) in crate::utils::HEADER_VALUE_MAP.iter().copied().enumerate() {
                    let mut buf = vec![b'a'; len];
                    buf[pos] = b as u8;
                    let want = if allowed { len } else { pos };
                    assert_eq!(
                        check_value(&buf),
                        want,
                        "sse2 value len={len} pos={pos} byte={b:#04x}"
                    );
                }
            }
        }
        for outlier in [b'\t', 0x80, 0xc3, 0xff] {
            for len in 2..=70 {
                let mut buf = vec![b'v'; len];
                buf[0] = outlier;
                if len > 20 {
                    buf[17] = outlier;
                }
                buf[len - 1] = b'\r';
                assert_eq!(
                    check_value(&buf),
                    len - 1,
                    "sse2 outlier={outlier:#x} len={len}"
                );
            }
        }
    }

    let mut raw = Vec::new();
    raw.extend_from_slice(b"Host: example.com \t\r\n");
    raw.extend_from_slice(b"X-Tab-Obs:\ta\tb ");
    raw.extend(0x80u8..=0xffu8);
    raw.extend_from_slice(b" \n");
    raw.extend_from_slice(b"X-Med: 0123456789abcdef0123456789abcdef\r\n");
    raw.extend_from_slice(b"A: b\r\n\r\n");

    let mut hdr_e = Header::default();
    let mut st_e = State::default();
    let mut hdr_s = Header::default();
    let mut st_s = State::default();
    let mut e_off = 0;
    let mut s_off = 0;
    for end in 1..=raw.len() {
        let mut oe = [MaybeUninit::uninit(); 2];
        let mut os = [MaybeUninit::uninit(); 2];
        #[allow(clippy::undocumented_unsafe_blocks)]
        let pe = unsafe { parse_headers_block(&raw[e_off..end], &mut oe, &mut hdr_e, &mut st_e) }
            .unwrap();
        let ps = super::swar::parse_headers_block(&raw[s_off..end], &mut os, &mut hdr_s, &mut st_s)
            .unwrap();
        assert_eq!(pe.status, ps.status, "sse2 partial status end={end}");
        assert_eq!(pe.consumed, ps.consumed, "sse2 partial consumed end={end}");
        assert_eq!(pe.headers, ps.headers, "sse2 partial headers end={end}");
        e_off += pe.consumed;
        s_off += ps.consumed;
        if pe.status == crate::HeadersStatus::Complete {
            break;
        }
    }
    assert_eq!(e_off, raw.len());

    // Invalid value byte rejection across < 16 and >= 16 tails.
    for bad in [0x00u8, 0x0b, 0x1f, 0x7f] {
        for pad in [0usize, 8, 16, 40] {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"X-Bad: ");
            buf.extend(core::iter::repeat_n(b'a', pad));
            buf.push(bad);
            buf.extend_from_slice(b"z\r\n\r\n");
            let mut out = [MaybeUninit::uninit(); 4];
            #[allow(clippy::undocumented_unsafe_blocks)]
            let res = unsafe {
                parse_headers_block(
                    &buf,
                    &mut out,
                    &mut Header::default(),
                    &mut State::default(),
                )
            };
            assert_eq!(res.unwrap_err(), Error::HeaderValue);
        }
    }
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
