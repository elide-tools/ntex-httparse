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

/// Out-of-line 32-byte AVX2 header-value scanner for values past the inline
/// SWAR prefix. Keeps `pos += 32` independent of `tzcnt` on the loop edge and
/// covers any `< 32` byte tail with a single overlapping 32-byte load.
#[inline(never)]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn match_header_value_long(src: &[u8]) -> usize {
    let len = src.len();
    if len >= 32 {
        let ptr = src.as_ptr();
        let end = len - 32;
        let low = _mm256_set1_epi8(0x20);
        let tab = _mm256_set1_epi8(0x09);
        let del = _mm256_set1_epi8(0x7f);

        let mut pos = 0usize;
        loop {
            let dat = _mm256_lddqu_si256(ptr.add(pos) as *const _);
            let ge_low = _mm256_cmpeq_epi8(_mm256_max_epu8(dat, low), dat);
            let is_tab = _mm256_cmpeq_epi8(dat, tab);
            let is_del = _mm256_cmpeq_epi8(dat, del);
            let bit = _mm256_andnot_si256(is_del, _mm256_or_si256(ge_low, is_tab));
            let mask = _mm256_movemask_epi8(bit) as u32;
            if mask != u32::MAX {
                return pos + mask.trailing_ones() as usize;
            }
            pos += 32;
            if pos > end {
                break;
            }
        }
        if pos < len {
            if !super::is_header_value_byte(*ptr.add(pos)) {
                return pos;
            }
            let dat = _mm256_lddqu_si256(ptr.add(end) as *const _);
            let ge_low = _mm256_cmpeq_epi8(_mm256_max_epu8(dat, low), dat);
            let is_tab = _mm256_cmpeq_epi8(dat, tab);
            let is_del = _mm256_cmpeq_epi8(dat, del);
            let bit = _mm256_andnot_si256(is_del, _mm256_or_si256(ge_low, is_tab));
            let mask = _mm256_movemask_epi8(bit) as u32;
            if mask != u32::MAX {
                return end + mask.trailing_ones() as usize;
            }
        }
        return len;
    }
    if len >= 16 {
        let ptr = src.as_ptr();
        let end = len - 16;
        let low = _mm_set1_epi8(0x20);
        let tab = _mm_set1_epi8(0x09);
        let del = _mm_set1_epi8(0x7f);

        let dat = _mm_loadu_si128(ptr as *const _);
        let ge_low = _mm_cmpeq_epi8(_mm_max_epu8(dat, low), dat);
        let is_tab = _mm_cmpeq_epi8(dat, tab);
        let is_del = _mm_cmpeq_epi8(dat, del);
        let bit = _mm_andnot_si128(is_del, _mm_or_si128(ge_low, is_tab));
        let mask = _mm_movemask_epi8(bit) as u16;
        if mask != u16::MAX {
            return mask.trailing_ones() as usize;
        }
        if len > 16 {
            if !super::is_header_value_byte(*ptr.add(16)) {
                return 16;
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
pub(crate) struct Avx2HeaderMatcher;

// SAFETY: `match_header_name_slice` and `match_header_value_x86_prefix` (with
// `match_header_value_long`) never return more than `src.len()`.
unsafe impl HeaderMatcher for Avx2HeaderMatcher {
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
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn parse_headers_block<'h>(
    src: &[u8],
    out: &'h mut [MaybeUninit<Header>],
    hdr: &mut Header,
    st: &mut State,
) -> result::Result<ParsedHeaders<'h>, Error> {
    parse_headers_with_matcher::<Avx2HeaderMatcher>(src, out, hdr, st)
}

#[inline(never)]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn match_header_name_long(src: &[u8]) -> usize {
    let len = src.len();
    if len >= 32 {
        let ptr = src.as_ptr();
        let end = len - 32;

        // see `sse2::match_header_name_long`, `vpshufb` works on each
        // 128-bit lane separately, so the tables are duplicated in both lanes
        let bitmap = _mm_loadu_si128(crate::utils::TOKEN_NIBBLES.as_ptr() as *const _);
        let bits = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
        let bitmap256 = _mm256_broadcastsi128_si256(bitmap);
        let bits256 = _mm256_broadcastsi128_si256(bits);
        let mask_lo = _mm256_set1_epi8(0x8f_u8.cast_signed());
        let mask_hi = _mm256_set1_epi8(0x0f);

        let mut pos = 0;
        loop {
            let dat = _mm256_lddqu_si256(ptr.add(pos) as *const _);
            let rows = _mm256_shuffle_epi8(bitmap256, _mm256_and_si256(dat, mask_lo));
            let hi = _mm256_and_si256(_mm256_srli_epi16(dat, 4), mask_hi);
            let bit = _mm256_shuffle_epi8(bits256, hi);
            let ok = _mm256_cmpeq_epi8(_mm256_and_si256(rows, bit), bit);
            let mask = _mm256_movemask_epi8(ok) as u32;
            if mask != u32::MAX {
                return pos + mask.trailing_ones() as usize;
            }
            pos += 32;
            if pos > end {
                break;
            }
        }
        if pos < len {
            if !crate::utils::is_header_name_token(*ptr.add(pos)) {
                return pos;
            }
            let dat = _mm256_lddqu_si256(ptr.add(end) as *const _);
            let rows = _mm256_shuffle_epi8(bitmap256, _mm256_and_si256(dat, mask_lo));
            let hi = _mm256_and_si256(_mm256_srli_epi16(dat, 4), mask_hi);
            let bit = _mm256_shuffle_epi8(bits256, hi);
            let ok = _mm256_cmpeq_epi8(_mm256_and_si256(rows, bit), bit);
            let mask = _mm256_movemask_epi8(ok) as u32;
            if mask != u32::MAX {
                return end + mask.trailing_ones() as usize;
            }
        }
        return len;
    }

    if len >= 16 {
        let ptr = src.as_ptr();
        let end = len - 16;
        let bitmap = _mm_loadu_si128(crate::utils::TOKEN_NIBBLES.as_ptr() as *const _);
        let bits = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
        let mask_lo = _mm_set1_epi8(0x8f_u8.cast_signed());
        let mask_hi = _mm_set1_epi8(0x0f);

        let dat = _mm_loadu_si128(ptr as *const _);
        let rows = _mm_shuffle_epi8(bitmap, _mm_and_si128(dat, mask_lo));
        let hi = _mm_and_si128(_mm_srli_epi16(dat, 4), mask_hi);
        let bit = _mm_shuffle_epi8(bits, hi);
        let ok = _mm_cmpeq_epi8(_mm_and_si128(rows, bit), bit);
        let mask = _mm_movemask_epi8(ok) as u16;
        if mask != u16::MAX {
            return mask.trailing_ones() as usize;
        }
        if len > 16 {
            if !crate::utils::is_header_name_token(*ptr.add(16)) {
                return 16;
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
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn match_uri_long(src: &[u8]) -> usize {
    let len = src.len();
    if len >= 32 {
        let ptr = src.as_ptr();
        let end = len - 32;
        let mut pos = 0;
        // %x21-%x7e %x80-%xff
        let del = _mm256_set1_epi8(0x7f);
        let low = _mm256_set1_epi8(0x21);

        loop {
            let dat = _mm256_lddqu_si256(ptr.add(pos) as *const _);
            // unsigned comparison dat >= low
            let ge_low = _mm256_cmpeq_epi8(_mm256_max_epu8(dat, low), dat);
            let is_del = _mm256_cmpeq_epi8(dat, del);
            let bit = _mm256_andnot_si256(is_del, ge_low);
            let mask = _mm256_movemask_epi8(bit) as u32;
            if mask != u32::MAX {
                return pos + mask.trailing_ones() as usize;
            }
            pos += 32;
            if pos > end {
                break;
            }
        }
        if pos < len {
            if !super::is_uri_byte(*ptr.add(pos)) {
                return pos;
            }
            let dat = _mm256_lddqu_si256(ptr.add(end) as *const _);
            let ge_low = _mm256_cmpeq_epi8(_mm256_max_epu8(dat, low), dat);
            let is_del = _mm256_cmpeq_epi8(dat, del);
            let bit = _mm256_andnot_si256(is_del, ge_low);
            let mask = _mm256_movemask_epi8(bit) as u32;
            if mask != u32::MAX {
                return end + mask.trailing_ones() as usize;
            }
        }
        return len;
    }
    if len >= 16 {
        let ptr = src.as_ptr();
        let end = len - 16;
        // %x21-%x7e %x80-%xff
        let del = _mm_set1_epi8(0x7f);
        let low = _mm_set1_epi8(0x21);

        let dat = _mm_loadu_si128(ptr as *const _);
        let ge_low = _mm_cmpeq_epi8(_mm_max_epu8(dat, low), dat);
        let is_del = _mm_cmpeq_epi8(dat, del);
        let bit = _mm_andnot_si128(is_del, ge_low);
        let mask = _mm_movemask_epi8(bit) as u16;
        if mask != u16::MAX {
            return mask.trailing_ones() as usize;
        }
        if len > 16 {
            if !super::is_uri_byte(*ptr.add(16)) {
                return 16;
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
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn match_uri_ascii_long(
    src: &[u8],
    base_pos: usize,
    query: &mut Option<usize>,
) -> usize {
    let len = src.len();
    if len >= 32 {
        let ptr = src.as_ptr();
        let end = len - 32;
        let mut pos = 0;
        // Shift valid %x21-%x7e to signed -128..=-35 (`0x80..=0xDD`); every
        // invalid byte maps to -34..=+127 (`> -35`).
        let shift = _mm256_set1_epi8(0x5f);
        let limit = _mm256_set1_epi8(-35);

        if query.is_none() {
            let q_bound = _mm256_set1_epi8(b'?'.cast_signed());
            loop {
                let dat = _mm256_lddqu_si256(ptr.add(pos) as *const _);
                let invalid = _mm256_cmpgt_epi8(_mm256_add_epi8(dat, shift), limit);
                let q = _mm256_cmpeq_epi8(dat, q_bound);
                let stop = _mm256_movemask_epi8(_mm256_or_si256(invalid, q)) as u32;

                if stop == 0 {
                    pos += 32;
                    if pos > end {
                        break;
                    }
                    continue;
                }

                let qmask = _mm256_movemask_epi8(q) as u32;
                if let Some(n) = super::handle_uri_ascii_stop(base_pos, query, pos, stop, qmask) {
                    return n;
                }
                pos += 32;
                break;
            }

            if query.is_none() {
                if pos < len {
                    if !super::is_uri_ascii_byte(*ptr.add(pos)) {
                        return pos;
                    }
                    let dat = _mm256_lddqu_si256(ptr.add(end) as *const _);
                    let invalid = _mm256_cmpgt_epi8(_mm256_add_epi8(dat, shift), limit);
                    let q = _mm256_cmpeq_epi8(dat, q_bound);
                    let stop = _mm256_movemask_epi8(_mm256_or_si256(invalid, q)) as u32;
                    if stop != 0 {
                        let qmask = _mm256_movemask_epi8(q) as u32;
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
                let dat = _mm256_lddqu_si256(ptr.add(pos) as *const _);
                let invalid = _mm256_cmpgt_epi8(_mm256_add_epi8(dat, shift), limit);
                let inv = _mm256_movemask_epi8(invalid) as u32;
                if inv == 0 {
                    pos += 32;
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
            let dat = _mm256_lddqu_si256(ptr.add(end) as *const _);
            let invalid = _mm256_cmpgt_epi8(_mm256_add_epi8(dat, shift), limit);
            let inv = _mm256_movemask_epi8(invalid) as u32;
            if inv != 0 {
                return end + inv.trailing_zeros() as usize;
            }
        }
        return len;
    }

    if len >= 16 {
        return match_uri_ascii_16(src, base_pos, query);
    }

    super::swar::match_uri_ascii_slice(src, base_pos, query)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn match_uri_ascii_16(src: &[u8], base_pos: usize, query: &mut Option<usize>) -> usize {
    let len = src.len();
    let ptr = src.as_ptr();
    let end = len - 16;
    // Shift valid %x21-%x7e to signed -128..=-35 (`0x80..=0xDD`); every
    // invalid byte maps to -34..=+127 (`> -35`).
    let shift = _mm_set1_epi8(0x5f);
    let limit = _mm_set1_epi8(-35);

    if query.is_none() {
        let q_bound = _mm_set1_epi8(b'?'.cast_signed());
        let dat = _mm_loadu_si128(ptr as *const _);
        let invalid = _mm_cmpgt_epi8(_mm_add_epi8(dat, shift), limit);
        let q = _mm_cmpeq_epi8(dat, q_bound);
        let stop = _mm_movemask_epi8(_mm_or_si128(invalid, q)) as u32;
        if stop == 0 {
            if len > 16 {
                if !super::is_uri_ascii_byte(*ptr.add(16)) {
                    return 16;
                }
                let dat = _mm_loadu_si128(ptr.add(end) as *const _);
                let invalid = _mm_cmpgt_epi8(_mm_add_epi8(dat, shift), limit);
                let q = _mm_cmpeq_epi8(dat, q_bound);
                let stop = _mm_movemask_epi8(_mm_or_si128(invalid, q)) as u32;
                if stop != 0 {
                    let qmask = _mm_movemask_epi8(q) as u32;
                    if let Some(n) = super::handle_uri_ascii_stop(base_pos, query, end, stop, qmask)
                    {
                        return n;
                    }
                }
            }
            return len;
        }
        let qmask = _mm_movemask_epi8(q) as u32;
        if let Some(n) = super::handle_uri_ascii_stop(base_pos, query, 0, stop, qmask) {
            return n;
        }
    } else {
        let dat = _mm_loadu_si128(ptr as *const _);
        let invalid = _mm_cmpgt_epi8(_mm_add_epi8(dat, shift), limit);
        let inv = _mm_movemask_epi8(invalid) as u32;
        if inv != 0 {
            return inv.trailing_zeros() as usize;
        }
    }

    if len > 16 {
        if !super::is_uri_ascii_byte(*ptr.add(16)) {
            return 16;
        }
        let dat = _mm_loadu_si128(ptr.add(end) as *const _);
        let invalid = _mm_cmpgt_epi8(_mm_add_epi8(dat, shift), limit);
        let inv = _mm_movemask_epi8(invalid) as u32;
        if inv != 0 {
            return end + inv.trailing_zeros() as usize;
        }
    }
    len
}

#[cfg(test)]
#[target_feature(enable = "avx2")]
pub unsafe fn match_header_name_vectored(bytes: &mut Bytes) {
    bytes.advance(match_header_name_long(bytes.as_ref()));
}

#[cfg(test)]
#[target_feature(enable = "avx2")]
pub unsafe fn match_uri_vectored(bytes: &mut Bytes) {
    bytes.advance(match_uri_long(bytes.as_ref()));
}

#[cfg(test)]
#[target_feature(enable = "avx2")]
pub unsafe fn match_uri_ascii_vectored(bytes: &mut Bytes, query: &mut Option<usize>) {
    let n = match_uri_ascii_long(bytes.as_ref(), bytes.cursor(), query);
    bytes.advance(n);
}

#[cfg(test)]
#[target_feature(enable = "avx2")]
pub unsafe fn match_header_value_vectored(bytes: &mut Bytes) {
    bytes.advance(match_header_value_long(bytes.as_ref()));
}

/// STATEMENT: The AVX2 URI scanner accepts exactly `URI_MAP` across 32-byte,
/// 16-byte, and multi-block buffers.
///
/// HOW:
/// - When AVX2 is supported, verify every byte `0..=255` on both a 32-byte
///   buffer and a 20-byte buffer (hitting the 16-byte step), and check stop
///   offsets across a 100-byte buffer.
#[test]
fn avx2_code_matches_uri_chars_table() {
    if !is_x86_feature_detected!("avx2") {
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
            assert_eq!(
                byte_is_allowed_16(b as u8, match_uri_vectored),
                allowed,
                "byte_is_allowed_16({b:?}) should be {allowed:?}"
            );
        }
        check_multiblock(match_uri_vectored, b' ');
    }
}

/// STATEMENT: The AVX2 header-value scanner accepts exactly `HEADER_VALUE_MAP`
/// across 32-byte, 16-byte, and multi-block buffers.
///
/// HOW:
/// - When AVX2 is supported, verify every byte `0..=255` on both a 32-byte
///   buffer and a 20-byte buffer (hitting the 16-byte step), and check stop
///   offsets across a 100-byte buffer.
#[test]
fn avx2_code_matches_header_value_chars_table() {
    if !is_x86_feature_detected!("avx2") {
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
            assert_eq!(
                byte_is_allowed_16(b as u8, match_header_value_vectored),
                allowed,
                "byte_is_allowed_16({b:?}) should be {allowed:?}"
            );
        }
        check_multiblock(match_header_value_vectored, b'\r');
    }
}

/// STATEMENT: The AVX2 header-name scanner accepts exactly `TOKEN_MAP` across
/// 32-byte, 16-byte, and multi-block buffers.
///
/// HOW:
/// - When AVX2 is supported, verify every byte `0..=255` on both a 32-byte
///   buffer and a 20-byte buffer (hitting the 16-byte step), and check stop
///   offsets across a 100-byte buffer.
#[test]
fn avx2_code_matches_header_name_chars_table() {
    if !is_x86_feature_detected!("avx2") {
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
            // the 16-byte step
            assert_eq!(
                byte_is_allowed_16(b as u8, match_header_name_vectored),
                allowed,
                "byte_is_allowed_16({b:?}) should be {allowed:?}"
            );
        }
        check_multiblock(match_header_name_vectored, b':');
    }
}

#[cfg(test)]
unsafe fn check_multiblock(f: unsafe fn(bytes: &mut Bytes<'_, '_>), stop: u8) {
    for pos in [0, 15, 16, 31, 32, 47, 63, 64, 79, 95, 99] {
        let mut buf = [b'_'; 100];
        buf[pos] = stop;
        let mut st = crate::State::default();
        let mut bytes = Bytes::new(&buf, &mut st);
        f(&mut bytes);
        assert_eq!(bytes.cursor(), pos, "multiblock stop at {pos}");
    }
    let buf = [b'_'; 100];
    let mut st = crate::State::default();
    let mut bytes = Bytes::new(&buf, &mut st);
    f(&mut bytes);
    assert_eq!(bytes.cursor(), buf.len(), "multiblock all-valid");
}

#[cfg(test)]
unsafe fn byte_is_allowed_16(byte: u8, f: unsafe fn(bytes: &mut Bytes<'_, '_>)) -> bool {
    let mut st = crate::State::default();
    let mut slice = [b'_'; 20];
    slice[10] = byte;
    let mut bytes = Bytes::new(&slice, &mut st);

    f(&mut bytes);

    match bytes.cursor() - bytes.start() {
        20 => true,
        10 => false,
        _ => unreachable!(),
    }
}

#[cfg(test)]
unsafe fn byte_is_allowed(byte: u8, f: unsafe fn(bytes: &mut Bytes<'_, '_>)) -> bool {
    let mut st = crate::State::default();
    let slice = [
        b'_', b'_', b'_', b'_', b'_', b'_', b'_', b'_', b'_', b'_', b'_', b'_', b'_', b'_', b'_',
        b'_', b'_', b'_', b'_', b'_', b'_', b'_', b'_', b'_', b'_', b'_', byte, b'_', b'_', b'_',
        b'_', b'_',
    ];
    let mut bytes = Bytes::new(&slice, &mut st);

    f(&mut bytes);

    match bytes.cursor() - bytes.start() {
        32 => true,
        26 => false,
        _ => unreachable!(),
    }
}
