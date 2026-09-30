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

/// Out-of-line exact AVX2 header-value scanner invoked when the printable-ASCII
/// fast path encounters a rare valid outlier (`\t` or `0x80..=0xFF` obs-text).
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
unsafe fn match_header_value_outlier(src: &[u8]) -> usize {
    let len = src.len();
    let ptr = src.as_ptr();
    if len >= 32 {
        let end = len - 32;
        let low_m1 = _mm256_set1_epi8(0x1f);
        let tab = _mm256_set1_epi8(0x09);
        let del = _mm256_set1_epi8(0x7f);

        let mut pos = 0usize;
        loop {
            let dat = _mm256_loadu_si256(ptr.add(pos).cast());
            let lt_low = _mm256_cmpeq_epi8(_mm256_min_epu8(dat, low_m1), dat);
            let td = _mm256_or_si256(_mm256_cmpeq_epi8(dat, tab), _mm256_cmpeq_epi8(dat, del));
            let mask = _mm256_movemask_epi8(_mm256_xor_si256(lt_low, td)) as u32;
            if mask != 0 {
                return pos + mask.trailing_zeros() as usize;
            }
            pos += 32;
            if pos > end {
                break;
            }
        }
        if pos < len {
            let dat = _mm256_loadu_si256(ptr.add(end).cast());
            let lt_low = _mm256_cmpeq_epi8(_mm256_min_epu8(dat, low_m1), dat);
            let td = _mm256_or_si256(_mm256_cmpeq_epi8(dat, tab), _mm256_cmpeq_epi8(dat, del));
            let mask = _mm256_movemask_epi8(_mm256_xor_si256(lt_low, td)) as u32;
            if mask != 0 {
                return end + mask.trailing_zeros() as usize;
            }
        }
        return len;
    }
    if len >= 16 {
        let end = len - 16;
        let low_m1 = _mm_set1_epi8(0x1f);
        let tab = _mm_set1_epi8(0x09);
        let del = _mm_set1_epi8(0x7f);

        let dat0 = _mm_loadu_si128(ptr.cast());
        let lt0 = _mm_cmpeq_epi8(_mm_min_epu8(dat0, low_m1), dat0);
        let td0 = _mm_or_si128(_mm_cmpeq_epi8(dat0, tab), _mm_cmpeq_epi8(dat0, del));
        let mask0 = _mm_movemask_epi8(_mm_xor_si128(lt0, td0)) as u32;
        if mask0 != 0 {
            return mask0.trailing_zeros() as usize;
        }
        if len > 16 {
            let dat1 = _mm_loadu_si128(ptr.add(end).cast());
            let lt1 = _mm_cmpeq_epi8(_mm_min_epu8(dat1, low_m1), dat1);
            let td1 = _mm_or_si128(_mm_cmpeq_epi8(dat1, tab), _mm_cmpeq_epi8(dat1, del));
            let mask1 = _mm_movemask_epi8(_mm_xor_si128(lt1, td1)) as u32;
            if mask1 != 0 {
                return end + mask1.trailing_zeros() as usize;
            }
        }
        return len;
    }
    super::swar::match_header_value_swar_long(src)
}

/// Out-of-line exact AVX2 URI scanner invoked when the printable-ASCII fast
/// path encounters a valid non-ASCII byte (`0x80..=0xFF`).
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
unsafe fn match_uri_outlier(src: &[u8]) -> usize {
    let len = src.len();
    let ptr = src.as_ptr();
    if len >= 32 {
        let end = len - 32;
        let del = _mm256_set1_epi8(0x7f);
        let low = _mm256_set1_epi8(0x21);

        let mut pos = 0usize;
        loop {
            let dat = _mm256_lddqu_si256(ptr.add(pos).cast());
            let ge_low = _mm256_cmpeq_epi8(_mm256_max_epu8(dat, low), dat);
            let is_del = _mm256_cmpeq_epi8(dat, del);
            let mask = _mm256_movemask_epi8(_mm256_andnot_si256(is_del, ge_low)) as u32;
            if mask != u32::MAX {
                return pos + mask.trailing_ones() as usize;
            }
            pos += 32;
            if pos > end {
                break;
            }
        }
        if pos < len {
            let dat = _mm256_lddqu_si256(ptr.add(end).cast());
            let ge_low = _mm256_cmpeq_epi8(_mm256_max_epu8(dat, low), dat);
            let is_del = _mm256_cmpeq_epi8(dat, del);
            let mask = _mm256_movemask_epi8(_mm256_andnot_si256(is_del, ge_low)) as u32;
            if mask != u32::MAX {
                return end + mask.trailing_ones() as usize;
            }
        }
        return len;
    }
    if len >= 16 {
        let end = len - 16;
        let del = _mm_set1_epi8(0x7f);
        let low = _mm_set1_epi8(0x21);

        let dat0 = _mm_loadu_si128(ptr.cast());
        let ge_low0 = _mm_cmpeq_epi8(_mm_max_epu8(dat0, low), dat0);
        let is_del0 = _mm_cmpeq_epi8(dat0, del);
        let mask0 = _mm_movemask_epi8(_mm_andnot_si128(is_del0, ge_low0)) as u16;
        if mask0 != u16::MAX {
            return mask0.trailing_ones() as usize;
        }
        if len > 16 {
            let dat1 = _mm_loadu_si128(ptr.add(end).cast());
            let ge_low1 = _mm_cmpeq_epi8(_mm_max_epu8(dat1, low), dat1);
            let is_del1 = _mm_cmpeq_epi8(dat1, del);
            let mask1 = _mm_movemask_epi8(_mm_andnot_si128(is_del1, ge_low1)) as u16;
            if mask1 != u16::MAX {
                return end + mask1.trailing_ones() as usize;
            }
        }
        return len;
    }
    super::swar::match_uri_slice(src)
}

/// Out-of-line 32-byte/64-byte AVX2 header-value scanner for values past the
/// inline SWAR prefix. Scans printable ASCII (`0x20..=0x7E`) in 2 vector ops
/// (`vpaddb` + `vpcmpgtb`) and hands rare HTAB / obs-text outliers to
/// [`match_header_value_outlier`].
#[inline(never)]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn match_header_value_long(src: &[u8]) -> usize {
    #[cfg(feature = "std")]
    if let Some(n) = super::wide::match_header_value(src) {
        return n;
    }
    let len = src.len();
    let ptr = src.as_ptr();
    let outlier = 'outlier: {
        if len >= 32 {
            // Shift printable ASCII `0x20..=0x7E` to signed `-128..=-34`; every
            // byte outside (`< 0x20`, `0x7F`, `0x80..=0xFF`) maps to `> -34`.
            let bias = _mm256_set1_epi8(0x60);
            let limit = _mm256_set1_epi8(-34);

            let mut pos = 0usize;
            while pos + 64 <= len {
                let dat0 = _mm256_lddqu_si256(ptr.add(pos).cast());
                let dat1 = _mm256_lddqu_si256(ptr.add(pos + 32).cast());
                let inv0 = _mm256_cmpgt_epi8(_mm256_add_epi8(dat0, bias), limit);
                let inv1 = _mm256_cmpgt_epi8(_mm256_add_epi8(dat1, bias), limit);
                if _mm256_movemask_epi8(_mm256_or_si256(inv0, inv1)) != 0 {
                    let m0 = _mm256_movemask_epi8(inv0) as u32;
                    let stop = if m0 != 0 {
                        pos + m0.trailing_zeros() as usize
                    } else {
                        let m1 = _mm256_movemask_epi8(inv1) as u32;
                        pos + 32 + m1.trailing_zeros() as usize
                    };
                    if !super::swar::is_rare_header_value_byte(*ptr.add(stop)) {
                        return stop;
                    }
                    break 'outlier stop;
                }
                pos += 64;
            }
            if pos + 32 <= len {
                let dat = _mm256_lddqu_si256(ptr.add(pos).cast());
                let mask =
                    _mm256_movemask_epi8(_mm256_cmpgt_epi8(_mm256_add_epi8(dat, bias), limit))
                        as u32;
                if mask != 0 {
                    let stop = pos + mask.trailing_zeros() as usize;
                    if !super::swar::is_rare_header_value_byte(*ptr.add(stop)) {
                        return stop;
                    }
                    break 'outlier stop;
                }
                pos += 32;
            }
            if pos < len {
                if !super::is_header_value_byte(*ptr.add(pos)) {
                    return pos;
                }
                let end = len - 32;
                let dat = _mm256_lddqu_si256(ptr.add(end).cast());
                let mask =
                    _mm256_movemask_epi8(_mm256_cmpgt_epi8(_mm256_add_epi8(dat, bias), limit))
                        as u32;
                if mask != 0 {
                    let stop = end + mask.trailing_zeros() as usize;
                    if !super::swar::is_rare_header_value_byte(*ptr.add(stop)) {
                        return stop;
                    }
                    break 'outlier stop;
                }
            }
            return len;
        }
        if len >= 16 {
            let bias = _mm_set1_epi8(0x60);
            let limit = _mm_set1_epi8(-34);

            let dat0 = _mm_loadu_si128(ptr.cast());
            let mask0 = _mm_movemask_epi8(_mm_cmpgt_epi8(_mm_add_epi8(dat0, bias), limit)) as u32;
            if mask0 != 0 {
                let stop = mask0.trailing_zeros() as usize;
                if !super::swar::is_rare_header_value_byte(*ptr.add(stop)) {
                    return stop;
                }
                break 'outlier stop;
            }
            if len > 16 {
                if !super::is_header_value_byte(*ptr.add(16)) {
                    return 16;
                }
                let end = len - 16;
                let dat1 = _mm_loadu_si128(ptr.add(end).cast());
                let mask1 =
                    _mm_movemask_epi8(_mm_cmpgt_epi8(_mm_add_epi8(dat1, bias), limit)) as u32;
                if mask1 != 0 {
                    let stop = end + mask1.trailing_zeros() as usize;
                    if !super::swar::is_rare_header_value_byte(*ptr.add(stop)) {
                        return stop;
                    }
                    break 'outlier stop;
                }
            }
            return len;
        }
        return super::swar::match_header_value_swar_long(src);
    };
    outlier + match_header_value_outlier(src.get_unchecked(outlier..))
}

/// Hoisted AVX2 constants for [`parse_headers_block`].
///
/// Only two printable-ASCII range constants stay live in YMM registers across
/// the header block (`bias = 0x60`, `limit = -34`), comfortably fitting inside
/// Windows x64's 6 volatile YMM registers (`ymm0..ymm5`) with zero callee-saved
/// XMM spills in the prologue/epilogue.
/// Values with >= 512 remaining bytes hand off after the first 32 bytes to the
/// out-of-line 64-byte unrolled loop in [`match_header_value_long_64`]; names
/// longer than 16 bytes hand off to [`match_header_name_long`]; rare HTAB and
/// obs-text (`0x80..=0xFF`) values hand off to [`match_header_value_outlier`].
#[allow(dead_code)]
pub(crate) struct Avx2HeaderMatcher {
    bias: __m256i,
    limit: __m256i,
}

#[allow(dead_code)]
impl Avx2HeaderMatcher {
    #[inline(always)]
    unsafe fn non_ascii_value_mask_32(&self, ptr: *const u8) -> u32 {
        let dat = _mm256_loadu_si256(ptr.cast());
        // Shift printable ASCII `0x20..=0x7E` to signed `-128..=-34`; every
        // byte outside (`< 0x20`, `0x7F`, `0x80..=0xFF`) maps to `> -34`.
        _mm256_movemask_epi8(_mm256_cmpgt_epi8(
            _mm256_add_epi8(dat, self.bias),
            self.limit,
        )) as u32
    }
}

// SAFETY: `match_name` and `match_value` never return more than `src.len()`.
unsafe impl HeaderMatcher for Avx2HeaderMatcher {
    #[inline(always)]
    unsafe fn new() -> Self {
        Self {
            bias: _mm256_set1_epi8(0x60),
            limit: _mm256_set1_epi8(-34),
        }
    }

    #[inline(always)]
    unsafe fn match_name(&self, src: &[u8]) -> usize {
        let len = src.len();
        let ptr = src.as_ptr();
        // Compact fast path for names up to 16 bytes so the header block loop
        // stays small in the DSB/uop cache; hands longer names to the cold
        // AVX2 `vpshufb` scanner.
        let fast_end = len.min(17);
        let mut pos = 0usize;
        while pos < fast_end {
            if !crate::utils::is_header_name_token(*ptr.add(pos)) {
                return pos;
            }
            pos += 1;
        }
        if pos == len {
            return len;
        }
        pos + match_header_name_long(core::slice::from_raw_parts(ptr.add(pos), len - pos))
    }

    #[inline(always)]
    unsafe fn match_value(&self, src: &[u8]) -> usize {
        let len = src.len();
        let ptr = src.as_ptr();
        if len < 32 {
            return match_header_value_short(src);
        }
        let outlier = 'outlier: {
            let mask = self.non_ascii_value_mask_32(ptr);
            if mask != 0 {
                let stop = mask.trailing_zeros() as usize;
                if !super::swar::is_rare_header_value_byte(*ptr.add(stop)) {
                    return stop;
                }
                break 'outlier stop;
            }
            if len >= 512 {
                return 32
                    + match_header_value_long_64(core::slice::from_raw_parts(
                        ptr.add(32),
                        len - 32,
                    ));
            }
            let end = len - 32;
            let mut pos = 32usize;
            while pos <= end {
                let mask = self.non_ascii_value_mask_32(ptr.add(pos));
                if mask != 0 {
                    let stop = pos + mask.trailing_zeros() as usize;
                    if !super::swar::is_rare_header_value_byte(*ptr.add(stop)) {
                        return stop;
                    }
                    break 'outlier stop;
                }
                pos += 32;
            }
            if pos < len {
                let mask = self.non_ascii_value_mask_32(ptr.add(end));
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
}

/// Out-of-line `< 32`-byte tail scanner for [`Avx2HeaderMatcher::match_value`].
/// Keeping the short-tail SWAR/16B logic out of [`parse_headers_block`] avoids
/// GPR spills in the main `>= 32`-byte header loop.
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
unsafe fn match_header_value_short(src: &[u8]) -> usize {
    let len = src.len();
    let ptr = src.as_ptr();
    let mut pos = 0usize;
    if len >= 16 {
        let bias = _mm_set1_epi8(0x60);
        let limit = _mm_set1_epi8(-34);

        let dat0 = _mm_loadu_si128(ptr.cast());
        let mask0 = _mm_movemask_epi8(_mm_cmpgt_epi8(_mm_add_epi8(dat0, bias), limit)) as u32;
        if mask0 != 0 {
            let stop = mask0.trailing_zeros() as usize;
            if !super::swar::is_rare_header_value_byte(*ptr.add(stop)) {
                return stop;
            }
            pos = stop + 1;
        } else if len > 16 {
            let tail = len - 16;
            let dat1 = _mm_loadu_si128(ptr.add(tail).cast());
            let mask1 = _mm_movemask_epi8(_mm_cmpgt_epi8(_mm_add_epi8(dat1, bias), limit)) as u32;
            if mask1 != 0 {
                let stop = tail + mask1.trailing_zeros() as usize;
                if !super::swar::is_rare_header_value_byte(*ptr.add(stop)) {
                    return stop;
                }
                pos = stop + 1;
            } else {
                return len;
            }
        } else {
            return len;
        }
    } else if len >= super::swar::BLOCK_SIZE {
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

/// Out-of-line 64-byte unrolled AVX2 scanner for very long header values
/// (>= 512 bytes remaining at `match_value` entry, so >= 480 bytes left here).
/// Keeping this 2x32B loop out of [`parse_headers_block`] keeps the block hot
/// loop within Windows x64's 6 volatile YMM registers (`ymm0..ymm5`) and avoids
/// GPR/LSR spills per header.
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
unsafe fn match_header_value_long_64(src: &[u8]) -> usize {
    #[cfg(feature = "std")]
    if let Some(n) = super::wide::match_header_value(src) {
        return n;
    }
    let len = src.len();
    let ptr = src.as_ptr();
    let bias = _mm256_set1_epi8(0x60);
    let limit = _mm256_set1_epi8(-34);

    let outlier = 'outlier: {
        let mut pos = 0usize;
        while pos + 64 <= len {
            let dat0 = _mm256_loadu_si256(ptr.add(pos).cast());
            let dat1 = _mm256_loadu_si256(ptr.add(pos + 32).cast());

            let inv0 = _mm256_cmpgt_epi8(_mm256_add_epi8(dat0, bias), limit);
            let inv1 = _mm256_cmpgt_epi8(_mm256_add_epi8(dat1, bias), limit);

            if _mm256_movemask_epi8(_mm256_or_si256(inv0, inv1)) != 0 {
                let m0 = _mm256_movemask_epi8(inv0) as u32;
                let stop = if m0 != 0 {
                    pos + m0.trailing_zeros() as usize
                } else {
                    let m1 = _mm256_movemask_epi8(inv1) as u32;
                    pos + 32 + m1.trailing_zeros() as usize
                };
                if !super::swar::is_rare_header_value_byte(*ptr.add(stop)) {
                    return stop;
                }
                break 'outlier stop;
            }
            pos += 64;
        }
        if pos + 32 <= len {
            let dat = _mm256_loadu_si256(ptr.add(pos).cast());
            let mask =
                _mm256_movemask_epi8(_mm256_cmpgt_epi8(_mm256_add_epi8(dat, bias), limit)) as u32;
            if mask != 0 {
                let stop = pos + mask.trailing_zeros() as usize;
                if !super::swar::is_rare_header_value_byte(*ptr.add(stop)) {
                    return stop;
                }
                break 'outlier stop;
            }
            pos += 32;
        }
        if pos < len {
            let tail = len - 32;
            let dat = _mm256_loadu_si256(ptr.add(tail).cast());
            let mask =
                _mm256_movemask_epi8(_mm256_cmpgt_epi8(_mm256_add_epi8(dat, bias), limit)) as u32;
            if mask != 0 {
                let stop = tail + mask.trailing_zeros() as usize;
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
#[inline(never)]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn parse_headers_block<'h>(
    src: &[u8],
    out: &'h mut [MaybeUninit<Header>],
    hdr: &mut Header,
    st: &mut State,
) -> result::Result<ParsedHeaders<'h>, Error> {
    parse_headers_with_matcher::<Avx2HeaderMatcher>(src, out, hdr, st)
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn match_header_name_long(src: &[u8]) -> usize {
    #[cfg(feature = "std")]
    if let Some(n) = super::wide::match_header_name(src) {
        return n;
    }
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
    #[cfg(feature = "std")]
    if let Some(n) = super::wide::match_uri(src) {
        return n;
    }
    let len = src.len();
    let ptr = src.as_ptr();
    let outlier = 'outlier: {
        if len >= 32 {
            // Shift printable ASCII URI `0x21..=0x7E` to signed `-128..=-35`;
            // every byte outside (`<= 0x20`, `0x7F`, `0x80..=0xFF`) maps to `> -35`.
            let shift = _mm256_set1_epi8(0x5f);
            let limit = _mm256_set1_epi8(-35);

            let mut pos = 0usize;
            while pos + 64 <= len {
                let dat0 = _mm256_lddqu_si256(ptr.add(pos).cast());
                let dat1 = _mm256_lddqu_si256(ptr.add(pos + 32).cast());
                let inv0 = _mm256_cmpgt_epi8(_mm256_add_epi8(dat0, shift), limit);
                let inv1 = _mm256_cmpgt_epi8(_mm256_add_epi8(dat1, shift), limit);
                if _mm256_movemask_epi8(_mm256_or_si256(inv0, inv1)) != 0 {
                    let m0 = _mm256_movemask_epi8(inv0) as u32;
                    let stop = if m0 != 0 {
                        pos + m0.trailing_zeros() as usize
                    } else {
                        let m1 = _mm256_movemask_epi8(inv1) as u32;
                        pos + 32 + m1.trailing_zeros() as usize
                    };
                    if *ptr.add(stop) < 0x80 {
                        return stop;
                    }
                    break 'outlier stop;
                }
                pos += 64;
            }
            if pos + 32 <= len {
                let dat = _mm256_lddqu_si256(ptr.add(pos).cast());
                let mask =
                    _mm256_movemask_epi8(_mm256_cmpgt_epi8(_mm256_add_epi8(dat, shift), limit))
                        as u32;
                if mask != 0 {
                    let stop = pos + mask.trailing_zeros() as usize;
                    if *ptr.add(stop) < 0x80 {
                        return stop;
                    }
                    break 'outlier stop;
                }
                pos += 32;
            }
            if pos < len {
                if !super::is_uri_byte(*ptr.add(pos)) {
                    return pos;
                }
                let end = len - 32;
                let dat = _mm256_lddqu_si256(ptr.add(end).cast());
                let mask =
                    _mm256_movemask_epi8(_mm256_cmpgt_epi8(_mm256_add_epi8(dat, shift), limit))
                        as u32;
                if mask != 0 {
                    let stop = end + mask.trailing_zeros() as usize;
                    if *ptr.add(stop) < 0x80 {
                        return stop;
                    }
                    break 'outlier stop;
                }
            }
            return len;
        }
        if len >= 16 {
            let shift = _mm_set1_epi8(0x5f);
            let limit = _mm_set1_epi8(-35);

            let dat0 = _mm_loadu_si128(ptr.cast());
            let mask0 = _mm_movemask_epi8(_mm_cmpgt_epi8(_mm_add_epi8(dat0, shift), limit)) as u32;
            if mask0 != 0 {
                let stop = mask0.trailing_zeros() as usize;
                if *ptr.add(stop) < 0x80 {
                    return stop;
                }
                break 'outlier stop;
            }
            if len > 16 {
                if !super::is_uri_byte(*ptr.add(16)) {
                    return 16;
                }
                let end = len - 16;
                let dat1 = _mm_loadu_si128(ptr.add(end).cast());
                let mask1 =
                    _mm_movemask_epi8(_mm_cmpgt_epi8(_mm_add_epi8(dat1, shift), limit)) as u32;
                if mask1 != 0 {
                    let stop = end + mask1.trailing_zeros() as usize;
                    if *ptr.add(stop) < 0x80 {
                        return stop;
                    }
                    break 'outlier stop;
                }
            }
            return len;
        }
        return super::swar::match_uri_slice(src);
    };
    outlier + match_uri_outlier(src.get_unchecked(outlier..))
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
    #[cfg(feature = "std")]
    if let Some(n) = super::wide::match_uri_ascii(src, base_pos, query) {
        return n;
    }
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

/// STATEMENT: `Avx2HeaderMatcher` matches `HEADER_VALUE_MAP` and `TOKEN_MAP`
/// across every byte value (`0..=255`) and across all short, 16-byte, 32-byte,
/// overlapping-tail, and `>= 512`-byte 64-byte-unrolled length boundaries.
///
/// HOW:
/// - When AVX2 is supported, invoke `Avx2HeaderMatcher::match_value` across
///   lengths `0..=130` plus `>= 512` boundary lengths with all 256 byte values
///   at start/middle/boundary/end offsets, and verify against
///   `HEADER_VALUE_MAP`.
/// - Invoke `Avx2HeaderMatcher::match_name` across lengths `0..=130` with all
///   256 byte values at start/middle/16B-handoff/end offsets, and verify
///   against `TOKEN_MAP`.
#[test]
fn avx2_header_matcher_boundaries_and_all_bytes() {
    if !is_x86_feature_detected!("avx2") {
        return;
    }

    #[target_feature(enable = "avx2")]
    unsafe fn check_value(src: &[u8]) -> usize {
        let m = Avx2HeaderMatcher::new();
        m.match_value(src)
    }

    #[target_feature(enable = "avx2")]
    unsafe fn check_name(src: &[u8]) -> usize {
        let m = Avx2HeaderMatcher::new();
        m.match_name(src)
    }

    #[allow(clippy::undocumented_unsafe_blocks)]
    unsafe {
        assert_eq!(check_value(b""), 0);
        assert_eq!(check_name(b""), 0);

        let value_lens: Vec<usize> = (1..=130)
            .chain([479, 480, 511, 512, 513, 543, 544, 545, 575, 576, 577, 640])
            .collect();
        for &len in &value_lens {
            let mut positions = vec![0, len / 2, len - 1];
            for &p in &[7, 8, 15, 16, 31, 32, 63, 64, 95, 96, 511, 512, 543, 575] {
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
                        "value len={len} pos={pos} byte={b:#04x}"
                    );
                }
            }
        }

        // Verify HTAB and obs-text followed by a later invalid byte across
        // `< 16` SWAR, 16B, 32B, and `>= 512` 64B-unrolled paths.
        for outlier in [b'\t', 0x80, 0xc3, 0xff] {
            for len in (2..=70).chain([513, 577, 640]) {
                let mut buf = vec![b'v'; len];
                buf[0] = outlier;
                if len > 40 {
                    buf[35] = outlier;
                }
                buf[len - 1] = b'\r';
                assert_eq!(check_value(&buf), len - 1, "outlier={outlier:#x} len={len}");
            }
        }

        for len in 1..=130 {
            let mut positions = vec![0, len / 2, len - 1];
            for &p in &[7, 8, 15, 16, 17, 31, 32, 47, 48, 63, 64] {
                if p < len && !positions.contains(&p) {
                    positions.push(p);
                }
            }
            for &pos in &positions {
                for (b, allowed) in crate::utils::TOKEN_MAP.iter().copied().enumerate() {
                    let mut buf = vec![b'x'; len];
                    buf[pos] = b as u8;
                    let want = if allowed { len } else { pos };
                    assert_eq!(
                        check_name(&buf),
                        want,
                        "name len={len} pos={pos} byte={b:#04x}"
                    );
                }
            }
        }
    }
}

/// STATEMENT: `avx2::parse_headers_block` matches `swar::parse_headers_block`
/// on complete blocks (short/long names and values, HTAB, obs-text, trailing
/// OWS, bare LF, overlapping tails) and `HeadersStatus::Full` resumption.
///
/// HOW:
/// - Build a block spanning names up to 65 bytes, values up to 608 bytes
///   (crossing the 16B, 32B, and 512B boundaries), HTAB, obs-text `0x80..=0xFF`,
///   leading/trailing SP+HTAB OWS, bare LF, and a short final header (`< 32B`
///   tail), and assert `avx2::parse_headers_block` matches
///   `swar::parse_headers_block` for full parsing and 2-slot `Full` resumption.
#[test]
fn avx2_parse_headers_block_matches_swar() {
    if !is_x86_feature_detected!("avx2") {
        return;
    }

    let raw = sample_avx2_headers_block();

    // 1. Full block parse.
    let mut out_avx = [MaybeUninit::uninit(); 16];
    let mut hdr_avx = Header::default();
    let mut st_avx = State::default();
    #[allow(clippy::undocumented_unsafe_blocks)]
    let parsed_avx =
        unsafe { parse_headers_block(&raw, &mut out_avx, &mut hdr_avx, &mut st_avx) }.unwrap();

    let mut out_swar = [MaybeUninit::uninit(); 16];
    let mut hdr_swar = Header::default();
    let mut st_swar = State::default();
    let parsed_swar =
        super::swar::parse_headers_block(&raw, &mut out_swar, &mut hdr_swar, &mut st_swar).unwrap();

    assert_eq!(parsed_avx.status, crate::HeadersStatus::Complete);
    assert_eq!(parsed_avx.consumed, raw.len());
    assert_eq!(parsed_avx.consumed, parsed_swar.consumed);
    assert_eq!(parsed_avx.status, parsed_swar.status);
    assert_eq!(parsed_avx.headers, parsed_swar.headers);

    // 2. HeadersStatus::Full with a 2-slot output slice and resume.
    let mut collected_avx = Vec::new();
    let mut pos = 0;
    let mut hdr = Header::default();
    let mut st = State::default();
    loop {
        let mut out = [MaybeUninit::uninit(); 2];
        #[allow(clippy::undocumented_unsafe_blocks)]
        let p = unsafe { parse_headers_block(&raw[pos..], &mut out, &mut hdr, &mut st) }.unwrap();
        for h in p.headers {
            collected_avx.push((
                &raw[pos + h.name.start..pos + h.name.end],
                &raw[pos + h.value.start..pos + h.value.end],
            ));
        }
        pos += p.consumed;
        match p.status {
            crate::HeadersStatus::Complete => break,
            crate::HeadersStatus::Full => {}
            crate::HeadersStatus::Partial => panic!("unexpected Partial on full buffer"),
        }
    }
    assert_eq!(pos, raw.len());
    let expected_pairs: Vec<(&[u8], &[u8])> = parsed_swar
        .headers
        .iter()
        .map(|h| {
            (
                &raw[h.name.start..h.name.end],
                &raw[h.value.start..h.value.end],
            )
        })
        .collect();
    assert_eq!(collected_avx, expected_pairs);
}

/// STATEMENT: `avx2::parse_headers_block` matches `swar::parse_headers_block`
/// across byte-by-byte `HeadersStatus::Partial` streaming resume and rejects
/// invalid header name and value bytes across all length tiers.
///
/// HOW:
/// - Stream `sample_avx2_headers_block()` 1 byte at a time through both
///   `avx2::parse_headers_block` and `swar::parse_headers_block`, asserting
///   identical status, consumed byte counts, and parsed headers at every step.
/// - Inject invalid control/DEL/non-token bytes at short, 16B, 32B, and 600B
///   offsets in names and values and assert `Error::HeaderName` /
///   `Error::HeaderValue` match SWAR.
#[test]
fn avx2_parse_headers_block_partial_and_errors() {
    if !is_x86_feature_detected!("avx2") {
        return;
    }

    let raw = sample_avx2_headers_block();

    let mut hdr_a = Header::default();
    let mut st_a = State::default();
    let mut hdr_s = Header::default();
    let mut st_s = State::default();
    let mut a_done = false;
    let mut a_off = 0;
    let mut s_off = 0;
    for end in 1..=raw.len() {
        let mut out_a = [MaybeUninit::uninit(); 16];
        let mut out_s = [MaybeUninit::uninit(); 16];
        #[allow(clippy::undocumented_unsafe_blocks)]
        let pa =
            unsafe { parse_headers_block(&raw[a_off..end], &mut out_a, &mut hdr_a, &mut st_a) }
                .unwrap();
        let ps =
            super::swar::parse_headers_block(&raw[s_off..end], &mut out_s, &mut hdr_s, &mut st_s)
                .unwrap();
        assert_eq!(pa.status, ps.status, "partial status at end={end}");
        assert_eq!(pa.consumed, ps.consumed, "partial consumed at end={end}");
        assert_eq!(pa.headers, ps.headers, "partial headers at end={end}");
        a_off += pa.consumed;
        s_off += ps.consumed;
        if pa.status == crate::HeadersStatus::Complete {
            a_done = true;
            break;
        }
    }
    assert!(a_done);
    assert_eq!(a_off, raw.len());

    for bad in [0x00u8, 0x08, 0x0b, 0x1f, 0x7f] {
        for pad in [0usize, 15, 32, 600] {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"X-Bad: ");
            buf.extend(core::iter::repeat_n(b'a', pad));
            buf.push(bad);
            buf.extend_from_slice(b"tail\r\n\r\n");

            let mut oa = [MaybeUninit::uninit(); 4];
            let mut os = [MaybeUninit::uninit(); 4];
            #[allow(clippy::undocumented_unsafe_blocks)]
            let ra = unsafe {
                parse_headers_block(&buf, &mut oa, &mut Header::default(), &mut State::default())
            };
            let rs = super::swar::parse_headers_block(
                &buf,
                &mut os,
                &mut Header::default(),
                &mut State::default(),
            );
            assert_eq!(
                ra.unwrap_err(),
                Error::HeaderValue,
                "bad={bad:#04x} pad={pad}"
            );
            assert_eq!(
                rs.unwrap_err(),
                Error::HeaderValue,
                "bad={bad:#04x} pad={pad}"
            );
        }
    }
    for bad in [0x00u8, 0x1f, b' ', 0x7f, 0x80] {
        for pad in [1usize, 16, 40] {
            let mut buf = vec![b'A'; pad];
            buf.push(bad);
            buf.extend_from_slice(b": val\r\n\r\n");

            let mut oa = [MaybeUninit::uninit(); 4];
            let mut os = [MaybeUninit::uninit(); 4];
            #[allow(clippy::undocumented_unsafe_blocks)]
            let ra = unsafe {
                parse_headers_block(&buf, &mut oa, &mut Header::default(), &mut State::default())
            };
            let rs = super::swar::parse_headers_block(
                &buf,
                &mut os,
                &mut Header::default(),
                &mut State::default(),
            );
            assert_eq!(
                ra.unwrap_err(),
                Error::HeaderName,
                "bad={bad:#04x} pad={pad}"
            );
            assert_eq!(
                rs.unwrap_err(),
                Error::HeaderName,
                "bad={bad:#04x} pad={pad}"
            );
        }
    }
}

#[cfg(test)]
fn sample_avx2_headers_block() -> Vec<u8> {
    let long_name = "X-".to_string() + &"LongName".repeat(8);
    let med_val = "0123456789abcdef".repeat(3);
    let long_val = "abcdefghijklmnopqrstuvwxyz012345".repeat(19); // 608 bytes >= 512
    let mut raw = Vec::new();
    raw.extend_from_slice(b"Host: example.com \t \r\n");
    raw.extend_from_slice(b"X-Empty:   \t\r\n");
    raw.extend_from_slice(b"X-Tab-Obs:\tfoo\tbar ");
    raw.extend(0x80u8..=0xffu8);
    raw.extend_from_slice(b" \t\n"); // bare LF + obs-text + OWS
    raw.extend_from_slice(long_name.as_bytes());
    raw.extend_from_slice(b": ");
    raw.extend_from_slice(med_val.as_bytes());
    raw.extend_from_slice(b"\r\n");
    raw.extend_from_slice(b"X-Huge: ");
    raw.extend_from_slice(long_val.as_bytes());
    raw.extend_from_slice(b"\r\n");
    raw.extend_from_slice(b"A: b\r\n\r\n"); // < 32B tail header
    raw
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
