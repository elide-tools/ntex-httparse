#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[cfg(test)]
use crate::iter::Bytes;

/// Masked 64-byte blocks scan the whole slice, tail included; masked-off lanes do not access
/// memory, including across an unmapped page.
#[inline(always)]
unsafe fn scan(src: &[u8], valid: impl Fn(__m512i) -> u64) -> usize {
    let len = src.len();
    let mut pos = 0;
    while pos < len {
        let active = u64::MAX >> (64 - (len - pos).min(64));
        let data = _mm512_maskz_loadu_epi8(active, src.as_ptr().add(pos).cast());
        let ok = valid(data) & active;
        if ok != active {
            return pos + ok.trailing_ones() as usize;
        }
        // Keep the next load independent of the mask-to-integer bit scan on full blocks.
        pos += 64;
    }
    len
}

#[target_feature(enable = "avx512f,avx512bw")]
pub(crate) unsafe fn match_uri(src: &[u8]) -> usize {
    scan(src, |data| {
        _mm512_cmpge_epu8_mask(data, _mm512_set1_epi8(0x21))
            & !_mm512_cmpeq_epi8_mask(data, _mm512_set1_epi8(0x7f))
    })
}

#[target_feature(enable = "avx512f,avx512bw")]
pub(crate) unsafe fn match_header_value(src: &[u8]) -> usize {
    scan(src, |data| {
        (_mm512_cmpge_epu8_mask(data, _mm512_set1_epi8(0x20))
            | _mm512_cmpeq_epi8_mask(data, _mm512_set1_epi8(0x09)))
            & !_mm512_cmpeq_epi8_mask(data, _mm512_set1_epi8(0x7f))
    })
}

/// Like [`match_uri`], but also stops at `0x80..=0xFF`, and records the cursor position of the
/// first `?` in `query` if it is `None`.
#[target_feature(enable = "avx512f,avx512bw")]
pub(crate) unsafe fn match_uri_ascii(
    src: &[u8],
    base_pos: usize,
    query: &mut Option<usize>,
) -> usize {
    let len = src.len();
    let mut pos = 0;
    while pos < len {
        let active = u64::MAX >> (64 - (len - pos).min(64));
        let data = _mm512_maskz_loadu_epi8(active, src.as_ptr().add(pos).cast());
        let ok = _mm512_cmplt_epu8_mask(
            _mm512_sub_epi8(data, _mm512_set1_epi8(0x21)),
            _mm512_set1_epi8(0x5e),
        ) & active;
        let advance = ok.trailing_ones() as usize;
        if query.is_none() {
            let q = _mm512_cmpeq_epi8_mask(data, _mm512_set1_epi8(b'?'.cast_signed())) & ok;
            let q = if advance < 64 {
                q & ((1 << advance) - 1)
            } else {
                q
            };
            if q != 0 {
                *query = Some(base_pos + pos + q.trailing_zeros() as usize);
            }
        }
        if ok != active {
            return pos + advance;
        }
        pos += 64;
    }
    len
}

const fn name_table() -> [u8; 128] {
    let mut table = [0; 128];
    let mut i = 0;
    while i < table.len() {
        table[i] = if matches!(i as u8, b'0'..=b'9' | b'a'..=b'z' | b'A'..=b'Z' |
            b'!' | b'#' | b'$' | b'%' | b'&' | b'\'' | b'*' | b'+' | b'-' | b'.' |
            b'^' | b'_' | b'`' | b'|' | b'~')
        {
            255
        } else {
            0
        };
        i += 1;
    }
    table
}
const NAMES: [u8; 128] = name_table();

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
pub(crate) unsafe fn match_header_name(src: &[u8]) -> usize {
    let low = _mm512_loadu_si512(NAMES.as_ptr().cast());
    let high = _mm512_loadu_si512(NAMES.as_ptr().add(64).cast());
    scan(src, |data| {
        _mm512_movepi8_mask(_mm512_permutex2var_epi8(low, data, high)) & !_mm512_movepi8_mask(data)
    })
}

#[cfg(test)]
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn match_uri_vectored(bytes: &mut Bytes) {
    bytes.advance(match_uri(bytes.as_ref()));
}

#[cfg(test)]
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn match_header_value_vectored(bytes: &mut Bytes) {
    bytes.advance(match_header_value(bytes.as_ref()));
}

#[cfg(test)]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
pub unsafe fn match_header_name_vectored(bytes: &mut Bytes) {
    bytes.advance(match_header_name(bytes.as_ref()));
}
