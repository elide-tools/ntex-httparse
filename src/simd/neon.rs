use core::arch::aarch64::*;
use core::mem::MaybeUninit;
use core::result;

use crate::headers::{Header, HeaderMatcher, ParsedHeaders, parse_headers_with_matcher};
use crate::iter::Bytes;
use crate::{Error, State};

pub(crate) struct NeonHeaderMatcher {
    low: uint8x16_t,
    span: uint8x16_t,
}

impl NeonHeaderMatcher {
    #[inline(always)]
    unsafe fn non_ascii_value_mask(&self, input: uint8x16_t) -> uint8x16_t {
        // Map printable ASCII `0x20..=0x7E` to `0x00..=0x5E`; every byte
        // outside (`< 0x20`, `0x7F`, `0x80..=0xFF`) wraps to `>= 0x5F`.
        vcgeq_u8(vsubq_u8(input, self.low), self.span)
    }
}

// SAFETY: `match_header_name_slice`, the 32-byte NEON loop, and the SWAR tail
// never return more than `src.len()`.
unsafe impl HeaderMatcher for NeonHeaderMatcher {
    #[inline(always)]
    unsafe fn new() -> Self {
        Self {
            low: vdupq_n_u8(0x20),
            span: vdupq_n_u8(0x5F),
        }
    }

    #[inline(always)]
    unsafe fn match_name(&self, src: &[u8]) -> usize {
        // Header names are almost always short (< 24 bytes), where NEON's
        // SIMD-to-GPR mask extraction latency dominates. Staying in GPRs avoids
        // the cross-domain stall on every header line.
        super::swar::match_header_name_slice(src)
    }

    #[inline(always)]
    unsafe fn match_value(&self, src: &[u8]) -> usize {
        let len = src.len();
        let ptr = src.as_ptr();

        // Short values finish in GPR SWAR without paying NEON's SIMD-to-GPR
        // latency; only long values (32+ bytes remaining after the prefix) enter
        // the 32-byte unrolled NEON scan.
        const SWAR_PREFIX: usize = 32;
        if len < SWAR_PREFIX + 32 {
            return super::swar::match_header_value_slice(src);
        }
        let prefix =
            super::swar::match_header_value_slice(core::slice::from_raw_parts(ptr, SWAR_PREFIX));
        if prefix < SWAR_PREFIX {
            return prefix;
        }

        let mut pos = SWAR_PREFIX;
        while pos + 32 <= len {
            let inv0 = self.non_ascii_value_mask(vld1q_u8(ptr.add(pos)));
            let inv1 = self.non_ascii_value_mask(vld1q_u8(ptr.add(pos + 16)));
            if nibble_mask(vorrq_u8(inv0, inv1)) != 0 {
                let m0 = nibble_mask(inv0);
                let stop = if m0 != 0 {
                    pos + first_nibble_pos(m0)
                } else {
                    pos + 16 + first_nibble_pos(nibble_mask(inv1))
                };
                if super::swar::is_rare_header_value_byte(*ptr.add(stop)) {
                    pos = stop + 1;
                    break;
                }
                return stop;
            }
            pos += 32;
        }
        pos + super::swar::match_header_value_slice(core::slice::from_raw_parts(
            ptr.add(pos),
            len - pos,
        ))
    }
}

#[inline]
pub(crate) fn parse_headers_block<'h>(
    src: &[u8],
    out: &'h mut [MaybeUninit<Header>],
    hdr: &mut Header,
    st: &mut State,
) -> result::Result<ParsedHeaders<'h>, Error> {
    // SAFETY: module is compiled only on aarch64 with neon target_feature.
    unsafe { parse_headers_with_matcher::<NeonHeaderMatcher>(src, out, hdr, st) }
}

#[inline(always)]
pub fn match_header_name_vectored(bytes: &mut Bytes) {
    if super::swar::match_header_name_prefix::<16>(bytes) {
        // SAFETY: module is compiled only on aarch64 with neon target_feature.
        let n = unsafe { match_header_name_neon(bytes.as_ref()) };
        bytes.advance(n);
    }
}

#[inline(never)]
unsafe fn match_header_name_neon(src: &[u8]) -> usize {
    let len = src.len();
    let mut pos = 0;
    if len >= 16 {
        let ptr = src.as_ptr();
        let end = len - 16;
        let bitmap = vld1q_u8(crate::utils::TOKEN_NIBBLES.as_ptr());
        const BITMASK_LOOKUP: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let bitmask_lookup = vld1q_u8(BITMASK_LOOKUP.as_ptr());
        let mask_lo = vdupq_n_u8(0x8F);

        loop {
            let input = vld1q_u8(ptr.add(pos));
            // Low nibble selects a bitmap row (`vqtbl1q_u8` returns 0 for
            // indices >= 16, so bytes >= 0x80 with bit 7 kept yield row 0).
            // High nibble selects the single bit to test via `vtstq_u8`.
            let row = vqtbl1q_u8(bitmap, vandq_u8(input, mask_lo));
            let bit = vqtbl1q_u8(bitmask_lookup, vshrq_n_u8::<4>(input));
            let valid = nibble_mask(vtstq_u8(row, bit));
            if valid != u64::MAX {
                return pos + first_nibble_pos(!valid);
            }
            pos += 16;
            if pos > end {
                break;
            }
        }
    }
    pos + super::swar::match_header_name_slice(src.get_unchecked(pos..))
}

#[inline(always)]
pub fn match_header_value_vectored(bytes: &mut Bytes) {
    let src = bytes.as_ref();
    let len = src.len();
    let mut pos = 0;
    if len >= 16 {
        let ptr = src.as_ptr();
        let end = len - 16;
        // SAFETY: module is compiled only on aarch64 with neon; loop runs while `pos <= len - 16`.
        unsafe {
            let low = vdupq_n_u8(0x20);
            let span = vdupq_n_u8(0x5F);
            loop {
                let input = vld1q_u8(ptr.add(pos));
                // Printable ASCII `0x20..=0x7E` maps to `0x00..=0x5E`; outliers
                // (`< 0x20`, `0x7F`, `0x80..=0xFF`) wrap to `>= 0x5F`.
                let invalid = vcgeq_u8(vsubq_u8(input, low), span);
                let inv = nibble_mask(invalid);
                if inv != 0 {
                    let stop = pos + first_nibble_pos(inv);
                    if !super::swar::is_rare_header_value_byte(*ptr.add(stop)) {
                        bytes.advance(stop);
                        return;
                    }
                    pos = stop + 1;
                    break;
                }
                pos += 16;
                if pos > end {
                    break;
                }
            }
        }
    }
    // SAFETY: `pos <= len`.
    let tail = unsafe { src.get_unchecked(pos..) };
    bytes.advance(pos + super::swar::match_header_value_slice(tail));
}

#[inline(always)]
pub fn match_uri_vectored(bytes: &mut Bytes) {
    let src = bytes.as_ref();
    let len = src.len();
    let mut pos = 0;
    if len >= 16 {
        let ptr = src.as_ptr();
        let end = len - 16;
        // SAFETY: module is compiled only on aarch64 with neon; loop runs while `pos <= len - 16`.
        unsafe {
            let low = vdupq_n_u8(b'!');
            let del = vdupq_n_u8(0x7F);
            loop {
                let input = vld1q_u8(ptr.add(pos));
                // Invalid URI bytes: b < b'!' || b == 0x7F.
                let invalid = vorrq_u8(vcltq_u8(input, low), vceqq_u8(input, del));
                let inv = nibble_mask(invalid);
                if inv != 0 {
                    bytes.advance(pos + first_nibble_pos(inv));
                    return;
                }
                pos += 16;
                if pos > end {
                    break;
                }
            }
        }
    }
    // SAFETY: `pos <= len`.
    bytes.advance(pos + super::swar::match_uri_slice(unsafe { src.get_unchecked(pos..) }));
}

/// Like [`match_uri_vectored`], but also stops at bytes `0x80..=0xFF`, and
/// records the cursor position of the first `?` in `query` if it is `None`.
#[inline(always)]
pub fn match_uri_ascii_vectored(bytes: &mut Bytes, query: &mut Option<usize>) {
    let src = bytes.as_ref();
    let len = src.len();
    let base_pos = bytes.cursor();
    let mut pos = 0;
    if len >= 16 {
        let ptr = src.as_ptr();
        let end = len - 16;
        // SAFETY: module is compiled only on aarch64 with neon; loops run while `pos <= len - 16`.
        unsafe {
            // Map valid %x21-%x7e to 0x00..=0x5D via wrapping subtraction;
            // every invalid byte wraps to >= 0x5E.
            let min = vdupq_n_u8(0x21);
            let span = vdupq_n_u8(0x5E);

            if query.is_none() {
                let q_vec = vdupq_n_u8(b'?');
                loop {
                    let input = vld1q_u8(ptr.add(pos));
                    let invalid = vcgeq_u8(vsubq_u8(input, min), span);
                    let q = vceqq_u8(input, q_vec);
                    let stop = nibble_mask(vorrq_u8(invalid, q));
                    if stop == 0 {
                        pos += 16;
                        if pos > end {
                            break;
                        }
                        continue;
                    }

                    // `?` (0x3F) is strictly within %x21-%x7e, so `invalid`
                    // and `q` are disjoint and `stop ^ q_nib == nibble_mask(invalid)`.
                    let q_nib = nibble_mask(q);
                    let inv_nib = stop ^ q_nib;
                    if inv_nib == 0 {
                        *query = Some(base_pos + pos + first_nibble_pos(q_nib));
                        pos += 16;
                        break;
                    }
                    let advance = first_nibble_pos(inv_nib);
                    if q_nib != 0 {
                        let qpos = first_nibble_pos(q_nib);
                        if qpos < advance {
                            *query = Some(base_pos + pos + qpos);
                        }
                    }
                    bytes.advance(pos + advance);
                    return;
                }
            }

            if query.is_some() && pos <= end {
                loop {
                    let input = vld1q_u8(ptr.add(pos));
                    let invalid = vcgeq_u8(vsubq_u8(input, min), span);
                    let inv_nib = nibble_mask(invalid);
                    if inv_nib == 0 {
                        pos += 16;
                        if pos > end {
                            break;
                        }
                        continue;
                    }
                    bytes.advance(pos + first_nibble_pos(inv_nib));
                    return;
                }
            }
        }
    }

    // SAFETY: `pos <= len`.
    let tail = unsafe { src.get_unchecked(pos..) };
    bytes.advance(pos + super::swar::match_uri_ascii_slice(tail, base_pos + pos, query));
}

#[inline]
unsafe fn nibble_mask(mask: uint8x16_t) -> u64 {
    // Each lane of `mask` is `0x00` or `0xFF`; narrowing right-shift by 4
    // packs all 16 lanes into a single 64-bit nibble mask (4 bits per byte).
    vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(vreinterpretq_u16_u8(
        mask,
    ))))
}

#[inline]
fn first_nibble_pos(nib: u64) -> usize {
    let bits = if cfg!(target_endian = "little") {
        nib.trailing_zeros()
    } else {
        nib.leading_zeros()
    };
    (bits >> 2) as usize
}

/// STATEMENT: The NEON URI scanner accepts exactly `URI_MAP` and stops at the
/// right offset across multi-block buffers.
///
/// HOW:
/// - Check every byte `0..=255` at offset 10 of a 16-byte buffer.
/// - Check stop offsets across a 50-byte buffer (spanning multiple 16B blocks
///   plus tail) and an all-valid 50-byte buffer.
#[test]
fn neon_code_matches_uri_chars_table() {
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

/// STATEMENT: The NEON header-value scanner accepts exactly `HEADER_VALUE_MAP`
/// and stops at the right offset across multi-block buffers.
///
/// HOW:
/// - Check every byte `0..=255` at offset 10 of a 16-byte buffer.
/// - Check stop offsets across a 50-byte buffer (spanning multiple 16B blocks
///   plus tail) and an all-valid 50-byte buffer.
#[test]
fn neon_code_matches_header_value_chars_table() {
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

/// STATEMENT: Both the NEON header-name loop (`match_header_name_neon`) and
/// the SWAR-prefixed `match_header_name_vectored` accept exactly `TOKEN_MAP`
/// across single-block and multi-block buffers.
///
/// HOW:
/// - Check every byte `0..=255` directly through `match_header_name_neon` on a
///   16-byte buffer so the SWAR prefix cannot mask NEON regressions.
/// - Check `match_header_name_vectored` across a 50-byte buffer covering the
///   SWAR prefix (`< 16`), NEON blocks (`16..48`), and SWAR tail (`48..50`).
#[test]
fn neon_code_matches_header_name_chars_table() {
    unsafe fn match_header_name_neon_bytes(bytes: &mut Bytes<'_, '_>) {
        // SAFETY: test runs on aarch64 with neon target_feature.
        unsafe { bytes.advance(match_header_name_neon(bytes.as_ref())) };
    }

    #[allow(clippy::undocumented_unsafe_blocks)]
    unsafe {
        assert!(byte_is_allowed(b'_', match_header_name_neon_bytes));

        for (b, allowed) in crate::utils::TOKEN_MAP.iter().copied().enumerate() {
            assert_eq!(
                byte_is_allowed(b as u8, match_header_name_neon_bytes),
                allowed,
                "byte_is_allowed({b:?}) should be {allowed:?}"
            );
        }
        check_multiblock(match_header_name_vectored, b':');
    }
}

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

#[cfg(test)]
unsafe fn byte_is_allowed(byte: u8, f: unsafe fn(bytes: &mut Bytes<'_, '_>)) -> bool {
    let mut st = crate::State::default();
    let mut slice = [b'_'; 16];
    slice[10] = byte;
    let mut bytes = Bytes::new(&slice, &mut st);

    f(&mut bytes);

    match bytes.cursor() - bytes.start() {
        16 => true,
        10 => false,
        x => panic!("unexpected pos: {x}"),
    }
}

/// STATEMENT: `NeonHeaderMatcher::match_value`, `match_header_value_vectored`,
/// and `match_uri_vectored` match `HEADER_VALUE_MAP` / `URI_MAP` when rare
/// valid outliers (`\t` and `0x80..=0xFF` obs-text) appear before a later
/// invalid terminator across 16-byte and 32-byte NEON boundaries.
///
/// HOW:
/// - Place `\t`, `0x80`, `0xC3`, and `0xFF` at prefix/32B/tail offsets before
///   `\r` or `0x7F` across lengths `2..=140` for `NeonHeaderMatcher::match_value`
///   and `match_header_value_vectored`, and place `0x80`/`0xFF` before `' '`
///   and `0x7F` for `match_uri_vectored`, asserting exact stop offsets.
#[test]
fn neon_outlier_runs_match_tables() {
    #[allow(clippy::undocumented_unsafe_blocks)]
    unsafe {
        let matcher = NeonHeaderMatcher::new();
        for outlier in [b'\t', 0x80, 0xc3, 0xff] {
            for len in 2..=140 {
                let mut buf = vec![b'v'; len];
                buf[0] = outlier;
                if len > 40 {
                    buf[35] = outlier;
                }
                if len > 80 {
                    buf[70] = outlier;
                }
                buf[len - 1] = b'\r';
                assert_eq!(
                    matcher.match_value(&buf),
                    len - 1,
                    "NeonHeaderMatcher outlier={outlier:#x} len={len}"
                );

                let mut st = State::default();
                let mut bytes = Bytes::new(&buf, &mut st);
                match_header_value_vectored(&mut bytes);
                assert_eq!(
                    bytes.cursor(),
                    len - 1,
                    "match_header_value_vectored outlier={outlier:#x} len={len}"
                );
            }
        }
        for outlier in [0x80u8, 0xc3, 0xff] {
            for stop in [b' ', 0x7f] {
                for len in 2..=96 {
                    let mut buf = vec![b'a'; len];
                    buf[0] = outlier;
                    if len > 20 {
                        buf[18] = outlier;
                    }
                    buf[len - 1] = stop;
                    let mut st = State::default();
                    let mut bytes = Bytes::new(&buf, &mut st);
                    match_uri_vectored(&mut bytes);
                    assert_eq!(
                        bytes.cursor(),
                        len - 1,
                        "match_uri_vectored outlier={outlier:#x} stop={stop:#x} len={len}"
                    );
                }
            }
        }
    }
}
