/// SWAR: SIMD Within A Register
/// SIMD validator backend that validates register-sized chunks of data at a time.
use core::mem::MaybeUninit;
use core::result;

use crate::headers::{Header, HeaderMatcher, ParsedHeaders, parse_headers_with_matcher};
use crate::{Bytes, Error, State, utils};

#[allow(dead_code)]
pub(crate) struct SwarHeaderMatcher;

// SAFETY: `match_header_name_slice`, `match_header_value_slice`, and
// `match_header_value_x86_prefix` never return more than `src.len()`.
unsafe impl HeaderMatcher for SwarHeaderMatcher {
    #[inline(always)]
    unsafe fn new() -> Self {
        Self
    }

    #[inline(always)]
    unsafe fn match_name(&self, src: &[u8]) -> usize {
        match_header_name_slice(src)
    }

    #[inline(always)]
    unsafe fn match_value(&self, src: &[u8]) -> usize {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            match_header_value_x86_prefix(src, match_header_value_swar_long)
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            match_header_value_slice(src)
        }
    }
}

#[allow(dead_code)]
#[cfg_attr(
    all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(httparse_disable_simd),
    ),
    inline(never)
)]
#[cfg_attr(
    not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(httparse_disable_simd),
    )),
    inline
)]
pub(crate) fn parse_headers_block<'h>(
    src: &[u8],
    out: &'h mut [MaybeUninit<Header>],
    hdr: &mut Header,
    st: &mut State,
) -> result::Result<ParsedHeaders<'h>, Error> {
    // SAFETY: SWAR requires no CPU target features.
    unsafe { parse_headers_with_matcher::<SwarHeaderMatcher>(src, out, hdr, st) }
}

/// Returns the number of leading header-name token bytes in `src` using
/// unrolled block loads with zero bounds checks.
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn match_header_name_slice(src: &[u8]) -> usize {
    let len = src.len();
    let ptr = src.as_ptr();
    let mut pos = 0usize;

    while pos + BLOCK_SIZE <= len {
        // SAFETY: `pos + BLOCK_SIZE <= len`.
        let block = unsafe { ptr.add(pos).cast::<ByteBlock>().read_unaligned() };
        let n = match_block(utils::is_header_name_token, block);
        pos += n;
        if n != BLOCK_SIZE {
            return pos;
        }
    }
    while pos < len {
        // SAFETY: `pos < len`.
        if !utils::is_header_name_token(unsafe { *ptr.add(pos) }) {
            return pos;
        }
        pos += 1;
    }
    pos
}

/// Returns `true` for the rare valid header-value bytes outside printable ASCII
/// (`0x20..=0x7E`): HTAB (`0x09`) and obs-text (`0x80..=0xFF`).
#[inline(always)]
pub(super) fn is_rare_header_value_byte(b: u8) -> bool {
    b >= 0x80 || b == b'\t'
}

/// Returns `(word, mask)` for one `BLOCK_SIZE` word at `ptr`, where `mask` has
/// bit 7 set in every byte lane outside printable ASCII (`0x20..=0x7E`).
/// Callers must handle rare valid outliers (`0x09` HTAB and `0x80..=0xFF`
/// obs-text) on the first matching lane.
#[inline(always)]
pub(super) unsafe fn header_value_word_mask(ptr: *const u8) -> (usize, usize) {
    const BM: usize = uniform_block(0x20);
    const ONE: usize = uniform_block(0x01);
    const M128: usize = uniform_block(0x80);

    let raw = ptr.cast::<ByteBlock>().read_unaligned();
    let x = usize::from_le_bytes(raw);
    // Valid `0x20..=0x7E` lanes never borrow from `x - 0x20`, never carry out
    // of `x + 0x01`, and keep bit 7 clear in `x`, `x - 0x20`, and `x + 0x01`.
    // Every `< 0x20`, `0x7F`, or `>= 0x80` lane sets bit 7.
    let mask = (x.wrapping_sub(BM) | x.wrapping_add(ONE) | x) & M128;
    (x, mask)
}

/// Returns the number of leading header-value token bytes in `src` using
/// word-sized SWAR checks and `trailing_zeros` bit scanning.
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn match_header_value_slice(src: &[u8]) -> usize {
    let len = src.len();
    let ptr = src.as_ptr();
    let mut pos = 0usize;

    'outer: loop {
        while pos + BLOCK_SIZE <= len {
            // SAFETY: `pos + BLOCK_SIZE <= len`.
            let (x, mask) = unsafe { header_value_word_mask(ptr.add(pos)) };
            if mask == 0 {
                pos += BLOCK_SIZE;
                continue;
            }
            let p = first_byte_pos(mask);
            pos += p;
            let b = (x >> (p * 8)) as u8;
            // Printable ASCII already passed; valid outliers are HTAB and obs-text.
            if is_rare_header_value_byte(b) {
                pos += 1;
                continue 'outer;
            }
            return pos;
        }
        while pos < len {
            // SAFETY: `pos < len`.
            if !utils::is_header_value_token(unsafe { *ptr.add(pos) }) {
                return pos;
            }
            pos += 1;
        }
        return pos;
    }
}

/// Out-of-line SWAR scanner for long header values on x86/x86-64.
/// Keeping the 8-byte loop in its own frame lets LLVM hoist all three 64-bit
/// SWAR constants and `src.as_ptr()` into registers instead of reloading them
/// on every iteration.
#[allow(dead_code)]
#[inline(never)]
pub(crate) fn match_header_value_swar_long(src: &[u8]) -> usize {
    match_header_value_slice(src)
}

/// Fast inline prefix (up to two `BLOCK_SIZE` words) for x86/x86-64 header
/// values, handing longer values to an out-of-line scanner (`long`: AVX2,
/// SSE2, or hoisted-constant SWAR). Short requests never execute SIMD
/// setup, `vzeroupper`, or runtime feature checks.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[allow(dead_code)]
#[inline(always)]
pub(crate) unsafe fn match_header_value_x86_prefix(
    src: &[u8],
    long: unsafe fn(&[u8]) -> usize,
) -> usize {
    let len = src.len();
    let ptr = src.as_ptr();
    let mut pos = 0usize;

    'long: {
        let mut outlier_pos = 'outlier: {
            if len >= BLOCK_SIZE {
                // SAFETY: `BLOCK_SIZE <= len`.
                let (x, mask) = header_value_word_mask(ptr);
                if mask != 0 {
                    // Fast exit for 1-byte values (e.g. `a: b\r\n`) where `\r` is at
                    // byte 0 after the caller already consumed the first value byte.
                    if (mask & 0x80) != 0 {
                        if is_rare_header_value_byte(x as u8) {
                            break 'outlier 1;
                        }
                        return 0;
                    }
                    let p = first_byte_pos(mask);
                    if is_rare_header_value_byte(*ptr.add(p)) {
                        break 'outlier p + 1;
                    }
                    return p;
                }
                pos = BLOCK_SIZE;
                if pos + BLOCK_SIZE <= len {
                    // SAFETY: `pos + BLOCK_SIZE <= len`.
                    let (_, mask) = header_value_word_mask(ptr.add(pos));
                    if mask != 0 {
                        let p = first_byte_pos(mask);
                        if is_rare_header_value_byte(*ptr.add(pos + p)) {
                            break 'outlier pos + p + 1;
                        }
                        return pos + p;
                    }
                    pos += BLOCK_SIZE;
                    if pos + 16 <= len {
                        // Catch exact-16-byte values (e.g. `Host: www.kittyhell.com\r\n`)
                        // before paying an out-of-line call / SIMD transition.
                        if !super::is_header_value_byte(*ptr.add(pos)) {
                            return pos;
                        }
                        break 'long;
                    }
                }
            }
            while pos < len {
                // SAFETY: `pos < len`.
                if !super::is_header_value_byte(*ptr.add(pos)) {
                    return pos;
                }
                pos += 1;
            }
            return pos;
        };

        // HTAB or obs-text in the first two words: finish the inline prefix
        // scalar scan so short values avoid an out-of-line SIMD call (`vzeroupper`).
        let can_long = len >= 2 * BLOCK_SIZE + 16;
        let limit = if can_long { 2 * BLOCK_SIZE + 1 } else { len };
        while outlier_pos < limit {
            // SAFETY: `outlier_pos < limit <= len`.
            if !super::is_header_value_byte(*ptr.add(outlier_pos)) {
                return outlier_pos;
            }
            outlier_pos += 1;
        }
        if can_long {
            break 'long;
        }
        return outlier_pos;
    }

    // SAFETY: both `break 'long` paths verify `2 * BLOCK_SIZE + 16 <= len`.
    2 * BLOCK_SIZE + long(src.get_unchecked(2 * BLOCK_SIZE..))
}

// Adapt block-size to match native register size, i.e: 32bit => 4, 64bit => 8
pub(super) const BLOCK_SIZE: usize = core::mem::size_of::<usize>();
type ByteBlock = [u8; BLOCK_SIZE];

#[allow(dead_code)]
#[inline(always)]
pub(crate) fn match_uri_slice(src: &[u8]) -> usize {
    let len = src.len();
    if len >= BLOCK_SIZE {
        return match_uri_swar_long(src);
    }
    let ptr = src.as_ptr();
    let mut pos = 0;
    while pos < len {
        // SAFETY: `pos < len`.
        if !utils::is_uri_token(unsafe { *ptr.add(pos) }) {
            break;
        }
        pos += 1;
    }
    pos
}

#[allow(dead_code)]
#[inline]
pub fn match_uri_vectored(bytes: &mut Bytes) {
    bytes.advance(match_uri_slice(bytes.as_ref()));
}

#[cfg_attr(
    all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(httparse_disable_simd),
    ),
    inline(never)
)]
#[cfg_attr(
    not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(httparse_disable_simd),
    )),
    inline
)]
fn match_uri_swar_long(src: &[u8]) -> usize {
    let len = src.len();
    let ptr = src.as_ptr();
    let mut pos = 0;
    'outer: loop {
        while pos + BLOCK_SIZE <= len {
            // SAFETY: `pos + BLOCK_SIZE <= len`.
            let bytes8 = unsafe { ptr.add(pos).cast::<ByteBlock>().read_unaligned() };
            let inv_mask = match_uri_ascii_inv_mask_8_swar(bytes8);
            if inv_mask == 0 {
                pos += BLOCK_SIZE;
                continue;
            }
            let p = first_byte_pos(inv_mask);
            pos += p;
            // Printable ASCII URI bytes (`0x21..=0x7E`) already passed; `0x80..=0xFF`
            // are valid in `URI_MAP` and skipped before re-entering the ASCII SWAR loop.
            if bytes8[p] < 0x80 {
                return pos;
            }
            pos += 1;
            while pos < len && unsafe { *ptr.add(pos) } >= 0x80 {
                pos += 1;
            }
            continue 'outer;
        }
        while pos < len {
            // SAFETY: `pos < len`.
            if !utils::is_uri_token(unsafe { *ptr.add(pos) }) {
                break;
            }
            pos += 1;
        }
        return pos;
    }
}

/// Like [`match_uri_slice`], but also stops at bytes `0x80..=0xFF`, and
/// records the cursor position of the first `?` in `query` if it is `None`.
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn match_uri_ascii_slice(
    src: &[u8],
    base_pos: usize,
    query: &mut Option<usize>,
) -> usize {
    if src.len() >= BLOCK_SIZE {
        return match_uri_ascii_swar_long(src, base_pos, query);
    }
    match_uri_ascii_tail(src, base_pos, query)
}

/// Like [`match_uri_vectored`], but also stops at bytes `0x80..=0xFF`, and
/// records the cursor position of the first `?` in `query` if it is `None`.
#[allow(dead_code)]
#[inline]
pub fn match_uri_ascii_vectored(bytes: &mut Bytes, query: &mut Option<usize>) {
    let n = match_uri_ascii_slice(bytes.as_ref(), bytes.cursor(), query);
    bytes.advance(n);
}

#[cfg_attr(
    all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(httparse_disable_simd),
    ),
    inline(never)
)]
#[cfg_attr(
    not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(httparse_disable_simd),
    )),
    inline
)]
fn match_uri_ascii_swar_long(src: &[u8], base_pos: usize, query: &mut Option<usize>) -> usize {
    const M128: usize = uniform_block(128);
    let len = src.len();
    let ptr = src.as_ptr();
    let mut pos = 0;

    if query.is_none() {
        loop {
            if pos + BLOCK_SIZE > len {
                // SAFETY: `pos <= len`.
                return pos
                    + match_uri_ascii_tail(
                        unsafe { src.get_unchecked(pos..) },
                        base_pos + pos,
                        query,
                    );
            }
            // SAFETY: `pos + BLOCK_SIZE <= len`.
            let bytes8 = unsafe { ptr.add(pos).cast::<ByteBlock>().read_unaligned() };
            let (inv_raw, q_raw) = match_uri_ascii_masks_8_swar(bytes8);
            if ((inv_raw | q_raw) & M128) == 0 {
                pos += BLOCK_SIZE;
                continue;
            }
            let inv_mask = inv_raw & M128;
            let q_mask = q_raw & M128;
            if inv_mask == 0 {
                *query = Some(base_pos + pos + first_byte_pos(q_mask));
                pos += BLOCK_SIZE;
                break;
            }
            let n = first_byte_pos(inv_mask);
            if q_mask != 0 {
                let q = first_byte_pos(q_mask);
                if q < n {
                    *query = Some(base_pos + pos + q);
                }
            }
            return pos + n;
        }
    }

    while pos + BLOCK_SIZE <= len {
        // SAFETY: `pos + BLOCK_SIZE <= len`.
        let bytes8 = unsafe { ptr.add(pos).cast::<ByteBlock>().read_unaligned() };
        let inv_mask = match_uri_ascii_inv_mask_8_swar(bytes8);
        if inv_mask == 0 {
            pos += BLOCK_SIZE;
            continue;
        }
        return pos + first_byte_pos(inv_mask);
    }

    while pos < len {
        // SAFETY: `pos < len`.
        let b = unsafe { *ptr.add(pos) };
        if !b.is_ascii() || !utils::is_uri_token(b) {
            break;
        }
        pos += 1;
    }
    pos
}

#[inline]
fn match_uri_ascii_tail(src: &[u8], base_pos: usize, query: &mut Option<usize>) -> usize {
    let len = src.len();
    let ptr = src.as_ptr();
    let mut pos = 0;
    while pos < len {
        // SAFETY: `pos < len`.
        let b = unsafe { *ptr.add(pos) };
        if !b.is_ascii() || !utils::is_uri_token(b) {
            break;
        }
        if b == b'?' && query.is_none() {
            *query = Some(base_pos + pos);
        }
        pos += 1;
    }
    pos
}

#[allow(dead_code)]
#[inline]
pub fn match_header_value_vectored(bytes: &mut Bytes) {
    let src = bytes.as_ref();
    let len = src.len();
    if len >= BLOCK_SIZE {
        bytes.advance(match_header_value_swar_long(src));
        return;
    }
    let ptr = src.as_ptr();
    let mut pos = 0;
    while pos < len {
        // SAFETY: `pos < len`.
        if !utils::is_header_value_token(unsafe { *ptr.add(pos) }) {
            break;
        }
        pos += 1;
    }
    bytes.advance(pos);
}

#[allow(dead_code)]
#[inline]
pub fn match_header_name_vectored(bytes: &mut Bytes) {
    loop {
        if let Some(bytes8) = bytes.peek_n::<BLOCK_SIZE>() {
            let n = match_block(utils::is_header_name_token, bytes8);
            bytes.advance(n);
            if n == BLOCK_SIZE {
                continue;
            }
            return;
        }
        break;
    }
    while let Some(b) = bytes.peek()
        && utils::is_header_name_token(b)
    {
        bytes.advance(1);
    }
}

/// Out-of-line `< 16`-byte fallback for SIMD header-name matchers so they do
/// not pull the SWAR block scanner into their prologue.
#[allow(dead_code)]
#[inline(never)]
pub(crate) fn match_header_name_short(src: &[u8]) -> usize {
    match_header_name_slice(src)
}

/// Matches up to `N` header name chars. Returns `true` if `N` chars were
/// consumed and the name may continue.
///
/// Header names are short, for them a table lookup per byte is faster than
/// setting up a SIMD match.
#[allow(dead_code)]
#[inline(always)]
pub fn match_header_name_prefix<const N: usize>(bytes: &mut Bytes) -> bool {
    let buf = bytes.as_ref();
    let len = buf.len();
    let ptr = buf.as_ptr();
    let mut pos = 0;

    while pos + BLOCK_SIZE <= N {
        if pos + BLOCK_SIZE > len {
            while pos < len {
                // SAFETY: `pos < len`.
                if !utils::is_header_name_token(unsafe { *ptr.add(pos) }) {
                    bytes.advance(pos);
                    return false;
                }
                pos += 1;
            }
            bytes.advance(pos);
            return false;
        }
        // SAFETY: `pos + BLOCK_SIZE <= len`.
        let block = unsafe { ptr.add(pos).cast::<ByteBlock>().read_unaligned() };
        let n = match_block(utils::is_header_name_token, block);
        if n != BLOCK_SIZE {
            bytes.advance(pos + n);
            return false;
        }
        pos += BLOCK_SIZE;
    }
    while pos < N {
        if pos == len {
            bytes.advance(pos);
            return false;
        }
        // SAFETY: `pos < len`.
        if !utils::is_header_name_token(unsafe { *ptr.add(pos) }) {
            bytes.advance(pos);
            return false;
        }
        pos += 1;
    }
    bytes.advance(N);
    // SAFETY: `N < len` is checked before reading `ptr.add(N)`.
    len > N && unsafe { *ptr.add(N) != b':' }
}

// Naive fallback block matcher
#[inline(always)]
fn match_block(f: impl Fn(u8) -> bool, block: ByteBlock) -> usize {
    for (i, &b) in block.iter().enumerate() {
        if !f(b) {
            return i;
        }
    }
    BLOCK_SIZE
}

// creates a u64 whose bytes are each equal to b
const fn uniform_block(b: u8) -> usize {
    usize::from_ne_bytes([b; BLOCK_SIZE])
}

// Byte-wise unmasked indicators for ASCII URI bytes (`0x21..=0x7E`): returns
// `(inv_raw, q_raw)` where bit 7 of each byte lane is set on a match.
// Uses little-endian lane order so subtraction borrows and addition carries
// only flow to higher byte indices and never corrupt the first matching lane.
#[inline]
fn match_uri_ascii_masks_8_swar(block: ByteBlock) -> (usize, usize) {
    const BM: usize = uniform_block(0x21);
    const ONE: usize = uniform_block(0x01);
    const QM: usize = uniform_block(b'?');

    let x = usize::from_le_bytes(block);
    // Valid `0x21..=0x7E` lanes have bit 7 clear in `x`, `x - 0x21`, and `x + 1`,
    // with no borrow/carry into higher lanes; `< 0x21`, `0x7F`, and `>= 0x80`
    // all set bit 7.
    let inv_raw = x.wrapping_sub(BM) | x.wrapping_add(ONE) | x;

    // Every byte >= 0x80 already has bit 7 set in `inv_raw` (via `| x`), so
    // `q_raw` only needs to be exact on ASCII lanes (`0x00..=0x7F`), where
    // `(x ^ '?') - 1` has bit 7 set iff `x == '?'` (for the first match).
    let q_raw = (x ^ QM).wrapping_sub(ONE);

    (inv_raw, q_raw)
}

#[inline(always)]
pub(super) fn first_byte_pos(mask: usize) -> usize {
    (mask.trailing_zeros() >> 3) as usize
}

// Byte-wise mask for bytes outside ASCII URI (`0x21..=0x7E`), bit 7 set per lane.
#[inline]
fn match_uri_ascii_inv_mask_8_swar(block: ByteBlock) -> usize {
    const BM: usize = uniform_block(0x21);
    const ONE: usize = uniform_block(0x01);
    const M128: usize = uniform_block(128);

    let x = usize::from_le_bytes(block);
    (x.wrapping_sub(BM) | x.wrapping_add(ONE) | x) & M128
}

#[test]
fn test_is_header_value_block() {
    let is_ascii_value_block = |b: ByteBlock| {
        // SAFETY: `b` has length `BLOCK_SIZE`.
        unsafe { header_value_word_mask(b.as_ptr()).1 == 0 }
    };

    // Fast-path ASCII mask accepts exactly 0x20..=0x7E.
    for b in 0..=255_u8 {
        let expect_ascii = (0x20..=0x7e).contains(&b);
        assert_eq!(is_ascii_value_block([b; BLOCK_SIZE]), expect_ascii, "b={b}");
        // Full slice matcher accepts exact `HEADER_VALUE_MAP` including `\t` and obs-text.
        let slice = [b; BLOCK_SIZE * 2];
        let expected = if utils::is_header_value_token(b) {
            slice.len()
        } else {
            0
        };
        assert_eq!(match_header_value_slice(&slice), expected, "slice b={b}");
    }

    for pos in 0..BLOCK_SIZE {
        for b in 0..=255_u8 {
            let mut block = [b'a'; BLOCK_SIZE];
            block[pos] = b;
            // SAFETY: `block` has length `BLOCK_SIZE`.
            let (_, mask) = unsafe { header_value_word_mask(block.as_ptr()) };
            if (0x20..=0x7e).contains(&b) {
                assert_eq!(mask, 0, "valid ascii b={b} at pos={pos}");
            } else {
                assert_ne!(mask, 0, "outlier/invalid b={b} at pos={pos}");
                assert_eq!(first_byte_pos(mask), pos, "b={b} at pos={pos}");
            }
        }
    }

    #[cfg(target_pointer_width = "64")]
    {
        // A few sanity checks on non-uniform bytes for safe-measure
        assert!(!is_ascii_value_block(*b"foo.com\n"));
        assert!(!is_ascii_value_block(*b"o.com\r\nU"));
    }
}

/// STATEMENT: The SWAR ASCII URI mask accepts exactly `0x21..=0x7E` without
/// cross-lane borrow/carry corruption, and `match_uri_swar_long` accepts
/// exactly `URI_MAP` (including `0x80..=0xFF`).
///
/// HOW:
/// - Check every uniform block `0..=255` against `0x21..=0x7E` for the ASCII
///   mask and against `utils::is_uri_token` for `match_uri_swar_long`.
/// - Place every byte `0..=255` at each lane `0..BLOCK_SIZE` in an `'a'`-filled
///   block and verify the mask is zero iff `0x21..=0x7E` and `first_byte_pos`
///   equals the lane index otherwise.
/// - Verify boundary pairs (`! `, `!\0`, `~\x7f`, `~\x80`) adjacent in every
///   lane pair report the non-ASCII/invalid lane rather than the preceding valid
///   boundary byte.
#[test]
fn test_is_uri_block() {
    let is_ascii_uri_block = |b| match_uri_ascii_inv_mask_8_swar(b) == 0;

    for b in 0..=255_u8 {
        assert_eq!(
            is_ascii_uri_block([b; BLOCK_SIZE]),
            (0x21..=0x7e).contains(&b),
            "b={b}"
        );
        let slice = [b; BLOCK_SIZE * 2];
        let expected = if utils::is_uri_token(b) {
            slice.len()
        } else {
            0
        };
        assert_eq!(match_uri_swar_long(&slice), expected, "slice b={b}");
    }

    for pos in 0..BLOCK_SIZE {
        for b in 0..=255_u8 {
            let mut block = [b'a'; BLOCK_SIZE];
            block[pos] = b;
            let mask = match_uri_ascii_inv_mask_8_swar(block);
            if (0x21..=0x7e).contains(&b) {
                assert_eq!(mask, 0, "valid ascii b={b} at pos={pos}");
            } else {
                assert_ne!(mask, 0, "outlier/invalid b={b} at pos={pos}");
                assert_eq!(first_byte_pos(mask), pos, "b={b} at pos={pos}");
            }
            let expected = if utils::is_uri_token(b) {
                BLOCK_SIZE
            } else {
                pos
            };
            assert_eq!(
                match_uri_swar_long(&block),
                expected,
                "swar_long b={b} at pos={pos}"
            );
        }
    }

    for pos in 0..BLOCK_SIZE - 1 {
        for (valid, invalid) in [(b'!', b' '), (b'!', 0x00), (b'~', 0x7f), (b'~', 0x80)] {
            let mut block = [b'a'; BLOCK_SIZE];
            block[pos] = valid;
            block[pos + 1] = invalid;
            let mask = match_uri_ascii_inv_mask_8_swar(block);
            assert_eq!(
                first_byte_pos(mask),
                pos + 1,
                "pair ({valid:#x}, {invalid:#x}) at pos={pos}"
            );
        }
    }
}

/// STATEMENT: `first_byte_pos` returns the lowest little-endian byte index
/// whose bit 7 is set.
///
/// HOW:
/// - Set `0x80` at each byte index `0..BLOCK_SIZE` (both alone and with higher
///   lanes also set) in a little-endian word and assert `first_byte_pos`
///   returns that index.
#[test]
fn test_first_byte_pos() {
    for i in 0..BLOCK_SIZE {
        let mut seq = [0_u8; BLOCK_SIZE];
        seq[i] = 0x80;
        assert_eq!(first_byte_pos(usize::from_le_bytes(seq)), i);
        for slot in &mut seq[i + 1..] {
            *slot = 0x80;
        }
        assert_eq!(first_byte_pos(usize::from_le_bytes(seq)), i);
    }
}

/// STATEMENT: `match_header_value_x86_prefix` finishes short values containing
/// `\t` or `obs-text` (`0x80..=0xFF`) in the first two words inline without
/// invoking the out-of-line `long` scanner, and hands off at `2 * BLOCK_SIZE`
/// only when the value extends past byte `2 * BLOCK_SIZE` with at least 16
/// bytes remaining.
///
/// HOW:
/// - Place `\t`, `0x80`, and `0xFF` at every index `0..2 * BLOCK_SIZE` inside
///   a 64-byte buffer terminated by `\r` at every stop offset
///   `outlier + 1..=2 * BLOCK_SIZE`, and assert `match_header_value_x86_prefix`
///   returns the exact stop offset without calling a panicking `long` callback.
/// - Verify short-buffer tails (`len < 2 * BLOCK_SIZE + 16`) with leading
///   outliers never call `long`, and longer values (`stop > 2 * BLOCK_SIZE`,
///   `len >= 2 * BLOCK_SIZE + 16`) invoke `long` at `2 * BLOCK_SIZE`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn test_x86_prefix_short_tab_avoids_long() {
    unsafe fn panic_long(_: &[u8]) -> usize {
        panic!("unexpected out-of-line long scanner call for short outlier value");
    }

    for outlier in [b'\t', 0x80, 0xc3, 0xff] {
        // Short outlier values inside a large buffer (len = 64 >= 2*BLOCK_SIZE + 16).
        for pos in 0..2 * BLOCK_SIZE {
            for stop in (pos + 1)..=2 * BLOCK_SIZE {
                let mut buf = [b'a'; 64];
                buf[pos] = outlier;
                if pos + 2 < stop {
                    buf[pos + 2] = outlier;
                }
                buf[stop] = b'\r';
                // SAFETY: `panic_long` is a valid function pointer and `buf` is a slice.
                let n = unsafe { match_header_value_x86_prefix(&buf, panic_long) };
                assert_eq!(n, stop, "outlier={outlier:#x}, pos={pos}, stop={stop}");
            }
        }

        // Buffers shorter than `2 * BLOCK_SIZE + 16` never invoke `long` even if all valid.
        for len in 1..(2 * BLOCK_SIZE + 16) {
            for pos in 0..len.min(2 * BLOCK_SIZE) {
                let mut buf = [b'a'; 2 * BLOCK_SIZE + 16];
                buf[pos] = outlier;
                // SAFETY: `panic_long` is a valid function pointer and `&buf[..len]` is a slice.
                let n = unsafe { match_header_value_x86_prefix(&buf[..len], panic_long) };
                assert_eq!(n, len, "outlier={outlier:#x}, len={len}, pos={pos}");
            }
        }

        // Values extending past `2 * BLOCK_SIZE` with `>= 16` bytes left hand off to `long`.
        for pos in 0..2 * BLOCK_SIZE {
            for stop in (2 * BLOCK_SIZE + 1)..=48 {
                let mut buf = [b'a'; 64];
                buf[pos] = outlier;
                buf[stop] = b'\r';
                // SAFETY: `match_header_value_swar_long` never returns more than `src.len()`.
                let n =
                    unsafe { match_header_value_x86_prefix(&buf, match_header_value_swar_long) };
                assert_eq!(n, stop, "long outlier={outlier:#x}, pos={pos}, stop={stop}");
            }
        }
    }
}
