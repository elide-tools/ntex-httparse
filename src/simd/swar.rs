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
#[inline]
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

/// Returns the non-zero byte-lane mask of invalid (or HTAB) bytes in one
/// `BLOCK_SIZE` word at `ptr`.
#[inline(always)]
unsafe fn header_value_word_mask(ptr: *const u8) -> usize {
    const BM: usize = uniform_block(0x20);
    const ONE: usize = uniform_block(0x01);
    const DEL: usize = uniform_block(0x7f);
    const M128: usize = uniform_block(0x80);

    let raw = ptr.cast::<ByteBlock>().read_unaligned();
    let x = usize::from_le_bytes(raw);
    let lt = x.wrapping_sub(BM) & !x;
    let xor_del = x ^ DEL;
    let eq_del = xor_del.wrapping_sub(ONE) & !xor_del;
    (lt | eq_del) & M128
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
            let mask = unsafe { header_value_word_mask(ptr.add(pos)) };
            if mask == 0 {
                pos += BLOCK_SIZE;
                continue;
            }
            pos += first_byte_pos(mask);
            // `x < 0x20` also triggers on HTAB (`0x09`), which is valid in header values.
            // SAFETY: `pos < len` because `first_byte_pos(mask) < BLOCK_SIZE`.
            if unsafe { *ptr.add(pos) } == b'\t' {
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
/// Keeping the 8-byte loop in its own frame lets LLVM hoist all four 64-bit
/// SWAR constants and `src.as_ptr()` into registers instead of reloading them
/// on every iteration.
#[allow(dead_code)]
#[inline(never)]
pub(crate) fn match_header_value_swar_long(src: &[u8]) -> usize {
    match_header_value_slice(src)
}

/// Fast inline prefix (up to two `BLOCK_SIZE` words) for x86/x86-64 header
/// values, handing longer values to an out-of-line scanner (`long`: AVX2,
/// SSE4.2, or hoisted-constant SWAR). Short requests never execute SIMD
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

    if len >= BLOCK_SIZE {
        // SAFETY: `BLOCK_SIZE <= len`.
        let mask = header_value_word_mask(ptr);
        if mask != 0 {
            let p = first_byte_pos(mask);
            // SAFETY: `p < BLOCK_SIZE <= len`.
            if *ptr.add(p) == b'\t' {
                return p + 1 + long(&src[p + 1..]);
            }
            return p;
        }
        pos = BLOCK_SIZE;
        if pos + BLOCK_SIZE <= len {
            // SAFETY: `pos + BLOCK_SIZE <= len`.
            let mask = header_value_word_mask(ptr.add(pos));
            if mask != 0 {
                let p = pos + first_byte_pos(mask);
                // SAFETY: `p < pos + BLOCK_SIZE <= len`.
                if *ptr.add(p) == b'\t' {
                    return p + 1 + long(&src[p + 1..]);
                }
                return p;
            }
            pos += BLOCK_SIZE;
            if pos < len {
                // Catch exact-16-byte values (e.g. `application/json\r\n`) before
                // paying an out-of-line call / SIMD transition.
                if !utils::is_header_value_token(*ptr.add(pos)) {
                    return pos;
                }
                if pos + BLOCK_SIZE <= len {
                    return pos + long(&src[pos..]);
                }
                pos += 1;
            }
        }
    }
    while pos < len {
        // SAFETY: `pos < len`.
        if !utils::is_header_value_token(*ptr.add(pos)) {
            return pos;
        }
        pos += 1;
    }
    pos
}

// Adapt block-size to match native register size, i.e: 32bit => 4, 64bit => 8
const BLOCK_SIZE: usize = core::mem::size_of::<usize>();
type ByteBlock = [u8; BLOCK_SIZE];

#[inline]
pub fn match_uri_vectored(bytes: &mut Bytes) {
    loop {
        if let Some(bytes8) = bytes.peek_n::<BLOCK_SIZE>() {
            let n = match_uri_char_8_swar(bytes8);
            // using peek_n to retrieve the bytes ensures that there are at least n more bytes
            // in `bytes`, so calling `advance(n)` is safe.
            bytes.advance(n);
            if n == BLOCK_SIZE {
                continue;
            }
        }
        if let Some(b) = bytes.peek()
            && utils::is_uri_token(b)
        {
            // using peek to retrieve the byte ensures that there is at least 1 more byte
            // in bytes, so calling advance is safe.
            bytes.advance(1);
            continue;
        }
        break;
    }
}

/// Like [`match_uri_vectored`], but also stops at bytes `0x80..=0xFF`, and
/// records the cursor position of the first `?` in `query` if it is `None`.
#[inline]
pub fn match_uri_ascii_vectored(bytes: &mut Bytes, query: &mut Option<usize>) {
    const M128: usize = uniform_block(128);

    if query.is_none() {
        loop {
            let Some(bytes8) = bytes.peek_n::<BLOCK_SIZE>() else {
                match_uri_ascii_tail(bytes, query);
                return;
            };
            let (inv_raw, q_raw) = match_uri_ascii_masks_8_swar(bytes8);
            if ((inv_raw | q_raw) & M128) == 0 {
                // using peek_n to retrieve the bytes ensures that there are at least
                // BLOCK_SIZE more bytes in `bytes`, so calling `advance` is safe.
                bytes.advance(BLOCK_SIZE);
                continue;
            }
            let inv_mask = inv_raw & M128;
            let q_mask = q_raw & M128;
            if inv_mask == 0 {
                *query = Some(bytes.cursor() + first_byte_pos(q_mask));
                bytes.advance(BLOCK_SIZE);
                break;
            }
            let n = first_byte_pos(inv_mask);
            if q_mask != 0 {
                let q = first_byte_pos(q_mask);
                if q < n {
                    *query = Some(bytes.cursor() + q);
                }
            }
            bytes.advance(n);
            return;
        }
    }

    while let Some(bytes8) = bytes.peek_n::<BLOCK_SIZE>() {
        let inv_mask = match_uri_ascii_inv_mask_8_swar(bytes8);
        if inv_mask == 0 {
            bytes.advance(BLOCK_SIZE);
            continue;
        }
        bytes.advance(first_byte_pos(inv_mask));
        return;
    }

    while let Some(b) = bytes.peek()
        && b.is_ascii()
        && utils::is_uri_token(b)
    {
        bytes.advance(1);
    }
}

#[inline]
fn match_uri_ascii_tail(bytes: &mut Bytes, query: &mut Option<usize>) {
    while let Some(b) = bytes.peek()
        && b.is_ascii()
        && utils::is_uri_token(b)
    {
        if b == b'?' && query.is_none() {
            *query = Some(bytes.cursor());
        }
        bytes.advance(1);
    }
}

#[inline]
pub fn match_header_value_vectored(bytes: &mut Bytes) {
    loop {
        if let Some(bytes8) = bytes.peek_n::<BLOCK_SIZE>() {
            let n = match_header_value_char_8_swar(bytes8);
            // using peek_n to retrieve the bytes ensures that there are at least n more bytes
            // in `bytes`, so calling `advance(n)` is safe.
            bytes.advance(n);
            if n == BLOCK_SIZE {
                continue;
            }
        }
        if let Some(b) = bytes.peek()
            && utils::is_header_value_token(b)
        {
            // using peek to retrieve the byte ensures that there is at least 1 more byte
            // in bytes, so calling advance is safe.
            bytes.advance(1);
            continue;
        }
        break;
    }
}

#[inline]
pub fn match_header_name_vectored(bytes: &mut Bytes) {
    while let Some(block) = bytes.peek_n::<BLOCK_SIZE>() {
        let n = match_block(utils::is_header_name_token, block);
        // using peek_n to retrieve the bytes ensures that there are at least n more bytes
        // in `bytes`, so calling `advance(n)` is safe.
        bytes.advance(n);
        if n != BLOCK_SIZE {
            return;
        }
    }
    // match_tail processes at most the remaining data in `bytes`. advances `bytes` to the
    // end, but no further.
    bytes.advance(match_tail(utils::is_header_name_token, bytes.as_ref()));
}

// Matches "tail", i.e: when we have <BLOCK_SIZE bytes in the buffer, should be uncommon
#[cold]
#[inline]
fn match_tail(f: impl Fn(u8) -> bool, bytes: &[u8]) -> usize {
    for (i, &b) in bytes.iter().enumerate() {
        if !f(b) {
            return i;
        }
    }
    bytes.len()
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
    let len = buf.len().min(N);
    for (i, &b) in buf[..len].iter().enumerate() {
        if !utils::is_header_name_token(b) {
            bytes.advance(i);
            return false;
        }
    }
    bytes.advance(len);
    len == N && bytes.peek().is_some_and(|b| b != b':')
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

// A byte-wise range-check on an entire word/block,
// ensuring all bytes in the word satisfy `33 <= (x != 127) <= 255`
#[inline]
fn match_uri_char_8_swar(block: ByteBlock) -> usize {
    // 33 <= (x != 127) <= 255
    const M: u8 = 0x21;
    // uniform block full of exclamation mark (!) (33).
    const BM: usize = uniform_block(M);
    // uniform block full of 1.
    const ONE: usize = uniform_block(0x01);
    // uniform block full of DEL (127).
    const DEL: usize = uniform_block(0x7f);
    // uniform block full of 128.
    const M128: usize = uniform_block(128);

    let x = usize::from_ne_bytes(block); // Really just a transmute
    let lt = x.wrapping_sub(BM) & !x; // <= m

    let xor_del = x ^ DEL;
    let eq_del = xor_del.wrapping_sub(ONE) & !xor_del; // == DEL

    offsetnz((lt | eq_del) & M128)
}

// Byte-wise unmasked indicators for ASCII URI bytes (`0x21..=0x7E`): returns
// `(inv_raw, q_raw)` where bit 7 of each byte lane is set on a match.
// Uses little-endian lane order so subtraction borrows only flow to higher
// byte indices and never corrupt the first matching lane.
#[inline]
fn match_uri_ascii_masks_8_swar(block: ByteBlock) -> (usize, usize) {
    const BM: usize = uniform_block(0x21);
    const ONE: usize = uniform_block(0x01);
    const DEL: usize = uniform_block(0x7f);
    const QM: usize = uniform_block(b'?');

    let x = usize::from_le_bytes(block);
    let lt = x.wrapping_sub(BM) & !x; // <= 0x20

    let xor_del = x ^ DEL;
    let eq_del = xor_del.wrapping_sub(ONE) & !xor_del; // == DEL

    // Every byte >= 0x80 already has bit 7 set in `inv_raw` (via `| x`), so
    // `q_raw` only needs to be exact on ASCII lanes (`0x00..=0x7F`), where
    // `(x ^ '?') - 1` has bit 7 set iff `x == '?'` (for the first match).
    let q_raw = (x ^ QM).wrapping_sub(ONE);

    // `x` itself marks bytes >= 128
    (lt | eq_del | x, q_raw)
}

#[inline]
fn first_byte_pos(mask: usize) -> usize {
    (mask.trailing_zeros() >> 3) as usize
}

// Byte-wise mask for bytes outside ASCII URI (`0x21..=0x7E`), bit 7 set per lane.
#[inline]
fn match_uri_ascii_inv_mask_8_swar(block: ByteBlock) -> usize {
    const BM: usize = uniform_block(0x21);
    const ONE: usize = uniform_block(0x01);
    const DEL: usize = uniform_block(0x7f);
    const M128: usize = uniform_block(128);

    let x = usize::from_le_bytes(block);
    let lt = x.wrapping_sub(BM) & !x; // <= 0x20

    let xor_del = x ^ DEL;
    let eq_del = xor_del.wrapping_sub(ONE) & !xor_del; // == DEL

    (lt | eq_del | x) & M128
}

// A byte-wise range-check on an entire word/block,
// ensuring all bytes in the word satisfy `32 <= (x != 127) <= 255`
#[inline]
fn match_header_value_char_8_swar(block: ByteBlock) -> usize {
    // 32 <= (x != 127) <= 255
    const M: u8 = 0x20;
    // uniform block full of exclamation mark (!) (33).
    const BM: usize = uniform_block(M);
    // uniform block full of 1.
    const ONE: usize = uniform_block(0x01);
    // uniform block full of DEL (127).
    const DEL: usize = uniform_block(0x7f);
    // uniform block full of 128.
    const M128: usize = uniform_block(128);

    let x = usize::from_ne_bytes(block); // Really just a transmute
    let lt = x.wrapping_sub(BM) & !x; // <= m

    let xor_del = x ^ DEL;
    let eq_del = xor_del.wrapping_sub(ONE) & !xor_del; // == DEL

    offsetnz((lt | eq_del) & M128)
}

/// Check block to find offset of first non-zero byte
// NOTE: Curiously `block.trailing_zeros() >> 3` appears to be slower, maybe revisit
#[inline]
fn offsetnz(block: usize) -> usize {
    // fast path optimistic case (common for long valid sequences)
    if block == 0 {
        return BLOCK_SIZE;
    }

    // perf: rust will unroll this loop
    for (i, b) in block.to_ne_bytes().iter().copied().enumerate() {
        if b != 0 {
            return i;
        }
    }
    unreachable!()
}

#[test]
fn test_is_header_value_block() {
    let is_header_value_block = |b| match_header_value_char_8_swar(b) == BLOCK_SIZE;

    // 0..32 => false
    for b in 0..32_u8 {
        assert!(!is_header_value_block([b; BLOCK_SIZE]), "b={b}");
    }
    // 32..=126 => true
    for b in 32..=126_u8 {
        assert!(is_header_value_block([b; BLOCK_SIZE]), "b={b}");
    }
    // 127 => false
    assert!(
        !is_header_value_block([b'\x7F'; BLOCK_SIZE]),
        "b={}",
        b'\x7F'
    );
    // 128..=255 => true
    for b in 128..=255_u8 {
        assert!(is_header_value_block([b; BLOCK_SIZE]), "b={b}");
    }

    #[cfg(target_pointer_width = "64")]
    {
        // A few sanity checks on non-uniform bytes for safe-measure
        assert!(!is_header_value_block(*b"foo.com\n"));
        assert!(!is_header_value_block(*b"o.com\r\nU"));
    }
}

#[test]
fn test_is_uri_block() {
    let is_uri_block = |b| match_uri_char_8_swar(b) == BLOCK_SIZE;

    // 0..33 => false
    for b in 0..33_u8 {
        assert!(!is_uri_block([b; BLOCK_SIZE]), "b={b}");
    }
    // 33..=126 => true
    for b in 33..=126_u8 {
        assert!(is_uri_block([b; BLOCK_SIZE]), "b={b}");
    }
    // 127 => false
    assert!(!is_uri_block([b'\x7F'; BLOCK_SIZE]), "b={}", b'\x7F');
    // 128..=255 => true
    for b in 128..=255_u8 {
        assert!(is_uri_block([b; BLOCK_SIZE]), "b={b}");
    }
}

#[test]
fn test_offsetnz() {
    let seq = [0_u8; BLOCK_SIZE];
    for i in 0..BLOCK_SIZE {
        let mut seq = seq;
        seq[i] = 1;
        let x = usize::from_ne_bytes(seq);
        assert_eq!(offsetnz(x), i);
    }
}
