use core::mem::MaybeUninit;
use core::result;

use crate::{Error, Result, SlicePos, State, Status, iter::Bytes, simd, utils};

/// A parsed header.
#[derive(Copy, Clone, Eq, PartialEq, Debug, Default)]
pub struct Header {
    /// Header name, an ASCII token.
    pub name: SlicePos,
    /// Header value, without surrounding whitespace, `0..0` if empty.
    ///
    /// May contain HTAB, SP, visible ASCII and bytes `0x80..=0xFF`, so it is
    /// not guaranteed to be UTF-8.
    pub value: SlicePos,
}

/// Header parse result.
///
/// Both variants hold the position in `src` right after the parsed input,
/// i.e. the number of bytes consumed when parsing started at position 0.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HeaderParsed {
    /// A header was parsed, its positions are stored in `Header`.
    Header(usize),
    /// The empty line ending the header section was parsed.
    Eof(usize),
}

/// Status of a batched header parse returned by [`parse_headers`] and
/// [`parse_headers_with_state`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HeadersStatus {
    /// The empty line ending the header section was parsed.
    Complete,
    /// The output slice was filled before the empty line was reached.
    Full,
    /// Input ended before the header section completed.
    ///
    /// Any headers completed before the incomplete line are returned in
    /// [`ParsedHeaders::headers`]. Advance the input buffer by
    /// [`ParsedHeaders::consumed`] before resuming with the updated `Header`
    /// and `State`.
    Partial,
}

/// Result of parsing a batch of headers.
#[derive(Debug, PartialEq, Eq)]
pub struct ParsedHeaders<'a> {
    /// Completed headers with [`SlicePos`] offsets into the `src` slice passed
    /// to the parse call.
    pub headers: &'a [Header],
    /// Number of bytes consumed from `src` by `headers`, plus the terminating
    /// empty line when `status` is [`HeadersStatus::Complete`].
    pub consumed: usize,
    /// Whether the header section finished, filled the output buffer, or needs
    /// more input.
    pub status: HeadersStatus,
}

/// Parse a block of headers from `src` into `out`.
///
/// Parses headers in a single pass with hoisted SIMD constants until the
/// terminating empty line (`\r\n` or `\n`), `out` is full, or `src` ends.
/// For streaming input that may end mid-header, use
/// [`parse_headers_with_state`].
#[inline]
pub fn parse_headers<'h>(
    src: &[u8],
    out: &'h mut [MaybeUninit<Header>],
) -> result::Result<ParsedHeaders<'h>, Error> {
    let mut hdr = Header::default();
    let mut st = State::default();
    simd::parse_headers_block(src, out, &mut hdr, &mut st)
}

/// Parse a block of headers from `src` into `out`, resuming an incomplete
/// header from `hdr` and `st`.
///
/// When [`HeadersStatus::Partial`] is returned, any headers completed before
/// the incomplete line are returned in [`ParsedHeaders::headers`] and
/// [`ParsedHeaders::consumed`] bytes were consumed by them. `hdr` and `st` are
/// updated relative to `&src[consumed..]`, so the caller must advance `src` by
/// `consumed` before resuming.
///
/// `st` and `hdr` must come from a previous `Partial` call (after advancing by
/// its `consumed`), or be `Default`. An invalid state returns
/// [`Error::HeaderName`].
#[inline]
pub fn parse_headers_with_state<'h>(
    src: &[u8],
    out: &'h mut [MaybeUninit<Header>],
    hdr: &mut Header,
    st: &mut State,
) -> result::Result<ParsedHeaders<'h>, Error> {
    simd::parse_headers_block(src, out, hdr, st)
}

/// Backend-specific SIMD/SWAR matcher whose lookup constants stay live in
/// registers across an entire header block.
///
/// # Safety
///
/// Implementations must ensure that [`match_name`](Self::match_name) and
/// [`match_value`](Self::match_value) always return a byte count `<= src.len()`.
pub(crate) unsafe trait HeaderMatcher {
    /// Load or initialize backend constants before entering the header loop.
    ///
    /// # Safety
    ///
    /// Caller must satisfy the backend's CPU target-feature requirements.
    unsafe fn new() -> Self;

    /// Returns the number of leading valid header-name token bytes in `src`
    /// (`0..=src.len()`).
    ///
    /// # Safety
    ///
    /// Caller must satisfy the backend's CPU target-feature requirements.
    unsafe fn match_name(&self, src: &[u8]) -> usize;

    /// Returns the number of leading valid header-value token bytes in `src`
    /// (`0..=src.len()`).
    ///
    /// # Safety
    ///
    /// Caller must satisfy the backend's CPU target-feature requirements.
    unsafe fn match_value(&self, src: &[u8]) -> usize;
}

/// Validates that `(hdr, st)` satisfies the position invariants required by
/// `st.state` against `src`.
#[inline]
fn is_valid_header_state(src: &[u8], hdr: &Header, st: &State) -> bool {
    if st.start > st.cursor || st.cursor > src.len() {
        return false;
    }
    match st.state {
        0 => true,
        1 => st.start <= hdr.name.start && hdr.name.start < st.cursor,
        2 => {
            st.start <= hdr.name.start && hdr.name.start < hdr.name.end && hdr.name.end < st.cursor
        }
        3 => {
            st.start <= hdr.name.start
                && hdr.name.start < hdr.name.end
                && hdr.name.end < hdr.value.start
                && hdr.value.start < st.cursor
        }
        _ => false,
    }
}

#[inline]
unsafe fn assume_init_slice(out: &[MaybeUninit<Header>], count: usize) -> &[Header] {
    debug_assert!(count <= out.len());
    // SAFETY: Caller guarantees `out[..count]` was initialized via `MaybeUninit::write`.
    unsafe { core::slice::from_raw_parts(out.as_ptr().cast::<Header>(), count) }
}

/// Parse a header block using a backend `HeaderMatcher` so SIMD constants stay
/// hoisted across all header lines.
///
/// # Safety
///
/// Caller must satisfy `M`'s CPU target-feature requirements.
#[inline(always)]
#[allow(clippy::inline_always, clippy::too_many_lines)]
pub(crate) unsafe fn parse_headers_with_matcher<'h, M: HeaderMatcher>(
    src: &[u8],
    out: &'h mut [MaybeUninit<Header>],
    hdr: &mut Header,
    st: &mut State,
) -> result::Result<ParsedHeaders<'h>, Error> {
    if !is_valid_header_state(src, hdr, st) {
        return Err(Error::HeaderName);
    }

    let mut pos = st.cursor;
    let mut count = 0usize;

    // Slow path: resume an in-progress header from a previous `Partial` return.
    // Handled before constructing `M` so `M` and `pos` never escape to a cold call.
    if st.state != 0 {
        if out.is_empty() {
            return Ok(ParsedHeaders {
                headers: &[],
                consumed: 0,
                status: HeadersStatus::Full,
            });
        }
        match resume_one_header(src, hdr, st)? {
            Status::Complete(n) => {
                out[0].write(*hdr);
                count = 1;
                pos = n;
                *st = State::default();
            }
            Status::Partial => {
                return Ok(ParsedHeaders {
                    headers: &[],
                    consumed: 0,
                    status: HeadersStatus::Partial,
                });
            }
        }
    }

    // SAFETY: upheld by caller.
    let matcher = unsafe { M::new() };
    let base = src.as_ptr();
    let len = src.len();
    let out_len = out.len();

    // Fast path: parse complete headers with `pos` kept in a register and no
    // per-phase `State` writes.
    loop {
        let completed = pos;
        if pos >= len {
            *st = State::default();
            // SAFETY: `out[..count]` was initialized in prior iterations.
            let headers = unsafe { assume_init_slice(out, count) };
            return Ok(ParsedHeaders {
                headers,
                consumed: completed,
                status: HeadersStatus::Partial,
            });
        }

        // SAFETY: `pos < len` was checked above.
        let first = unsafe { *base.add(pos) };
        if first == b'\r' {
            if pos + 1 >= len {
                *st = State::default();
                // SAFETY: `out[..count]` was initialized in prior iterations.
                let headers = unsafe { assume_init_slice(out, count) };
                return Ok(ParsedHeaders {
                    headers,
                    consumed: completed,
                    status: HeadersStatus::Partial,
                });
            }
            // SAFETY: `pos + 1 < len` was checked above.
            if unsafe { *base.add(pos + 1) } == b'\n' {
                *st = State::default();
                // SAFETY: `out[..count]` was initialized in prior iterations.
                let headers = unsafe { assume_init_slice(out, count) };
                return Ok(ParsedHeaders {
                    headers,
                    consumed: pos + 2,
                    status: HeadersStatus::Complete,
                });
            }
            return Err(Error::NewLine);
        }
        if first == b'\n' {
            *st = State::default();
            // SAFETY: `out[..count]` was initialized in prior iterations.
            let headers = unsafe { assume_init_slice(out, count) };
            return Ok(ParsedHeaders {
                headers,
                consumed: pos + 1,
                status: HeadersStatus::Complete,
            });
        }

        if count == out_len {
            *st = State::default();
            // SAFETY: `out[..count]` was initialized in prior iterations.
            let headers = unsafe { assume_init_slice(out, count) };
            return Ok(ParsedHeaders {
                headers,
                consumed: completed,
                status: HeadersStatus::Full,
            });
        }

        // Phase 1: header name until `:`.
        let name_start = completed;
        // SAFETY: `pos <= len` and `M` target features are upheld by caller;
        // `HeaderMatcher` guarantees `name_len <= len - pos`.
        let name_len =
            unsafe { matcher.match_name(core::slice::from_raw_parts(base.add(pos), len - pos)) };
        debug_assert!(name_len <= len - pos);
        pos += name_len;
        let name_end = pos;
        if pos >= len {
            hdr.name.start = 0;
            *st = State {
                state: 1,
                start: 0,
                cursor: name_end - completed,
            };
            // SAFETY: `out[..count]` was initialized in prior iterations.
            let headers = unsafe { assume_init_slice(out, count) };
            return Ok(ParsedHeaders {
                headers,
                consumed: completed,
                status: HeadersStatus::Partial,
            });
        }
        // SAFETY: `pos < len` was checked above.
        if unsafe { *base.add(pos) } != b':' || name_end == name_start {
            return Err(Error::HeaderName);
        }
        pos += 1;

        // Phase 2: skip leading OWS (` ` / `\t`) after `:`.
        while pos < len {
            // SAFETY: `pos < len`.
            let b = unsafe { *base.add(pos) };
            if b == b' ' || b == b'\t' {
                pos += 1;
            } else {
                break;
            }
        }
        if pos >= len {
            hdr.name = SlicePos {
                start: name_start - completed,
                end: name_end - completed,
            };
            *st = State {
                state: 2,
                start: 0,
                cursor: pos - completed,
            };
            // SAFETY: `out[..count]` was initialized in prior iterations.
            let headers = unsafe { assume_init_slice(out, count) };
            return Ok(ParsedHeaders {
                headers,
                consumed: completed,
                status: HeadersStatus::Partial,
            });
        }

        // Phase 3: header value until `\r\n` or `\n`. If the header has an
        // empty value (`\r\n` or `\n` right after OWS), `match_value` returns 0.
        let val_start = pos;
        // SAFETY: `pos <= len` and `M` target features are upheld by caller;
        // `HeaderMatcher` guarantees `val_len <= len - pos`.
        let val_len =
            unsafe { matcher.match_value(core::slice::from_raw_parts(base.add(pos), len - pos)) };
        debug_assert!(val_len <= len - pos);
        pos += val_len;
        let mut val_end = pos;
        if pos >= len {
            hdr.name = SlicePos {
                start: name_start - completed,
                end: name_end - completed,
            };
            hdr.value.start = val_start - completed;
            *st = State {
                state: 3,
                start: 0,
                cursor: val_end - completed,
            };
            // SAFETY: `out[..count]` was initialized in prior iterations.
            let headers = unsafe { assume_init_slice(out, count) };
            return Ok(ParsedHeaders {
                headers,
                consumed: completed,
                status: HeadersStatus::Partial,
            });
        }

        // SAFETY: `pos < len` was checked above.
        let term = unsafe { *base.add(pos) };
        if term == b'\r' {
            if pos + 1 >= len {
                hdr.name = SlicePos {
                    start: name_start - completed,
                    end: name_end - completed,
                };
                if val_end == val_start {
                    // Stay in state 2 so resuming an empty value resets `hdr.value`
                    // instead of trimming backwards past `val_start`.
                    *st = State {
                        state: 2,
                        start: 0,
                        cursor: val_start - completed,
                    };
                } else {
                    hdr.value.start = val_start - completed;
                    *st = State {
                        state: 3,
                        start: 0,
                        cursor: val_end - completed,
                    };
                }
                // SAFETY: `out[..count]` was initialized in prior iterations.
                let headers = unsafe { assume_init_slice(out, count) };
                return Ok(ParsedHeaders {
                    headers,
                    consumed: completed,
                    status: HeadersStatus::Partial,
                });
            }
            // SAFETY: `pos + 1 < len` was checked above.
            if unsafe { *base.add(pos + 1) } != b'\n' {
                return Err(Error::HeaderValue);
            }
            pos += 2;
        } else if term == b'\n' {
            pos += 1;
        } else {
            return Err(Error::HeaderValue);
        }

        // Trim trailing SP / HTAB. `src[val_start]` is non-OWS when non-empty.
        while val_end > val_start {
            // SAFETY: `val_start < val_end <= len`.
            let b = unsafe { *base.add(val_end - 1) };
            if b == b' ' || b == b'\t' {
                val_end -= 1;
            } else {
                break;
            }
        }
        let value = if val_end == val_start {
            SlicePos::default()
        } else {
            SlicePos {
                start: val_start,
                end: val_end,
            }
        };
        // SAFETY: `count < out_len` was checked above.
        unsafe {
            out.get_unchecked_mut(count).write(Header {
                name: SlicePos {
                    start: name_start,
                    end: name_end,
                },
                value,
            });
        }
        count += 1;
    }
}

#[cold]
#[inline(never)]
fn resume_one_header(src: &[u8], hdr: &mut Header, st: &mut State) -> Result<usize> {
    debug_assert!(st.state != 0 && is_valid_header_state(src, hdr, st));
    parse_header_after_first_byte(&mut Bytes::new(src, st), hdr)
}

impl Header {
    /// Parse a single header from a buffer of bytes.
    ///
    /// If complete and successful, name and value positions are stored in
    /// `self` and the returned `HeaderParsed` holds the position in the
    /// buffer where parsing stopped.
    ///
    /// Obsolete line folding is not supported: a line starting with SP or
    /// HTAB is rejected with `Error::HeaderName`.
    ///
    /// # Example
    ///
    /// ```
    /// use ntex_httparse::{Status, Header, HeaderParsed};
    ///
    /// let buf = b"Host: foo.bar \nAccept: */*\n\nblah blah";
    /// let mut header = Header::default();
    /// assert_eq!(header.parse(buf), Ok(Status::Complete(HeaderParsed::Header(15))));
    /// assert_eq!(&buf[header.name.start..header.name.end], b"Host");
    /// assert_eq!(&buf[header.value.start..header.value.end], b"foo.bar");
    /// ```
    pub fn parse(&mut self, src: &[u8]) -> Result<HeaderParsed> {
        let mut st = State::default();
        let mut bytes = Bytes::new(src, &mut st);
        parse_header_iter_uninit(&mut bytes, self)
    }

    /// Parse a header, resuming from `st` saved by a previous `Partial` result.
    ///
    /// `st` must come from a previous call with the same buffer (which may have
    /// grown since), or be `State::default()`. An invalid state returns
    /// `Error::HeaderName`.
    pub fn parse_with_state(&mut self, src: &[u8], st: &mut State) -> Result<HeaderParsed> {
        if !is_valid_header_state(src, self, st) {
            return Err(Error::HeaderName);
        }
        parse_header_iter_uninit(&mut Bytes::new(src, st), self)
    }
}

fn parse_header_iter_uninit(
    bytes: &mut Bytes<'_, '_>,
    header: &mut Header,
) -> Result<HeaderParsed> {
    // header eof
    if bytes.st.state == 0 {
        // a newline here means the head is over!
        let b = next!(bytes);
        if b == b'\r' {
            expect_lf!(bytes => Err(Error::NewLine));
            bytes.commit();
            return Ok(Status::Complete(HeaderParsed::Eof(bytes.cursor())));
        } else if b == b'\n' {
            bytes.commit();
            return Ok(Status::Complete(HeaderParsed::Eof(bytes.cursor())));
        } else if !utils::is_header_name_token(b) {
            return Err(Error::HeaderName);
        }
        bytes.st.state = 1;
        header.name.start = bytes.cursor() - 1;
    }

    let end = complete!(parse_header_after_first_byte(bytes, header));
    Ok(Status::Complete(HeaderParsed::Header(end)))
}

#[inline]
fn parse_header_after_first_byte(bytes: &mut Bytes<'_, '_>, header: &mut Header) -> Result<usize> {
    // parse header name until colon
    if bytes.st.state == 1 {
        simd::match_header_name_vectored(bytes);
        if next!(bytes) == b':' {
            bytes.st.state = 2;
            header.name.end = bytes.cursor() - 1;
        } else {
            return Err(Error::HeaderName);
        }
    }

    // header value start position
    if bytes.st.state == 2 {
        // eat white space between colon and value
        'whitespace_after_colon: loop {
            let b = next!(bytes);
            if b == b' ' || b == b'\t' {
                continue 'whitespace_after_colon;
            }
            if utils::is_header_value_token(b) {
                bytes.st.state = 3;
                header.value.start = bytes.cursor() - 1;
                break 'whitespace_after_colon;
            }

            if b == b'\r' {
                expect_lf!(bytes => Err(Error::HeaderValue));
            } else if b != b'\n' {
                return Err(Error::HeaderValue);
            }

            // This produces an empty slice that points to the beginning
            // of the whitespace.
            header.value.reset();
            bytes.st.state = 0;
            bytes.commit();
            return Ok(Status::Complete(bytes.cursor()));
        }
    }

    // header value
    if bytes.st.state == 3 {
        // parse value till EOL
        simd::match_header_value_vectored(bytes);

        let val_end = bytes.cursor();

        // check ctl
        let b = next!(bytes);
        if b == b'\r' {
            expect_lf!(bytes => Err(Error::HeaderValue));
        } else if b != b'\n' {
            return Err(Error::HeaderValue);
        }

        // trim trailing SP / HTAB without scanning past `header.value.start`
        let mut val = &bytes.slice()[header.value.start..val_end];
        while let Some((&b, rest)) = val.split_last() {
            if b == b' ' || b == b'\t' {
                val = rest;
            } else {
                break;
            }
        }
        if val.is_empty() {
            header.value.reset();
        } else {
            header.value.end = header.value.start + val.len();
        }
    }
    bytes.st.state = 0;
    bytes.commit();

    Ok(Status::Complete(bytes.cursor()))
}

#[cfg(test)]
mod tests {
    use core::mem::MaybeUninit;

    use super::*;

    type ParsedList = Vec<(Vec<u8>, Vec<u8>)>;

    /// Reference parse using `Header::parse_with_state` one header at a time.
    fn ref_parse_all(buf: &[u8]) -> result::Result<(ParsedList, usize), Error> {
        let mut out = Vec::new();
        let mut pos = 0;
        let mut hdr = Header::default();
        let mut st = State::default();
        loop {
            match hdr.parse_with_state(&buf[pos..], &mut st)? {
                Status::Complete(HeaderParsed::Header(l)) => {
                    let s = &buf[pos..];
                    out.push((
                        s[hdr.name.start..hdr.name.end].to_vec(),
                        s[hdr.value.start..hdr.value.end].to_vec(),
                    ));
                    pos += l;
                    st = State::default();
                }
                Status::Complete(HeaderParsed::Eof(l)) => {
                    pos += l;
                    return Ok((out, pos));
                }
                Status::Partial => panic!("reference input unexpectedly partial"),
            }
        }
    }

    fn batch_parse_chunked(
        buf: &[u8],
        chunk: usize,
        out_cap: usize,
    ) -> result::Result<(ParsedList, usize), Error> {
        let mut result = Vec::new();
        let mut out = vec![MaybeUninit::uninit(); out_cap];
        let mut hdr = Header::default();
        let mut st = State::default();
        let mut consumed_total = 0usize;
        let mut fed = 0usize;

        loop {
            let src = &buf[consumed_total..fed];
            let parsed = parse_headers_with_state(src, &mut out, &mut hdr, &mut st)?;
            for h in parsed.headers {
                result.push((
                    src[h.name.start..h.name.end].to_vec(),
                    src[h.value.start..h.value.end].to_vec(),
                ));
            }
            consumed_total += parsed.consumed;
            match parsed.status {
                HeadersStatus::Complete => return Ok((result, consumed_total)),
                HeadersStatus::Full => {
                    assert!(out_cap > 0, "Full with zero cap would spin");
                }
                HeadersStatus::Partial => {
                    assert!(fed != buf.len(), "batch parse unexpectedly partial at EOF");
                    fed = (fed + chunk).min(buf.len());
                }
            }
        }
    }

    /// STATEMENT: `parse_headers_with_state` produces the exact same header names,
    /// trimmed values, and consumed byte count as `Header::parse_with_state`,
    /// both on complete buffers and under arbitrary streaming and output-capacity splits.
    ///
    /// HOW:
    /// - Parse diverse header blocks (empty, short, long browser block with >32B
    ///   names/values, OWS, empty values, tabs, obs-text, LF-only endings) with
    ///   `Header::parse_with_state` as the reference.
    /// - Re-parse each block with `parse_headers` and with `parse_headers_with_state`
    ///   across input chunk sizes (1, 2, 7, 16, 32, full) and output capacities
    ///   (1, 2, 4, exact count, 64) and assert identical headers and consumed lengths.
    #[test]
    fn batch_headers_match_single_header_parser() {
        let long_name = "X-".to_string() + &"LongName".repeat(6); // 50 bytes
        let long_val = "val-".to_string() + &"0123456789abcdef".repeat(5); // 84 bytes
        let mut obs_case = b"Host: example.com\r\nX-Obs: \x80\xff\t  mid \t \r\nEmpty:\r\nEmpty-Ws:   \t \r\nLF-Only: ok\n".to_vec();
        obs_case.extend_from_slice(long_name.as_bytes());
        obs_case.extend_from_slice(b":   ");
        obs_case.extend_from_slice(long_val.as_bytes());
        obs_case.extend_from_slice(b"  \t\r\n\r\ntrailing body");

        let cases: &[&[u8]] = &[
            b"\r\n",
            b"\n",
            b"\r\ntrailing",
            b"Host: example.com\r\n\r\n",
            b"Host: example.com\r\nConnection: keep-alive\r\n\r\n",
            b"Host: www.kittyhell.com\r\n\
User-Agent: Mozilla/5.0 (Macintosh; U; Intel Mac OS X 10.6; ja-JP-mac; rv:1.9.2.3) Gecko/20100401 Firefox/3.6.3 Pathtraq/0.9\r\n\
Accept: text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8\r\n\
Accept-Language: ja,en-us;q=0.7,en;q=0.3\r\n\
Accept-Encoding: gzip,deflate\r\n\
Accept-Charset: Shift_JIS,utf-8;q=0.7,*;q=0.7\r\n\
Keep-Alive: 115\r\n\
Connection: keep-alive\r\n\
Cookie: wp_ozh_wsa_visits=2; wp_ozh_wsa_visit_lasttime=xxxxxxxxxx; __utma=xxxxxxxxx.xxxxxxxxxx.xxxxxxxxxx.xxxxxxxxxx.xxxxxxxxxx.x\r\n\r\n",
            b"Host: api.example.com\r\n\
User-Agent: ntex-client/2.5.0\r\n\
Accept: application/json\r\n\
Content-Type: application/json; charset=utf-8\r\n\
Content-Length: 256\r\n\
X-Request-Id: 00000000-0000-4000-8000-000000000001\r\n\
X-Correlation-Id: 00000000-0000-4000-8000-000000000002\r\n\
traceparent: 00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01\r\n\
Authorization: Bearer eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCIsImtpZCI6ImV4YW1wbGUtc2lnbmluZy1rZXktMDEifQ.eyJpc3MiOiJodHRwczovL2F1dGguZXhhbXBsZS5jb20vdjIiLCJzdWIiOiIwMDAwMDAwMC0wMDAwLTAwMDAtMDAwMC0wMDAwMDAwMDAwMDEiLCJhdWQiOiJodHRwczovL2FwaS5leGFtcGxlLmNvbSIsImV4cCI6MTg5MzQ1NjAwMCwibmJmIjoxNzA0MDY3MjAwLCJpYXQiOjE3MDQwNjcyMDAsImp0aSI6ImV4YW1wbGUtdG9rZW4taWQtMDAwMDAwMDAtMDAwMC00MDAwLTgwMDAtMDAwMDAwMDAwMDAxIiwidGlkIjoiZXhhbXBsZS10ZW5hbnQtMDAwMDAwMDAtMDAwMC00MDAwLTgwMDAtMDAwMDAwMDAwMDAyIiwic2NwIjoibWVzc2FnZXMucmVhZCBtZXNzYWdlcy53cml0ZSBzZXNzaW9ucy5tYW5hZ2UgbWV0cmljcy5yZWFkIiwicm9sZXMiOlsicHVibGlzaGVyIiwic3Vic2NyaWJlciIsInJlYWRlciJdLCJjbGllbnRfaWQiOiJleGFtcGxlLWNsaWVudC1hcHAtMDEifQ.DTJXfKHG6xA1Wn-kye4TOF2Cp8zxFjtgharP9Bk-Y4it0vccQWaLsNX6H0RpjrPY_SJHbJG22wAlSm-Uud4DKE1yl7zhBitQdZq_5AkuU3idwucMMVZ7oMXqDzRZfqPI7RI3XIGmy_AVOl-Eqc7zGD1ih6zR9htAZYqv1PkeQ2iNstf8IUZrkLXa_yRJbpO43QInTHGWu-AFKk90mb7jCC1Sd5zB5gswVXqfxOkOM1h9osfsETZbgKXK7xQ5XoOozfIXPGGGq9D1Gj9kia7T-B1CZ4yx1vsgRWqPtNn-I0htkrfcASZLcJW63wQpTnOYveIHLFF2m8DlCi9UeZ7D6A\r\n\
Connection: keep-alive\r\n\r\n",
            b"Host: portal.example.com\r\n\
Sec-Ch-Ua-Platform: \"macOS\"\r\n\
Sec-Ch-Ua-Full-Version-List: \"Chromium\";v=\"131.0.6778.109\", \"Not_A Brand\";v=\"24.0.0.0\"\r\n\
Upgrade-Insecure-Requests: 1\r\n\
X-Forwarded-For: 203.0.113.42, 198.51.100.17, 2001:db8:85a3::8a2e:370:7334\r\n\
X-Forwarded-Proto: https\r\n\
Access-Control-Request-Headers: authorization, content-type, x-correlation-id\r\n\
Cookie: _sid=7c9e6679-7425-40de-944b-e07fc1f90ae7; _csrf=9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d; feature_flags=batch_hdrs,simd_v2,streaming_metrics\r\n\r\n",
            b"Date: Thu, 17 Dec 2026 22:00:00 GMT\r\n\
Strict-Transport-Security: max-age=63072000; includeSubDomains; preload\r\n\
X-Content-Type-Options: nosniff\r\n\
Access-Control-Allow-Origin: https://portal.example.com\r\n\
Access-Control-Allow-Headers: Authorization, Content-Type, X-Request-Id, traceparent\r\n\
Content-Security-Policy: default-src 'self'; script-src 'self' 'nonce-rAnd0mN0nc3Valu3' https://cdn.example.com; connect-src 'self' wss://mqtt.example.com https://api.example.com; frame-ancestors 'none'\r\n\
Set-Cookie: _sid=7c9e6679-7425-40de-944b-e07fc1f90ae7; Path=/; HttpOnly; Secure; SameSite=Lax\r\n\
Set-Cookie: region=usw2; Path=/; Secure; SameSite=Lax\r\n\r\n",
            b"Host: broker.example.com\r\n\
Upgrade: websocket\r\n\
Connection: Upgrade\r\n\
Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
Sec-WebSocket-Version: 13\r\n\
Sec-WebSocket-Protocol: mqtt\r\n\
Sec-WebSocket-Extensions: permessage-deflate; client_max_window_bits\r\n\r\n",
            b"Host: files.example.com\r\n\
Content-Disposition: attachment; filename=\"r\xc3\xa9sum\xc3\xa9-2026.pdf\"\r\n\
X-Display-Name: \xc3\x89tienne M\xc3\xbcller (\xe6\x9d\xb1\xe4\xba\xac)\r\n\
X-Proxy-Trace: edge-01\tnode-02\tregion=usw2\tlatency=1.4ms\r\n\
Server-Timing: db;dur=5.3,\tapp;dur=12.4,\tcdn;desc=\"cache\thit\"\r\n\r\n",
            &obs_case,
        ];

        for case in cases {
            let (ref_hdrs, ref_len) = ref_parse_all(case).unwrap();

            // Full buffer with `parse_headers`
            let mut out = [const { MaybeUninit::uninit() }; 64];
            let parsed = parse_headers(case, &mut out).unwrap();
            assert_eq!(parsed.status, HeadersStatus::Complete);
            assert_eq!(parsed.consumed, ref_len);
            let got: Vec<_> = parsed
                .headers
                .iter()
                .map(|h| {
                    (
                        case[h.name.start..h.name.end].to_vec(),
                        case[h.value.start..h.value.end].to_vec(),
                    )
                })
                .collect();
            assert_eq!(got, ref_hdrs);

            // Chunked streaming and varying output capacities including exact-fit.
            let mut caps = vec![1, 2, 4, 64];
            if !ref_hdrs.is_empty() {
                caps.push(ref_hdrs.len());
            }
            for &cap in &caps {
                for &chunk in &[1, 2, 7, 16, 32, case.len().max(1)] {
                    let (got, len) = batch_parse_chunked(case, chunk, cap).unwrap();
                    assert_eq!(len, ref_len, "cap={cap} chunk={chunk}");
                    assert_eq!(got, ref_hdrs, "cap={cap} chunk={chunk}");
                }
            }
        }
    }

    /// STATEMENT: `parse_headers_with_state` handles zero-length output slices,
    /// partial line endings, invalid states, and all syntax errors identically to
    /// `Header::parse_with_state`.
    ///
    /// HOW:
    /// - Check empty output slice on `\r\n`, `\n`, `\r`, empty input, a header
    ///   line (`Full`), and an in-progress resumed state (`Full`).
    /// - Check invalid `State` inputs return `Error::HeaderName`.
    /// - Check invalid bytes at every relevant boundary in header names, colons,
    ///   values, and CRLFs match `Header::parse_with_state`'s error variant.
    #[test]
    fn batch_headers_errors_and_edge_cases() {
        let mut hdr = Header::default();
        let mut st = State::default();

        // Empty output slice behavior
        let p = parse_headers_with_state(b"\r\n", &mut [], &mut hdr, &mut st).unwrap();
        assert_eq!(p.status, HeadersStatus::Complete);
        assert_eq!(p.consumed, 2);
        assert_eq!(p.headers, []);

        let p = parse_headers_with_state(b"\n", &mut [], &mut hdr, &mut st).unwrap();
        assert_eq!(p.status, HeadersStatus::Complete);
        assert_eq!(p.consumed, 1);

        let p = parse_headers_with_state(b"\r", &mut [], &mut hdr, &mut st).unwrap();
        assert_eq!(p.status, HeadersStatus::Partial);
        assert_eq!(p.consumed, 0);

        let p = parse_headers_with_state(b"Host: a\r\n\r\n", &mut [], &mut hdr, &mut st).unwrap();
        assert_eq!(p.status, HeadersStatus::Full);
        assert_eq!(p.consumed, 0);

        // Resuming an in-progress header with an empty output slice returns Full without mutating st
        let mut partial_st = State {
            state: 1,
            start: 0,
            cursor: 2,
        };
        let p = parse_headers_with_state(b"Host: a\r\n\r\n", &mut [], &mut hdr, &mut partial_st)
            .unwrap();
        assert_eq!(p.status, HeadersStatus::Full);
        assert_eq!(partial_st.state, 1);

        // Invalid states
        let mut out = [const { MaybeUninit::uninit() }; 4];
        for bad_st in [
            State {
                state: 4,
                start: 0,
                cursor: 0,
            },
            State {
                state: 0,
                start: 2,
                cursor: 1,
            },
            State {
                state: 0,
                start: 0,
                cursor: 12,
            },
        ] {
            let mut s = bad_st;
            assert_eq!(
                parse_headers_with_state(b"Host: a\r\n\r\n", &mut out, &mut hdr, &mut s),
                Err(Error::HeaderName)
            );
        }

        // Syntax errors match single-header parser
        let bad_cases: &[(&[u8], Error)] = &[
            (b": value\r\n\r\n", Error::HeaderName),
            (b" Host: a\r\n\r\n", Error::HeaderName),
            (b"\tHost: a\r\n\r\n", Error::HeaderName),
            (b"Ho st: a\r\n\r\n", Error::HeaderName),
            (b"Host\x80: a\r\n\r\n", Error::HeaderName),
            (b"Host\x7f: a\r\n\r\n", Error::HeaderName),
            (b"0123456789abcdef\x00: a\r\n\r\n", Error::HeaderName),
            (
                b"0123456789abcdef0123456789abcdef\x80: a\r\n\r\n",
                Error::HeaderName,
            ),
            (b"\rx", Error::NewLine),
            (b"Host: a\r\n\rx", Error::NewLine),
            (b"Host: \x00\r\n\r\n", Error::HeaderValue),
            (b"Host: a\x7fb\r\n\r\n", Error::HeaderValue),
            (b"Host: 0123456789abcdef\x01\r\n\r\n", Error::HeaderValue),
            (
                b"Host: 0123456789abcdef0123456789abcdef\x1f\r\n\r\n",
                Error::HeaderValue,
            ),
            (b"Host: a\rx\r\n\r\n", Error::HeaderValue),
            (b"Host: \rx\r\n\r\n", Error::HeaderValue),
        ];

        for &(buf, expected) in bad_cases {
            assert_eq!(ref_parse_all(buf), Err(expected), "ref mismatch on {buf:?}");
            assert_eq!(
                parse_headers(buf, &mut out),
                Err(expected),
                "batch mismatch on {buf:?}"
            );
            // Also verify 1-byte streaming hits the same error
            let mut h = Header::default();
            let mut s = State::default();
            let mut consumed = 0;
            let mut got = None;
            for fed in 1..=buf.len() {
                match parse_headers_with_state(&buf[consumed..fed], &mut out, &mut h, &mut s) {
                    Ok(p) => consumed += p.consumed,
                    Err(e) => {
                        got = Some(e);
                        break;
                    }
                }
            }
            assert_eq!(got, Some(expected), "stream mismatch on {buf:?}");
        }
    }

    /// STATEMENT: Every byte value `0x00..=0xFF` is classified identically by the
    /// batched header parser and the `TOKEN_MAP` / `HEADER_VALUE_MAP` tables across
    /// 8-, 16-, and 32-byte boundaries.
    ///
    /// HOW:
    /// - Place every byte `0..=255` at offsets `0, 1, 7, 15, 16, 31, 32` inside
    ///   header names and header values, parse with `parse_headers`, and confirm
    ///   acceptance matches `TOKEN_MAP` / `HEADER_VALUE_MAP`.
    #[test]
    fn batch_headers_byte_classification_exhaustive() {
        let mut out = [const { MaybeUninit::uninit() }; 4];

        // Header name byte classification across SIMD boundaries
        for pos in [0, 1, 7, 15, 16, 31, 32] {
            for b in 0..=255u8 {
                if matches!(b, b':' | b'\r' | b'\n') {
                    continue;
                }
                let mut buf = vec![b'a'; pos + 4];
                buf[pos] = b;
                buf.extend_from_slice(b": v\r\n\r\n");
                let res = parse_headers(&buf, &mut out);
                assert_eq!(
                    res.is_ok(),
                    utils::TOKEN_MAP[b as usize],
                    "name byte {b:#04x} at pos {pos}"
                );
            }
        }

        // Header value byte classification across SIMD boundaries
        for pos in [0, 1, 7, 15, 16, 31, 32] {
            for b in 0..=255u8 {
                if matches!(b, b'\r' | b'\n') {
                    continue;
                }
                let mut buf = b"H: ".to_vec();
                let start = buf.len();
                buf.extend(core::iter::repeat_n(b'v', pos + 4));
                buf[start + pos] = b;
                buf.extend_from_slice(b"\r\n\r\n");
                let res = parse_headers(&buf, &mut out);
                assert_eq!(
                    res.is_ok(),
                    utils::HEADER_VALUE_MAP[b as usize],
                    "value byte {b:#04x} at pos {pos}"
                );
            }
        }
    }

    /// STATEMENT: Crafted `Header`/`State` combinations never cause integer
    /// underflow or inverted `SlicePos` ranges in `Header::parse_with_state` or
    /// `parse_headers_with_state`.
    ///
    /// HOW:
    /// - Feed invalid `(Header, State)` pairs across states `1..=3` (including
    ///   `State { state: 3, start: 0, cursor: 0 }` against `\r\n`, `\n`, and
    ///   spaces, empty-name `state: 1`, and inverted/out-of-order `name`/`value`
    ///   positions) to both parsers and assert `Err(Error::HeaderName)`.
    /// - Feed a structurally valid crafted `state: 3` whose value slice is all
    ///   OWS (`H:   \r\n`) and confirm both parsers complete with `value == 0..0`
    ///   rather than underflowing or returning `start > end`.
    #[test]
    fn crafted_header_state_never_panics_or_inverts_positions() {
        let mut out = [const { MaybeUninit::uninit() }; 4];
        let mk_hdr = |ns, ne, vs| Header {
            name: SlicePos { start: ns, end: ne },
            value: SlicePos { start: vs, end: 0 },
        };
        let mk_st = |state, start, cursor| State {
            state,
            start,
            cursor,
        };

        let invalid_cases: &[(&[u8], Header, State)] = &[
            // Previously panicked with subtraction underflow in debug / wrapped in release
            (b"\r\n", Header::default(), mk_st(3, 0, 0)),
            (b"\n", Header::default(), mk_st(3, 0, 0)),
            (b"   \r\n", Header::default(), mk_st(3, 0, 0)),
            // state 1: empty name / name.start out of [st.start, st.cursor)
            (b": v\r\n\r\n", Header::default(), mk_st(1, 0, 0)),
            (b"Host: v\r\n\r\n", mk_hdr(2, 0, 0), mk_st(1, 0, 2)),
            (b"Host: v\r\n\r\n", mk_hdr(0, 0, 0), mk_st(1, 1, 2)),
            // state 2: empty/inverted name or name.end not strictly before cursor
            (b"Host: v\r\n\r\n", mk_hdr(1, 1, 0), mk_st(2, 0, 5)),
            (b"Host: v\r\n\r\n", mk_hdr(4, 2, 0), mk_st(2, 0, 5)),
            (b"Host: v\r\n\r\n", mk_hdr(0, 5, 0), mk_st(2, 0, 5)),
            // state 3: value.start not strictly in (name.end, cursor)
            (b"H: v\r\n\r\n", mk_hdr(0, 1, 1), mk_st(3, 0, 4)),
            (b"H: v\r\n\r\n", mk_hdr(0, 1, 4), mk_st(3, 0, 4)),
        ];

        for &(src, hdr, st) in invalid_cases {
            let mut h = hdr;
            let mut s = st;
            assert_eq!(
                h.parse_with_state(src, &mut s),
                Err(Error::HeaderName),
                "Header::parse_with_state accepted {hdr:?} {st:?} on {src:?}"
            );

            let mut h = hdr;
            let mut s = st;
            assert_eq!(
                parse_headers_with_state(src, &mut out, &mut h, &mut s),
                Err(Error::HeaderName),
                "parse_headers_with_state accepted {hdr:?} {st:?} on {src:?}"
            );
        }

        // Structurally valid crafted state 3 whose value region is all OWS resets
        // value to `0..0` instead of underflowing past `value.start`.
        let ws_buf = b"H:   \r\n\r\n";
        let crafted_hdr = mk_hdr(0, 1, 2);
        let crafted_st = mk_st(3, 0, 5);

        let mut h = crafted_hdr;
        let mut s = crafted_st;
        assert_eq!(
            h.parse_with_state(ws_buf, &mut s),
            Ok(Status::Complete(HeaderParsed::Header(7)))
        );
        assert_eq!(h.name, SlicePos { start: 0, end: 1 });
        assert_eq!(h.value, SlicePos { start: 0, end: 0 });

        let mut h = crafted_hdr;
        let mut s = crafted_st;
        let parsed = parse_headers_with_state(ws_buf, &mut out, &mut h, &mut s).unwrap();
        assert_eq!(parsed.status, HeadersStatus::Complete);
        assert_eq!(parsed.consumed, ws_buf.len());
        assert_eq!(parsed.headers.len(), 1);
        assert_eq!(parsed.headers[0].name, SlicePos { start: 0, end: 1 });
        assert_eq!(parsed.headers[0].value, SlicePos { start: 0, end: 0 });
    }
}
