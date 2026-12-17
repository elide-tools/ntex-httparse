#![no_main]

use core::mem::MaybeUninit;

use libfuzzer_sys::{arbitrary::Unstructured, fuzz_target};
use ntex_httparse::{
    parse_headers, parse_headers_with_state, Error, Header, HeaderParsed, HeadersStatus,
    ParsedHeaders, SlicePos, State, Status,
};

const MAX_CAP: usize = 64;
const MAX_CHUNKS: usize = 32;

#[derive(Debug, PartialEq, Eq)]
enum Outcome<'a> {
    Complete(Vec<(&'a [u8], &'a [u8])>, usize),
    Partial(Vec<(&'a [u8], &'a [u8])>, usize),
    Err(Error),
}

fn check_single_header(src: &[u8], hdr: &Header, consumed: usize) {
    assert!(consumed <= src.len());
    assert!(hdr.name.start < hdr.name.end);
    assert!(hdr.name.end <= consumed);
    assert!(hdr.value.start <= hdr.value.end);
    assert!(hdr.value.end <= consumed);
    if hdr.value.start == hdr.value.end {
        assert_eq!(hdr.value, SlicePos::default());
    }
}

fn check_parsed_headers(src: &[u8], parsed: &ParsedHeaders<'_>, cap: usize) {
    assert!(parsed.consumed <= src.len());
    assert!(parsed.headers.len() <= cap);
    for h in parsed.headers {
        check_single_header(src, h, parsed.consumed);
    }
    match parsed.status {
        HeadersStatus::Complete => assert!(parsed.consumed >= 1),
        HeadersStatus::Full => {
            assert_eq!(parsed.headers.len(), cap);
            if cap > 0 {
                assert!(parsed.consumed > 0);
            }
        }
        HeadersStatus::Partial => {}
    }
}

fn ref_parse_headers(src: &[u8]) -> Outcome<'_> {
    ref_from_state(src, Header::default(), State::default())
}

fn ref_from_state(src: &[u8], mut hdr: Header, mut st: State) -> Outcome<'_> {
    let init_state = st.state;
    let init_cursor = st.cursor;
    let mut headers = Vec::new();
    let mut pos = 0usize;

    loop {
        let rem = &src[pos..];
        match hdr.parse_with_state(rem, &mut st) {
            Ok(Status::Complete(HeaderParsed::Header(n))) => {
                check_single_header(rem, &hdr, n);
                headers.push((
                    &rem[hdr.name.start..hdr.name.end],
                    &rem[hdr.value.start..hdr.value.end],
                ));
                pos += n;
                hdr = Header::default();
                st = State::default();
            }
            Ok(Status::Complete(HeaderParsed::Eof(n))) => {
                assert!(n >= 1 && n <= rem.len());
                pos += n;
                return Outcome::Complete(headers, pos);
            }
            Ok(Status::Partial) => {
                // When starting in state 0 with a non-zero cursor and no
                // headers completed yet, `parse_headers_with_state` advances
                // `consumed` past `init_cursor` and rebases `(hdr, st)` to
                // `&src[init_cursor..]`.
                let consumed = if pos == 0 && init_state == 0 {
                    init_cursor
                } else {
                    pos
                };
                return Outcome::Partial(headers, consumed);
            }
            Err(e) => return Outcome::Err(e),
        }
    }
}

fn ref_parse_chunked<'a>(src: &'a [u8], chunk_lens: &[usize]) -> Outcome<'a> {
    let mut headers = Vec::new();
    let mut hdr = Header::default();
    let mut st = State::default();
    let mut consumed = 0usize;
    let mut fed = 0usize;
    let mut idx = 0usize;

    loop {
        let rem = &src[consumed..fed];
        match hdr.parse_with_state(rem, &mut st) {
            Ok(Status::Complete(HeaderParsed::Header(n))) => {
                check_single_header(rem, &hdr, n);
                headers.push((
                    &rem[hdr.name.start..hdr.name.end],
                    &rem[hdr.value.start..hdr.value.end],
                ));
                consumed += n;
                hdr = Header::default();
                st = State::default();
            }
            Ok(Status::Complete(HeaderParsed::Eof(n))) => {
                assert!(n >= 1 && n <= rem.len());
                consumed += n;
                return Outcome::Complete(headers, consumed);
            }
            Ok(Status::Partial) => {
                if fed == src.len() {
                    return Outcome::Partial(headers, consumed);
                }
                let step = if idx < chunk_lens.len() {
                    let s = chunk_lens[idx];
                    idx += 1;
                    s
                } else {
                    src.len() - fed
                };
                fed = fed.saturating_add(step).min(src.len());
            }
            Err(e) => return Outcome::Err(e),
        }
    }
}

fn batch_parse_full(src: &[u8], cap: usize) -> Outcome<'_> {
    assert!(cap > 0 && cap <= MAX_CAP);
    let mut headers = Vec::new();
    let mut out_buf = [MaybeUninit::uninit(); MAX_CAP];
    let out = &mut out_buf[..cap];
    let mut pos = 0usize;

    loop {
        let rem = &src[pos..];
        match parse_headers(rem, out) {
            Ok(parsed) => {
                check_parsed_headers(rem, &parsed, cap);
                for h in parsed.headers {
                    headers.push((
                        &rem[h.name.start..h.name.end],
                        &rem[h.value.start..h.value.end],
                    ));
                }
                pos += parsed.consumed;
                match parsed.status {
                    HeadersStatus::Complete => return Outcome::Complete(headers, pos),
                    HeadersStatus::Partial => return Outcome::Partial(headers, pos),
                    HeadersStatus::Full => {}
                }
            }
            Err(e) => return Outcome::Err(e),
        }
    }
}

fn check_zero_cap_parse_headers(src: &[u8], expected: &Outcome<'_>) {
    match parse_headers(src, &mut []) {
        Ok(parsed) => {
            check_parsed_headers(src, &parsed, 0);
            match parsed.status {
                HeadersStatus::Complete => {
                    assert_eq!(expected, &Outcome::Complete(Vec::new(), parsed.consumed));
                }
                HeadersStatus::Partial => {
                    assert_eq!(parsed.consumed, 0);
                    assert_eq!(expected, &Outcome::Partial(Vec::new(), 0));
                }
                HeadersStatus::Full => {
                    assert_eq!(parsed.consumed, 0);
                    assert!(!src.is_empty() && src[0] != b'\r' && src[0] != b'\n');
                }
            }
        }
        Err(e) => {
            assert_eq!(e, Error::NewLine);
            assert_eq!(expected, &Outcome::Err(Error::NewLine));
        }
    }
}

fn batch_parse_chunked<'a>(
    src: &'a [u8],
    chunk_lens: &[usize],
    caps: &[usize],
    probe_zero_cap: bool,
) -> Outcome<'a> {
    assert!(!caps.is_empty());
    let mut headers = Vec::new();
    let mut out_buf = [MaybeUninit::uninit(); MAX_CAP];
    let mut hdr = Header::default();
    let mut st = State::default();
    let mut consumed = 0usize;
    let mut fed = 0usize;
    let mut chunk_idx = 0usize;
    let mut cap_idx = 0usize;

    loop {
        let rem = &src[consumed..fed];

        if probe_zero_cap && st.state != 0 {
            let saved_hdr = hdr;
            let saved_st = st;
            let z = parse_headers_with_state(rem, &mut [], &mut hdr, &mut st)
                .expect("zero-cap with valid mid-header state must return Full");
            check_parsed_headers(rem, &z, 0);
            assert_eq!(z.status, HeadersStatus::Full);
            assert_eq!(z.consumed, 0);
            assert_eq!(hdr, saved_hdr);
            assert_eq!(st, saved_st);
        }

        let cap = caps[cap_idx % caps.len()];
        cap_idx += 1;
        assert!(cap > 0 && cap <= MAX_CAP);

        match parse_headers_with_state(rem, &mut out_buf[..cap], &mut hdr, &mut st) {
            Ok(parsed) => {
                check_parsed_headers(rem, &parsed, cap);
                for h in parsed.headers {
                    headers.push((
                        &rem[h.name.start..h.name.end],
                        &rem[h.value.start..h.value.end],
                    ));
                }
                consumed += parsed.consumed;
                match parsed.status {
                    HeadersStatus::Complete => {
                        assert_eq!(st, State::default());
                        return Outcome::Complete(headers, consumed);
                    }
                    HeadersStatus::Full => {
                        assert_eq!(st, State::default());
                    }
                    HeadersStatus::Partial => {
                        if fed == src.len() {
                            return Outcome::Partial(headers, consumed);
                        }
                        let step = if chunk_idx < chunk_lens.len() {
                            let s = chunk_lens[chunk_idx];
                            chunk_idx += 1;
                            s
                        } else {
                            src.len() - fed
                        };
                        fed = fed.saturating_add(step).min(src.len());
                    }
                }
            }
            Err(e) => return Outcome::Err(e),
        }
    }
}

fn batch_from_state(
    src: &[u8],
    mut hdr: Header,
    mut st: State,
    cap: usize,
) -> (Outcome<'_>, Header, State) {
    assert!(cap > 0 && cap <= MAX_CAP);
    let mut headers = Vec::new();
    let mut out_buf = [MaybeUninit::uninit(); MAX_CAP];
    let out = &mut out_buf[..cap];
    let mut pos = 0usize;

    loop {
        let rem = &src[pos..];
        match parse_headers_with_state(rem, out, &mut hdr, &mut st) {
            Ok(parsed) => {
                check_parsed_headers(rem, &parsed, cap);
                for h in parsed.headers {
                    headers.push((
                        &rem[h.name.start..h.name.end],
                        &rem[h.value.start..h.value.end],
                    ));
                }
                pos += parsed.consumed;
                match parsed.status {
                    HeadersStatus::Complete => return (Outcome::Complete(headers, pos), hdr, st),
                    HeadersStatus::Partial => return (Outcome::Partial(headers, pos), hdr, st),
                    HeadersStatus::Full => {}
                }
            }
            Err(e) => return (Outcome::Err(e), hdr, st),
        }
    }
}

fn fuzz_crafted_state(src: &[u8], init_hdr: Header, init_st: State, cap: usize) {
    // Zero-capacity probe with crafted state.
    let mut hdr0 = init_hdr;
    let mut st0 = init_st;
    if let Ok(parsed) = parse_headers_with_state(src, &mut [], &mut hdr0, &mut st0) {
        check_parsed_headers(src, &parsed, 0);
        if init_st.state != 0 {
            assert_eq!(parsed.status, HeadersStatus::Full);
            assert_eq!(parsed.consumed, 0);
            assert_eq!(hdr0, init_hdr);
            assert_eq!(st0, init_st);
        }
    }

    let ref_res = ref_from_state(src, init_hdr, init_st);
    let (batch_1, mut partial_hdr, mut partial_st) = batch_from_state(src, init_hdr, init_st, 1);
    assert_eq!(batch_1, ref_res);

    if cap != 1 {
        let (batch_k, _, _) = batch_from_state(src, init_hdr, init_st, cap);
        assert_eq!(batch_k, ref_res);
    }

    // If the crafted state yielded `Partial`, verify the returned `(hdr, st)`
    // can be resumed cleanly on grown input without panicking or breaking invariants.
    if let Outcome::Partial(_, consumed) = batch_1 {
        let suffix: &[u8] = if partial_st.state == 1 {
            b": v\r\n\r\n"
        } else {
            b"\r\n\r\n"
        };
        let mut resumed = Vec::with_capacity(src.len() - consumed + suffix.len());
        resumed.extend_from_slice(&src[consumed..]);
        resumed.extend_from_slice(suffix);
        let mut out = [MaybeUninit::uninit(); 4];
        if let Ok(parsed) =
            parse_headers_with_state(&resumed, &mut out, &mut partial_hdr, &mut partial_st)
        {
            check_parsed_headers(&resumed, &parsed, 4);
        }
    }
}

fn pick_pos_from_bytes(u: &mut Unstructured<'_>, len: usize) -> usize {
    let tag: u8 = u.arbitrary().unwrap_or(0);
    match tag % 10 {
        0..=5 => u.int_in_range(0..=len).unwrap_or(0),
        6 => 0,
        7 => len,
        8 => len.saturating_add(1),
        _ => {
            if u.arbitrary().unwrap_or(false) {
                usize::MAX
            } else {
                usize::from(u.arbitrary::<u16>().unwrap_or(0))
            }
        }
    }
}

fn pick_state_tag(u: &mut Unstructured<'_>) -> u8 {
    let tag: u8 = u.arbitrary().unwrap_or(0);
    match tag % 8 {
        0..=3 => tag % 4,
        4 => 4,
        5 => 5,
        6 => u8::MAX,
        _ => u.arbitrary().unwrap_or(0),
    }
}

fn arbitrary_crafted_state(u: &mut Unstructured<'_>, len: usize) -> (Header, State) {
    let hdr = Header {
        name: SlicePos {
            start: pick_pos_from_bytes(u, len),
            end: pick_pos_from_bytes(u, len),
        },
        value: SlicePos {
            start: pick_pos_from_bytes(u, len),
            end: pick_pos_from_bytes(u, len),
        },
    };
    let st = State {
        state: pick_state_tag(u),
        start: pick_pos_from_bytes(u, len),
        cursor: pick_pos_from_bytes(u, len),
    };
    (hdr, st)
}

/// Builds a `(Header, State)` guaranteed to satisfy `is_valid_header_state`
/// for `state` in `0..=3` whenever `len >= state`, covering every valid
/// boundary ordering so `resume_one_header` is exercised on arbitrary bytes.
fn valid_crafted_state(u: &mut Unstructured<'_>, len: usize) -> (Header, State) {
    let max_state = len.min(3) as u8;
    let state = u.int_in_range(0..=max_state).unwrap_or(0);
    let slack = len - usize::from(state);
    let mut pts = [0usize; 5];
    for p in &mut pts {
        *p = u.int_in_range(0..=slack).unwrap_or(0);
    }
    pts.sort_unstable();

    let (name_start, name_end, val_start, cursor) = match state {
        0 => (
            pick_pos_from_bytes(u, len),
            pick_pos_from_bytes(u, len),
            pick_pos_from_bytes(u, len),
            pts[4],
        ),
        1 => (
            pts[1],
            pick_pos_from_bytes(u, len),
            pick_pos_from_bytes(u, len),
            pts[4] + 1,
        ),
        2 => (pts[1], pts[2] + 1, pick_pos_from_bytes(u, len), pts[4] + 2),
        _ => (pts[1], pts[2] + 1, pts[3] + 2, pts[4] + 3),
    };
    let hdr = Header {
        name: SlicePos {
            start: name_start,
            end: name_end,
        },
        value: SlicePos {
            start: val_start,
            end: pick_pos_from_bytes(u, len),
        },
    };
    let st = State {
        state,
        start: pts[0],
        cursor,
    };
    (hdr, st)
}

fuzz_target!(|data: &[u8]| {
    // 1. Direct single-shot parsing on raw `data` (keeps raw HTTP corpuses effective).
    let mut single = Header::default();
    match single.parse(data) {
        Ok(Status::Complete(HeaderParsed::Header(n))) => check_single_header(data, &single, n),
        Ok(Status::Complete(HeaderParsed::Eof(n))) => assert!(n >= 1 && n <= data.len()),
        Ok(Status::Partial) | Err(_) => {}
    }

    let ref_full = ref_parse_headers(data);
    check_zero_cap_parse_headers(data, &ref_full);
    for &cap in &[1, 2, 4, 64] {
        assert_eq!(batch_parse_full(data, cap), ref_full);
    }

    // Deterministic chunked sweeps across raw `data` (including SIMD boundaries).
    if data.len() <= 128 {
        let ones = [1usize; 128];
        assert_eq!(
            batch_parse_chunked(data, &ones[..data.len()], &[1], true),
            ref_full
        );
    }
    let strides = [7usize, 16, 32, 1, 0, 15, 31];
    assert_eq!(
        batch_parse_chunked(data, &strides, &[2, 1, 4], true),
        ref_full
    );

    // 2. Structured fuzzing: arbitrary split points, capacities, and crafted states.
    let mut u = Unstructured::new(data);
    let num_caps = u.int_in_range(1..=4).unwrap_or(1);
    let mut caps = [1usize; 4];
    for c in &mut caps[..num_caps] {
        *c = u.int_in_range(1..=MAX_CAP).unwrap_or(1);
    }
    let probe_zero_cap: bool = u.arbitrary().unwrap_or(false);

    let num_chunks = u.int_in_range(0..=MAX_CHUNKS).unwrap_or(0);
    let mut chunks = [0usize; MAX_CHUNKS];
    for ch in &mut chunks[..num_chunks] {
        *ch = u.int_in_range(0..=64).unwrap_or(0);
    }

    let crafted_cap = u.int_in_range(1..=MAX_CAP).unwrap_or(1);
    let state_ctrl_len = (u.len() / 2).min(32);
    let state_ctrl = u.bytes(state_ctrl_len).unwrap_or(&[]);
    let src = u.take_rest();

    // Arbitrary-split differential equivalence against `Header::parse_with_state`.
    let ref_sub = ref_parse_headers(src);
    assert_eq!(ref_parse_chunked(src, &chunks[..num_chunks]), ref_sub);
    assert_eq!(
        batch_parse_chunked(
            src,
            &chunks[..num_chunks],
            &caps[..num_caps],
            probe_zero_cap
        ),
        ref_sub
    );

    // Crafted arbitrary and valid-ordered `(Header, State)` against both parsers.
    let mut su = Unstructured::new(state_ctrl);
    let (raw_hdr, raw_st) = arbitrary_crafted_state(&mut su, src.len());
    let (valid_hdr, valid_st) = valid_crafted_state(&mut su, src.len());
    fuzz_crafted_state(src, raw_hdr, raw_st, crafted_cap);
    fuzz_crafted_state(src, valid_hdr, valid_st, crafted_cap);
});
