use std::{hint::black_box, mem::MaybeUninit, time::Duration};

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use ntex_httparse::{Header, HeaderParsed, HeadersStatus, Request, Response, SlicePos, State};

const REQ_SHORT: &[u8] = b"\
GET / HTTP/1.0\r\n\
Host: example.com\r\n\
Cookie: session=60; user_id=1\r\n\r\n";

const REQ: &[u8] = b"\
GET /wp-content/uploads/2010/03/hello-kitty-darth-vader-pink.jpg HTTP/1.1\r\n\
Host: www.kittyhell.com\r\n\
User-Agent: Mozilla/5.0 (Macintosh; U; Intel Mac OS X 10.6; ja-JP-mac; rv:1.9.2.3) Gecko/20100401 Firefox/3.6.3 Pathtraq/0.9\r\n\
Accept: text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8\r\n\
Accept-Language: ja,en-us;q=0.7,en;q=0.3\r\n\
Accept-Encoding: gzip,deflate\r\n\
Accept-Charset: Shift_JIS,utf-8;q=0.7,*;q=0.7\r\n\
Keep-Alive: 115\r\n\
Connection: keep-alive\r\n\
Cookie: wp_ozh_wsa_visits=2; wp_ozh_wsa_visit_lasttime=xxxxxxxxxx; __utma=xxxxxxxxx.xxxxxxxxxx.xxxxxxxxxx.xxxxxxxxxx.xxxxxxxxxx.x; __utmz=xxxxxxxxx.xxxxxxxxxx.x.x.utmccn=(referral)|utmcsr=reader.livedoor.com|utmcct=/reader/|utmcmd=referral|padding=under256\r\n\r\n";

/// Parse all headers of `input` starting at `consumed`, reusing one `Header`.
#[inline(always)]
fn parse_headers(header: &mut Header, input: &[u8], mut consumed: usize) -> usize {
    loop {
        match black_box(
            header
                .parse(black_box(&input[consumed..]))
                .unwrap()
                .unwrap(),
        ) {
            HeaderParsed::Header(l) => consumed += l,
            HeaderParsed::Eof(l) => return consumed + l,
        }
    }
}

fn empty_header() -> Header {
    Header {
        name: SlicePos { start: 0, end: 0 },
        value: SlicePos { start: 0, end: 0 },
    }
}

fn req(c: &mut Criterion) {
    c.benchmark_group("req")
        .throughput(Throughput::Bytes(REQ.len() as u64))
        .bench_function("req", |b| {
            let mut msg = Request::default();
            let mut header = empty_header();
            b.iter(|| {
                let consumed = black_box(msg.parse(black_box(REQ)).unwrap().unwrap());
                let consumed = parse_headers(&mut header, REQ, consumed);
                assert_eq!(consumed, REQ.len());
            })
        });
}

fn req_short(c: &mut Criterion) {
    c.benchmark_group("req_short")
        .throughput(Throughput::Bytes(REQ_SHORT.len() as u64))
        .bench_function("req_short", |b| {
            let mut msg = Request::default();
            let mut header = empty_header();
            b.iter(|| {
                let consumed = black_box(msg.parse(black_box(REQ_SHORT)).unwrap().unwrap());
                let consumed = parse_headers(&mut header, REQ_SHORT, consumed);
                assert_eq!(consumed, REQ_SHORT.len());
            })
        });
}

const RESP_SHORT: &[u8] = b"\
HTTP/1.0 200 OK\r\n\
Date: Wed, 21 Oct 2015 07:28:00 GMT\r\n\
Set-Cookie: session=60; user_id=1\r\n\r\n";

// These particular headers don't all make semantic sense for a response, but they're syntactically valid.
const RESP: &[u8] = b"\
HTTP/1.1 200 OK\r\n\
Date: Wed, 21 Oct 2015 07:28:00 GMT\r\n\
Host: www.kittyhell.com\r\n\
User-Agent: Mozilla/5.0 (Macintosh; U; Intel Mac OS X 10.6; ja-JP-mac; rv:1.9.2.3) Gecko/20100401 Firefox/3.6.3 Pathtraq/0.9\r\n\
Accept: text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8\r\n\
Accept-Language: ja,en-us;q=0.7,en;q=0.3\r\n\
Accept-Encoding: gzip,deflate\r\n\
Accept-Charset: Shift_JIS,utf-8;q=0.7,*;q=0.7\r\n\
Keep-Alive: 115\r\n\
Connection: keep-alive\r\n\
Cookie: wp_ozh_wsa_visits=2; wp_ozh_wsa_visit_lasttime=xxxxxxxxxx; __utma=xxxxxxxxx.xxxxxxxxxx.xxxxxxxxxx.xxxxxxxxxx.xxxxxxxxxx.x; __utmz=xxxxxxxxx.xxxxxxxxxx.x.x.utmccn=(referral)|utmcsr=reader.livedoor.com|utmcct=/reader/|utmcmd=referral|padding=under256\r\n\r\n";

fn resp(c: &mut Criterion) {
    c.benchmark_group("resp")
        .throughput(Throughput::Bytes(RESP.len() as u64))
        .bench_function("resp", |b| {
            let mut msg = Response::default();
            let mut header = empty_header();
            b.iter(|| {
                let consumed = black_box(msg.parse(black_box(RESP)).unwrap().unwrap());
                let consumed = parse_headers(&mut header, RESP, consumed);
                assert_eq!(consumed, RESP.len());
            })
        });
}

fn resp_short(c: &mut Criterion) {
    c.benchmark_group("resp_short")
        .throughput(Throughput::Bytes(RESP_SHORT.len() as u64))
        .bench_function("resp_short", |b| {
            let mut msg = Response::default();
            let mut header = empty_header();
            b.iter(|| {
                let consumed = black_box(msg.parse(black_box(RESP_SHORT)).unwrap().unwrap());
                let consumed = parse_headers(&mut header, RESP_SHORT, consumed);
                assert_eq!(consumed, RESP_SHORT.len());
            })
        });
}

fn uri(c: &mut Criterion) {
    fn _uri(c: &mut Criterion, name: &str, input: &'static [u8]) {
        c.benchmark_group("uri")
            .throughput(Throughput::Bytes(input.len() as u64))
            .bench_function(name, |b| {
                b.iter(|| black_box(ntex_httparse::parse_uri(black_box(input)).unwrap().unwrap()))
            });
    }

    const S: &[u8] = b" ";
    const CHUNK64: &[u8] = b"/wp-content/uploads/2022/08/31/hello-kitty-darth-vader-pink.webp";
    let chunk_4k = CHUNK64.repeat(64);

    // 1b to 4096b
    for p in 0..=12 {
        let n = 1 << p;
        _uri(
            c,
            &format!("uri_{:04}b", n),
            [chunk_4k[..n].to_vec(), S.into()].concat().leak(),
        );
    }
}

fn header(c: &mut Criterion) {
    fn _header(c: &mut Criterion, name: &str, input: &'static [u8]) {
        c.benchmark_group("header")
            .throughput(Throughput::Bytes(input.len() as u64))
            .bench_function(name, |b| {
                let mut header = empty_header();
                b.iter(|| parse_headers(&mut header, input, 0))
            });
    }

    const RN: &[u8] = b"\r\n";
    const RNRN: &[u8] = b"\r\n\r\n";
    const TINY_RN: &[u8] = b"a: b\r\n"; // minimal header line
    const XFOOBAR: &[u8] = b"X-Foobar";
    let xfoobar_4k = XFOOBAR.repeat(4096 / XFOOBAR.len());

    // header names 1b to 4096b
    for p in 0..=12 {
        let n = 1 << p;
        let payload = [&xfoobar_4k[..n], b": b", RNRN].concat().leak();
        _header(c, &format!("name_{:04}b", n), payload);
    }

    // header values 1b to 4096b
    for p in 0..=12 {
        let n = 1 << p;
        let payload = [b"a: ", &xfoobar_4k[..n], RNRN].concat().leak();
        _header(c, &format!("value_{:04}b", n), payload);
    }

    // 1 to 128
    for p in 0..=7 {
        let n = 1 << p;
        _header(
            c,
            &format!("count_{:03}", n),
            [TINY_RN.repeat(n), RN.into()].concat().leak(),
        );
    }
}

fn reason(c: &mut Criterion) {
    fn _reason(c: &mut Criterion, name: &str, input: &'static [u8]) {
        c.benchmark_group("reason")
            .throughput(Throughput::Bytes(input.len() as u64))
            .bench_function(name, |b| {
                let mut resp = Response::default();
                b.iter(|| black_box(resp.parse(black_box(input)).unwrap().unwrap()))
            });
    }

    const REASON: &[u8] = b"Non-Authoritative Information from the upstream proxy server ";
    let reason_4k = REASON.repeat(4096 / REASON.len() + 1);

    _reason(c, "ok", b"HTTP/1.1 200 OK\r\n");
    // 1b to 1024b
    for p in 0..=10 {
        let n = 1 << p;
        let payload = [b"HTTP/1.1 200 ", &reason_4k[..n], b"\r\n"].concat().leak();
        _reason(c, &format!("reason_{:04}b", n), payload);
    }
}

fn version(c: &mut Criterion) {
    fn _version(c: &mut Criterion, name: &str, input: &'static [u8]) {
        c.benchmark_group("version")
            .throughput(Throughput::Bytes(input.len() as u64))
            .bench_function(name, |b| {
                b.iter(|| black_box(ntex_httparse::parse_version(input).unwrap()))
            });
    }

    _version(c, "http10", b"HTTP/1.0\r\n");
    _version(c, "http11", b"HTTP/1.1\r\n");
    _version(c, "partial", b"HTTP/1.");
}

fn method(c: &mut Criterion) {
    fn _method(c: &mut Criterion, name: &str, input: &[u8]) {
        c.benchmark_group("method")
            .throughput(Throughput::Bytes(input.len() as u64))
            .bench_function(name, |b| {
                b.iter(|| black_box(ntex_httparse::parse_method(input).unwrap()))
            });
    }

    // Common methods should be fast-pathed
    const COMMON_METHODS: &[&str] = &[
        "GET", "HEAD", "POST", "PUT", "DELETE", "CONNECT", "OPTIONS", "TRACE", "PATCH",
    ];
    for method in COMMON_METHODS {
        _method(
            c,
            &method.to_lowercase(),
            format!("{} / HTTP/1.1\r\n", method).as_bytes(),
        );
    }
    // Custom methods should be infrequent and thus not worth optimizing
    _method(c, "custom", b"CUSTOM / HTTP/1.1\r\n");
    _method(c, "w3!rd", b"w3!rd / HTTP/1.1\r\n");
}

fn many_requests(c: &mut Criterion) {
    use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
    let mut requests = [
        ("GET", 500),
        ("POST", 300),
        ("OPTIONS", 100),
        ("HEAD", 50),
        ("w3!r`d", 20),
    ]
    .iter()
    .flat_map(|&(method, count)| std::iter::repeat_n(method, count))
    .map(|method| format!("{method} / HTTP/1.1\r\n\r\n"))
    .collect::<Vec<_>>();
    SliceRandom::shuffle(&mut *requests, &mut StdRng::seed_from_u64(0));

    let total_bytes: usize = requests.iter().map(String::len).sum();

    c.benchmark_group("many_requests")
        .throughput(Throughput::Bytes(total_bytes as u64))
        .measurement_time(Duration::from_secs(1))
        .sample_size(1000)
        .bench_function("_", |b| {
            b.iter(|| {
                requests.iter().for_each(|req| {
                    black_box(ntex_httparse::parse_method(req.as_bytes()).unwrap());
                });
            })
        });
}

const HEADERS_SHORT_ONLY: &[u8] = b"\
Host: localhost\r\n\
Connection: keep-alive\r\n\
Accept: */*\r\n\r\n";

fn req_batch(c: &mut Criterion) {
    let mut g = c.benchmark_group("req_batch");

    g.throughput(Throughput::Bytes(REQ.len() as u64))
        .bench_function("req", |b| {
            let mut msg = Request::default();
            let mut out = [MaybeUninit::<Header>::uninit(); 32];
            b.iter(|| {
                let consumed = black_box(msg.parse(black_box(REQ)).unwrap().unwrap());
                let parsed = black_box(
                    ntex_httparse::parse_headers(black_box(&REQ[consumed..]), &mut out).unwrap(),
                );
                assert_eq!(parsed.status, HeadersStatus::Complete);
                assert_eq!(consumed + parsed.consumed, REQ.len());
            })
        });

    g.throughput(Throughput::Bytes(REQ_SHORT.len() as u64))
        .bench_function("req_short", |b| {
            let mut msg = Request::default();
            let mut out = [MaybeUninit::<Header>::uninit(); 16];
            b.iter(|| {
                let consumed = black_box(msg.parse(black_box(REQ_SHORT)).unwrap().unwrap());
                let parsed = black_box(
                    ntex_httparse::parse_headers(black_box(&REQ_SHORT[consumed..]), &mut out)
                        .unwrap(),
                );
                assert_eq!(parsed.status, HeadersStatus::Complete);
                assert_eq!(consumed + parsed.consumed, REQ_SHORT.len());
            })
        });

    g.throughput(Throughput::Bytes(RESP.len() as u64))
        .bench_function("resp", |b| {
            let mut msg = Response::default();
            let mut out = [MaybeUninit::<Header>::uninit(); 32];
            b.iter(|| {
                let consumed = black_box(msg.parse(black_box(RESP)).unwrap().unwrap());
                let parsed = black_box(
                    ntex_httparse::parse_headers(black_box(&RESP[consumed..]), &mut out).unwrap(),
                );
                assert_eq!(parsed.status, HeadersStatus::Complete);
                assert_eq!(consumed + parsed.consumed, RESP.len());
            })
        });

    g.throughput(Throughput::Bytes(RESP_SHORT.len() as u64))
        .bench_function("resp_short", |b| {
            let mut msg = Response::default();
            let mut out = [MaybeUninit::<Header>::uninit(); 16];
            b.iter(|| {
                let consumed = black_box(msg.parse(black_box(RESP_SHORT)).unwrap().unwrap());
                let parsed = black_box(
                    ntex_httparse::parse_headers(black_box(&RESP_SHORT[consumed..]), &mut out)
                        .unwrap(),
                );
                assert_eq!(parsed.status, HeadersStatus::Complete);
                assert_eq!(consumed + parsed.consumed, RESP_SHORT.len());
            })
        });
}

fn headers_block(c: &mut Criterion) {
    fn bench_block(c: &mut Criterion, name: &str, input: &'static [u8]) {
        c.benchmark_group("headers_block")
            .throughput(Throughput::Bytes(input.len() as u64))
            .bench_function(name, |b| {
                let mut out = [MaybeUninit::<Header>::uninit(); 128];
                b.iter(|| {
                    let parsed = black_box(
                        ntex_httparse::parse_headers(black_box(input), &mut out).unwrap(),
                    );
                    assert_eq!(parsed.status, HeadersStatus::Complete);
                    assert_eq!(parsed.consumed, input.len());
                })
            });
    }

    let req_hdr_off = Request::default().parse(REQ).unwrap().unwrap();
    let req_hdrs = &REQ[req_hdr_off..];
    let req_short_hdr_off = Request::default().parse(REQ_SHORT).unwrap().unwrap();
    let req_short_hdrs = &REQ_SHORT[req_short_hdr_off..];

    bench_block(c, "req", req_hdrs);
    bench_block(c, "req_short", req_short_hdrs);
    bench_block(c, "short_only", HEADERS_SHORT_ONLY);

    c.benchmark_group("headers_block")
        .throughput(Throughput::Bytes(req_hdrs.len() as u64))
        .bench_function("req_with_state", |b| {
            let mut out = [MaybeUninit::<Header>::uninit(); 32];
            b.iter(|| {
                let mut hdr = empty_header();
                let mut st = State::default();
                let parsed = black_box(
                    ntex_httparse::parse_headers_with_state(
                        black_box(req_hdrs),
                        &mut out,
                        &mut hdr,
                        &mut st,
                    )
                    .unwrap(),
                );
                assert_eq!(parsed.status, HeadersStatus::Complete);
                assert_eq!(parsed.consumed, req_hdrs.len());
            })
        });

    let split = req_hdrs.len() / 2;
    c.benchmark_group("headers_block")
        .throughput(Throughput::Bytes(req_hdrs.len() as u64))
        .bench_function("req_with_state_partial", |b| {
            let mut out = [MaybeUninit::<Header>::uninit(); 32];
            b.iter(|| {
                let mut hdr = empty_header();
                let mut st = State::default();
                let first = black_box(
                    ntex_httparse::parse_headers_with_state(
                        black_box(&req_hdrs[..split]),
                        &mut out,
                        &mut hdr,
                        &mut st,
                    )
                    .unwrap(),
                );
                assert_eq!(first.status, HeadersStatus::Partial);
                let first_consumed = first.consumed;
                let rest = black_box(
                    ntex_httparse::parse_headers_with_state(
                        black_box(&req_hdrs[first_consumed..]),
                        &mut out,
                        &mut hdr,
                        &mut st,
                    )
                    .unwrap(),
                );
                assert_eq!(rest.status, HeadersStatus::Complete);
                assert_eq!(first_consumed + rest.consumed, req_hdrs.len());
            })
        });

    const RN: &[u8] = b"\r\n";
    const RNRN: &[u8] = b"\r\n\r\n";
    const TINY_RN: &[u8] = b"a: b\r\n";
    const XFOOBAR: &[u8] = b"X-Foobar";
    let xfoobar_4k = XFOOBAR.repeat(4096 / XFOOBAR.len());

    for n in [1usize, 8, 16, 32, 64, 256, 1024, 4096] {
        let payload = [b"a: ", &xfoobar_4k[..n], RNRN].concat().leak();
        bench_block(c, &format!("value_{n:04}b"), payload);
    }

    for n in [8usize, 16, 32, 64, 256] {
        let payload = [&xfoobar_4k[..n], b": b", RNRN].concat().leak();
        bench_block(c, &format!("name_{n:04}b"), payload);
    }

    for n in [8usize, 16, 32, 64, 128] {
        let payload = [TINY_RN.repeat(n), RN.into()].concat().leak();
        bench_block(c, &format!("count_{n:03}"), payload);
    }
}

fn req_line(c: &mut Criterion) {
    fn bench_line(c: &mut Criterion, name: &str, input: &'static [u8]) {
        let line_len = Request::default().parse(input).unwrap().unwrap();
        c.benchmark_group("req_line")
            .throughput(Throughput::Bytes(line_len as u64))
            .bench_function(name, |b| {
                let mut msg = Request::default();
                b.iter(|| {
                    let consumed = black_box(msg.parse(black_box(input)).unwrap().unwrap());
                    assert_eq!(consumed, line_len);
                })
            });
    }

    // Full request buffers (>= 64B) so Request::parse sees realistic remaining
    // slice lengths even for short URIs.
    const ROOT: &[u8] = b"\
GET / HTTP/1.1\r\n\
Host: example.com\r\n\
User-Agent: bench/1.0\r\n\
Accept: */*\r\n\
Connection: keep-alive\r\n\r\n";

    const SHORT_PATH: &[u8] = b"\
GET /plaintext HTTP/1.1\r\n\
Host: example.com\r\n\
User-Agent: bench/1.0\r\n\
Accept: */*\r\n\
Connection: keep-alive\r\n\r\n";

    const SHORT_QUERY: &[u8] = b"\
GET /api/v1/items?limit=20 HTTP/1.1\r\n\
Host: example.com\r\n\
User-Agent: bench/1.0\r\n\
Accept: */*\r\n\
Connection: keep-alive\r\n\r\n";

    const POST_SHORT: &[u8] = b"\
POST /api/events HTTP/1.1\r\n\
Host: example.com\r\n\
Content-Type: application/json\r\n\
Content-Length: 42\r\n\r\n";

    bench_line(c, "root", ROOT);
    bench_line(c, "short_path", SHORT_PATH);
    bench_line(c, "short_query", SHORT_QUERY);
    bench_line(c, "post_short", POST_SHORT);
    bench_line(c, "long_path", REQ);
}

fn chunk_size(c: &mut Criterion) {
    fn bench_chunk(c: &mut Criterion, name: &str, input: &'static [u8]) {
        let (consumed, expected_size) = ntex_httparse::parse_chunk_size(input).unwrap().unwrap();
        c.benchmark_group("chunk_size")
            .throughput(Throughput::Bytes(consumed as u64))
            .bench_function(name, |b| {
                b.iter(|| {
                    let res = black_box(
                        ntex_httparse::parse_chunk_size(black_box(input))
                            .unwrap()
                            .unwrap(),
                    );
                    assert_eq!(res, (consumed, expected_size));
                })
            });
    }

    bench_chunk(c, "zero_eof", b"0\r\n\r\n");
    bench_chunk(c, "small_1", b"4\r\nRust\r\n");
    bench_chunk(c, "medium_4", b"1a3f\r\npayload");
    bench_chunk(c, "large_8", b"deadbeef\r\npayload");
    bench_chunk(c, "max_16", b"ffffffffffffffff\r\n");
    bench_chunk(c, "with_ext", b"1a3f;ext=val;foo=\"bar\"\r\npayload");
}

const WARMUP: Duration = Duration::from_millis(100);
const MTIME: Duration = Duration::from_millis(100);
const SAMPLES: usize = 200;
criterion_group! {
    name = benches;
    config = Criterion::default().sample_size(SAMPLES).warm_up_time(WARMUP).measurement_time(MTIME);
    targets = req, req_short, resp, resp_short, req_batch, headers_block, req_line, chunk_size, uri, header, reason, version, method, many_requests
}
criterion_main!(benches);
