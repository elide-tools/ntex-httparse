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

// Synthetic RS256-shaped Bearer JWT (~1 KB token) in an authenticated JSON API request.
const REQ_JWT: &[u8] = b"\
POST /v1/tenants/example/messages?qos=1&retain=false HTTP/1.1\r\n\
Host: api.example.com\r\n\
User-Agent: ntex-client/2.5.0\r\n\
Accept: application/json\r\n\
Accept-Encoding: gzip, br\r\n\
Content-Type: application/json; charset=utf-8\r\n\
Content-Length: 256\r\n\
X-Request-Id: 00000000-0000-4000-8000-000000000001\r\n\
X-Correlation-Id: 00000000-0000-4000-8000-000000000002\r\n\
traceparent: 00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01\r\n\
Authorization: Bearer eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCIsImtpZCI6ImV4YW1wbGUtc2lnbmluZy1rZXktMDEifQ.eyJpc3MiOiJodHRwczovL2F1dGguZXhhbXBsZS5jb20vdjIiLCJzdWIiOiIwMDAwMDAwMC0wMDAwLTAwMDAtMDAwMC0wMDAwMDAwMDAwMDEiLCJhdWQiOiJodHRwczovL2FwaS5leGFtcGxlLmNvbSIsImV4cCI6MTg5MzQ1NjAwMCwibmJmIjoxNzA0MDY3MjAwLCJpYXQiOjE3MDQwNjcyMDAsImp0aSI6ImV4YW1wbGUtdG9rZW4taWQtMDAwMDAwMDAtMDAwMC00MDAwLTgwMDAtMDAwMDAwMDAwMDAxIiwidGlkIjoiZXhhbXBsZS10ZW5hbnQtMDAwMDAwMDAtMDAwMC00MDAwLTgwMDAtMDAwMDAwMDAwMDAyIiwic2NwIjoibWVzc2FnZXMucmVhZCBtZXNzYWdlcy53cml0ZSBzZXNzaW9ucy5tYW5hZ2UgbWV0cmljcy5yZWFkIiwicm9sZXMiOlsicHVibGlzaGVyIiwic3Vic2NyaWJlciIsInJlYWRlciJdLCJjbGllbnRfaWQiOiJleGFtcGxlLWNsaWVudC1hcHAtMDEifQ.DTJXfKHG6xA1Wn-kye4TOF2Cp8zxFjtgharP9Bk-Y4it0vccQWaLsNX6H0RpjrPY_SJHbJG22wAlSm-Uud4DKE1yl7zhBitQdZq_5AkuU3idwucMMVZ7oMXqDzRZfqPI7RI3XIGmy_AVOl-Eqc7zGD1ih6zR9htAZYqv1PkeQ2iNstf8IUZrkLXa_yRJbpO43QInTHGWu-AFKk90mb7jCC1Sd5zB5gswVXqfxOkOM1h9osfsETZbgKXK7xQ5XoOozfIXPGGGq9D1Gj9kia7T-B1CZ4yx1vsgRWqPtNn-I0htkrfcASZLcJW63wQpTnOYveIHLFF2m8DlCi9UeZ7D6A\r\n\
Connection: keep-alive\r\n\r\n";

// Modern browser request behind a CDN/reverse proxy (~1.8 KB, 21 headers, names > 16B).
const REQ_BROWSER_PROXY: &[u8] = b"\
GET /dashboard/clusters/usw2-prod?range=24h&tab=throughput HTTP/1.1\r\n\
Host: portal.example.com\r\n\
Connection: keep-alive\r\n\
Cache-Control: max-age=0\r\n\
Sec-Ch-Ua: \"Chromium\";v=\"131\", \"Not_A Brand\";v=\"24\"\r\n\
Sec-Ch-Ua-Mobile: ?0\r\n\
Sec-Ch-Ua-Platform: \"macOS\"\r\n\
Sec-Ch-Ua-Full-Version-List: \"Chromium\";v=\"131.0.6778.109\", \"Not_A Brand\";v=\"24.0.0.0\"\r\n\
Upgrade-Insecure-Requests: 1\r\n\
User-Agent: Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36\r\n\
Accept: text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8\r\n\
Sec-Fetch-Site: same-origin\r\n\
Sec-Fetch-Mode: navigate\r\n\
Sec-Fetch-User: ?1\r\n\
Sec-Fetch-Dest: document\r\n\
Referer: https://portal.example.com/dashboard/overview\r\n\
Accept-Encoding: gzip, deflate, br, zstd\r\n\
Accept-Language: en-US,en;q=0.9,ja;q=0.8\r\n\
X-Forwarded-For: 203.0.113.42, 198.51.100.17, 2001:db8:85a3::8a2e:370:7334\r\n\
X-Forwarded-Proto: https\r\n\
X-Forwarded-Host: portal.example.com\r\n\
Access-Control-Request-Headers: authorization, content-type, x-correlation-id\r\n\
Cookie: _sid=7c9e6679-7425-40de-944b-e07fc1f90ae7; _csrf=9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d; theme=dark; tz=America%2FLos_Angeles; region=usw2; _ga=GA1.2.1234567890.1704067200; _gid=GA1.2.987654321.1734472800; consent=essential:1,analytics:1,prefs:1; nav_state=eyJjb2xsYXBzZWQiOmZhbHNlLCJwYW5lIjoiY2x1c3RlcnMiLCJmaWx0ZXIiOiJwcm9kIn0; feature_flags=batch_hdrs,simd_v2,streaming_metrics,ws_keepalive; last_cluster=usw2-prod-01; locale=en-US\r\n\r\n";

// Modern HTTP/1.1 CDN/API response (~1.5 KB, security/CORS headers, CSP, multiple Set-Cookie).
const RESP_CDN: &[u8] = b"\
HTTP/1.1 200 OK\r\n\
Date: Thu, 17 Dec 2026 22:00:00 GMT\r\n\
Server: ntex-edge/2.5\r\n\
Content-Type: text/html; charset=utf-8\r\n\
Content-Encoding: br\r\n\
Transfer-Encoding: chunked\r\n\
Connection: keep-alive\r\n\
Cache-Control: public, max-age=60, stale-while-revalidate=300\r\n\
ETag: W/\"6761e4b0-4a8c1f2e\"\r\n\
Vary: Accept-Encoding, Origin, Access-Control-Request-Headers\r\n\
Strict-Transport-Security: max-age=63072000; includeSubDomains; preload\r\n\
X-Content-Type-Options: nosniff\r\n\
Referrer-Policy: strict-origin-when-cross-origin\r\n\
Access-Control-Allow-Origin: https://portal.example.com\r\n\
Access-Control-Allow-Headers: Authorization, Content-Type, X-Request-Id, X-Correlation-Id, traceparent\r\n\
Content-Security-Policy: default-src 'self'; script-src 'self' 'nonce-rAnd0mN0nc3Valu3' https://cdn.example.com; style-src 'self' 'unsafe-inline' https://cdn.example.com; img-src 'self' data: https://img.example.com; connect-src 'self' wss://mqtt.example.com https://api.example.com; font-src 'self' https://fonts.example.com; frame-ancestors 'none'; base-uri 'self'; form-action 'self'\r\n\
Set-Cookie: _sid=7c9e6679-7425-40de-944b-e07fc1f90ae7; Path=/; HttpOnly; Secure; SameSite=Lax; Max-Age=86400\r\n\
Set-Cookie: region=usw2; Path=/; Secure; SameSite=Lax; Max-Age=604800\r\n\
X-Request-Id: 00000000-0000-4000-8000-000000000099\r\n\
X-Cache: HIT from edge-usw2-07\r\n\r\n";

// WebSocket / MQTT-over-WS upgrade request and 101 Switching Protocols response.
const REQ_WS_MQTT: &[u8] = b"\
GET /mqtt?client_id=sensor-usw2-0042&api-version=2024-06-01 HTTP/1.1\r\n\
Host: broker.example.com\r\n\
Upgrade: websocket\r\n\
Connection: Upgrade\r\n\
Origin: https://portal.example.com\r\n\
User-Agent: mqtt-ws-client/3.1.0\r\n\
Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
Sec-WebSocket-Version: 13\r\n\
Sec-WebSocket-Protocol: mqtt\r\n\
Sec-WebSocket-Extensions: permessage-deflate; client_max_window_bits\r\n\
X-Forwarded-For: 203.0.113.88\r\n\
X-Request-Id: 00000000-0000-4000-8000-000000000042\r\n\r\n";

const RESP_WS_MQTT: &[u8] = b"\
HTTP/1.1 101 Switching Protocols\r\n\
Upgrade: websocket\r\n\
Connection: Upgrade\r\n\
Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n\
Sec-WebSocket-Protocol: mqtt\r\n\
Date: Thu, 17 Dec 2026 22:00:00 GMT\r\n\r\n";

// Minimal HTTP/1.1 keep-alive microservice request & response (HttpArena / RPC shape).
const REQ_API_MIN: &[u8] = b"\
GET /plaintext HTTP/1.1\r\n\
Host: api.example.com\r\n\
User-Agent: wrk/4.2.0\r\n\
Accept: */*\r\n\
X-Request-Id: 7f8c2a1b9e4d\r\n\r\n";

const RESP_API_MIN: &[u8] = b"\
HTTP/1.1 200 OK\r\n\
Content-Type: text/plain; charset=utf-8\r\n\
Content-Length: 13\r\n\
Date: Thu, 17 Dec 2026 22:00:00 GMT\r\n\
Server: ntex\r\n\r\n";

// Long query-string URI (Azure SAS / presigned storage URL, ~300B query).
const REQ_SAS_QUERY: &[u8] = b"\
GET /blobs/archive-2026/metrics.parquet?sv=2024-11-04&ss=bfqt&srt=sco&sp=rwdlacupiytfx&se=2026-12-31T23:59:59Z&st=2026-12-17T00:00:00Z&spr=https&sig=EXAMPLE0000000000000000000000000000000000000%3D&rscc=max-age%3D3600&rscd=inline%3B%20filename%3Dmetrics.parquet&rsct=application%2Foctet-stream HTTP/1.1\r\n\
Host: storage.example.com\r\n\
User-Agent: azcopy/10.27.0\r\n\
Accept: */*\r\n\
Range: bytes=0-1048575\r\n\
x-ms-version: 2024-11-04\r\n\
x-ms-client-request-id: 00000000-0000-4000-8000-000000000077\r\n\
Connection: keep-alive\r\n\r\n";

// Rare-valid SIMD regression guard: obs-text (0x80..=0xFF) and HTAB inside values.
const REQ_OBS_TAB: &[u8] = b"\
POST /uploads/documents HTTP/1.1\r\n\
Host: files.example.com\r\n\
User-Agent: legacy-sync/1.4\r\n\
Content-Type: application/pdf\r\n\
Content-Length: 48120\r\n\
Content-Disposition: attachment; filename=\"r\xc3\xa9sum\xc3\xa9-2026.pdf\"\r\n\
X-Display-Name: \xc3\x89tienne M\xc3\xbcller (\xe6\x9d\xb1\xe4\xba\xac)\r\n\
X-Proxy-Trace: edge-01\tnode-02\tregion=usw2\tlatency=1.4ms\r\n\
Server-Timing: db;dur=5.3,\tapp;dur=12.4,\tcdn;desc=\"cache\thit\"\r\n\
Connection: keep-alive\r\n\r\n";

// Enterprise SSO / large multi-cookie gateway request (~3.8 KB, ~2.2 KB Cookie + ~900B Negotiate).
const REQ_ENTERPRISE_SSO: &[u8] = b"\
GET /internal/portal/reports/q4?dept=engineering&export=summary HTTP/1.1\r\n\
Host: intranet.corp.example.com\r\n\
Connection: keep-alive\r\n\
User-Agent: Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0\r\n\
Accept: application/json, text/plain, */*\r\n\
Accept-Encoding: gzip, deflate, br, zstd\r\n\
Accept-Language: en-US,en;q=0.9\r\n\
Sec-Ch-Ua: \"Microsoft Edge\";v=\"131\", \"Chromium\";v=\"131\", \"Not_A Brand\";v=\"24\"\r\n\
Sec-Ch-Ua-Mobile: ?0\r\n\
Sec-Ch-Ua-Platform: \"Windows\"\r\n\
Sec-Fetch-Site: same-origin\r\n\
Sec-Fetch-Mode: cors\r\n\
Sec-Fetch-Dest: empty\r\n\
Referer: https://intranet.corp.example.com/internal/portal/\r\n\
X-Forwarded-For: 10.240.12.88, 10.240.0.5, 198.51.100.201\r\n\
X-Forwarded-Proto: https\r\n\
X-Forwarded-Host: intranet.corp.example.com\r\n\
X-Original-URL: /internal/portal/reports/q4?dept=engineering&export=summary\r\n\
X-ARR-SSL: 2048|256|CN=Example Corp Issuing CA 01|CN=intranet.corp.example.com\r\n\
X-MS-Client-Principal-Id: 00000000-0000-4000-8000-000000000abc\r\n\
X-MS-Client-Principal-Name: alice@corp.example.com\r\n\
X-Correlation-Id: 00000000-0000-4000-8000-000000000def\r\n\
traceparent: 00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01\r\n\
Authorization: Negotiate YIIFegYGKwYBBQUCoIIFbjCCBWqgMDAuBgkqhkiC9xIBAgIGCSqGSIb3EgECAgYKKwYBBAGCNwICHgYKKwYBBAGCNwICCqKCBTEEggUtYIIFKQYJKoZIhvcSAQICAQBuggUYMIIFFKADAgEFoQMCAQ6iBwMFACAAAACjggQwYYIELDCBBCigAwIBBaENGwtDT1JQLkVYQU1QTEWiJTAjoAMCAQKhHDAaGwRIVFRQGxJpbnRyYW5ldC5leGFtcGxlLmNvbaOCBAUwggQBoAMCARehAwIBAKKCA/MEggPvEXAMPLE0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ==\r\n\
Cookie: SSO_SESSION=v2.00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000; FED_AUTH_1=AQAAANCMnd8BFdERjHoAwE/Cl+sBAAAAExampleFederatedAuthChunkOne0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz; FED_AUTH_2=AQAAANCMnd8BFdERjHoAwE/Cl+sBAAAAExampleFederatedAuthChunkTwo0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz; ARRAffinity=8c1a2b3c4d5e6f708192a3b4c5d6e7f88c1a2b3c4d5e6f708192a3b4c5d6e7f8; ARRAffinitySameSite=8c1a2b3c4d5e6f708192a3b4c5d6e7f88c1a2b3c4d5e6f708192a3b4c5d6e7f8; XSRF-TOKEN=00000000-0000-4000-8000-000000000111-00000000-0000-4000-8000-000000000222; AppGatewayAffinity=4a5b6c7d8e9f00112233445566778899; AppGatewayAffinityCORS=4a5b6c7d8e9f00112233445566778899; MSISAuth=ExampleSamlTokenPart0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz; MSISAuth1=ExampleSamlTokenPartTwo0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz; prefs=density:compact,sidebar:open,tz:UTC,currency:USD,lang:en-US; recent_views=r-1001,r-1002,r-1003,r-1004,r-1005,r-1006,r-1007,r-1008; telemetry_opt=1; org_unit=platform-infra-usw2\r\n\r\n";

fn req_batch(c: &mut Criterion) {
    fn bench_req(
        g: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
        name: &str,
        input: &'static [u8],
    ) {
        g.throughput(Throughput::Bytes(input.len() as u64))
            .bench_function(name, |b| {
                let mut msg = Request::default();
                let mut out = [MaybeUninit::<Header>::uninit(); 32];
                b.iter(|| {
                    let consumed = black_box(msg.parse(black_box(input)).unwrap().unwrap());
                    let parsed = black_box(
                        ntex_httparse::parse_headers(black_box(&input[consumed..]), &mut out)
                            .unwrap(),
                    );
                    assert_eq!(parsed.status, HeadersStatus::Complete);
                    assert_eq!(consumed + parsed.consumed, input.len());
                })
            });
    }

    fn bench_resp(
        g: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
        name: &str,
        input: &'static [u8],
    ) {
        g.throughput(Throughput::Bytes(input.len() as u64))
            .bench_function(name, |b| {
                let mut msg = Response::default();
                let mut out = [MaybeUninit::<Header>::uninit(); 32];
                b.iter(|| {
                    let consumed = black_box(msg.parse(black_box(input)).unwrap().unwrap());
                    let parsed = black_box(
                        ntex_httparse::parse_headers(black_box(&input[consumed..]), &mut out)
                            .unwrap(),
                    );
                    assert_eq!(parsed.status, HeadersStatus::Complete);
                    assert_eq!(consumed + parsed.consumed, input.len());
                })
            });
    }

    let mut g = c.benchmark_group("req_batch");
    bench_req(&mut g, "req", REQ);
    bench_req(&mut g, "req_short", REQ_SHORT);
    bench_resp(&mut g, "resp", RESP);
    bench_resp(&mut g, "resp_short", RESP_SHORT);
    bench_req(&mut g, "req_jwt", REQ_JWT);
    bench_req(&mut g, "req_browser_proxy", REQ_BROWSER_PROXY);
    bench_resp(&mut g, "resp_cdn", RESP_CDN);
    bench_req(&mut g, "req_ws_mqtt", REQ_WS_MQTT);
    bench_resp(&mut g, "resp_ws_mqtt", RESP_WS_MQTT);
    bench_req(&mut g, "req_api_min", REQ_API_MIN);
    bench_resp(&mut g, "resp_api_min", RESP_API_MIN);
    bench_req(&mut g, "req_sas_query", REQ_SAS_QUERY);
    bench_req(&mut g, "req_obs_tab", REQ_OBS_TAB);
    bench_req(&mut g, "req_enterprise_sso", REQ_ENTERPRISE_SSO);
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

    let req_hdrs = &REQ[Request::default().parse(REQ).unwrap().unwrap()..];
    let req_short_hdrs = &REQ_SHORT[Request::default().parse(REQ_SHORT).unwrap().unwrap()..];
    let req_jwt_hdrs = &REQ_JWT[Request::default().parse(REQ_JWT).unwrap().unwrap()..];
    let browser_hdrs = &REQ_BROWSER_PROXY[Request::default()
        .parse(REQ_BROWSER_PROXY)
        .unwrap()
        .unwrap()..];
    let cdn_hdrs = &RESP_CDN[Response::default().parse(RESP_CDN).unwrap().unwrap()..];
    let ws_hdrs = &REQ_WS_MQTT[Request::default().parse(REQ_WS_MQTT).unwrap().unwrap()..];
    let obs_tab_hdrs = &REQ_OBS_TAB[Request::default().parse(REQ_OBS_TAB).unwrap().unwrap()..];
    let sso_hdrs = &REQ_ENTERPRISE_SSO[Request::default()
        .parse(REQ_ENTERPRISE_SSO)
        .unwrap()
        .unwrap()..];

    bench_block(c, "req", req_hdrs);
    bench_block(c, "req_short", req_short_hdrs);
    bench_block(c, "short_only", HEADERS_SHORT_ONLY);
    bench_block(c, "req_jwt", req_jwt_hdrs);
    bench_block(c, "req_browser_proxy", browser_hdrs);
    bench_block(c, "resp_cdn", cdn_hdrs);
    bench_block(c, "req_ws_mqtt", ws_hdrs);
    bench_block(c, "req_obs_tab", obs_tab_hdrs);
    bench_block(c, "req_enterprise_sso", sso_hdrs);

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

    const OAUTH_CALLBACK: &[u8] = b"\
GET /oauth2/v2.0/callback/tenant-example-usw2?code=0.AQoA_example_authorization_code_payload_0123456789abcdef&state=session-state-00000000-0000-4000-8000-000000000001&session_state=00000000-0000-4000-8000-000000000002 HTTP/1.1\r\n\
Host: auth.example.com\r\n\
Accept: text/html\r\n\
Connection: keep-alive\r\n\r\n";

    bench_line(c, "root", ROOT);
    bench_line(c, "short_path", SHORT_PATH);
    bench_line(c, "short_query", SHORT_QUERY);
    bench_line(c, "post_short", POST_SHORT);
    bench_line(c, "long_path", REQ);
    bench_line(c, "oauth_callback", OAUTH_CALLBACK);
    bench_line(c, "sas_query", REQ_SAS_QUERY);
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
