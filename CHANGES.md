# Changes

## [2.5.0] - 2026-12-17 (Unreleased)

* Remove loop-carried bit-scan dependencies in SSE2, AVX2, and NEON vectored
  scanners, unify NEON matchers on `nibble_mask` and `TOKEN_NIBBLES`, collapse
  ASCII URI range checks to 2 vector ops (with 1 mask extraction per 16-byte
  block on NEON), add a 16-byte SWAR prefix fast path to NEON header-name
  matching, and switch the SWAR URI matcher to `from_le_bytes` + bit-scanning
  (fixing big-endian cross-lane borrow false positives)

* Lower x86 16-byte SIMD scanners from SSE4.2 to SSE2 (SSSE3 for vectorized
  header names), enabling SSE2 in `no_std` x86_64 builds, keeping runtime AVX2
  dispatch active on `x86-64-v2` / `+sse4.2` `std` builds, and using 16-byte
  SSE2 steps for 16–31 byte URI and header-value inputs on AVX2 CPUs

* Fix subtraction underflow panic and incomplete `Header`/`State` validation in
  `Header::parse_with_state` and `parse_headers_with_state` on crafted `State`
  inputs

* Add `parse_headers` and `parse_headers_with_state` (with `ParsedHeaders` and
  `HeadersStatus`) to parse a block of HTTP headers in one call, keeping
  hybrid SIMD/SWAR header matching across the entire block

## [2.4.2] - 2026-11-15

* `parse_chunk_size` rejects chunk extensions that do not match the RFC 9112
  section 7.1.1 grammar, such as a bare `;` or a non-token name

* `parse_chunk_size` rejects whitespace before the CRLF of a chunk size line,
  such as `5 \r\n`; whitespace is accepted only before `;` and around `=`
  (RFC 9112 section 7.1)

## [2.4.1] - 2026-11-15

* Parse a higher HTTP/1.x minor version, `HTTP/1.2` to `HTTP/1.9`, as HTTP/1.1
  instead of rejecting it (RFC 9110 section 2.5)

## [2.4.0] - 2026-11-12

* Add `Request::path_ascii`, set when the request target is pure ASCII, so
  callers can skip UTF-8 validation of the target

* Add `Request::query`, the position of the first `?` of the request target,
  found by the same SIMD scan as the target

## [2.3.0] - 2026-10-20

* Use constant-stride AVX2 loops for request targets, header names and values

* Keep response reason scanning vectorized after early obs-text, optimize
  the ASCII-check tail, and avoid SIMD handoffs at scalar-prefix delimiters

* On runtime-dispatched AVX2, scan short header values directly with SWAR

* Empty response reason phrases consistently use `0..0`, including when
  spaces follow the status code

* Disable `simdutf8`'s default features and forward the `std` feature so
  `no_std` builds do not require the standard library

* The benchmark-only `parse_uri` completes at the delimiter space and
  validates UTF-8 even when no bytes follow it; URI benchmarks require a
  complete result

## [2.2.0] - 2026-09-28

* Header names longer than 16 bytes are matched with SSE4.2 or AVX2 on x86

* Response reason phrases longer than 8 bytes are matched with SIMD

* `Request::parse_with_state` is fully resumable: every part of the request
  line, including the method and leading empty lines, continues where the
  previous `Partial` result stopped instead of being rescanned

* Add `Response::parse_with_state`, a resumable status line parser.
  `Request::parse` and `Response::parse` are kept for compatibility

* Multiple spaces between the method and the path are accepted for every
  method, not only `GET` and `POST`

* A bare CR before the request or status line is rejected when the input is
  split right after it

* `parse_chunk_size` rejects control characters other than HTAB in chunk
  extensions. Previously any octet was accepted, so a bare LF inside an
  extension could be treated as the line end by other parsers (request
  smuggling)

* Header parsing resumed after a `Partial` result that ended right after a
  `\r` no longer accepts a bare CR (e.g. `X: a\rb\r\n` split after the `\r`
  produced the value `"a\rb"`)

* `Request::parse_with_state` no longer fails with `Error::Token` when the
  input is split right after the space following the request path

* `parse_chunk_size` rejects a chunk size line without digits (e.g. `\r\n` or
  `;ext\r\n`), which was accepted as the last chunk

* `Request::parse_with_state` and `Header::parse_with_state` return an error
  for an invalid `State` instead of panicking or returning stale positions

* `Response::parse` no longer skips empty lines between the version and the
  status code (e.g. `HTTP/1.1\r\n 200 OK`)

* `HeaderParsed::Eof` holds the position in the buffer, like
  `HeaderParsed::Header`, instead of the length of the final empty line. This
  only differs when `State` is not reset between headers

* Rewrite API docs and README for the fork's API; hide the benchmark-only
  `parse_method` and `parse_uri` from docs
