# ADR 0004 - Web app and its security model

- Status: accepted
- Date: 2026-12-13

## Context

Phase 5 adds a browser interface for the Mac and for the phone on the home
Wi-Fi. The server can read ID cards, contracts and receipts, so a mistake here
exposes everything BeyondMe knows.

## Decision

1. **FastAPI server plus a single page in plain HTML, CSS and JavaScript.**
   No framework, no build step, no file loaded from the internet. The same
   session builder (`assistant.make_session`) serves the CLI and the web app.
2. **Local by default.** `beyondme serve` listens on 127.0.0.1. Home-network
   access needs `--lan`, and `--lan` needs HTTPS (`--cert/--key`, e.g. from
   mkcert); plain HTTP on the LAN needs the explicit `--allow-http`.
3. **Every API call needs the pairing token** (32 random bytes, stored with mode
   600 in the data folder). The printed link carries it in the URL fragment,
   which is never sent to the server or written to logs; the page exchanges it
   for an HttpOnly, SameSite=Strict cookie (Secure under HTTPS) and removes it
   from the address bar. `--new-token` unpairs all devices.
4. **Host header allow-list** (localhost, and in LAN mode the Mac's address and
   `<name>.local`) against DNS rebinding.
5. **Content Security Policy** `default-src 'self'`, scripts and styles only from
   the server, `frame-ancestors 'none'`; `nosniff`, `no-referrer`.
6. **Model output is escaped before formatting.** The page applies a small
   Markdown subset (bold, code, lists, citations) to already escaped text, so a
   document containing HTML cannot inject script.
7. **Uploads** are limited to 50 MB per file, written to a private temporary
   folder and removed after reading. Stored originals are served only from
   inside the data folder.

## Measurements

168 unit tests (12 for the server: token, cookie flags, host check, headers,
streaming, uploads, deletion options, memories, LAN without HTTPS refused).
A real run against Ollama: unpaired and wrong-host requests refused; a streamed
answer used `days_between` and cited the ID card.

## Open

- The interface has been tested through the API, not yet by hand in Safari
  on an iPhone.
- No rate limiting; the token is the only barrier, which is acceptable on a
  home network with HTTPS.
