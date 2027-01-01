# Writing servers with Apsi (`use web`)

```apsi
use web
let app = server(name="my-api")

@app.get("/hello/{name}")
fn hello(req) = {"message": "Hello " + req.params["name"]}

@app.post("/energy")
fn energy(req):
    let b = req.json()                         # {"mass": {"value": 2, "unit": "kg"}, ...}
    return {"energy": 0.5 * b["mass"] * b["speed"] ** 2}   # units are checked on every request

app.run(host="0.0.0.0", port=8080)            # run with --allow-net
```

## Architecture

| Part | How it works |
|---|---|
| Accepting connections | one asyncio event loop holds tens of thousands of keep-alive clients with little memory |
| Processing | handlers run on a worker thread pool (`workers=`), so numpy/AI work runs truly in parallel and never blocks accepting requests. A route that proves fast (under 0.5 ms, measured by CPU time so a busy server does not mislead it) runs directly on the event loop, without a thread hand-off; a route that is slow or blocks on I/O stays on the workers |
| Several cores | `app.run(processes="auto")` (one per CPU) or `processes=N` forks processes on the same port (SO_REUSEPORT, Linux and macOS) and the kernel spreads connections between them. Each process has its own memory: keep shared state in a database or `memory.store()` |
| Event loop | uvloop (libuv) when it is installed — `pip install "apsi[web]"` or `pip install uvloop` — otherwise asyncio's loop; `APSI_UVLOOP=0` turns uvloop off. The start-up line names the loop in use |
| Per-request cost | request ids from a counter (no system call), the security headers merged in one step, routes without parameters found by a dictionary lookup, the header block validated by one regular expression, one timer per connection instead of one per request, and fast routes timed by the wall clock only |
| Shutdown | on SIGINT/SIGTERM the server stops accepting new connections and lets running requests finish (graceful shutdown) |

**Measured — a synthetic benchmark** (a route that returns a fixed 25-byte JSON object, keep-alive, the Go load
generator in `benchmarks/web` on the same machine):

| AMD EPYC 7763 GitHub Actions runner (4 vCPU), best of 3 rounds | 64 connections | 256 connections |
|---|---:|---:|
| Apsi, 1 process | 14,008–14,978 req/s | 13,671–14,830 req/s |
| Apsi, 1 process, uvloop | 15,493–16,863 req/s | 14,958–15,392 req/s |
| Apsi, `processes="auto"` | **41,718–42,085 req/s** | **44,042–44,269 req/s** |
| Node.js 22 bare `http` (1 process) | 19,872–22,198 req/s | 22,862–25,155 req/s |

Per process, the work per request went down by about 16 % in this release (measured on a 2-core VM). With one process
per core Apsi answers about 1.8× the requests of a single Node.js process; one Apsi process answers about two thirds
of Node's (Node.js itself needs its `cluster` module to use more than one core). With 1,000 open connections no
request fails (15,454 req/s); while 64 connections keep a blocking 10 ms route busy, a fast route on the same process
still answers 9,888 requests/s with a p99 of 7.9 ms (the slow route runs on worker threads, the fast one on the event
loop).

**What these numbers are and are not.** This is a synthetic test of the server's fixed cost per request: no database,
no request body to parse, no TLS, no real network (loopback), and the load generator shares the cores with the
server. It shows how much work the server itself adds. It does not predict a real application, where a request
usually spends milliseconds in the database, in other services or in the handler's own work; there, the per-request
overhead measured here (tens of microseconds) is a small part of the total, and the worker threads (which run
handlers in parallel) and `processes="auto"` matter more. Measure your own routes with `tools/loadtest.py` or
`benchmarks/web/`.

```bash
python tools/loadtest.py http://127.0.0.1:8080/health --requests 20000 --concurrency 500
```

### Many connections and long uptime (the native server)

Measured on the 2-vCPU Linux VM with `tests/servers/load_server.apsi` (a JSON route and a WebSocket echo) built with
`apsi build --native`, the load generators on the same machine (`tools/c10k.py`, `tools/soak.py`):

| test | result |
|---|---|
| 10,000 concurrent keep-alive connections, 20 requests each | all 10,000 open, 200,000 of 200,000 answered, 0 errors, 34,325 req/s (p50 263 ms, p99 355 ms: the 10,000 clients wait their turn on 2 cores) |
| 1,000 concurrent WebSockets, 50 messages each | all open, 50,000 of 50,000 echoed, 0 errors, 52,322 messages/s (p50 17 ms, p99 29 ms) |
| soak: 64 keep-alive + 16 churning connections + 16 WebSockets, 8 minutes | 18,022,674 answered, 0 errors, server memory 98.5 MB from the first minute to the last (+0.0 %) |

The 24-hour soak was not run here: `python tests/run_all.py --only servers` with `APSI_SOAK_MINUTES=1440` runs it
(10 minutes by default). Each connection keeps its input buffer only while a request is arriving (an idle keep-alive
connection holds none), and the server raises its open-file limit to `max_connections` (10,000) on start where the
system allows it.

### Latency against Node.js (the native server)

`benchmarks/web/realistic` (a shop API: SQLite lookups, a search over 5,000 rows, an HTML page, a static file),
built with `apsi build --native` and run against the same API in Node.js 22 (`node:http`, `node:sqlite`) on the same
2-vCPU VM, the two runs back to back, 32 connections at 3,000 requests/s for 6 s, four rounds:

| | p50 | p90 | p99 |
|---|---|---|---|
| Apsi, one process | 0.71–0.78 ms | 1.46–1.67 ms | 2.5–4.0 ms |
| Node.js 22 | 0.71–0.76 ms | 1.43–1.55 ms | 2.2–3.6 ms |
| Apsi before the changes of December 2026 | 0.77–0.85 ms | 1.65–2.00 ms | 4.2–8.4 ms |

The search route alone at 1,000 requests/s: Apsi p99 3.2–3.3 ms, Node.js 2.6–3.5 ms (before: 5.3–6.1 ms). The VM
has pauses of 20 ms and more now and then, which land in either server's p99.9. What changed: the answer is sent in
the same round of the event loop (not one poll later), connection buffers are reused, the default security headers
are added in C, SQLite statements are reused in place without a copy, `Result.dicts()` and JSON are made in C, and
route matching reads each part from its fixed place.

### Overload and abusive clients

- `app.run(..., shed_after=0.5, max_per_client=1000)`. `shed_after` (seconds): when one round of the event loop has run longer than this, the requests still
  waiting in it are answered at once with `503` and `Retry-After: 1`, so the server keeps answering quickly instead
  of answering everyone late.
- `max_per_client` (default 1,000): the connections one address may hold; loopback is exempt. Past it a new
  connection is refused.

## Security (on by default)

| Threat | Protection |
|---|---|
| Slowloris (slow headers) | `header_timeout` (10 s), `body_timeout` (30 s), `keepalive_timeout` (15 s) |
| Oversized body/headers | `max_body` (1 MB) → 413; headers over 16 KB or over 100 lines → 431 |
| Request smuggling | duplicate `Content-Length` or `Transfer-Encoding`, both together, codings other than chunked, and obs-fold headers are rejected; chunked bodies are decoded and counted against `max_body` |
| Header injection | headers containing line breaks are dropped |
| Brute force / DoS | `app.rate_limit(rate, per, burst)` — a token bucket per IP → 429 with `Retry-After`; connection limit (`max_connections`) |
| Stuck handlers | `handler_timeout` → 504 |
| Path traversal | `app.static()` checks the real path, so nothing outside the folder can be served (including `%2e%2e`) |
| HTTP/2 floods (own runtime) | Each connection is limited per second: 1,000 control frames (SETTINGS, PING, PRIORITY, WINDOW_UPDATE: CVE-2019-9512/9515), 200 stream resets ("rapid reset", CVE-2023-44487) and 1,000 empty frames (CVE-2019-9518). Answers the client does not read are capped at 8 MB. Past any limit the server sends GOAWAY with ENHANCE_YOUR_CALM and closes that connection only. A WINDOW_UPDATE past 2^31-1 is a flow-control error. `tests/test_native_aot.py` sends PING floods and rapid resets |
| Weak TLS (own runtime) | TLS 1.2 at the least (`APSI_TLS_MIN=1.3` for 1.3 only), no TLS compression, no renegotiation; with TLS 1.2 the server picks ECDHE with AES-GCM or ChaCha20-Poly1305 in its own order |
| Information leaks | clients never see a stack trace (only a `request id`); details go to the server log |
| Clickjacking / MIME sniffing | `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, CSP, `Referrer-Policy`, `Permissions-Policy`, HSTS with TLS |
| Authentication | `jwt_sign` / `jwt_verify` (HS256, `alg=none` refused, `exp`/`nbf` checked), `require_jwt`, `require_api_key` (constant-time compare) |
| Passwords | `use crypto` → `password_hash` (scrypt, or PBKDF2 with 600k rounds) |
| TLS | `app.run(tls_cert="cert.pem", tls_key="key.pem")` — TLS 1.2 or newer |
| HTTP/2 | native programs: over TLS when the client offers it (ALPN `h2`; curl and browsers do), and in cleartext with prior knowledge (h2c). Up to 100 streams at once, flow control both ways, header blocks to 64 KB, a malformed frame ends only its own connection. The handlers are the same; WebSocket stays on HTTP/1.1. `APSI_NO_HTTP2=1` offers HTTP/1.1 only. Under `apsi run --python` HTTP/2 comes from the `h2` package when it is installed (`pip install h2`; the Windows installer adds it), else HTTP/1.1 |
| TLS on Windows | native programs use OpenSSL's DLLs when the machine has them (Git for Windows installs `libssl-3-x64.dll`; `APSI_LIBSSL` / `APSI_LIBCRYPTO` can name others); without them, serve HTTP behind Caddy, IIS or a tunnel |
| Program permissions | opening a port needs `--allow-net`; serving files needs the `fs` permission |
| Spoofed visitor address | `app.trust_proxy(...)`: forwarding headers are believed only from the proxies you name |
| Host-header attacks | `app.allowed_hosts("example.com", "*.example.com")` → 421 for any other name |
| Plain http | `app.force_https()` → 308 to https, HSTS on https answers (also behind a proxy) |

Socket-level tests for all of this live in `tests/test_web.py`.

## On the internet: Cloudflare, proxies, one call for production

```apsi
use web
let app = server(name="site")
app.get("/", fn(req) => {"hello": req.client})
app.production(domain="example.com", cloudflare=true)
app.run(port=8080)
```

`app.production(domain, cloudflare, rate, per, compress)` turns on, in one call: security headers, a rate limit
per visitor (50 requests/s, bursts of 100, unless you set one), gzip, `/health` and `/ready`, with a domain only
that domain (and `www.`) plus localhost, and https enforced. `cloudflare=true` believes Cloudflare's published
address ranges (`CF-Connecting-IP`) and a tunnel on this machine (`X-Forwarded-For` from 127.0.0.1), so rate
limits and logs see each visitor and `req.scheme` says `"https"`.

`app.production()` with no domain takes it from `APSI_DOMAIN`, and `app.run()` with no port listens on `PORT`
(else 8080), so one program runs unchanged on a laptop, in a container and behind a platform that sets them.
Both work the same in native programs (`apsi run`, `apsi build --native`) and on the Python host.

**Measuring it: `apsi loadtest`.**

```
apsi loadtest http://127.0.0.1:8080/ -c 64 -d 10        # 64 keep-alive connections for 10 seconds
apsi loadtest http://127.0.0.1:8080/api -m POST -b '{"a": 1}' -H "Content-Type: application/json" --json
```

It prints requests per second, MB/s, answers by status, errors by kind, mean / stdev / min / max and p50, p75,
p90, p95, p99, p99.9 and p99.99 of the latency, and a histogram on a doubling scale. Measured here (2-core cloud VM,
the server and the load on the same machine, 32 connections, one load process, `{"ok": true}` from a native
server): 99,531 requests/s, p50 0.256 ms, p99 1.081 ms, p99.9 1.704 ms, max 3.440 ms.

**Without opening a port: Cloudflare Tunnel.** `apsi tunnel` runs Cloudflare's `cloudflared`
(`winget install --id Cloudflare.cloudflared` on Windows, `brew install cloudflared` on macOS):

```
apsi tunnel server.apsi --port 8080                 # starts the program and gives a https://….trycloudflare.com address
apsi tunnel --port 8080                             # a server that is already running
apsi tunnel server.apsi --name my-site --setup      # the one-time steps for your own domain (a named tunnel)
apsi tunnel server.apsi --name my-site              # then: your domain -> this machine, no open port, no public IP
```

**The pieces on their own:** `app.trust_proxy("cloudflare", "local", "10.0.0.0/8")`,
`app.allowed_hosts("example.com", "*.example.com")`, `app.force_https(hsts=true)`. A request whose TCP peer is not
a trusted proxy keeps its real address: nobody can pick their own `req.client` by sending headers.
`req.peer` is the TCP peer, `req.client` the visitor, `req.scheme` `"http"`/`"https"`, `req.host` the host name,
`req.url` the full address.

## A database admin page: `use admin`

```apsi
use web
use db
use admin
let app = server(name="shop")
let data = db.sqlite("shop.db")
admin.mount(app, data, token=env.get("ADMIN_TOKEN"))   # /admin: tables, rows, search, add, edit, delete
app.run()
```

`admin.mount(app, database, token=none, prefix="/admin", tables=none, page_size=50, read_only=false)` adds one
page (no files, no CDN) and its JSON API under the prefix. With a token a request needs it: the login form sets a
cookie (HttpOnly, SameSite=Strict) or send `Authorization: Bearer TOKEN`; without one the page answers only this
machine (127.0.0.1, ::1). Table and column names are checked against the database's own list and values go as
parameters, so nothing a visitor types becomes SQL. It runs the same in native programs and on the Python host.

## API

```apsi
let app = server(name="api", max_body=1048576, workers=64, max_connections=10000, log=true,
                 handler_timeout=60[s], header_timeout=10[s], body_timeout=30[s],
                 keepalive_timeout=15[s], security_headers=true)

app.get(path, handler)  /  @app.get(path)          # also post, put, patch, delete, route(method, path)
app.before(fn(req) => none | response)             # middleware before the handler
app.after(fn(req, resp) => ...)                    # middleware after the handler
app.rate_limit(100, per=1[s], burst=200)
app.cors(["https://example.com"])                  # or "*"
app.static("/assets", "public")
app.spa("dist")          # a React / JSX / Vue / Svelte build: its files, and index.html for the app's own
                         # routes (a GET that is no file and has no extension); your API routes still come first
app.health()            # GET /health: status, name, uptime
app.ready()             # GET /ready: 200 while serving, 503 once app.stop() was called (load balancers drain it)
app.expose_metrics()    # GET /metrics: requests, errors, status codes, p50/p90/p99, req/s
app.production(domain="example.com", cloudflare=true)   # everything a public server needs (above)
app.trust_proxy("cloudflare", "local")             # visitor address and https from these proxies only
app.allowed_hosts("example.com", "*.example.com")  # other Host names -> 421
app.force_https()                                  # http -> 308 https, HSTS
app.compress(min_size=1024, level=5)               # gzip text / HTML / JSON / JS / CSS / XML / SVG for clients
                                                   # that accept it (smaller bodies and images are sent as they are)
let api = app.group("/api/v1")                     # routes under a prefix: @api.get("/users/{id:int}")
let admin = api.group("admin")                     #   -> /api/v1/users/{id}; groups nest (/api/v1/admin/...)
app.stats()             # the same numbers inside your program
app.handle("GET", "/path", body, headers)          # call a route directly without the network (for tests)
app.run(host, port, tls_cert, tls_key, processes, workers)
app.run_background(port=0)                         # run on a separate thread; returns record(port, url, stop)
```

**Path patterns:** `/users/{id:int}`, `/files/{rest:path}`, `/x/{v:float}`, `/name/{s}`

**Request:** `req.method`, `req.path`, `req.params`, `req.query`, `req.headers`, `req.header(name)`,
`req.body` (bytes), `req.text`, `req.json()`, `req.client`, `req.peer`, `req.scheme`, `req.host`, `req.url`, `req.id`,
`req.user` (set by `require_jwt`)

**Handler return values:** dict / list / tensor / quantity → JSON; `Str` → text;
`response(body, status, headers, type)`; `redirect(url)`; `abort(status, message)` to stop with an error; `none` → 204

**Errors:** a UnitError/ShapeError/TypeError caused by the client's data → 400; any other error → 500

## WebSocket

```apsi
use web
let app = web.server()

@app.websocket("/echo")
fn echo(ws, msg):                      # message mode: called once per message; no thread waits per connection,
    ws.send(msg)                       # so tens of thousands of idle connections cost almost nothing

@app.websocket("/chat", origins=["https://example.com"], max_message=1_000_000, ping=20)
fn chat(ws):                           # session mode: one conversation per connection
    ws.join("lobby")
    for msg in ws:                     # ends when the client closes
        app.room("lobby").send({"from": ws.id, "text": msg})    # dicts and lists are sent as JSON

app.run(port=8080)
```

* `app.websocket(path, handler, origins=, max_message=, ping=, on_open=, on_close=, subprotocols=)` — the handler
  takes `(ws, msg)` for message mode or `(ws)` for session mode.
* `ws.send(text | bytes | dict | list)`, `ws.receive(timeout=)`, `ws.close(code, reason)`, `ws.join(room)`,
  `ws.leave(room)`, `ws.receive_json()`, `ws.id`, `ws.request` (the upgrade request: path, headers, query).
* `app.room(name).send(msg, exclude=ws)` broadcasts to every member; `len(app.room(name))` counts them.
* Messages of one connection are handled in order; slow receivers get back-pressure instead of unbounded buffers.
* RFC 6455 in full: text and binary, fragmentation, ping/pong keep-alive (dead peers are dropped), the closing
  handshake, UTF-8 checking of text, client masking enforced, a size limit per message (16 MB by default) and Origin
  checking.

Client (needs `--allow-net` for the host):

```apsi
let c = web.websocket_connect("ws://localhost:8080/echo")
c.send("hi")
print(c.receive())
c.close()
```

Measured on an AMD EPYC 7763 GitHub Actions runner (4 vCPU) with a Node.js 22 client: a round trip takes 225 µs; a burst of 20,000 messages is
echoed at 50,591 messages/s, in order; 1,000 concurrent connections all answered. Reproduce with
`benchmarks/websocket/`.

## A front-end with an Apsi API: `apsi web`

One command serves any front-end folder and an Apsi program's functions on the same port (no CORS, no second
server):

```
apsi web site/                        # site/index.html at http://127.0.0.1:5173
apsi web dist/ --spa --api app.apsi   # a React / Vite / Vue build + app.apsi's functions at /api/<name>
apsi web site/ --reload               # the page reloads itself when a file changes
```

- **A built app** (Vite, Next export, Create React App, Angular, Svelte): point it at the build folder with `--spa`:
  a path that is not a file (`/users/7`) gets `index.html`, so client-side routes work on reload.
- **JSX without a build step**: `<script type="text/babel" src="app.jsx">` in `index.html` (Babel standalone in
  the page turns it into JavaScript); `.jsx`, `.tsx`, `.mjs` and `.ts` files are served as JavaScript.
- **Calling Apsi from the page**: `fetch("/api/total", {method: "POST", body: JSON.stringify({args: [2, 3]})})`
  answers `{"result": 5}`; `GET /api` lists the functions. Errors come back as `{"error": ..., "kind": ...}` with
  status 400 (a wrong type is refused by the function's annotations).
- The API program runs with the permissions given on the command line (`--allow-net`, `--allow-read` ...); no path
  leaves the folder; request bodies are limited to 1 MB.

For production behind a domain, the full server (`use web`, below) adds TLS, rate limits and the native event loop.

## Talking to Next.js / JavaScript / Java

See [`INTEROP.md`](INTEROP.md). Values with units always travel as `{"value": 9.0, "unit": "J"}`.

## Worked example: a notes API with login, checks and tests

A complete small service: passwords stored as hashes, a token on login, every notes route protected in one place,
input checked, and tests that call the routes without opening a port.

```apsi
# a small notes API: login, per-user data, validation, tests without the network
use web
use env
use crypto

let SECRET = env.get("JWT_SECRET", "dev-only-change-me")
let app = server(name="notes")
app.rate_limit(20, per=1[s], burst=40)
app.health()
let api = app.group("/api")
let users = {"ann": password_hash("pw-ann")}            # in a real service: hashes from a database
var notes = {}                                         # user -> list of notes

@api.post("/login")
fn login(req):
    let b = req.json()
    if b["user"] not in users or not password_verify(b["password"], users[b["user"]]):
        abort(401, "wrong user or password")
    return {"token": jwt_sign({"sub": b["user"]}, SECRET, expires_in=1[h])}

let auth = require_jwt(SECRET)
app.before(fn(req) => auth(req) if req.path.startswith("/api/notes") else none)   # every notes route needs a token

@api.post("/notes")
fn add_note(req):
    let text = req.json().get("text", "")
    if len(text) == 0 or len(text) > 500:
        abort(400, "text must be 1 to 500 characters")
    let mine = notes.get(req.user["sub"], [])
    mine.append(text)
    notes[req.user["sub"]] = mine
    return response({"id": len(mine)}, status=201)

@api.get("/notes")
fn list_notes(req):
    return {"notes": notes.get(req.user["sub"], [])}

test "notes are private and checked":
    let t = app.handle("POST", "/api/login", {"user": "ann", "password": "pw-ann"}).body["token"]
    let h = {"Authorization": "Bearer " + t}
    assert app.handle("POST", "/api/notes", {"text": "buy milk"}, h).status == 201
    assert app.handle("GET", "/api/notes", none, h).body["notes"] == ["buy milk"]
    assert app.handle("GET", "/api/notes").status == 401
    assert app.handle("POST", "/api/notes", {"text": ""}, h).status == 400
    assert app.handle("POST", "/api/login", {"user": "ann", "password": "x"}).status == 401

if not testing():
    app.run(host="127.0.0.1", port=8080)
```

```bash
apsi test notes.apsi                         # 1 passed — no network needed
apsi run notes.apsi --allow-net              # then, from another terminal:
curl -X POST localhost:8080/api/login -d '{"user":"ann","password":"pw-ann"}'          # {"token": "..."}
curl -X POST localhost:8080/api/notes -H "Authorization: Bearer TOKEN" -d '{"text":"buy milk"}'   # {"id":1}
curl localhost:8080/api/notes -H "Authorization: Bearer TOKEN"                        # {"notes":["buy milk"]}
curl localhost:8080/api/notes                                                          # 401
```

* `password_hash` (from `use crypto`) stores a salted scrypt hash; `password_verify` compares in constant time.
* `app.before(...)` runs before every route; returning `none` lets the request through, `require_jwt` answers
  401 itself and sets `req.user` from the token.
* `abort(400, ...)` ends a request with a clear message. An unexpected error becomes a 500 whose body names only
  the request id; the details go to the server's log.
* `app.handle(...)` runs the full request path (middleware, rate limit, JSON) in-process, so `apsi test` checks
  the same behaviour a client gets.
* `if not testing():` keeps `apsi test` from starting the server. For a public server add
  `app.production(domain="example.com", cloudflare=true)` (security headers, HTTPS, proxies, limits).
