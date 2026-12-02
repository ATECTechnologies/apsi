# A realistic web server test

`app.apsi` is a small shop API of the kind people deploy: an item lookup and a search in SQLite (5,000 rows), an
HTML page built from a row, and a 40 KB static script. `node_app.js` is the same server in Node.js 22 (`node:sqlite`,
`node:http`) and gives byte-for-byte the same answers.

```
python benchmarks/web/realistic/run.py --rounds 3 --pause 20
```

Every request comes from one mix: 60 % item lookups, 20 % searches, 15 % pages, 5 % the script.

* **normal load:** 200, 1,000 and 3,000 requests a second on a fixed schedule (32 connections). Latency is counted
  from when a request was due, not from when it was sent, so a server that falls behind cannot hide its queue.
* **full load:** 64 and 256 connections, each sending its next request as soon as the answer arrives.

Each case runs `--rounds` times with `--pause` seconds of rest between rounds; the median round is reported.
The load generator is `loadmix/` (Go).
