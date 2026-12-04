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

## Measured (2-vCPU Linux VM, December 2026)

`python run.py --rounds 3 --pause 10 --secs 8`, every server on the same VM as the load generator, medians of three
rounds (raw numbers: `results_vm.json`). Apsi built with its own runtime (`apsi build --native`); Node.js one process.

| server | 64 conns, full load | 256 conns, full load | p99 at 3,000 req/s |
|---|---|---|---|
| Apsi, one process | 15,040 req/s (p99 8.2 ms) | 13,831 req/s (p99 33.8 ms) | 4.9 ms |
| Apsi, one process per core | 21,221 req/s (p99 7.7 ms) | 23,920 req/s (p99 24.4 ms) | 4.0 ms |
| Apsi on the Python host | 7,926 req/s (p99 22.3 ms) | 7,580 req/s (p99 87.6 ms) | 4.0 ms |
| Node.js | 14,234 req/s (p99 10.2 ms) | 12,499 req/s (p99 39.2 ms) | 3.4 ms |

0 errors everywhere. The owner's machine has not run this yet.
