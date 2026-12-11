# Game networking: `use netgame`

Real-time online games over UDP, the same in `apsi run` and in compiled programs (one C implementation,
`apsi/aot/rt/apsi_netgame.c`).

```
use netgame

# the server
let server = netgame.host(7777, max_players=32, key="a secret both sides know", game="my game")
while running:
    for ev in server.update():
        if ev[0] == "connect":
            print("player", ev[1], "joined")
        elif ev[0] == "message":
            let (_, player, data, reliable) = ev
            ...
    server.broadcast(state_bytes, reliable=false)

# a client
let client = netgame.connect("game.example.org", 7777, key="a secret both sides know", game="my game")
for ev in client.update():
    ...
client.send(0, input_bytes, reliable=false)       # peer 0 is the server
client.send(0, b"chat: hello", reliable=true)
```

## What it does

- **Connecting**: a hybrid key exchange, X25519 and ML-KEM-512 together, so the keys stay secret while either
  holds (also against a future quantum computer), mixed with `key=` when given: then nobody without the key can
  pose as the server or join. Without `key=` the traffic is still encrypted, but a man in the middle is possible.
  The server answers a client only after the client proves it receives at its address (a cookie), and the first
  packet is padded so the server never answers with more bytes than it got (no amplification attacks).
- **Every packet** after that is sealed with ChaCha20-Poly1305 (a key per direction, a 64-bit counter as nonce);
  forged, altered and replayed packets are dropped. `game=` keeps other games' packets out.
- **Unreliable messages** (`reliable=false`): for state the next update replaces (positions, inputs); at most
  1080 bytes each, gathered into as few packets as fit.
- **Reliable messages** (`reliable=true`): arrive once, in order, of any size (split into pieces and joined);
  acknowledged by a window of 32 packets in every packet header, sent again after 1.25 round trips without an
  acknowledgement. Measured in tests/test_netgame.py: 50 messages and one of 76 800 bytes arrive complete and in
  order with 30 % and 50 % of the packets lost.
- **Deltas**: `netgame.delta(base, current)` is `current` as its difference to a state the other side already
  has; `netgame.undelta(base, d)` gives it back. A 10 000-byte state with 3 bytes changed becomes 13 bytes.
- `endpoint.stats(peer)`: round-trip time (ms), packet loss, bytes sent and received; `players()`,
  `connected(peer)`, `kick(peer)`, `port()` (a server given port 0 gets a free one), `close()`.
- A peer silent for 10 s is disconnected; when nothing else is sent, a packet goes every 100 ms (keep-alive and
  acknowledgements), and packets that arrived are acknowledged on the next `update()`.
- The network permission applies: `--allow-net` (or `--allow-net=host`), as for any other connection.
- `APSI_NETGAME_DROP=0.3` drops that share of the packets sent, to try a game on a bad connection.

## Not yet

Fragmenting unreliable messages, bandwidth limits per player, NAT traversal (players behind two home routers
connecting directly), a lobby / matchmaking service. Measured only over the loopback so far.
