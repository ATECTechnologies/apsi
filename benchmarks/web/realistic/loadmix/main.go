// loadmix: an HTTP/1.1 keep-alive load generator for a realistic mix of requests.
//
//	loadmix ADDR SPEC CONNS SECONDS [RATE]
//
// SPEC is a weighted list "60:/api/item/{n},20:/api/search?cat={cat},15:/page/{n},5:/static/app.js": every request
// picks a path by weight; {n} becomes a random item 1..5000 and {cat} a random category. Without RATE every
// connection sends the next request as soon as the answer arrives (full load). With RATE (requests a second for all
// connections together) requests are sent on a fixed schedule and the latency is counted from the time a request
// was due, not from when it was sent, so a slow server cannot hide its queue (no coordinated omission).
package main

import (
	"bufio"
	"fmt"
	"math/rand"
	"net"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

type route struct {
	weight int
	path   string
}

var cats = []string{"sensor", "motor", "board", "cable", "battery", "camera", "tool", "kit"}

func main() {
	if len(os.Args) < 5 {
		fmt.Println("loadmix ADDR SPEC CONNS SECONDS [RATE]")
		os.Exit(2)
	}
	addr, spec := os.Args[1], os.Args[2]
	conns, _ := strconv.Atoi(os.Args[3])
	secs, _ := strconv.Atoi(os.Args[4])
	rate := 0.0
	if len(os.Args) > 5 {
		rate, _ = strconv.ParseFloat(os.Args[5], 64)
	}
	var routes []route
	total := 0
	for _, part := range strings.Split(spec, ",") {
		kv := strings.SplitN(part, ":", 2)
		w, _ := strconv.Atoi(kv[0])
		routes = append(routes, route{w, kv[1]})
		total += w
	}
	var count, errs, bad, bytes int64
	var lat []int64
	var mu sync.Mutex
	start := time.Now()
	deadline := start.Add(time.Duration(secs) * time.Second)
	var wg sync.WaitGroup
	for i := 0; i < conns; i++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			rng := rand.New(rand.NewSource(int64(id) + 1))
			c, err := net.Dial("tcp", addr)
			if err != nil {
				atomic.AddInt64(&errs, 1)
				return
			}
			defer c.Close()
			r := bufio.NewReaderSize(c, 1<<16)
			local := make([]int64, 0, 1<<16)
			var interval time.Duration
			next := start
			if rate > 0 {
				interval = time.Duration(float64(time.Second) * float64(conns) / rate)
				next = start.Add(time.Duration(rng.Int63n(int64(interval) + 1)))
			}
			for {
				due := time.Now()
				if rate > 0 {
					if next.After(deadline) {
						break
					}
					if d := time.Until(next); d > 0 {
						time.Sleep(d)
					}
					due = next
					next = next.Add(interval)
				} else if due.After(deadline) {
					break
				}
				pick := rng.Intn(total)
				p := routes[0].path
				for _, rt := range routes {
					if pick < rt.weight {
						p = rt.path
						break
					}
					pick -= rt.weight
				}
				p = strings.ReplaceAll(p, "{n}", strconv.Itoa(1+rng.Intn(5000)))
				p = strings.ReplaceAll(p, "{cat}", cats[rng.Intn(len(cats))])
				if _, err := c.Write([]byte("GET " + p + " HTTP/1.1\r\nHost: x\r\nAccept-Encoding: identity\r\n\r\n")); err != nil {
					atomic.AddInt64(&errs, 1)
					return
				}
				n, status := -1, 0
				for {
					line, err := r.ReadString('\n')
					if err != nil {
						atomic.AddInt64(&errs, 1)
						return
					}
					if status == 0 && strings.HasPrefix(line, "HTTP/1.") && len(line) >= 12 {
						status, _ = strconv.Atoi(line[9:12])
					}
					if ll := strings.ToLower(line); strings.HasPrefix(ll, "content-length:") {
						n, _ = strconv.Atoi(strings.TrimSpace(line[15:]))
					}
					if line == "\r\n" {
						break
					}
				}
				if n < 0 {
					atomic.AddInt64(&errs, 1)
					return
				}
				buf := make([]byte, n)
				got := 0
				for got < n {
					m, err := r.Read(buf[got:])
					got += m
					if err != nil {
						atomic.AddInt64(&errs, 1)
						return
					}
				}
				local = append(local, time.Since(due).Microseconds())
				atomic.AddInt64(&count, 1)
				atomic.AddInt64(&bytes, int64(n))
				if status < 200 || status > 299 {
					atomic.AddInt64(&bad, 1)
				}
			}
			mu.Lock()
			lat = append(lat, local...)
			mu.Unlock()
		}(i)
	}
	wg.Wait()
	el := time.Since(start).Seconds()
	sort.Slice(lat, func(a, b int) bool { return lat[a] < lat[b] })
	q := func(f float64) float64 {
		if len(lat) == 0 {
			return 0
		}
		return float64(lat[int(f*float64(len(lat)-1))]) / 1000
	}
	fmt.Printf("%d req in %.1fs = %.0f req/s, p50 %.2f ms, p90 %.2f ms, p99 %.2f ms, p99.9 %.2f ms, %.1f MB/s, errors %d, non-2xx %d\n",
		count, el, float64(count)/el, q(0.5), q(0.9), q(0.99), q(0.999), float64(bytes)/el/1e6, errs, bad)
}
