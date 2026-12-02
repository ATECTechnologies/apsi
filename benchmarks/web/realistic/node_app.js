// The same shop API as app.apsi, in Node.js 22 (node:sqlite, node:http): the same routes, data and answers.
const http = require("node:http");
const fs = require("node:fs");
const path = require("node:path");
const { DatabaseSync } = require("node:sqlite");
const db = new DatabaseSync(":memory:");
db.exec("create table item (id integer primary key, name text, category text, price real, stock integer, body text)");
const cats = ["sensor", "motor", "board", "cable", "battery", "camera", "tool", "kit"];
const ins = db.prepare("insert into item (id, name, category, price, stock, body) values (?, ?, ?, ?, ?, ?)");
for (let i = 1; i <= 5000; i++) ins.run(i, `item ${i} ${cats[i % 8]}`, cats[i % 8], (i % 97) + 0.99, i % 50, `Description of item ${i}. `.repeat(8));
db.exec("create index item_cat on item (category)");
const one = db.prepare("select id, name, category, price, stock from item where id = ?");
const search = db.prepare("select id, name, price from item where category = ? and stock > 0 order by price limit 20");
const pageq = db.prepare("select id, name, category, price, body from item where id = ?");
const js = fs.readFileSync(path.join(__dirname, "static", "app.js"));
const send = (res, status, type, body) => { res.writeHead(status, { "Content-Type": type, "Content-Length": Buffer.byteLength(body) }); res.end(body); };
http.createServer((req, res) => {
  const u = new URL(req.url, "http://x");
  let m;
  if ((m = u.pathname.match(/^\/api\/item\/(\d+)$/))) {
    const r = one.get(Number(m[1]));
    return r ? send(res, 200, "application/json", JSON.stringify(r)) : send(res, 404, "text/plain", "no such item");
  }
  if (u.pathname === "/api/search") {
    const cat = u.searchParams.get("cat") || "sensor";
    const rows = search.all(cat);
    return send(res, 200, "application/json", JSON.stringify({ category: cat, count: rows.length, items: rows }));
  }
  if ((m = u.pathname.match(/^\/page\/(\d+)$/))) {
    const it = pageq.get(Number(m[1]));
    if (!it) return send(res, 404, "text/plain", "no such item");
    const parts = [`<!doctype html><html><head><title>${it.name}</title></head><body><h1>${it.name}</h1>`, `<p class="price">${it.price}</p><p>${it.body}</p><ul>`];
    for (let k = 0; k < 20; k++) parts.push(`<li><a href="/page/${(it.id + k) % 5000 + 1}">related ${k}</a></li>`);
    parts.push("</ul></body></html>");
    return send(res, 200, "text/html", parts.join(""));
  }
  if (u.pathname === "/static/app.js") return send(res, 200, "text/javascript", js);
  send(res, 404, "text/plain", "not found");
}).listen(58192);
