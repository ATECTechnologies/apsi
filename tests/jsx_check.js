const fs = require("fs");
const code = fs.readFileSync(process.argv[2], "utf8");
const React = { createElement: (t, p, ...k) => ({t: typeof t === "string" ? t : (t === React.Fragment ? "#frag" : t.name || "fn"), p, k}), Fragment: {} };
const Comp = { Sub: function Sub() {} };
const cond = true;
eval(code + "\nconsole.log(JSON.stringify(App({name: 'Ann', items: [1, 2], extra: 5})))");
