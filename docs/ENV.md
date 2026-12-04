# Configuration, secrets and virtual environments

## `.env` files (`use env`)

```apsi
use env
env.load(".env")                         # KEY=value lines
let db_url = env.get("DATABASE_URL")     # the .env file first, then the real environment
let key = env.secret("OPENAI_API_KEY")   # prints as ******; key.reveal() gives the text
let port = env.int("PORT", 8080)
let debug = env.bool("DEBUG", false)     # true/false, 1/0, yes/no, on/off
let hosts = env.list("ALLOWED_HOSTS")    # comma-separated
env.require("DATABASE_URL", "SECRET_KEY")   # one clear error listing everything that is missing
```

The file format is the one python-dotenv and Docker Compose read: `KEY=value`, `export KEY=value`, single and double
quotes, multi-line double-quoted values, `\n` escapes in double quotes, `# comments`, and `${OTHER}` expansion.

`apsi run app.apsi --env-file .env` loads the file before the program starts.

**Permissions:** values from a `.env` file need only `--allow-read` for that file. Reading the process environment
needs `--allow-env` (or `--allow-env=PORT,DEBUG` for named variables). A default (`env.int("PORT", 8080)`) is used
when the permission is missing, so a program still starts.

**Secrets stay secret:** a `Secret` prints and logs as `******`, is left out of error messages, and compares in
constant time. Pass it to `db.postgres(...)`, `web` clients or `crypto` functions directly; call `.reveal()` only
where the text itself is needed.

## Settings files (`use config`)

```apsi
use config
let cfg = config.load("config/default.toml", "config/local.toml?", env="APP", args=true,
                      defaults=record(train=record(lr=3e-4, epochs=10)), required=["data.path"])
print(cfg.train.lr, config.get(cfg, "server.port", 8080))
config.save("runs/42/config.toml", cfg)          # exactly what this run used
```

- **Formats:** `.toml`, `.json`, `.yaml` / `.yml` (with PyYAML), `.ini` / `.cfg`, `.env`. A name ending in `?` is
  optional (a local file only some machines have).
- **Layers:** later files override earlier ones key by key; tables are merged, not replaced. Then the environment
  (`env="APP"`: `APP_SERVER__PORT=9000` sets `server.port`; needs `--allow-env`), then the command line
  (`args=true`: `--set train.lr=0.01` or `train.lr=0.01` after `--`).
- **Checked:** the types of `defaults` are the schema; a file that gives text where a number belongs is an error
  that names the file and the key. `required=[...]` lists keys that must be set.
- **References:** `"${name}-run"` uses another setting, `"${ENV:HOME}"` an environment variable.
- `config.sources(cfg)` says which file, variable or argument set each key; `config.parse(text, "toml")` reads text.

## Python virtual environments

```bash
apsi run app.apsi --venv .venv          # pyimport() uses the packages installed in that venv
```

A venv is used only when `--venv` names it. A program made by `apsi convert` does not need one: the libraries it
imports that are written in Python were converted to Apsi with it (`apsi_packages/` next to the program), so it
runs on Apsi alone. The venv's Python version must match the one Apsi runs on (Apsi says so when it does not).

## Reference (`use env`)

| Function | Returns | Behaviour |
|---|---|---|
| `env.load(path=".env", override=true, export=false)` | names defined | Reads a `.env` file. A missing file is an error. With `override=false`, names already loaded keep their value. With `export=true`, the values are also put into the process environment for child processes. Needs `--allow-read` for the file. |
| `env.get(name, default=none)` | `Str` or default | The loaded `.env` value first, then the process environment. Without a permission to read the environment, returns `default` when one is given and raises a permission error otherwise. |
| `env.has(name)` | `Bool` | Whether the name is set in the loaded files or the environment. |
| `env.require(name, …)` | the values | Raises one error listing **every** missing or empty name, so a deployment shows all problems at once. |
| `env.secret(name, default=none)` | `Secret` or `none` | The value wrapped so it never prints. `.reveal()` returns the text. |
| `env.int(name, default=none)`, `env.float(…)` | number | Converts the value. An empty or missing value gives `default`. A value that is not a number is an error (never silently 0). |
| `env.bool(name, default=false)` | `Bool` | `1`, `true`, `yes`, `on`, `y` (any case) are true; any other set value is false. |
| `env.list(name, sep=",", default=none)` | `List[Str]` | Splits and trims; empty items are dropped. |
| `env.parse(text)` | `Dict` | Parses `.env` text without touching any state — useful in tests. |
| `env.values` | `Dict` | Everything loaded from files so far. |

### File format in detail

```dotenv
# comments start with #
PORT=8080
export DEBUG=true                     # "export " is allowed and ignored
NAME='single quotes: taken literally, no ${EXPANSION}'
GREETING="double quotes: \n becomes a line break"
KEY="-----BEGIN KEY-----
spans several lines
-----END KEY-----"
DATABASE_URL=postgres://${DB_USER}:${DB_PASS}@db/app   # ${NAME} from this file or the environment
EMPTY=
TRAILING=value   # an unquoted value ends before " #"
```

A byte-order mark at the start of the file (common with Windows editors) is ignored.

### Secrets in practice

```apsi
use env
use db
env.load()
let pg = db.postgres(host=env.get("DB_HOST"), user="app", password=env.secret("DB_PASSWORD"))
print(env.secret("DB_PASSWORD"))          # ******
log(f"connecting with {env.secret("DB_PASSWORD")}")   # connecting with ******
```

* Keep `.env` out of version control (add it to `.gitignore`) and commit a `.env.example` with the
  names and harmless values instead.
* On servers, prefer real environment variables or your platform's secret store, and run with
  `--allow-env=NAME1,NAME2` so the program can read only what it needs.
* `Secret` values compare in constant time, so checking an API key with `==` does not leak it through timing.

## Worked example: settings for a real service

A service gets its settings from three places: a checked-in `config/default.toml`, an optional
`config/local.toml` that only some machines have, and secrets in a `.env` file that is never committed.

```toml
# config/default.toml
[server]
port = 9000
```

```bash
# .env  (add it to .gitignore)
SECRET_KEY=s3cr3t-value-123
DATABASE_URL=postgres://app@localhost/app
```

```apsi
# a service that reads its settings from config files, the environment and a .env file, and checks them at start
use env
use config

# the .env file is loaded by: apsi run app.apsi --env-file .env
env.require("SECRET_KEY", "DATABASE_URL")               # one error that lists everything missing

let cfg = config.load("config/default.toml", "config/local.toml?",
                      defaults=record(server=record(host="127.0.0.1", port=8080), workers=4))
let key = env.secret("SECRET_KEY")
print("listening on", cfg.server.host, cfg.server.port, "with", cfg.workers, "workers")
print("key:", key, "(", len(key.reveal()), "characters )")
print("port came from:", config.sources(cfg)["server.port"])
```

```bash
apsi run app.apsi --env-file .env --allow-read=config,.env
```

```text
listening on 127.0.0.1 9000 with 4 workers
key: ****** ( 16 characters )
port came from: default.toml
```

* `defaults=` gives every setting a value and a type; the file only overrides `server.port`.
* `env.require(...)` stops at start with one message naming every missing variable, instead of failing later in
  the middle of a request.
* The secret prints as `******`, also by accident in a log line; `key.reveal()` is called only where the text is
  needed.
* `config.sources(cfg)` answers "why is the port 9000?" when a value is not the one you expected.
* `--env-file` loads the file before the program starts. Loading it inside the program with `env.load(".env")` also
  works; Apsi Guard then prints a warning, because the program itself opens a credentials file.
