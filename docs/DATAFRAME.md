# Tables (`use dataframe`)

A columnar table engine built into Apsi: typed columns, whole-column kernels, no per-cell objects. It reads CSV,
JSON and JSON Lines, filters, groups, joins, sorts and writes, with an API close to Polars.

```apsi
use dataframe as df

let sales = df.read_csv("sales.csv")                 # needs --allow-read for the file
let eu = sales.filter((df.col("amount") > 90) & (df.col("region") == "EU"))
let by = sales.group_by("customer").agg(total=df.col("amount").sum(), n=df.count(), avg=df.col("amount").mean())
let top = by.sort("total", descending=true).head(3)
let full = top.join(df.read_csv("customers.csv"), on="customer", how="left")
print(full)
full.write_csv("top.csv")                            # needs --allow-write
```

```text
shape: (3, 5)
┌──────────┬───────┬─────┬────────┬──────┐
│ customer │ total │   n │    avg │ tier │
│ str      │ float │ int │  float │  str │
├──────────┼───────┼─────┼────────┼──────┤
│ cid      │   300 │   1 │    300 │ gold │
│ ann      │ 219.5 │   2 │ 109.75 │ gold │
│ dan      │   150 │   1 │    150 │ null │
└──────────┴───────┴─────┴────────┴──────┘
```

## Building tables

| | |
|---|---|
| `df.read_csv(path, sep=",", columns=[…])` | typed columns (int, float, bool, date, str); a C parser is used when a C compiler is present |
| `df.read_jsonl(path)`, `df.read_json(path)` | JSON Lines / a JSON array of objects |
| `df.from_records([{…}, …])`, `df.frame({"a": [1, 2], "b": ["x", "y"]})` | from Apsi values |
| `df.from_csv_text(text)` | CSV already in memory |
| `df.concat(a, b, …)` | rows of several tables |

## Expressions

`df.col("name")` refers to a column; `df.lit(v)` is a constant; `df.count()` counts rows in a group. Expressions
combine with `+ - * / % ** == != < <= > >= & | ~` and are evaluated column-wise, without Python loops.

* numbers: `abs sqrt log exp round(n) cast("float")`
* aggregates: `sum mean min max std var median count first last n_unique`
* windows: `cumsum shift(k) rolling_mean(w)`
* nulls and sets: `is_null fill_null(v) is_in([…])`
* strings: `str_lower str_upper str_strip str_len str_contains str_startswith str_endswith str_replace(a, b)`
* names: `alias("new")`, or keyword arguments: `with_columns(double=df.col("x") * 2)`
* anything else: `map(fn)` (runs per value — slower)

## Table operations

`select`, `with_columns`, `drop`, `rename`, `filter`, `head`, `tail`, `sample(n, seed=)`, `sort(by, descending=)`,
`unique(subset=)`, `group_by(…).agg(…)`, `join(other, on= | left_on= right_on=, how="inner" | "left" | "outer",
suffix="_right")`, `value_counts(column)`, `describe()`, `concat`.

Reading back: `height`, `width`, `shape`, `columns`, `dtypes`, `row(i)`, `rows()`, `to_dicts()`, `to_dict()`,
`to_numpy()`, `to_pandas()`, `memory_bytes()`; writing: `write_csv`, `write_jsonl`, `write_json`, `to_json`.

## How it is fast

* **Columns are contiguous typed arrays** (int64, float64, bool, datetime64). A million numbers take 8 MB.
* **Strings are dictionary-encoded**: an int32 code per row into a list of unique values. Comparing, grouping and
  joining on strings compares integers.
* **Group-by** factorises the keys once and reduces with `bincount` / `reduceat`. **Joins** match the factorised keys
  by direct addressing. **Filters** are boolean masks.

Measured against pandas 2 on 2 million rows (AMD EPYC 7763 GitHub Actions runner (4 vCPU), best of 3, results checked equal):

| operation | pandas | Apsi | |
|---|---|---|---|
| filter with two conditions | 98.8 ms | 4.6 ms | **21.5× faster** |
| group by 50,000 string keys: sum, mean, count | 202.2 ms | 35.6 ms | **5.7× faster** |
| group by two keys: std, max | 170.1 ms | 39.0 ms | **4.4× faster** |
| left join 2M × 50k on a string key | 168.9 ms | 45.1 ms | **3.7× faster** |
| sort by a float column | 168.4 ms | 105.1 ms | **1.6× faster** |
| arithmetic on columns | 2.8 ms | 2.7 ms | same |
| read a 1M-row CSV | 0.18 s | 0.20 s | 1.1× slower |
| memory for the table | 262 MB | 65 MB | **4× less** |

Reproduce with `benchmarks/dataframe/run.py` and `benchmarks/dataframe/csv.py`.

## Worked example: a monthly revenue report

Real files have gaps. This report drops the broken row, adds a computed column, groups, ranks and says how many
rows it used. The data is in the program so it runs as it is; with a file, replace `df.from_csv_text(...)` by
`df.read_csv("orders.csv")` and run with `--allow-read`.

```apsi
# monthly revenue report from an orders file: clean, enrich, group, rank, save
use dataframe as df

let orders = df.from_csv_text("""order_id,date,customer,region,product,qty,unit_price
1,2026-10-03,ann,EU,sensor,4,25.0
2,2026-10-05,bob,US,cable,10,3.5
3,2026-10-17,ann,EU,board,1,120.0
4,2026-11-02,cid,APAC,sensor,8,25.0
5,2026-11-09,bob,US,board,2,120.0
6,2026-11-21,dan,EU,cable,,3.5
7,2026-11-28,ann,EU,sensor,2,25.0
""")

let clean = (orders.filter(~df.col("qty").is_null())                         # drop the broken row
    .with_columns(revenue=df.col("qty") * df.col("unit_price")))

let by_region = (clean.group_by("region")
    .agg(revenue=df.col("revenue").sum(), orders=df.count(), customers=df.col("customer").n_unique())
    .sort("revenue", descending=true))
print(by_region)

let best = clean.group_by("customer").agg(total=df.col("revenue").sum()).sort("total", descending=true).head(1)
print("best customer:", best.row(0))
print(f"{orders.height - clean.height} row(s) skipped, {clean.height} used")
```

```text
shape: (3, 4)
┌────────┬─────────┬────────┬───────────┐
│ region │ revenue │ orders │ customers │
│ str    │   float │    int │       int │
├────────┼─────────┼────────┼───────────┤
│ US     │     275 │      2 │         1 │
│ EU     │     270 │      3 │         1 │
│ APAC   │     200 │      1 │         1 │
└────────┴─────────┴────────┴───────────┘
best customer: {"customer": "bob", "total": 275.0}
1 row(s) skipped, 6 used
```

Notes:

* An empty field becomes `null`; `~df.col("qty").is_null()` keeps the rows where it is present
  (`fill_null(0)` would keep them with a value instead).
* A chain of operations over several lines goes inside parentheses.
* `with_columns(revenue=...)` names the new column with a keyword; `alias("revenue")` does the same inside a list.
* `n_unique()` counts distinct values per group (here: customers per region).
* `best.row(0)` gives one row as a dictionary; `to_dicts()` gives all of them, `to_pandas()` a pandas table.
