# The Apsi grammar

The full grammar of Apsi 3.09.5, as Python's reference has its own. Apsi's parser (`apsi/parser.py`, and the
self-hosted one in `apsi/selfhost/parser.apsi`) reads exactly this; when the two disagree, the parser is the bug.

Notation (EBNF): `a b` sequence, `a | b` choice, `[a]` optional, `{a}` zero or more, `"x"` a literal token,
`NAME` `NUMBER` `STRING` `FSTRING` `UNIT` `NEWLINE` `INDENT` `DEDENT` tokens of the lexer. Rules are listed from
whole programs down to single tokens.

## 1. Lexical structure

```
keyword      = "let" | "var" | "fn" | "return" | "if" | "elif" | "else" | "while" | "for" | "in" | "break"
             | "continue" | "struct" | "true" | "false" | "none" | "and" | "or" | "not" | "use" | "import"
             | "assert" | "evolve" | "as" | "pass"
soft keyword = "class" | "with" | "enum" | "match" | "case" | "from" | "del" | "global" | "nonlocal" | "try"
             | "except" | "finally" | "raise" | "yield" | "await" | "async" | "parallel" | "type" | "test"
             | "lambda" | "is" | "over" | "step" | "using" | "tol" | "record" | "every" | "into"
```

Soft keywords are ordinary names everywhere except at the place shown in the rules below (`match = 3` is a
variable).

```
NAME     = (letter | "_") {letter | digit | "_"}                      (letters: any Unicode letter)
NUMBER   = digits ["." digits] [("e" | "E") ["+" | "-"] digits] [UNIT_SUFFIX]
         | "0x" hexdigits | "0o" octdigits | "0b" bindigits
digits   = digit {digit | "_"}
UNIT     = "[" unit_expr "]"                                         9.81[m/s^2], 3[kg*m]
UNIT_SUFFIX = unit_name                                              5km, 2s, 3kg  (no space before the unit)
unit_expr = unit_factor {("*" | "/" | "·") unit_factor}
unit_factor = unit_name ["^" ["-"] digits] | "(" unit_expr ")"
STRING   = ["r" | "b" | "rb"] ('"' chars '"' | "'" chars "'" | '"""' chars '"""')
FSTRING  = "f" STRING                                                f"{x:.3f} {y=}"
operator = "+" "-" "*" "/" "//" "%" "@" "**" "^" "<<" ">>" "&" "|" "~" "==" "!=" "<" ">" "<=" ">=" "~="
         | "=" "+=" "-=" "*=" "/=" "//=" "%=" "@=" "**=" "<<=" ">>=" "&=" "|=" "^=" ":="
         | ".." "..=" "->" "=>" "|>" "??" "?." "?[" "±" "'" "(" ")" "[" "]" "{" "}" "," "." ":"
unicode  = "×" "·" → "*",  "≤" → "<=",  "≥" → ">=",  "≠" → "!=",  "≈" → "~=",  "→" → "->",  "−" → "-"
comment  = "#" {any character} end of line
```

Indentation makes blocks, as in Python: a line indented more than the one before opens a block (`INDENT`), a line
indented less closes blocks (`DEDENT`). Inside `(` `[` `{` lines join freely. Tabs and spaces may not be mixed in one
block.

## 2. Programs and statements

```
program     = {NEWLINE | statement} EOF
block       = ":" (simple_line | NEWLINE INDENT {NEWLINE | statement} DEDENT)
simple_line = simple_stmt NEWLINE

statement   = decorated | fn_def | struct_def | class_def | enum_def | if_stmt | while_stmt | for_stmt
            | try_stmt | with_stmt | match_stmt | evolve_stmt | test_stmt | async_stmt
            | simple_stmt NEWLINE

simple_stmt = let_stmt | return_stmt | "break" | "continue" | "pass" | use_stmt | import_stmt | from_import
            | assert_stmt | raise_stmt | yield_stmt | del_stmt | global_stmt | type_alias | deriv_stmt
            | annotated_assign | assignment | expr_stmt
```

### Declarations and assignment

```
let_stmt     = ("let" | "var") target_list [":" type] "=" rhs           let x = 1   var (a, b): ... = f()
             | "var" NAME                                               (under `use pycompat`: declared, unbound)
target_list  = target_item {"," target_item}
target_item  = NAME | "*" NAME | pattern_target
pattern_target = "(" target_list ")" | "[" target_list "]" | "{" NAME {"," NAME} "}"
rhs          = tuple_expr | yield_expr

assignment   = targets ("=" targets)* "=" rhs                            a = b = 0   x, y = y, x
             | target aug_op rhs                                        n += 1
aug_op       = "+=" | "-=" | "*=" | "/=" | "//=" | "%=" | "@=" | "**=" | "<<=" | ">>=" | "&=" | "|=" | "^="
targets      = target {"," target} [","]
target       = postfix_target | pattern_target | "*" NAME
postfix_target = primary {"." NAME | "[" subscript "]"}                  (no call at the end)
annotated_assign = NAME ":" type ["=" rhs]                               x: Int = 5
type_alias   = "type" NAME "=" type                                     type Vec3 = Tensor[3, float32]
deriv_stmt   = NAME "'" "=" expr                                        x' = v   (inside evolve)
expr_stmt    = tuple_expr
```

### Functions, structures, classes and enums

```
decorated    = decorator {decorator} (fn_def | class_def | struct_def | async_stmt)
decorator    = "@" dotted_name ["(" [arguments] ")"] NEWLINE             @native("fast")  @gpu  @kernel

fn_def       = "fn" NAME ["[" NAME {"," NAME} "]"] params ["->" type] (block | "=" expr NEWLINE)
                                                                        fn f[N](x: Tensor[N]) -> Float = sum(x)
params       = "(" [param {"," param} [","]] ")"
param        = NAME [":" type] ["=" expr]
             | "*" [NAME [":" type]] | "**" NAME [":" type] | "/"       (keyword-only / positional-only markers)
             | pattern_target [":" type] ["=" expr]                     fn f((a, b), {x, y})

struct_def   = "struct" NAME ":" NEWLINE INDENT {field | fn_def | decorated | "pass" NEWLINE} DEDENT
field        = NAME ":" type ["=" expr] NEWLINE

class_def    = "class" NAME ["(" [arguments] ")"] block                 (fields, fn / def methods, @property ...)
enum_def     = "enum" NAME ":" NEWLINE INDENT {NAME ["=" expr] NEWLINE} DEDENT
async_stmt   = "async" (fn_def | with_stmt | for_stmt)
```

### Control flow

```
if_stmt      = "if" expr block {"elif" expr block} ["else" block]
while_stmt   = "while" expr block ["else" block]
for_stmt     = ["parallel"] "for" for_targets "in" tuple_expr block ["else" block]
for_targets  = target_item {"," target_item}
try_stmt     = "try" block {"except" [expr ["as" NAME]] block} ["else" block] ["finally" block]
with_stmt    = "with" with_item {"," with_item} block | "with" "(" with_item {"," with_item} ")" block
with_item    = expr ["as" target]
return_stmt  = "return" [tuple_expr]
raise_stmt   = "raise" [expr ["from" expr]]
yield_stmt   = yield_expr
yield_expr   = "yield" ["from"] [tuple_expr]
assert_stmt  = "assert" expr ["," expr]
del_stmt     = "del" postfix_target {"," postfix_target}
global_stmt  = ("global" | "nonlocal") NAME {"," NAME}
test_stmt    = "test" STRING block                                      (run by `apsi test`)
```

### Pattern matching

```
match_stmt   = "match" tuple_expr ":" NEWLINE INDENT case {case} DEDENT
case         = "case" pattern ["if" expr] block
pattern      = or_pattern ["as" NAME]
or_pattern   = one_pattern {"|" one_pattern}
one_pattern  = "_" | NAME | literal | dotted_name                       (a dotted name compares by value)
             | "(" [pattern {"," pattern} [","]] ")" | "[" [pattern {"," pattern}] "]" | "*" NAME
             | "{" [key ":" pattern {"," key ":" pattern}] ["**" NAME] "}"
             | dotted_name "(" [pattern {"," pattern}] {"," NAME "=" pattern} ")"     Point(x=0, y=y)
literal      = ["-"] NUMBER | STRING | "true" | "false" | "none"
```

### Simulation

```
evolve_stmt  = "evolve" NAME {"," NAME} "over" NAME "in" expr "step" expr
               ["using" method] ["tol" expr] ["record" ["every" expr] "into" NAME] block
method       = "euler" | "midpoint" | "rk4" | "rk45" | "symplectic" | "verlet"          (default rk4)
```

### Modules

```
use_stmt     = "use" dotted_name ["as" NAME]                            use physics.constants
import_stmt  = "import" STRING ["as" NAME]                              import "lib.apsi" as lib
             | "import" dotted_name ["as" NAME] {"," dotted_name ["as" NAME]}     (a Python module: host only)
from_import  = "from" ({"."} dotted_name | STRING | "." {"."}) "import" ("*" | import_names)
import_names = NAME ["as" NAME] {"," NAME ["as" NAME]} | "(" ... ")"
dotted_name  = NAME {"." NAME}
```

## 3. Types

```
type        = type_atom ["|" type]                                      Int | none
type_atom   = NAME ["[" type_arg {"," type_arg} "]"]                    List[Int], Dict[Str, Float]
            | "Tensor" "[" dims ["," dtype] "]"                         Tensor[B, 3, float32]
            | UNIT                                                      a quantity of that dimension: [m/s]
            | "(" [type {"," type}] ")" ["->" type]                     a function type
            | "none"
dims        = dim {("x" | ",") dim}                                     Tensor[2x3]  Tensor[N, M]
dim         = NUMBER | NAME | "_"
```

Dimension names (`Length`, `Mass`, `Time`, `Energy`, `Velocity`, …) are types too: `fn f(m: Mass) -> Energy`.

## 4. Expressions

From the loosest binding to the tightest. Every binary level is left-associative unless marked.

```
tuple_expr  = expr {"," expr} [","]
expr        = lambda | py_lambda | NAME ":=" expr | pipe
lambda      = "fn" params "=>" expr                                     fn(x) => x * 2
py_lambda   = "lambda" [NAME ["=" expr] {"," NAME ["=" expr]}] ":" expr
pipe        = ternary {"|>" ternary}                                    x |> f |> g(2)   is   g(f(x), 2)
ternary     = coalesce ["if" coalesce "else" ternary]                   (right-associative)
coalesce    = or_expr {"??" or_expr}                                    a ?? b: b when a is none
or_expr     = and_expr {"or" and_expr}
and_expr    = not_expr {"and" not_expr}
not_expr    = "not" not_expr | comparison
comparison  = bit_or {comp_op bit_or}                                   0 < x <= 10 is a chain
comp_op     = "==" | "!=" | "<" | ">" | "<=" | ">=" | "~=" | "in" | "not" "in" | "is" | "is" "not"
bit_or      = bit_xor {"|" bit_xor}
bit_xor     = bit_and {"^" bit_and}                                     (only under `use pycompat`: else ^ is power)
bit_and     = shift {"&" shift}
shift       = range {("<<" | ">>") range}
range       = additive [(".." | "..=") additive] {"as" UNIT}            0..n   1..=10   v as [km/h]
additive    = term {("+" | "-") term}
term        = unary {("*" | "/" | "//" | "%" | "@") unary}
unary       = ("-" | "+" | "~") unary | "await" unary | plusminus
plusminus   = power ["±" power]                                         a measurement: 9.81 ± 0.02
power       = postfix [("**" | "^") unary]                              (right-associative)
postfix     = primary {trailer}
trailer     = "(" [arguments] ")" | "[" subscript "]" | "." NAME
            | "?." NAME | "?[" subscript "]"                            a?.b: none when a is none
            | "'"                                                       (a derivative, inside evolve)
arguments   = argument {"," argument} [","]
argument    = expr | NAME "=" expr | "*" expr | "**" expr | expr comp_for
subscript   = slice {"," slice} [","]
slice       = [expr] ":" [expr] [":" [expr]] | expr | "..."
```

### Atoms

```
primary     = NAME | NUMBER | STRING {STRING} | FSTRING | "true" | "false" | "none"
            | "(" [tuple_expr | expr comp_for] ")"
            | "[" [list_item {"," list_item} [","] | expr comp_for] "]"
            | "{" [dict_item {"," dict_item} [","] | dict_item comp_for] "}"          a dict
            | "{" expr {"," expr} [","] | expr comp_for "}"                         a set
            | NUMBER UNIT | "(" expr ")" UNIT                           a quantity: 3[m], (a + b)[s]
list_item   = expr | "*" expr
dict_item   = expr ":" expr | "**" expr
comp_for    = comp_clause {comp_clause}
comp_clause = ["async"] "for" for_targets "in" or_expr | "if" coalesce
```

## 5. What the checker adds

The grammar accepts some programs the checker then refuses before anything runs:

- units: `5m + 2s` (adding different dimensions), `sin(3[m])` (a function of a plain number given a quantity);
- shapes: `Tensor[B, T]` parameters must agree at each call; `a @ b` needs matching inner sizes when they are known;
- names: a name read before it is bound, `let` bound twice in one scope, a `let` variable assigned;
- types: an annotated parameter, field or return value given a value of another type;
- `return` outside a function, `break` / `continue` outside a loop, `yield` in a lambda.

See [`LANGUAGE.md`](LANGUAGE.md) for what each construct does.
