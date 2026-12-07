# Model language

A model is UTF-8 text made of items. Item order carries no meaning; the store
keeps items in the order they arrive and the printer emits the canonical form
described at the end.

## Lexical structure

- Whitespace separates tokens. There are no comments; prose lives in
  annotations.
- A name matches `[a-z][a-z0-9_]*`. Nodes, plates, units and levels share one
  namespace, except that several categorical nodes may use the same level
  names.
- A family matches `[A-Z][A-Za-z0-9]*` and names a distribution.
- A number matches `[0-9][0-9_]*(\.[0-9][0-9_]*)?([eE][+-]?[0-9]+)?`;
  underscores are ignored.
- A string is `"…"` on one line. Its only escapes are `\"` and `\`.
- Reserved words are not names: `question unit plate rows column target omit
  gloss because source by data reference judgment owner agent from if else
  match true false centred set prior observe`.

## Items

| Item | Form | Number |
|---|---|---|
| question | `question "<text>"` | 1 |
| unit | `unit <name>` | any |
| plate | `plate <name> = <integer> ..= <integer>` or `plate <name> = rows("<attachment>")` | any |
| node | see Nodes | at least 1 |
| target | `target <reference>` | at least 1 |
| omission | `omit "<text>"` | at most 12 |

A unit item declares a base unit. Units have no conversions; a model that
mixes months and years converts through a constant node.

A range plate's indices are the integers between its bounds, inclusive; in
expressions they are dimensionless Count values. A rows plate has one index
per row of a CSV attachment, numbered from 1; its indices are not values.
Range indices are integers between −2⁵³ and 2⁵³.

A target names a quantity the model exists to estimate: a node, or one
element of a node written with integer indices, such as `value[3]`.

## Nodes

    <name>[<plate>, …] ~ <Family>(<parameter>: <expr>, …) [centred] [from <expr>]
    <name>[<plate>, …] ~ <Family>(<parameter>: <expr>, …) = <data>
    <name>[<plate>, …] = <expr> [from <expr>]

The bracketed plate list is omitted for a node outside every plate; its plates
are distinct.

- A `~` node without data is random. With `= <data>` it is observed: the
  family is the likelihood of the data.
- An `=` node is computed. A computed node whose expression references no node
  is a constant node.
- `centred` turns off automatic non-centring for that node
  (`docs/engine.md`).
- `from` declares a recurrence over one range plate `p` of the node's plates.
  The node's own definition references the node at `p - 1`, with every other
  index equal to the node's own; at the first index of `p` that reference
  reads the `from` expression. The `from` expression has the node's type and
  dimension and does not reference `p`. A node references itself only in this
  way.

Each node statement is followed by its annotations, in this order:

- `gloss "<text>"`: what the node is. Required on every node.
- `because "<text>" <basis> by <who>`: why the node has its numbers. Required
  on every observed node and on every node whose statement contains a signed
  number literal other than 0 or 1 outside an index; allowed on every node. The
  basis is `data` (a measurement or record named in the sources),
  `reference` (a reference class of past cases listed in the sources) or
  `judgment` (a best guess). The asserter `<who>` is `owner` or `agent`.
  A data or reference basis requires at least one source.
- `source "<label>"` or `source "<label>" "<url>"`: at most 5 per node.

### Data

Data takes one of four forms, each optionally followed by `* <unit
expression>`:

- a literal: a number, `true`, `false` or a level name;
- a list `[<literal>, …]`, for a node over one plate whose extent equals the
  list's length;
- `column("<attachment>", "<column>")`, for a node over that attachment's rows
  plate;
- `{ [<integer>, …]: <literal>, … }`, for observations of individual
  elements of a plated, non-joint node. Each coordinate occurs once; elements
  without data are still random.

Lists and columns also supply constant arrays as the whole right side of a
computed node. A CSV cell that does not
parse as the node's type is a checker error; missing values are not
supported.

## Expressions

The parser limits an expression to 512 terms and 128 levels of nesting.

Precedence, from tightest to loosest:

1. atoms: literal, name, indexed reference, call, parenthesized expression,
   `if`, `match`
2. `^`, right-associative
3. prefix `-` and `!`
4. `*` `/`
5. `+` `-`
6. `<` `<=` `>` `>=` `==` `!=`, non-associative
7. `&&`
8. `||`

A name denotes a node outside plates, a unit (the quantity one of that unit),
a plate index in scope, or a level. An indexed reference `<name>[<index>, …]`
gives one index per plate of the node, in the node's plate order: a plate in
scope, an integer (an index of that plate), or `<plate> - 1` inside a
recurrence. A reference never omits an index; there is no implicit
broadcasting. The plates in scope are the defining node's plates and those
bound by enclosing reductions. A reduction does not rebind an in-scope or
defining plate.

- Reductions bind a plate: `sum(<plate>: <expr>)`, `prod(…)`, `mean(…)`,
  `min(…)`, `max(…)`.
- Functions: `exp`, `log`, `log1p`, `expm1`, `sqrt`, `abs`, `floor`, `ceil`,
  `logit` and `inv_logit` of one argument; `min(a, b)` and `max(a, b)`;
  `clamp(x, low, high)`.
- `if <condition> { <expr> } else { <expr> }`, with `else if` chains.
- `match <expr> { <level> => <expr>, … }` covers every level of the matched
  categorical node exactly once.

## Types and units

Values are Real, Count, Bool or Level. Number literals are Real. Count values
come from discrete families, range-plate indices and integer literals given
to Count parameters; a Count converts to Real wherever Real is expected.
Arithmetic yields Real. Comparisons of Real or Count yield Bool; `==` and `!=`
also compare Bools, and a categorical node with one of its levels. `&&`, `||`
and `!` take Bool. Both branches of an `if` and all arms of a `match` share
one type and dimension.

A dimension is a product of base units with rational exponents. Literals are
dimensionless.

- `+`, `-`, comparisons, `min`, `max`, `clamp`, `if` branches and `match` arms
  require equal dimensions.
- `*` and `/` multiply and divide dimensions.
- `x ^ e` requires `e` to be a dimensionless constant when `x` has a
  dimension, and raises the dimension to `e`. The checker evaluates the exponent as a rational
  with signed 128-bit numerator and positive denominator.
- `sqrt` halves exponents; `abs`, `floor`, `ceil`, `sum`, `mean`, `min` and
  `max` preserve the dimension.
- `exp`, `log`, `log1p`, `expm1`, `logit`, `inv_logit` and `prod` take and
  return dimensionless values.

## Families

`U` stands for one dimension shared by a family's parameters and value. Where
a family has several parameter sets, separated by `·`, the names given select
one.

| Family | Parameters | Value |
|---|---|---|
| Normal | mean: U, sd: U | Real U |
| StudentT | dof: 1, mean: U, scale: U | Real U |
| Cauchy | location: U, scale: U | Real U |
| LogNormal | median: U, fold95: 1 · median: U, sigma: 1 | Real U, positive |
| Gamma | shape: 1, rate: 1/U · mean: U, sd: U | Real U, positive |
| InverseGamma | shape: 1, scale: U | Real U, positive |
| Exponential | rate: 1/U · mean: U | Real U, positive |
| Weibull | shape: 1, scale: U | Real U, positive |
| Beta | alpha: 1, beta: 1 · mean: 1, concentration: 1 | Real 1, in (0, 1) |
| Uniform | low: U, high: U | Real U, in (low, high) |
| PERT | low: U, mode: U, high: U | Real U, in (low, high) |
| Quantiles | three to five of p1 p5 p10 p25 p50 p75 p90 p95 p99: U; optionally low: U, high: U | Real U |
| BaseRate | hits: Count, of: Count | Real 1, in (0, 1) |
| HalfNormal | sd: U | Real U, non-negative |
| HalfStudentT | dof: 1, scale: U | Real U, non-negative |
| Dirichlet | alpha: 1 per event index | simplex over the event plate |
| LKJ | eta: 1 | correlation matrix over the event plate |
| MvNormal | mean: U and sd: U per event index; corr: an LKJ node over the event plate | Real U per event index |
| Bernoulli | p: 1 | Bool |
| Binomial | n: Count, p: 1 | Count, 0 to n |
| BetaBinomial | n: Count, alpha: 1, beta: 1 | Count, 0 to n |
| Categorical | `<level>: 1` for each of at least two levels | Level |
| Poisson | rate: U | Count U, non-negative |
| NegativeBinomial | mean: U, dispersion: 1 | Count U, non-negative |
| Geometric | p: 1 | Count: failures before the first success |

- `fold95` places 95 % of the mass between median ÷ fold95 and median ×
  fold95; it exceeds 1.
- Categorical weights are non-negative, with at least one positive weight.
  The checker normalizes them to probabilities.
- Quantiles fits a metalog distribution (Keelin 2016) with one term per
  quantile given; `low` and `high` select the semi-bounded or bounded form.
  Its arguments are constant, its quantiles strictly increase, and the fitted
  quantile function must have a positive derivative throughout (0, 1). The
  checker refuses fits it cannot certify. Quantiles is not a likelihood.
- BaseRate is Beta(hits + ½, of − hits + ½): Jeffreys' prior updated by the
  reference class. Its arguments are constant with 0 ≤ hits ≤ of; its sources
  list the reference-class cases.
- In Dirichlet, LKJ and MvNormal the last plate of the node's plate list is
  the event plate and has at least two indices. A parameter given per event
  index is an expression with the event plate in scope. An LKJ node supplies
  only an MvNormal `corr` argument: the reference fixes the LKJ node's outer
  indices and omits its event index. The event plate does not scope `eta`.
  Joint events cannot recur or be observed in part; LKJ cannot be observed.

## Gambits

A Gambit is a list of operations that turns a model into a what-if:

- `set <reference> = <expr>`: an intervention. The node becomes the
  expression and its parents stop influencing it. An element reference such
  as `set rate[2] = 0.07` applies only to computed nodes over range plates.
  A categorical intervention retains the distribution's levels and replaces
  its weights: one for the selected level and zero for the others.
- `prior <name> ~ <Family>(…)`: replaces a random node's distribution.
- `observe <reference> = <data>`: a hypothetical observation of a random node
  or element. Observation cannot replace a recurrence. An element observation
  takes one literal and becomes the sparse data form above on adoption.

A Gambit applies only if the model it produces passes the checker. Adopting a
Gambit rewrites the model the same way and gives every rewritten node
`because "<Gambit description>" judgment by owner`, unless the owner writes a
reason.

## Queries

Queries read an Ensemble:

    <reference>
    P(<condition> [| <condition>])
    E(<expr> [| <condition>])
    sd(<expr> [| <condition>])
    quantile(<expr>, <probability>, … [| <condition>])
    corr(<expr>, <expr> [| <condition>])

A bare numeric reference returns the mean, standard deviation and
5, 25, 50, 75 and 95 % quantiles. Use `P` for Bool and Level predicates.
Expressions follow the model's rules; every plate is indexed by an integer
or reduced. Standard deviation uses the empirical population variance, and
quantiles invert the empirical cumulative distribution. Both account for
importance weights when present. A condition after `|` retains only the
draws that satisfy it. The answer reports their count, even if their total
weight is zero. No estimate is reported when no weight remains or either
operand of a correlation is constant.

Without explicit queries, the MCP reads each Target element: quantiles for
numeric values, probabilities for Bool values and each Level. One readout
admits at most 128 queries; select explicit queries to read a subset of larger
Targets. A pending readout reports its route while the Ensemble is computed.
Porcelain rounds numerical estimates to four significant digits. JSON
retains their precision. Draw counts and Revision numbers are exact in both.

## Explanation law

| Text | Required on | Word cap |
|---|---|---|
| question | every model | 30 |
| gloss | every node | 12 |
| because | see Nodes | 30 |
| source label (the URL is not counted) | at most 5 per node | 12 |
| omission | at most 12 per model | 15 |
| Revision reason | every Revision | 20 |
| Gambit description | every Gambit | 15 |
| Flare note | every Flare | 12 |
| Mark note, Mark reply | optional note; every reply | 40 |

A word is a maximal run of non-whitespace characters. Each text is also
limited to ten characters per word of its cap. Missing required text and every
excess are refused, never truncated, and one refusal lists every violation.

## Canonical form

- Items appear by kind: the question, units, plates, nodes, targets,
  omissions; within a kind, in stored order. A blank line separates kinds and
  separates node statements.
- A node statement is one line; each annotation follows on its own line,
  indented two spaces.
- Binary operators are surrounded by one space; parentheses appear only where
  precedence requires them; arguments read `name: value` separated by `, `.
- An integral number whose magnitude is at least 10 000 is grouped in
  thousands with `_`. Other numbers use the shortest decimal that reads back
  exactly, in exponent form when the magnitude is non-zero and below 1e-4 or
  at least 1e15.

Printing a parsed model and parsing the result yields the same model;
printing canonical text reproduces it byte for byte.

## Example

    question "Hamden house value after three years, net of fiscal and political risk"

    unit usd

    plate year = 1 ..= 3

    price ~ LogNormal(median: 285_000 * usd, fold95: 1.2)
      gloss "Fair market value today"
      because "Zestimate 289k; six nearby sales Sep–Nov 2026, median 281k" data by agent
      source "Zillow listing" "https://www.zillow.com/"

    escalation ~ BaseRate(hits: 2, of: 7)
      gloss "Chance oversight escalates to state control"
      because "Connecticut oversight cases 1991–2025: two of seven escalated" reference by agent
      source "Connecticut municipal oversight cases"

    regime ~ Categorical(oversight: 1 - escalation, takeover: escalation)
      gloss "Fiscal regime over the holding period"

    growth[year] ~ Normal(mean: match regime { oversight => 0.02, takeover => -0.03 }, sd: 0.05)
      gloss "Annual change in market value"
      because "County trend, discounted under state control" judgment by agent

    value[year] = value[year - 1] * (1 + growth[year]) from price
      gloss "Market value at the end of each year"

    target value[3]

    omit "No renovation, forced sale or change in mortgage rates"
