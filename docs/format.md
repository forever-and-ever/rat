# Files

Rat stores files under the platform directories that `ApplicationPaths`
resolves for `moe.eternalist.rat`. On Linux these are `~/.config/rat`,
`~/.local/share/rat`, `~/.local/state/rat`, `~/.cache/rat` and
`$XDG_RUNTIME_DIR/rat`. Every TOML file carries `format = 1`. Rat reads only
formats it knows; a format change raises the number, keeps reading the
previous one, and writes only the new one.

| Root | Holds | Writers | Lost on |
|---|---|---|---|
| data | Sandtables: Revisions, attachments, Marks | GUI and MCP, by atomic creation | never |
| config | settings | GUI, through `ConfigurationLedger` | never |
| state | what the GUI shows and the Gambits | GUI only, under the host's `instance.lock` | deletion of state |
| runtime | Flares and Proposals | MCP; the GUI consumes them | logout |
| cache | Ensembles and their claims | GUI and MCP | eviction |

Nothing in state, runtime or cache is the only record of a model. The MCP
never writes state: it reads `sight.toml` and Gambits, and sends Gambits as
Proposals.

## Data

    sandtables/<slug>/revisions/<number>.toml
    sandtables/<slug>/attachments/<sha256>.csv
    sandtables/<slug>/marks/<id>.toml

A slug matches `[a-z0-9][a-z0-9-]*`, at most 48 characters, and is the
Sandtable's name. A Sandtable exists when it has a Revision 1.

### Revision

    format = 1
    number = 42
    parent = 41
    author = "agent"
    at = "2026-12-07T19:03:11Z"
    reason = "Add state takeover outcome with Connecticut base rate"
    model = """
    question "Hamden house value after three years, net of fiscal and political risk"
    …
    """

    [attachments]
    "comps.csv" = "<sha256>"

The file name is the number padded to six digits. `parent` is absent in
Revision 1. `author` is `owner` or `agent`. `model` is canonical model text
(`docs/language.md`). The head is the highest number. A Revision file never
changes.

A writer serializes the Revision to `sandtables/<slug>/tmp/<random>`, syncs
it, and hard-links it to `revisions/<number>.toml`. When that name exists the
write is a conflict: the writer removes its temporary file and re-reads the
head. A patch whose operations touch only nodes unchanged since its base is
rebased onto the new head; any other conflict is refused, naming the nodes
both sides changed. Readers ignore `tmp/`.

### Attachment

A CSV file with a header row, named by the SHA-256 of its bytes and never
changed. A Revision maps attachment names to hashes.

### Mark

    format = 1
    node = "price"
    revision = 42
    at = "2026-12-07T19:20:00Z"
    note = "Why this wide?"

    [reply]
    at = "2026-12-07T19:21:30Z"
    text = "Six sales spread ±9 %; widened for a thin winter market"

The file name is `<unix milliseconds>-<4 hex digits>`. The GUI creates a Mark;
the MCP adds `[reply]` by atomic replacement; the GUI deletes a Mark the owner
dismisses. `note` is optional.

## Config

`rat.toml`, admitted and settled by `ConfigurationLedger`:

    format = 1
    font_size = …

    [inference]
    forward_draws = 16384
    chains = 4
    tune = 1000
    draws = 1000
    particles = 4096

    [cache]
    ceiling_mib = 2048

The MCP reads the same file, so the agent and the GUI compute the same
Ensembles.

## State

    sight.toml
    gambits/<slug>/<name>.toml

`sight.toml` is what a reopened GUI restores:

    format = 1
    open = "hamden-house"
    follow = true

    [inspector]
    panel = "node"
    scroll = 0.0

    [sandtables.hamden-house]
    seen = 42
    selected = ["price"]
    gambit = "takeover"
    pan = [0.0, 0.0]
    zoom = 1.0

- `open`: the Sandtable on the tube; absent when none.
- `follow`: whether the GUI switches to the Sandtable the agent last changed.
- `seen`: the last Revision shown. On reopen, nodes changed after it glow as
  fresh changes.
- `selected`, `gambit`, `pan` and `zoom`: per Sandtable, restored on opening
  it.

A Gambit file:

    format = 1
    name = "takeover"
    description = "State takes control of Hamden finances by 2028"
    author = "agent"
    base = 42
    visible = true
    ops = [
      "set regime = takeover",
      "prior growth ~ Normal(mean: -0.01, sd: 0.04)",
    ]

The GUI writes state through `SettledScribe`. A Gambit whose base is older
than the head is re-applied to the head and kept when it still passes the
checker; otherwise it is kept and marked stale.

## Runtime

    flares/<session>.toml
    proposals/<id>.toml

Platforms without a runtime directory use `cache/mailbox` instead.

A Flare names a Sandtable, nodes, a note and an expiry ten minutes after it
is fired. The GUI pulses the newest unexpired Flare of the open Sandtable
until it expires or the owner selects a flared node.

A Proposal is a Gambit file the MCP creates atomically. The GUI moves it into
state as a Gambit by `agent` when it next runs, then deletes it.

## Cache

    ensembles/<key>/manifest.toml
    ensembles/<key>/draws.f64
    claims/<key>.lock

The key is the SHA-256 of the engine's epoch, the canonical model text, the
attachment hashes, the canonical Gambit operations, the inference settings and
the seed. `draws.f64` holds little-endian f64 values: for each node in
manifest order, for each element in row-major plate order, every draw. The
manifest records the key's inputs, the route, the draw count, chain
boundaries, each node's plates, extents and offset, the diagnostics, and the
offsets of the log-prior and log-likelihood columns.

A process computing an Ensemble holds an exclusive lock on its claim file;
another process wanting the same key waits for the manifest. Retention keeps
the Ensembles of each Sandtable's newest eight Revisions and their Gambits
within `ceiling_mib`, evicting the least recently read first.
