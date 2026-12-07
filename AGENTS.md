rat: Bayesian sandtable: agent-built probabilistic models as plate diagrams on a phosphor tube; beliefs only, never decisions

## gate
- `./check.py check` after edits; `./check.py verify` runs same gate without writes
- `cargo install --locked --force --path crates/rat` once a change lands on main; PATH `rat` runs main

## invariants
- Output is posterior over world states; no decision, utility or policy nodes
- Agent shapes model structure through MCP; GUI selects, marks, tweaks into Gambits, adopts
- Every Revision passes checker; failing patch writes nothing
- Explanation law in `docs/language.md` refuses excess, never truncates
- `crates/rat-engine` holds no UI, MCP, filesystem or app nouns (Sandtable, Sight, Flare, Mark, Proposal)
- File layout or format change: raise `format` per `docs/format.md`; data stays readable without Rat
- MCP never writes state or claims host `StateLock`
- `references/` is gitignored evidence corpus under $ad-fontes; never commit papers
- MCP runs standalone as `rat mcp serve`; depot registration only opts in

## routes
- Changing language, checker or Gambit operations → `docs/language.md`
- Changing compiler, routes, diagnostics or readout → `docs/engine.md`
- Changing anything under XDG roots → `docs/format.md`

## terms
- Rat nouns → `docs/glossary.md`
