# Rat

A Bayesian sandtable. Ask a question about the world, such as what a house
will be worth in three years or how many children a plan admits, and an
agent builds a probabilistic model of it while you watch: nodes, plates and
priors drawn as a plate diagram on a phosphor tube. The answer is always a
posterior distribution over states of the world, never a decision.

- The agent shapes the model through Rat's MCP server, `rat mcp serve`.
- You select nodes, mark the ones you doubt, and drag priors into what-ifs
  that you can adopt or discard.
- Every number carries a gloss, a reason, a basis (data, reference class or
  judgment) and its sources.
- The engine compiles each model to a log density with reverse-mode
  gradients and draws from it by exact forward sampling, NUTS or tempered
  SMC.

## Connecting an agent

`rat mcp serve` is a standalone MCP server over stdio. In Codex:

    [mcp_servers.rat]
    command = "rat"
    args = ["mcp", "serve"]

The repository also satisfies the `mcp-depot` contract (`.mcp-depot.toml`), so
a machine running the depot can register it instead. Use one of the two, not
both. The GUI and any number of MCP sessions share the same files
(`docs/format.md`).

## Documents

- `docs/language.md`: the model language.
- `docs/engine.md`: the compiler and inference.
- `docs/format.md`: files under the platform directories.
- `docs/glossary.md`: Rat's nouns.

## License

MIT.
