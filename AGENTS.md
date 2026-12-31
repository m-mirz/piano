# AGENTS.md

## Checks

Run before every commit:

```
cargo fmt --all --check && cargo clippy --all-targets -- -D warnings && cargo test
```

Formatting is rustfmt's defaults, no `rustfmt.toml`.

## Commits and pull requests

- Commit, push and open pull requests only when asked to.
- Sign commits off (`git commit -s`), and add no attribution lines for tools.
- Titles say what the change does, in the imperative and sentence case: "Report XML that is cut off
  as an error". No type prefix such as `fix:`, no full stop.
- Descriptions are short, plain prose: the problem, the change, how it was checked. No headings or
  lists, lines of at most 72 characters.
- Say what results change, with figures where there are any, and name the checks that were not run.
- One topic per pull request, from a branch with a short descriptive name such as `fix-truncated-xml`.
- Pull requests are squashed into `main`: the title and description become the commit message, so
  write them as one and end the description with the sign-off.
