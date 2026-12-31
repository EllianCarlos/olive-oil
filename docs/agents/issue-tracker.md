# Issue tracker: GitHub

Issues for this repo live as GitHub issues on `EllianCarlos/olive-oil`. Use the `gh` CLI for all operations.

If `gh` is not on PATH, run it through Nix: `nix shell nixpkgs#gh -c gh <args>`.

## Conventions

- **Create an issue**: `gh issue create --title "..." --body "..."`.
- **Read an issue**: `gh issue view <number> --json number,title,body,labels,comments`.
- **List open issues**: `gh issue list --state open --json number,title,body,labels,comments`.
- **Blocking**: Use GitHub's native issue dependencies (`gh issue create --blocked-by <n>,<n> ...` or `gh issue edit <child> --add-blocked-by <blocker>`). A ticket is unblocked when every blocker is closed.
- **Count open blockers**: `gh api repos/EllianCarlos/olive-oil/issues/<n> --jq .issue_dependencies_summary.blocked_by` (0 means startable).
- **Apply / remove labels**: `gh issue edit <number> --add-label "..."` / `--remove-label "..."`.
- **Close**: post the explanation with `gh issue comment <number> --body "..."`, then `gh issue close <number>`.
