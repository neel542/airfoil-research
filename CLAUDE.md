# Rules for every Claude session in this repo

## Engineering rules (every code change)

Follow `~/Documents/ava-local-only/engineering-rules/RELIABILITY-RULES.md` (on Neel's Mac). In short:

- Branch and pull request for every change. Never push code to `main`, never merge: Neel merges.
- The PR description is the change record (What, Why, Risk, How to undo, Proof it works). The `gate` check fails while a section is empty; it also scans for secrets and runs the tests.
- Two reviews before merge, by agents that did not write the change: `review/logic` (ponytail-review) and `review/safety` (security-review plus the rules), each recorded with `~/Documents/ava-local-only/engineering-rules/bin/review-status`.
- Small changes, one problem per PR. New SQL migrations carry a `-- rollback:` block.
