## Summary

Briefly describe what this PR changes and why.

## Checklist

- [ ] `ruff check .` and `ruff format --check .` pass
- [ ] `mypy src/open_rag` passes with zero errors
- [ ] Offline tests pass (`LOGFIRE_SEND_TO_LOGFIRE=false pytest -q`)
- [ ] If adding a plugin: passes the interface's contract suite in `tests/contracts/`
- [ ] No secrets, `.env`, or local `.openrag/` files included
- [ ] Updated `README.md` or `CHANGELOG.md` if user-facing behavior changed
