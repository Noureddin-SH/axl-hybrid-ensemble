# checks

Small, cheap analyses that answer a specific question about the article. Each
reads committed files, trains nothing, opens no cache, and runs in seconds.

| folder | what it settles |
|---|---|
| `blend-sweep/` | Appendix B. Re-derives the 126 sweep points and puts a number on the claim that the low-error, high-correlation corner is empty |
| `docking-control/` | Appendix A. The control-set AUC on the compounds the set actually holds, which is 8 unique actives against 9, not 8 against 10 |
| `tautomer-keys/` | Limitation 1. What deduplicating on tautomer-standardized keys would cost, under random partitioning |

Each folder keeps its own `config.py` with its own read-only pointers into the
rest of the tree, and they are deliberately not kept in step. Every path a
`config.py` hands out fails loudly if the file is absent rather than creating
one, and the inputs are checksummed so a number produced here can be traced to
the bytes it came from.

```bash
cd code/checks/blend-sweep && python 01_tradeoff_points.py
```
