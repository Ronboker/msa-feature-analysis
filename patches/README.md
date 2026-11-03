# Patches (optional — for history only)

You do **not** need these to run the project.  
Use `sp_alternative_fixed/` (Nimrod’s code with our fixes already inside).

These files only record what we changed relative to Nimrod’s public GitHub:

| File | What it is |
|---|---|
| `sp_alternative_local_changes_31oct.patch` | Diff vs `sp_alternative` (RankNet, ListNet/NDCG, aligner mask, …) |
| `sp_alternative_cpp_local_changes.patch` | Pair-count feature for the C++ tool (used only if you rebuild C++ features) |
| `archive/sp_alternative_local_changes.patch` | Older incomplete patch — ignore |

Main fixes in the Python patch / in `sp_alternative_fixed/`:

1. RankNet loss sign  
2. ListNet / approx-NDCG direction  
3. Aligners filtered with train/validation families  
