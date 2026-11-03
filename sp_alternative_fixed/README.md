# sp_alternative_fixed

Nimrod Serok’s MSA-DL code (from https://github.com/nimrodSerokTAU/sp_alternative, commit 766a6a6)
with our few bug fixes already applied. **This is the model code you run.**

Fixes inside:

1. RankNet loss sign  
2. ListNet / approx-NDCG direction  
3. Aligner labels filtered with train/validation families (`per_aligner`)

After `./setup.sh` in the repo root, `../sp_alternative` is a symlink here so
`merge_feature` scripts find the code.

You do not need to apply anything from `../patches/` to use this folder.
