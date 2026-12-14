# GitHub privacy checklist

1. This archive contains code and reproducibility data only. Do not copy the manuscript, supplementary material, cover letter, response documents, or author experiment report into this repository.
2. The root `.gitignore` and the project-level `.gitignore` exclude Word and PDF manuscripts, common submission filenames, and local archive bundles. Check with `git status --ignored` before committing.
3. `.gitignore` does **not** protect a file that is already tracked or erase a file from Git history. If a manuscript was previously staged or committed, remove it from the index and inspect the repository history before pushing. If a confidential file was pushed, removing the latest copy is not enough; the history may need to be rewritten and the remote force-updated.
4. Repository visibility is a separate GitHub setting. If the entire source repository should not be public, change its visibility to **Private** in GitHub repository Settings → General → Danger Zone → Change repository visibility. Adding `.gitignore` does not make a public repository private.
5. Before every push, check `git status`, `git diff --cached --name-only`, and the GitHub repository file list. Confirm that only intended source, tests, and reproducibility data are staged.
