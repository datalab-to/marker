---
name: release
description: Prepare a release of this package - bump the version in pyproject.toml and write its CHANGELOG.md section in the format CONTRIBUTING.md describes. Use when asked to bump the version, cut or prepare a release, or write changelog notes. Merging the bump to the default branch publishes to PyPI.
---

# Preparing a release

In this repo, merging a version bump to the default branch is the release. The Release workflow
sees a version with no tag, then builds the package, uploads it to PyPI, tags `v<version>` and
creates the GitHub release. The release notes are the version's `CHANGELOG.md` section, followed
by a list of the pull requests merged since the last release.

So the release PR holds the new version (with the lockfile and any other copies of it) and its
changelog section, nothing else. Bump the version only when a maintainer asks.

## 1. Pick the version

- Find the current version in `pyproject.toml` (`[project]`, or `[tool.poetry]`) and the last
  release tag: `git describe --tags --abbrev=0 --match 'v*'`. Release tags are `v<version>`; the
  `--match` skips other tags, such as ones for model weights.
- Use semantic versioning: patch for fixes only, minor for new features, major for breaking
  changes. Below 1.0, a breaking change bumps the minor version.
- If the maintainer named a version, use it.

## 2. Bump it

- Change `version` in `pyproject.toml`.
- If the repo has `uv.lock`, run `uv lock`: the lock records the package's own version.
- Search for the old version anywhere else (`git grep -n '<old version>'`), such as a
  `__version__` string or the README, and update the copies that describe this package.

## 3. Write the changelog section

List what changed since the last release:

```bash
last=$(git describe --tags --abbrev=0 --match 'v*')
git log --oneline "$last"..HEAD
gh pr list --state merged --search "merged:>=$(git log -1 --format=%cs "$last")" --json number,title
```

For the first release, there's no tag: describe what the package does now.

Pull request titles are Conventional Commits (`<type>(<scope>)!: <description>`), so their types
give a first sort. Then read each change: the groups are about what users notice, not the type.

| Title | Changelog group |
|---|---|
| `feat` | New |
| `fix` | Fixed |
| `perf`, or a `refactor` users notice | Changed |
| `!` before the colon, any type | Breaking |
| `docs`, `test`, `ci`, `build`, `chore`, other `refactor` | Usually left out |

Add a section at the top of `CHANGELOG.md`, under `# Changelog`:

```markdown
## 1.4.0 - 2026-11-27

New:

- `convert` accepts a folder and processes every file in it.

Fixed:

- Tables that span two pages are no longer split in two.
```

- The heading is `## <version> - <YYYY-MM-DD>`, dated the day you expect the PR to merge. If that
  changes, fix the date before it merges.
- Group entries under "New:", "Changed:", "Fixed:" and "Breaking:". Leave out empty groups.
- Write for users of the package, not as commit messages: what they can now do, what works better,
  and what they must change. Start with "Breaking:" anything that needs users to change code,
  config or install, and say what to change.
- Leave out tests, CI, refactors and internal tooling unless users notice them.
- Don't list pull request numbers; the release notes add that list.

## 4. Open the PR

- Title it `chore(release): <version>`. Fill in the PR template.
- Where the repo uses the changelog check, it fails a PR that changes the version without a
  non-empty section for it.
- After a maintainer merges, the Release workflow runs on its own. If it fails partway, use "Re-run
  failed jobs" on the same run. Don't create the tag or the GitHub release by hand: the workflow
  skips versions that already have a tag.
