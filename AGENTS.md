# marker

Marker converts PDFs, images and Office documents (DOCX, PPTX, XLSX, HTML, EPUB) to markdown,
JSON, chunks and HTML. It runs layout, reading order and OCR with the Surya and Indra models.
Published to PyPI as `marker-pdf`. User documentation: the README and
[docs.datalab.to](https://docs.datalab.to).

## Layout

| Path | What it is |
| --- | --- |
| `marker/` | The library: providers (input formats), builders, processors, renderers, converters, LLM services |
| `marker/scripts/` | The CLI entry points: `marker`, `marker_single`, `marker_gui`, `marker_server` |
| `marker/skills/SKILL.md` | The agent skill shipped with the package |
| `tests/` | Unit and end-to-end tests. Tests marked `cpu` run without a GPU or inference server; the rest need a GPU |
| `benchmarks/` | The OmniParseBench, olmOCR-bench and throughput harness behind the README's numbers |
| `examples/` | Deployment examples, such as Modal |

## Setup and checks

```bash
uv sync --frozen --group dev --extra full   # CI also installs pango, cairo and other weasyprint libs with apt
uv run pytest -m cpu                         # what CI runs on every PR
uv run pre-commit run --files <changed files>   # ruff lint and format
```

Many existing files don't pass ruff yet, and CI doesn't run it. Run it on the files you change
only. Tests that use the `datalab-to/pdfs` dataset need `HF_TOKEN`; without it they skip.

GPU tests run the full suite, `uv run pytest`, and CLI smoke tests on a self-hosted GPU runner from
`gpu.yml`. A pull request from a branch in this repo starts them on its own. A fork's pull request
runs them only after a maintainer reviews it and starts them.

## Rules

- Follow the [org guide](https://github.com/datalab-to/.github/blob/main/CONTRIBUTING.md).
  Write PR descriptions with the headings in the PR template.
- Title PRs as Conventional Commits, `<type>(<scope>): <description>`; the guide lists the types.
  Add a scope naming the part of the repo you changed, usually a package or top-level folder
  (`fix(cli): ...`); leave it out only when no single part fits. PRs are squash-merged, so the
  title becomes the commit message.
- Keep each PR to one change. Match the patterns and tests near the code you change, and don't
  reformat unrelated files.
- Run the smallest relevant checks first, and say in the PR which checks you didn't run and why.
- Don't bump the version or edit `CHANGELOG.md` unless a maintainer asks: merging a version bump
  publishes to PyPI. When asked, load the `release` skill.
- When you change a CLI flag, Python API or output format, update `marker/skills/SKILL.md` and
  the README to match.
- Don't commit model weights, API keys, or sample documents you don't have the rights to share.

## Skills

Skills live in `.agents/skills/`; `.claude/skills` is a link to the same folder.

- `marker`: how to use the package. A link to the `marker/skills/` folder, the skill the package
  ships.
- `release`: bump the version and write the changelog section.
