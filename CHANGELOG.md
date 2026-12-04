# Changelog

Releases before October 2026 are summarized in one line each. Their full notes are on the
[GitHub releases page](https://github.com/datalab-to/marker/releases).

## 2.2.1 - 2026-11-27

Changed:

- Requires surya-ocr 0.24 and indra-ocr 1.2.0.
- `torch` and `streamlit` are no longer dependencies.

## 2.2.0 - 2026-11-12

New:

- Four conversion modes, chosen with `--mode`: `no_ocr` (the PDF's text layer only, fastest),
  `fast` (in-process Indra ONNX layout, reading order and OCR, no server needed), `balanced` (sends
  tables, math, non-Latin scripts and scanned pages to Surya 2.5) and `vllm` (Surya 2.5 on every
  page). By default Marker uses `balanced` on CUDA GPUs and `fast` on CPU and Apple Silicon.
- `marker_gui` and `marker_server` open a built-in web viewer, replacing the Streamlit app: layout,
  line and reading-order overlays, stage timings, and Markdown, HTML, chunks and JSON output.
  `marker_server` also serves the REST API.
- `--stdout` prints the output; `--recursive` and `--skip_existing` convert folders and resume
  interrupted runs; `--keep_headers_footers` and `--keep_server`.
- `--skill` prints the bundled agent skill, and `--install_skill` installs it.

Changed:

- Up to 20x faster on CPU with the `fast` and `no_ocr` modes, and 88.9% on OmniParseBench in
  `balanced` mode.

Fixed:

- Layout, table and caption detection, handling of existing OCR text, and falling back to the
  Hugging Face model.

## 2.1.0 - 2026-10-29

Changed:

- Uses Surya 2.5 through surya-ocr 0.23. To stay on Surya 2, set
  `SURYA_MODEL_CHECKPOINT=datalab-to/surya-ocr-2`.

## 2.0.0 - 2026-07-20

- Marker 2: a rewrite for speed, full CPU support and accuracy, built on Surya OCR 2, a fast layout
  model and a faster pdftext. See the release notes to upgrade.

## 1.10.2 - 2026-01-31

- Model license added and LaTeX fixes from surya.

## 1.10.1 - 2025-09-30

- Arbitrary config can be passed, and a superscript and subscript check is fixed.

## 1.10.0 - 2025-09-24

- New layout model.

## 1.9.3 - 2025-09-09

- Quality improvements and a Modal deployment example.

## 1.9.2 - 2025-09-04

- Table fixes, and the image format is set when encoding images.

## 1.9.1 - 2025-09-02

- Fixes blank table cells.

## 1.9.0 - 2025-08-29

- Adds block mode.

## 1.8.5 - 2025-08-23

- Model weights move to an OpenRAIL license.

## 1.8.4 - 2025-08-20

- Optional block IDs in HTML output, retries on invalid JSON from Gemini, and more tokens for
  equations.

## 1.8.3 - 2025-08-04

- New OCR model, and an option to keep tables split across pages.

## 1.8.2 - 2025-07-15

- Image data in chunk output, and a smaller batch size on Apple Silicon.

## 1.8.1 - 2025-07-04

- Fixes LLM retries for Azure OpenAI and a missing block config.

## 1.8.0 - 2025-06-27

- Blank page detection, an image format option for OpenAI services, and better LLM retries.

## 1.7.5 - 2025-06-11

- Adds a block relabeling processor.

## 1.7.4 - 2025-06-02

- Better line merging, an option to drop repeated text, and annotation fixes.

## 1.7.3 - 2025-05-22

- Fixes HTML spans and table parsing.

## 1.7.2 - 2025-05-20

- Fixes passing config.

## 1.7.1 - 2025-05-19

- Works with click 8.2.0.

## 1.7.0 - 2025-05-19

- New OCR model and structured extraction (beta).

## 1.6.2 - 2025-03-26

- Adds an OpenAI-compatible LLM service, and flattens pages when extracting images.

## 1.6.1 - 2025-03-04

- Fixes stripping existing OCR text.

## 1.6.0 - 2025-02-28

- Converts DOCX, PPTX, XLSX, HTML and EPUB files, and detects inline math.

## 1.5.5 - 2025-02-19

- Fixes missing text in LLM layout mode.

## 1.5.4 - 2025-02-19

- Minor fixes.

## 1.5.3 - 2025-02-19

- Fixes reopening and deleting PDFs on Windows.

## 1.5.2 - 2025-02-14

- Fixes starting the LLM service with no default set.

## 1.5.1 - 2025-02-14

- Fixes OCR on documents with a mix of good and bad pages.

## 1.5.0 - 2025-02-13

- Batches LLM requests, supports local models and handles inline math.

## 1.4.0 - 2025-02-11

- LLM mode handles references and superscripts.

## 1.3.5 - 2025-02-06

- LLM mode uses Gemini Flash 2.0.

## 1.3.4 - 2025-01-31

- Fixes running on Apple Silicon (MPS) with PyTorch 2.6.

## 1.3.3 - 2025-01-29

- New LaTeX model, and the Streamlit app shows extracted blocks.

## 1.3.2 - 2025-01-27

- Fixes blocks hidden around tables and tables that weren't OCRed.

## 1.3.1 - 2025-01-24

- Fixes equations and tables in LLM mode, and the `convert.py` script.

## 1.3.0 - 2025-01-24

- New table model, PDF links and references, and a context manager for `PdfProvider`.

## 1.2.7 - 2025-01-20

- Removes unreleased code from the CLI scripts.

## 1.2.6 - 2025-01-19

- CLI scripts no longer need the server dependencies.

## 1.2.5 - 2025-01-19

- Fixes CLI scripts broken in 1.2.4.

## 1.2.4 - 2025-01-14

- Fixes nested section headers.

## 1.2.3 - 2025-01-03

- Handles mismatched math delimiters.

## 1.2.2 - 2025-01-02

- Fixes the progress bar.

## 1.2.1 - 2025-01-02

- Fixes an import error in 1.2.0.

## 1.2.0 - 2025-01-02

- Optional LLM mode for higher quality, better OCR decisions, and a faster layout model.

## 1.1.0 - 2024-12-12

- Fixes `output_dir` in `chunk_convert.sh`.

## 1.0.2 - 2024-12-03

- Fixes Python 3.10 and quote positions, and saves images as JPEG by default.

## 1.0.1 - 2024-12-03

- Nested lists, blockquotes and a fixed API server.

## 1.0.0 - 2024-11-27

- Marker 1: a new document model with providers, processors and renderers, and the Surya layout
  model.

## 0.3.10 - 2024-10-31

- 10-15% faster, and a simple API server.

## 0.3.9 - 2024-10-25

- Page separators show the page number, and form fields are flattened before conversion.

## 0.3.8 - 2024-10-24

- Fixes conversion with `start_page` on documents with tables.

## 0.3.7 - 2024-10-23

- Removes threading, which failed on some devices.

## 0.3.6 - 2024-10-23

- About 20% faster end to end, and OCR edge-case fixes.

## 0.3.5 - 2024-10-23

- Fixes boxes after OCR and resizing.

## 0.3.4 - 2024-10-22

- Fixes zero-area table boxes.

## 0.3.3 - 2024-10-22

- Better layout and heading levels.

## 0.3.2 - 2024-10-21

- Configurable batch size for the table model.

## 0.3.1 - 2024-10-18

- Fixes for Apple Silicon with PyTorch 2.5 and for headings.

## 0.3.0 - 2024-10-17

- A new table model and better Markdown output.

## 0.2.17 - 2024-08-19

- No need to set the language, a GUI demo app, and a fix for an OCR memory leak.

## 0.2.16 - 2024-07-12

- Much faster on CPU and Apple Silicon with new Surya models.

## 0.2.15 - 2024-06-30

- Works with newer transformers versions.

## 0.2.14 - 2024-06-17

- Optional page separators, and fixes for file names with dots and images at the end of blocks.

## 0.2.13 - 2024-05-30

- Fixes the device check.

## 0.2.12 - 2024-05-29

- Converts a page range with `start_page` and `max_pages`.

## 0.2.11 - 2024-05-28

- Supports Python 3.12 and uses less VRAM per process.

## 0.2.10 - 2024-05-28

- Faster OCR and text extraction, and fewer unnecessary OCR passes.

## 0.2.9 - 2024-05-23

- Parallel text extraction.

## 0.2.8 - 2024-05-18

- OCR about 2.5x faster.

## 0.2.7 - 2024-05-17

- Faster OCR, line detection and layout.

## 0.2.6 - 2024-05-16

- Fixes a memory leak on long documents.

## 0.2.5 - 2024-05-10

- A full rewrite: saves images, better tables, reading order and OCR, and installs with pip alone.
