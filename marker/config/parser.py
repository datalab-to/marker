import json
import os
from typing import Dict

import click

from marker.converters.pdf import PdfConverter
from marker.logger import get_logger
from marker.renderers.chunk import ChunkRenderer
from marker.renderers.html import HTMLRenderer
from marker.renderers.json import JSONRenderer
from marker.renderers.markdown import MarkdownRenderer
from marker.settings import settings
from marker.util import classes_to_strings, parse_range_str, strings_to_classes

logger = get_logger()


class ConfigParser:
    def __init__(self, cli_options: dict):
        self.cli_options = cli_options

    @staticmethod
    def common_options(fn):
        fn = click.option(
            "--output_dir",
            type=click.Path(exists=False),
            required=False,
            default=settings.OUTPUT_DIR,
            help="Directory to save output.",
        )(fn)
        fn = click.option("--debug", "-d", is_flag=True, help="Enable debug mode.")(fn)
        fn = click.option(
            "--output_format",
            type=click.Choice(["markdown", "json", "html", "chunks"]),
            default="markdown",
            help="Format to output results in.",
        )(fn)
        fn = click.option(
            "--processors",
            type=str,
            default=None,
            help="Comma separated list of processors to use.  Must use full module path.",
        )(fn)
        fn = click.option(
            "--config_json",
            type=str,
            default=None,
            help="Path to JSON file with additional configuration.",
        )(fn)
        fn = click.option(
            "--disable_multiprocessing",
            is_flag=True,
            default=False,
            help="Run pdftext extraction single-process (sets pdftext_workers=1).",
        )(fn)
        fn = click.option(
            "--disable_image_extraction",
            is_flag=True,
            default=False,
            help="Disable image extraction.",
        )(fn)
        # these are options that need a list transformation, i.e splitting/parsing a string
        fn = click.option(
            "--page_range",
            type=str,
            default=None,
            help="Page range to convert, specify comma separated page numbers or ranges.  Example: 0,5-10,20",
        )(fn)

        # we put common options here
        fn = click.option(
            "--converter_cls",
            type=str,
            default=None,
            help="Converter class to use.  Defaults to PDF converter.",
        )(fn)
        fn = click.option(
            "--llm_service",
            type=str,
            default=None,
            help="LLM service to use - should be full import path, like marker.services.gemini.GoogleGeminiService",
        )(fn)
        fn = click.option(
            "--keep_headers_footers",
            is_flag=True,
            default=False,
            help="Keep running page headers and footers in the output instead of stripping them.",
        )(fn)
        fn = click.option(
            "--keep_server",
            is_flag=True,
            default=False,
            help="Keep the Surya inference server (vLLM/llama.cpp) running after this command exits so later commands reuse it.",
        )(fn)
        fn = click.option(
            "--mode",
            type=click.Choice(
                [
                    "auto",
                    "no_ocr",
                    "fast",
                    "balanced",
                    "vllm",
                    "indra",
                    "surya",
                    "accurate",
                ]
            ),
            default=None,
            help="Conversion mode. 'no_ocr' disables OCR and uses lightweight models on "
            "the PDF text layer. 'fast' / 'indra' uses in-process Indra ONNX layout and "
            "OCR. 'balanced' uses smart routing (pdftext + Indra on clean prose, Surya VLM "
            "on tables/math/CJK/scanned pages). 'vllm' ('surya'/'accurate') runs full-page "
            "Surya VLM OCR on every page. 'auto' (default) picks 'balanced' on GPU and 'fast' on CPU/MPS.",
        )(fn)
        return fn

    def generate_config_dict(self) -> Dict[str, any]:
        config = {}
        output_dir = self.cli_options.get("output_dir", settings.OUTPUT_DIR)
        for k, v in self.cli_options.items():
            # None means "not provided". Explicit falsy values (False, 0) are
            # real settings and must flow through - dropping them made it
            # impossible to turn a default-True option off from the CLI.
            if v is None:
                continue

            match k:
                case "debug":
                    if v:
                        config["debug_pdf_images"] = True
                        config["debug_layout_images"] = True
                        config["debug_json"] = True
                        config["debug_data_folder"] = output_dir
                case "page_range":
                    if v:
                        config["page_range"] = parse_range_str(v)
                case "config_json":
                    if v:
                        with open(v, "r", encoding="utf-8") as f:
                            config.update(json.load(f))
                case "disable_multiprocessing":
                    if v:
                        config["pdftext_workers"] = 1
                case "disable_image_extraction":
                    if v:
                        config["extract_images"] = False
                case "keep_headers_footers":
                    if v:
                        config["keep_pageheader_in_output"] = True
                        config["keep_pagefooter_in_output"] = True
                case "keep_server":
                    if v:
                        os.environ["SURYA_INFERENCE_KEEP_ALIVE"] = "1"
                case "mode":
                    if v and v != "auto":
                        config["mode"] = v
                case _:
                    config[k] = v

        # Backward compatibility for google_api_key
        if settings.GOOGLE_API_KEY:
            config["gemini_api_key"] = settings.GOOGLE_API_KEY

        # Env-configured OpenAI-compatible service, mirroring the GOOGLE_API_KEY
        # special case: makes OpenAIService reachable from the server/REST path.
        # Explicitly provided llm_service always wins. When both OPENAI_API_KEY
        # and GOOGLE_API_KEY are set, OpenAI takes precedence (deterministic).
        if settings.OPENAI_API_KEY:
            config.setdefault("openai_api_key", settings.OPENAI_API_KEY)
        if settings.OPENAI_BASE_URL:
            config.setdefault("openai_base_url", settings.OPENAI_BASE_URL)
        if settings.OPENAI_MODEL:
            config.setdefault("openai_model", settings.OPENAI_MODEL)

        return config

    def get_llm_service(self):
        # Only return an LLM service when use_llm is enabled
        if not self.cli_options.get("use_llm", False):
            return None

        service_cls = self.cli_options.get("llm_service", None)
        if service_cls is None:
            # Env-configured OpenAI service takes precedence over the Gemini
            # default (mirrors the GOOGLE_API_KEY special case above)
            if settings.OPENAI_API_KEY:
                service_cls = "marker.services.openai.OpenAIService"
            else:
                service_cls = "marker.services.gemini.GoogleGeminiService"
        return service_cls

    def get_renderer(self):
        match self.cli_options["output_format"]:
            case "json":
                r = JSONRenderer
            case "markdown":
                r = MarkdownRenderer
            case "html":
                r = HTMLRenderer
            case "chunks":
                r = ChunkRenderer
            case _:
                raise ValueError("Invalid output format")
        return classes_to_strings([r])[0]

    def get_processors(self):
        processors = self.cli_options.get("processors", None)
        if processors is not None:
            processors = processors.split(",")
            for p in processors:
                try:
                    strings_to_classes([p])
                except Exception as e:
                    logger.error(f"Error loading processor: {p} with error: {e}")
                    raise

        return processors

    def get_converter_cls(self):
        converter_cls = self.cli_options.get("converter_cls", None)
        if converter_cls is not None:
            try:
                return strings_to_classes([converter_cls])[0]
            except Exception as e:
                logger.error(
                    f"Error loading converter: {converter_cls} with error: {e}"
                )
                raise

        return PdfConverter

    def get_output_folder(self, filepath: str, base_in_folder: str | None = None):
        output_dir = self.cli_options.get("output_dir", settings.OUTPUT_DIR)
        fname_base = os.path.splitext(os.path.basename(filepath))[0]
        if base_in_folder:
            try:
                rel_dir = os.path.dirname(
                    os.path.relpath(
                        os.path.abspath(filepath), os.path.abspath(base_in_folder)
                    )
                )
                if rel_dir and rel_dir != "." and not rel_dir.startswith(".."):
                    output_dir = os.path.join(output_dir, rel_dir)
            except ValueError:
                pass
        output_dir = os.path.join(output_dir, fname_base)
        os.makedirs(output_dir, exist_ok=True)
        return output_dir

    def get_base_filename(self, filepath: str):
        basename = os.path.basename(filepath)
        return os.path.splitext(basename)[0]
