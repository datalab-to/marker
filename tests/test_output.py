import pytest
from click.testing import CliRunner

from marker.output import output_exists
from marker.renderers.json import JSONOutput
from marker.scripts import convert

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize(
    ("output_format", "extension"),
    [("markdown", "md"), ("html", "html"), ("json", "json"), ("chunks", "json")],
)
def test_output_exists_checks_requested_extension(tmp_path, output_format, extension):
    for other_extension in {"md", "html", "json"} - {extension}:
        (tmp_path / f"report.{other_extension}").touch()

    assert not output_exists(str(tmp_path), "report", output_format)

    (tmp_path / f"report.{extension}").touch()

    assert output_exists(str(tmp_path), "report", output_format)


def test_output_exists_without_format_checks_any_extension(tmp_path):
    assert not output_exists(str(tmp_path), "report")

    (tmp_path / "report.html").touch()

    assert output_exists(str(tmp_path), "report")
    assert output_exists(str(tmp_path), "report", None)


def test_output_exists_rejects_invalid_format(tmp_path):
    with pytest.raises(ValueError, match="Invalid output format"):
        output_exists(str(tmp_path), "report", "invalid")


def test_skip_existing_only_skips_requested_format(tmp_path, monkeypatch):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "report.pdf").touch()
    (inputs / "already_done.pdf").touch()
    output = tmp_path / "output"
    report_dir = output / "report"
    report_dir.mkdir(parents=True)
    markdown = report_dir / "report.md"
    markdown.write_text("Existing Markdown", encoding="utf-8")
    completed_dir = output / "already_done"
    completed_dir.mkdir()
    completed_json = completed_dir / "already_done.json"
    completed_json.write_text('{"existing": true}', encoding="utf-8")

    class StubConverter:
        page_count = 1

        def __init__(self, **kwargs):
            pass

        def __call__(self, path):
            return JSONOutput(children=[], metadata={})

    monkeypatch.setattr(convert, "model_refs", {}, raising=False)
    monkeypatch.setattr(convert, "worker_init", lambda *_: None)
    monkeypatch.setattr(convert, "worker_exit", lambda: None)
    monkeypatch.setattr(
        convert.ConfigParser, "get_converter_cls", lambda self: StubConverter
    )

    result = CliRunner().invoke(
        convert.convert_cli,
        [
            str(inputs),
            "--output_dir",
            str(output),
            "--output_format",
            "json",
            "--skip_existing",
            "--mode",
            "no_ocr",
            "--workers",
            "1",
        ],
    )

    assert result.exit_code == 0, result.output
    assert (report_dir / "report.json").is_file(), result.output
    assert markdown.read_text(encoding="utf-8") == "Existing Markdown"
    assert completed_json.read_text(encoding="utf-8") == '{"existing": true}'
