import pytest
from bs4 import BeautifulSoup
from PIL import Image

from marker.config.parser import ConfigParser
from marker.renderers.chunk import ChunkRenderer
from marker.schema.blocks.picture import Picture
from marker.schema.document import Document
from marker.schema.groups.figure import FigureGroup
from marker.schema.groups.page import PageGroup
from marker.schema.polygon import PolygonBox


@pytest.mark.config({"page_range": [0]})
def test_chunk_renderer(pdf_document):
    renderer = ChunkRenderer()
    chunk_output = renderer(pdf_document)
    blocks = chunk_output.blocks
    page_info = chunk_output.page_info

    assert 12 <= len(blocks) <= 16
    assert blocks[0].block_type == "SectionHeader"
    assert page_info[0]["bbox"] is not None
    assert page_info[0]["polygon"] is not None

    figure_groups = [block for block in blocks if block.block_type == "FigureGroup"]
    figures = [block for block in blocks if block.block_type == "Figure"]
    captions = [block for block in blocks if block.block_type == "Caption"]

    assert len(figure_groups) == 1
    assert len(figures) == 0
    assert len(captions) == 0

    figure_group = figure_groups[0]
    assert figure_group.images is not None
    assert len(figure_group.images) == 1
    assert "<img src='/page/0/Figure/" in figure_group.html


@pytest.mark.cpu
@pytest.mark.parametrize("disable_image_extraction", [True, False])
def test_chunk_renderer_image_extraction(disable_image_extraction):
    polygon = PolygonBox.from_bbox([0, 0, 20, 20])
    picture = Picture(
        polygon=polygon,
        page_id=0,
        block_id=0,
        description="A sample picture",
        highres_image=Image.new("RGB", (20, 20)),
    )
    group = FigureGroup(polygon=polygon, page_id=0, block_id=1, structure=[picture.id])
    page = PageGroup(
        polygon=polygon, page_id=0, children=[picture, group], structure=[group.id]
    )
    document = Document(filepath="sample.pdf", pages=[page])
    config = ConfigParser(
        {"disable_image_extraction": disable_image_extraction}
    ).generate_config_dict()

    (chunk,) = ChunkRenderer(config)(document).blocks
    soup = BeautifulSoup(chunk.html, "html.parser")
    assert "A sample picture" in soup.get_text()
    if disable_image_extraction:
        assert chunk.images == {}
        assert soup.find("img") is None
    else:
        (image,) = soup.find_all("img")
        assert image["src"] == str(picture.id)
        assert chunk.images is not None
        assert chunk.images[image["src"]]
