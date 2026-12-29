import pytest

from marker.processors.line_merge import LineMergeProcessor
from marker.schema.blocks import Text
from marker.schema.polygon import PolygonBox
from marker.schema.text.line import Line

pytestmark = pytest.mark.cpu


def merged_bboxes(bboxes):
    """Run the merge on lines with these bboxes, and return the bboxes left in the block."""
    lines = [
        Line(polygon=PolygonBox.from_bbox(bbox), page_id=0, block_id=i)
        for i, bbox in enumerate(bboxes)
    ]
    block = Text(
        polygon=lines[0].polygon.merge([line.polygon for line in lines]),
        page_id=0,
        block_id=len(lines),
        structure=[line.id for line in lines],
    )
    LineMergeProcessor({"use_llm": True}).merge_lines(lines, block)
    return [line.polygon.bbox for line in lines if line.id in block.structure]


FULL_LINE = [0, 0, 200, 10]
LEFT, RIGHT = [0, 20, 100, 30], [101, 20, 200, 30]
MERGED = [0, 20, 200, 30]


def test_merge_split_line():
    assert merged_bboxes([LEFT, RIGHT]) == [MERGED]


def test_merge_split_line_after_unmerged_line():
    assert merged_bboxes([FULL_LINE, LEFT, RIGHT]) == [FULL_LINE, MERGED]


def test_merge_consecutive_split_lines():
    left, right = [0, 40, 100, 50], [101, 40, 200, 50]
    assert merged_bboxes([LEFT, RIGHT, left, right]) == [MERGED, [0, 40, 200, 50]]


def test_keep_separate_lines():
    bboxes = [FULL_LINE, MERGED, [0, 40, 200, 50]]
    assert merged_bboxes(bboxes) == bboxes
