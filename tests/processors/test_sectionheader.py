from marker.processors.sectionheader import SectionHeaderProcessor


def test_bucket_headings_clusters_jittered_heights_together():
    # Heights with sub-pixel rendering jitter around two distinct sizes.
    # Without clamping n_clusters to the number of distinct heights,
    # KMeans splits the near-identical values across extra clusters and
    # invents heading levels (see issue #1100).
    processor = SectionHeaderProcessor()
    heights = [11.9, 12.0, 12.1, 17.9, 18.0, 18.1]
    heading_ranges = processor.bucket_headings(heights)

    assert len(heading_ranges) == 2
    # Ranges are sorted in descending order and do not overlap.
    assert heading_ranges[0][0] > heading_ranges[1][1]


def test_bucket_headings_returns_empty_for_single_distinct_height():
    # All headers share one size: there is nothing to bucket, so no ranges
    # are produced and callers fall back to the default heading level.
    processor = SectionHeaderProcessor()
    heading_ranges = processor.bucket_headings([12.0] * 6)

    assert heading_ranges == []
