from raglab.safety.grounding import check_citations


def test_grounded_when_all_citations_were_retrieved() -> None:
    report = check_citations("Overlap helps [chunking#2]. Again [chunking#2].", {"chunking#2"})
    assert report.cited == ["chunking#2"]
    assert report.grounded


def test_unknown_citation_is_ungrounded() -> None:
    report = check_citations("Made up [nowhere#9].", {"chunking#2"})
    assert report.unknown == ["nowhere#9"]
    assert not report.grounded


def test_no_citations_is_ungrounded() -> None:
    assert not check_citations("No sources here.", {"chunking#2"}).grounded
