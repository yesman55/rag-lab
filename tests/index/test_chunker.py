import itertools

import pytest

from raglab.index.chunker import chunk_markdown

DOC = """# Title

Intro paragraph.

## Section A

First paragraph of A.

Second paragraph of A.

## Section B

Only paragraph of B.
"""


def test_splits_by_heading_and_numbers_ids() -> None:
    chunks = chunk_markdown("doc", DOC, size=200, overlap=20)
    assert [c.heading for c in chunks] == ["Title", "Section A", "Section B"]
    assert [c.id for c in chunks] == ["doc#0", "doc#1", "doc#2"]
    assert "Second paragraph of A." in chunks[1].text


def test_windows_respect_size_and_overlap() -> None:
    body = "\n\n".join(f"Paragraph {i} " + "word " * 30 for i in range(6))
    chunks = chunk_markdown("long", f"# Long\n\n{body}", size=300, overlap=60)
    assert len(chunks) > 1
    for previous, current in itertools.pairwise(chunks):
        assert previous.text[-20:].split()[-1] in current.text
    assert all(len(c.text) <= 300 + 60 + 2 for c in chunks)


def test_long_paragraph_is_split_on_words() -> None:
    chunks = chunk_markdown("wide", "# W\n\n" + "token " * 200, size=100, overlap=0)
    assert len(chunks) > 1
    assert all(not c.text.startswith(" ") for c in chunks)


def test_overlap_must_be_smaller_than_size() -> None:
    with pytest.raises(ValueError, match="overlap"):
        chunk_markdown("x", "# X\n\ntext", size=50, overlap=50)
