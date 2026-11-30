import re

from pydantic import BaseModel, ConfigDict


class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    source: str
    heading: str
    text: str


_HEADING = re.compile(r"^#{1,6}\s+(.*)$")


def _sections(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in text.splitlines():
        match = _HEADING.match(line)
        if match:
            sections.append((match.group(1).strip(), []))
        else:
            sections[-1][1].append(line)
    return [
        (heading, "\n".join(lines).strip()) for heading, lines in sections if "".join(lines).strip()
    ]


def _split_long(paragraph: str, size: int) -> list[str]:
    pieces: list[str] = []
    current = ""
    for word in paragraph.split():
        if current and len(current) + 1 + len(word) > size:
            pieces.append(current)
            current = word
        else:
            current = f"{current} {word}" if current else word
    if current:
        pieces.append(current)
    return pieces


def _tail(text: str, overlap: int) -> str:
    if overlap <= 0 or len(text) <= overlap:
        return ""
    cut = text[-overlap:]
    # Start the overlap on a word boundary so a chunk never opens mid-word.
    space = cut.find(" ")
    return cut[space + 1 :] if space != -1 else cut


def chunk_markdown(source: str, text: str, size: int, overlap: int) -> list[Chunk]:
    """Split a markdown document by heading, then pack paragraphs into windows of ~size chars.

    Consecutive windows within a section share `overlap` characters so a fact that straddles a
    boundary is still retrievable from either side.
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")

    chunks: list[Chunk] = []
    for heading, body in _sections(text):
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        pieces = [piece for p in paragraphs for piece in _split_long(" ".join(p.split()), size)]

        window = ""
        for piece in pieces:
            if window and len(window) + 2 + len(piece) > size:
                chunks.append(Chunk(id="", source=source, heading=heading, text=window))
                carry = _tail(window, overlap)
                window = f"{carry}\n\n{piece}" if carry else piece
            else:
                window = f"{window}\n\n{piece}" if window else piece
        if window:
            chunks.append(Chunk(id="", source=source, heading=heading, text=window))

    return [chunk.model_copy(update={"id": f"{source}#{i}"}) for i, chunk in enumerate(chunks)]
