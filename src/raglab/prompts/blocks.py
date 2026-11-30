from raglab.index.store import Hit


def format_hits(hits: list[Hit]) -> str:
    """Render search hits as tagged blocks the model can cite by id."""
    if not hits:
        return "No matching passages were found in the knowledge base."
    return "\n\n".join(
        f'<passage id="{hit.chunk.id}" source="{hit.chunk.source}" section="{hit.chunk.heading}">\n'
        f"{hit.chunk.text}\n</passage>"
        for hit in hits
    )
