# what `shape` stores, so a checkpoint written before a change to it is refetched
FIELDS = (
    "name", "sort-name", "type", "gender", "disambiguation", "country",
    "area", "begin-area", "begin", "end", "ended", "genres", "tags",
)  # fmt: skip


def text(value: str | None) -> str:
    return value or ""


def name_of(entity: dict | None) -> str:
    return text((entity or {}).get("name"))


def tags_by_votes(artist: dict) -> dict[str, int]:
    """Tag names mapped to their vote counts, most voted first."""
    tags = sorted(artist.get("tags", []), key=lambda tag: tag["count"], reverse=True)
    return {tag["name"]: tag["count"] for tag in tags}


def shape(artist: dict, genres: set[str]) -> dict:
    """Reduce an API response to the fields worth storing.

    Args:
        artist: One artist from a search or lookup response.
        genres: The genre vocabulary, which tells genres apart from other tags such as `british`.

    Returns:
        The stored record for that artist.
    """
    tags = tags_by_votes(artist)
    life_span = artist.get("life-span") or {}

    return {
        "name": artist["name"],
        "sort-name": artist["sort-name"],
        "type": text(artist.get("type")),
        "gender": text(artist.get("gender")),
        "disambiguation": text(artist.get("disambiguation")),
        "country": text(artist.get("country")),
        "area": name_of(artist.get("area")),
        "begin-area": name_of(artist.get("begin-area")),
        "begin": text(life_span.get("begin")),
        "end": text(life_span.get("end")),
        "ended": bool(life_span.get("ended")),
        "genres": [name for name in tags if name in genres],
        "tags": tags,
    }


def is_current(record: dict) -> bool:
    """Whether a stored record holds exactly the fields `shape` emits."""
    return record.keys() == set(FIELDS)
