import json
import re
from datetime import datetime


def parse_date(value: str | None) -> str | None:
    """Normalise a raw date string to MM/DD/YYYY. Returns None on failure."""
    if not value:
        return None

    value = value.strip()
    formats = [
        "%m/%d/%Y",
        "%m-%d-%Y",
        "%m/%d/%y",
        "%m-%d-%y",
        "%Y-%m-%d",
        "%d/%m/%Y",
        "%B %d, %Y",
        "%b %d, %Y",
    ]
    for fmt in formats:
        try:
            return datetime.strptime(value, fmt).strftime("%m/%d/%Y")
        except ValueError:
            continue

    # Try partial: 10.25 → assume MM.DD of current year
    partial = re.match(r"^(\d{1,2})[.\-/](\d{1,2})$", value)
    if partial:
        m, d = partial.groups()
        year = datetime.now().year
        try:
            return datetime(year, int(m), int(d)).strftime("%m/%d/%Y")
        except ValueError:
            pass

    return None


def parse_int_or_null(value) -> int | None:
    """Cast to int, stripping any non-numeric chars. Returns None on failure."""
    if value is None:
        return None
    try:
        cleaned = re.sub(r"[^\d]", "", str(value))
        return int(cleaned) if cleaned else None
    except (ValueError, TypeError):
        return None


def parse_bol_number(value: str | None) -> str | None:
    """Strip whitespace and common OCR noise from a BOL number string."""
    if not value:
        return None
    cleaned = re.sub(r"[^\w\-]", "", value.strip())
    return cleaned if cleaned else None


def safe_json_parse(text: str) -> dict:
    """
    Extract and parse the first JSON object from a VLM response.
    VLMs sometimes wrap JSON in markdown code fences — this handles that.
    """
    # Strip markdown fences if present
    text = re.sub(r"```(?:json)?", "", text).strip()

    # Find first { ... } block
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {}

    try:
        return json.loads(match.group())
    except json.JSONDecodeError:
        return {}
