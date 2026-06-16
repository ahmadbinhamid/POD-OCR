from utils.validators import parse_date, parse_int_or_null, parse_bol_number


class ResultParser:
    """
    Merges raw extraction outputs from all three regions into the
    final validated JSON schema.
    """

    def parse(
        self,
        bol_raw: str | None,
        stamp_raw: dict,
        table_raw: dict,
    ) -> dict:
        return {
            "bol_number": parse_bol_number(bol_raw),
            "stamp_exists": bool(stamp_raw.get("stamp_exists", False)),
            "date": parse_date(stamp_raw.get("date")),
            "received_qty": parse_int_or_null(stamp_raw.get("received_qty")),
            "issued_qty": parse_int_or_null(table_raw.get("issued_qty")),
            "over": parse_int_or_null(stamp_raw.get("over")),
            "damage": parse_int_or_null(stamp_raw.get("damage")),
            "short": parse_int_or_null(stamp_raw.get("short")),
        }
