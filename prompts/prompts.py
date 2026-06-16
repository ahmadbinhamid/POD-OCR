"""
VLM prompts for each BOL region.

Rules:
- Always request raw JSON only — no markdown, no explanation.
- Use <angle_bracket> placeholders in output schema — never real numbers.
- Chain-of-thought before JSON prevents small models from hallucinating.
"""

# ── Stamp / Receiving Area ────────────────────────────────────────────────────
STAMP_PROMPT = """You are reading the RECEIVING STAMP AREA of a Bill of Lading document.

This area contains pre-printed labels (DATE, SHORT, OVER, CARTONS, DAMAGE, PRINT NAME)
and handwritten values filled in next to those labels.
There may also be a company name printed at the top (e.g. INGRAM MICRO).

STEP 1 — Determine stamp_exists:
Set stamp_exists = true if ANY of the following are present:
  - A company name or logo printed in the area (e.g. INGRAM MICRO, CH ROBINSON)
  - Any handwritten value next to DATE, CARTONS, SHORT, OVER, or DAMAGE
Set stamp_exists = false ONLY if the entire area is completely blank with no writing at all.

STEP 2 — Read each field by finding its label and reading the value to its right:

DATE: Find "DATE" label → read the handwritten value on the same line.
  Return in MM/DD/YYYY format. If blank return null.

CARTONS (this is received_qty): Find "CARTONS" label → read the handwritten number next to it.
  This number is ONLY what is written next to the word CARTONS.
  Return as integer. If blank return null.

SHORT: Find "SHORT" label → read the handwritten number next to it.
  Return as integer. If blank return null.

OVER: Find "OVER" label → read the handwritten number next to it.
  Return as integer. If blank return null.

DAMAGE: Find "DAMAGE" label → read the handwritten number next to it.
  Return as integer. If blank return null.

STEP 3 — Return ONLY this JSON:
{"stamp_exists": <true|false>, "date": <"MM/DD/YYYY"|null>, "received_qty": <integer|null>, "short": <integer|null>, "damage": <integer|null>, "over": <integer|null>}

RULES:
- Return ONLY the JSON. No explanation, no markdown, no extra text.
- Every value must come from what is physically written in this image.
- If a field label exists but has no value next to it, return null for that field."""


# ── Customer Order Information Table ─────────────────────────────────────────
TABLE_PROMPT = """You are reading the CUSTOMER ORDER INFORMATION table of a Bill of Lading.

STEP 1 — Find the GRAND TOTAL row:
- Look at the BOTTOM of the table for a row labelled "GRAND TOTAL".
- This is the LAST data row. Ignore ALL other rows above it.
- Do NOT read from individual order lines (rows with order numbers).

STEP 2 — Read the #PKGS (PCS) column:
- In the GRAND TOTAL row, find the column labelled "#PKGS", "PCS", or "QTY (PCS)".
- Read the number printed in that cell.

STEP 3 — Return ONLY this JSON:
{"issued_qty": <integer|null>}

RULES:
- The value must be from the GRAND TOTAL row only.
- If unreadable or absent, use null.
- Return ONLY the JSON. No explanation, no markdown."""


# ── BOL Number (fallback — used when YOLO region crop fails) ─────────────────
BOL_FALLBACK_PROMPT = """You are extracting the Bill of Lading number from a BOL document header.

Look for text labelled "Bill of Lading:", "BOL#", "B/L Number", or similar.
Extract only the alphanumeric identifier that follows the label.

Return ONLY this JSON:
{"bol_number": <"NUMBER"|null>}

Rules:
- Return ONLY the JSON. No explanation, no markdown.
- Use null if no BOL number is found."""
