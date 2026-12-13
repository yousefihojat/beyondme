"""Reading a file: text out of images, PDFs and notes, plus key fields.

Images and scanned PDF pages are read by the chat model (it can see);
PDFs with a text layer are read directly. Then the model fills in the
fields (type, issuer, dates, total) as JSON. Dates are converted in code.
"""

from __future__ import annotations

import base64
import io
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from beyondme.config import Settings
from beyondme.dates import parse_date
from beyondme.llm import ChatModel, Message
from beyondme.text import normalize_digits

IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp", ".heic", ".heif"}
TEXT_TYPES = {".txt", ".md"}
SUPPORTED_TYPES = IMAGE_TYPES | TEXT_TYPES | {".pdf"}

DOC_TYPES = ["receipt", "invoice", "id_document", "contract", "letter", "insurance", "bank_statement",
             "medical", "certificate", "note", "other"]

MAX_IMAGE_SIDE = 2000
MAX_FIELD_TEXT = 12000  # characters of a long document used to fill in the fields
SCANNED_PAGE_MIN_CHARS = 25

_FIELD_PROPERTIES: dict[str, Any] = {
    "doc_type": {"type": "string", "enum": DOC_TYPES},
    "language": {"type": "string", "enum": ["de", "en", "fa", "other"]},
    "title": {"type": "string"},
    "issuer": {"type": ["string", "null"]},
    "holder": {"type": ["string", "null"]},
    "date": {"type": ["string", "null"]},
    "expiry_date": {"type": ["string", "null"]},
    "total": {"type": ["number", "null"]},
    "currency": {"type": ["string", "null"]},
    "summary": {"type": "string"},
}
FIELDS_SCHEMA = {"type": "object", "properties": _FIELD_PROPERTIES, "required": list(_FIELD_PROPERTIES)}
IMAGE_SCHEMA = {"type": "object", "properties": {**_FIELD_PROPERTIES, "text": {"type": "string"}},
                "required": [*_FIELD_PROPERTIES, "text"]}
TRANSCRIBE_SCHEMA = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}

FIELD_RULES = """Fields:
- doc_type: one of the allowed types.
- language: main language of the document (de, en, fa or other).
- title: a short title of at most 6 words in the document's language, e.g. the shop name for a receipt,
  "Personalausweis" for a German ID card, or the subject of a letter. Spell words correctly.
- issuer: the shop, company, insurer or authority that issued the document - never the customer. null if not printed.
- holder: the person the document belongs to or is addressed to. null if not printed.
- date: the purchase, issue or letter date exactly as printed. Not a birth date. null if none.
- expiry_date: the date it expires, is valid until, or a deadline to act by, exactly as printed. null if none.
- total: the final amount to pay, as a number (no thousands separators). null if none.
- currency: e.g. EUR, USD, IRR (Rial), IRT (Toman). null if none.
- summary: one sentence in the document's language saying what it is.
Copy names, numbers and dates exactly; do not guess values that are not printed."""

IMAGE_PROMPT = ("Read this document image.\n" + FIELD_RULES +
                "\n- text: a complete transcription of all text in reading order, in the original language and "
                "script, one printed line per line.")
TEXT_PROMPT = "Here is the text of a document.\n" + FIELD_RULES + "\n\nDocument text:\n"
TRANSCRIBE_PROMPT = ("Transcribe all text on this page in reading order, in the original language and script, "
                     "one printed line per line. Return JSON with the key text.")


@dataclass
class Extracted:
    text: str
    fields: dict[str, Any]
    extractor: str
    pages: int = 1


def image_to_base64(path: Path) -> str:
    """Load an image (HEIC via macOS sips), shrink it to MAX_IMAGE_SIDE, return JPEG as base64."""
    with tempfile.TemporaryDirectory() as tmp:
        source = path
        if path.suffix.lower() in (".heic", ".heif"):
            if not shutil.which("sips"):
                raise ValueError("HEIC photos need macOS (sips) to convert")
            source = Path(tmp) / "converted.jpg"
            subprocess.run(["sips", "-s", "format", "jpeg", str(path), "--out", str(source)],
                           check=True, capture_output=True)
        with Image.open(source) as image:
            return _encode(image)


def _encode(image: Image.Image) -> str:
    image = image.convert("RGB")
    image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return base64.b64encode(buffer.getvalue()).decode()


def clean_fields(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize what the model returned and add ISO dates computed in code."""
    fields = {key: raw.get(key) for key in _FIELD_PROPERTIES}
    if fields.get("doc_type") not in DOC_TYPES:
        fields["doc_type"] = "other"
    for key in ("title", "issuer", "holder", "date", "expiry_date", "currency", "summary"):
        value = fields.get(key)
        fields[key] = " ".join(str(value).split()) if value not in (None, "") else None
    fields["title"] = fields["title"] or ""
    total = fields.get("total")
    fields["total"] = float(total) if isinstance(total, (int, float)) and not isinstance(total, bool) else None
    if fields["currency"]:
        fields["currency"] = normalize_digits(fields["currency"])
    date = parse_date(fields["date"])
    expiry = parse_date(fields["expiry_date"])
    fields["date_iso"] = date.isoformat() if date else None
    fields["expiry_date_iso"] = expiry.isoformat() if expiry else None
    return fields


class Extractor:
    def __init__(self, client: ChatModel, settings: Settings) -> None:
        self.client = client
        self.settings = settings
        self.options = {"temperature": 0, "num_ctx": settings.num_ctx}

    def extract(self, path: Path) -> Extracted:
        suffix = path.suffix.lower()
        if suffix in IMAGE_TYPES:
            return self._image(path)
        if suffix == ".pdf":
            return self._pdf(path)
        if suffix in TEXT_TYPES:
            text = path.read_text(encoding="utf-8", errors="replace")
            return Extracted(text=text, fields=self._fields_from_text(text), extractor="text")
        raise ValueError(f"unsupported file type: {suffix or path.name}")

    def _image(self, path: Path) -> Extracted:
        data = self.client.chat_json([Message("user", IMAGE_PROMPT, images=(image_to_base64(path),))],
                                     model=self.settings.vision_model, schema=IMAGE_SCHEMA, options=self.options)
        text = str(data.pop("text", "") or "")
        return Extracted(text=text, fields=clean_fields(data), extractor=f"vision:{self.settings.vision_model}")

    def _pdf(self, path: Path) -> Extracted:
        import pypdfium2 as pdfium

        pages: list[str] = []
        scanned = 0
        pdf = pdfium.PdfDocument(str(path))
        try:
            for page in pdf:
                textpage = page.get_textpage()
                text = textpage.get_text_bounded().strip()
                textpage.close()
                if len(text) < SCANNED_PAGE_MIN_CHARS:
                    text = self._transcribe(_encode(page.render(scale=2).to_pil()))
                    scanned += 1
                page.close()
                pages.append(text)
        finally:
            pdf.close()
        full = "\n\n".join(p for p in pages if p)
        extractor = "pdf-text" if not scanned else f"pdf-text+vision:{self.settings.vision_model} ({scanned} scanned)"
        return Extracted(text=full, fields=self._fields_from_text(full), extractor=extractor, pages=len(pages))

    def _transcribe(self, image_b64: str) -> str:
        data = self.client.chat_json([Message("user", TRANSCRIBE_PROMPT, images=(image_b64,))],
                                     model=self.settings.vision_model, schema=TRANSCRIBE_SCHEMA, options=self.options)
        return str(data.get("text", "") or "").strip()

    def _fields_from_text(self, text: str) -> dict[str, Any]:
        data = self.client.chat_json([Message("user", TEXT_PROMPT + text[:MAX_FIELD_TEXT])],
                                     model=self.settings.vision_model, schema=FIELDS_SCHEMA, options=self.options)
        return clean_fields(data)
