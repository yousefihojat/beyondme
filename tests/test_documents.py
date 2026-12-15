import base64
import io
import stat
from pathlib import Path

import pytest
from PIL import Image

from beyondme.config import Settings
from beyondme.documents import DocumentStore, NewDocument
from beyondme.extract import MAX_IMAGE_SIDE, Extractor, clean_fields, image_to_base64
from beyondme.ingest import Ingestor
from beyondme.search import search
from tests.fakes import FakeModel, word_vector

DEMO = Path(__file__).resolve().parent.parent / "demo_data"


def new_doc(sha="a" * 64, **overrides):
    values = dict(sha256=sha, original_name="r.png", stored_path="documents/r.png", doc_type="receipt",
                  text="Summe 11,40", extractor="test", title="Bäckerei")
    values.update(overrides)
    return NewDocument(**values)


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path / "data")


@pytest.fixture
def store(settings):
    with DocumentStore(settings.db_path) as s:
        yield s


# -- store -------------------------------------------------------------------------


def test_store_round_trip_and_delete(store):
    chunks = ["[receipt] Bäckerei\nSumme ۱۱٫۴۰ EUR", "[receipt] Bäckerei\nKaffee 2,80"]
    doc_id = store.add(new_doc(fields={"total": 11.4}), chunks, [word_vector(c) for c in chunks])
    doc = store.get(doc_id)
    assert doc.title == "Bäckerei" and doc.fields == {"total": 11.4}
    assert store.find_by_sha("a" * 64) == doc_id
    assert [d.id for d in store.list(doc_type="receipt")] == [doc_id]
    # Persian digits are searchable as ASCII digits.
    assert store.chunk(store.keyword_search("11.40", 5)[0]).seq == 0
    # Parts of words match too (German compound words).
    assert store.chunk(store.keyword_search("ckerei", 5)[0]).document_id == doc_id
    nearest = store.vector_search(word_vector("Kaffee"), 2)
    assert store.chunk(nearest[0][0]).seq == 1

    assert store.delete(doc_id).id == doc_id
    assert store.get(doc_id) is None and store.count() == 0
    assert store.keyword_search("Kaffee", 5) == [] and store.vector_search(word_vector("Kaffee"), 2) == []


def test_store_rejects_changed_embedding_size(store):
    store.add(new_doc(), ["x"], [[1.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="rebuild"):
        store.add(new_doc(sha="b" * 64), ["y"], [[1.0, 0.0]])


def test_store_needs_matching_chunks(store):
    with pytest.raises(ValueError):
        store.add(new_doc(), ["a", "b"], [[1.0]])


# -- extraction --------------------------------------------------------------------


def test_clean_fields_converts_dates_and_types():
    fields = clean_fields({"doc_type": "receipt", "title": "  Setareh\n shop ", "date": "۱۴۰۵/۰۸/۲۰",
                           "expiry_date": "01.03.2027", "total": "245000", "currency": "تومان", "issuer": ""})
    assert fields["title"] == "Setareh shop"
    assert fields["date_iso"] == "2026-11-11" and fields["expiry_date_iso"] == "2027-03-01"
    assert fields["total"] is None  # a string is not trusted as a number
    assert fields["issuer"] is None
    assert clean_fields({"doc_type": "spaceship"})["doc_type"] == "other"


def test_images_are_shrunk_before_sending(tmp_path):
    big = tmp_path / "big.png"
    Image.new("RGB", (4000, 3000), "white").save(big)
    with Image.open(io.BytesIO(base64.b64decode(image_to_base64(big)))) as sent:
        assert max(sent.size) == MAX_IMAGE_SIDE and sent.format == "JPEG"


def test_extract_image_pdf_and_text(settings, tmp_path):
    fake = FakeModel()
    extractor = Extractor(fake, settings)

    image = extractor.extract(DEMO / "images" / "receipt_de.png")
    assert image.fields["total"] == 11.4 and "Summe EUR 11,40" in image.text
    assert fake.json_calls[-1]["messages"][0].images  # the image was sent

    contract = extractor.extract(DEMO / "pdfs" / "contract_de.pdf")
    assert contract.extractor == "pdf-text" and "Kaution" in contract.text
    assert contract.fields["doc_type"] == "contract" and contract.fields["date_iso"] == "2025-04-01"

    calls_before = len(fake.json_calls)
    scanned = extractor.extract(DEMO / "pdfs" / "scanned_receipt_de.pdf")
    assert "1 scanned" in scanned.extractor and "11,40" in scanned.text
    assert len(fake.json_calls) == calls_before + 2  # transcribe the page, then fill in fields

    note = tmp_path / "note.md"
    note.write_text("Personalausweis gültig bis 01.03.2027")
    assert extractor.extract(note).fields["expiry_date_iso"] == "2027-03-01"

    with pytest.raises(ValueError, match="unsupported"):
        extractor.extract(tmp_path / "file.exe")


# -- ingest ------------------------------------------------------------------------


def drop(settings, *names):
    settings.inbox_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        source = next(DEMO.rglob(name))
        (settings.inbox_dir / name).write_bytes(source.read_bytes())


def test_inbox_round_trip(settings, store):
    drop(settings, "receipt_de.png", "contract_de.pdf", "tax_letter_de.pdf")
    (settings.inbox_dir / "virus.exe").write_bytes(b"MZ")
    ingestor = Ingestor(FakeModel(), store, settings)
    results = {r.name: r for r in ingestor.process_inbox()}

    assert {n: r.status for n, r in results.items()} == {
        "contract_de.pdf": "added", "receipt_de.png": "added", "tax_letter_de.pdf": "added", "virus.exe": "skipped"}
    assert ingestor.pending() == []
    assert (settings.inbox_dir / "failed" / "virus.exe").exists()

    receipt = store.get(results["receipt_de.png"].document_id)
    stored = settings.data_dir / receipt.stored_path
    assert stored.exists() and stat.S_IMODE(stored.stat().st_mode) == 0o600
    for folder in (stored.parent, stored.parent.parent, settings.documents_dir):
        assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    assert receipt.total == 11.4 and receipt.doc_date_iso == "2026-11-14"

    drop(settings, "receipt_de.png")
    [again] = ingestor.process_inbox()
    assert again.status == "duplicate" and again.document_id == receipt.id
    assert (settings.inbox_dir / "duplicates" / "receipt_de.png").exists()

    assert ingestor.remove(receipt.id) and not stored.exists()
    assert not ingestor.remove(receipt.id)


def test_failures_are_kept_with_a_note(settings, store):
    drop(settings, "receipt_de.png")

    def broken(messages, schema):
        raise RuntimeError("model crashed")

    [result] = Ingestor(FakeModel(json_answer=broken), store, settings).process_inbox()
    assert result.status == "failed" and "model crashed" in result.message
    failed = settings.inbox_dir / "failed" / "receipt_de.png"
    assert failed.exists()
    assert "model crashed" in failed.with_name("receipt_de.png.error.txt").read_text()
    assert store.count() == 0
    assert not any((settings.data_dir / "documents").rglob("*.png"))


def test_same_paper_in_another_file_is_flagged(settings, store):
    drop(settings, "receipt_de.png", "scanned_receipt_de.pdf")
    first, second = Ingestor(FakeModel(), store, settings).process_inbox()
    assert first.status == second.status == "added"
    assert first.message == "" and second.message.startswith(f"possible duplicate of #{first.document_id}")


def test_explicit_files_are_copied_not_moved(settings, store, tmp_path):
    source = tmp_path / "Brief vom Amt.pdf"
    source.write_bytes((DEMO / "pdfs" / "tax_letter_de.pdf").read_bytes())
    result = Ingestor(FakeModel(), store, settings).ingest(source)
    assert result.status == "added" and source.exists()
    assert store.get(result.document_id).stored_path.endswith("Brief_vom_Amt.pdf")


# -- search ------------------------------------------------------------------------


def test_hybrid_search_finds_the_right_document(settings, store):
    drop(settings, "receipt_de.png", "contract_de.pdf", "tax_letter_de.pdf")
    fake = FakeModel()
    Ingestor(fake, store, settings).process_inbox()

    hits = search(store, fake, settings, "Kaution Mietvertrag Katze")
    assert hits[0].title == "Mietvertrag Ahornstraße 12" and hits[0].by_keyword
    hits = search(store, fake, settings, "Steuernummer Belege ELSTER")
    assert hits[0].doc_type == "letter"
    hits = search(store, fake, settings, "11,40", k=1)
    assert len(hits) == 1 and hits[0].doc_type == "receipt"
    assert len({h.document_id for h in search(store, fake, settings, "der die das", k=10)}) <= 3
    assert search(store, fake, settings, "   ") == []


def test_python_without_sqlite_extensions_gets_a_clear_message():
    from beyondme.documents import SearchIndexUnavailable, load_sqlite_vec

    class NoExtensions:  # what python.org builds for macOS look like
        pass

    with pytest.raises(SearchIndexUnavailable, match="uv python install"):
        load_sqlite_vec(NoExtensions())
