from base64 import b64decode
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from reportlab.lib.pdfencrypt import StandardEncryption
from reportlab.pdfgen import canvas

from test_api import main


@pytest.fixture(scope="module")
def client():
    # These endpoints stop before scoring and do not need scoring-model startup.
    return TestClient(main.app)


PAGE_COLORS = [(230, 30, 30), (30, 230, 30), (30, 30, 230)]


def make_pdf(page_count, *, password=None):
    output = BytesIO()
    encryption = StandardEncryption(password) if password else None
    pdf = canvas.Canvas(output, pagesize=(400, 500), encrypt=encryption)
    for index in range(page_count):
        pdf.setFillColorRGB(*(channel / 255 for channel in PAGE_COLORS[index % len(PAGE_COLORS)]))
        pdf.rect(0, 0, 400, 500, fill=1, stroke=0)
        pdf.showPage()
    pdf.save()
    return output.getvalue()


@pytest.mark.parametrize("page_count", [1, 3])
def test_pdf_pages_reach_vision_in_order(client, monkeypatch, page_count):
    monkeypatch.setattr(main.extractors, "_cfg_ready", lambda provider: provider == "gemini")

    def model_response(url, key, body):
        content = body["messages"][0]["content"]
        images = [item["image_url"]["url"] for item in content if item["type"] == "image_url"]
        assert len(images) == page_count
        for page, image_url in enumerate(images):
            with Image.open(BytesIO(b64decode(image_url.split(",", 1)[1]))) as image:
                pixel = image.getpixel((50, 50))
                assert pixel[page] > 200 and sum(pixel) < 320
        if page_count > 1:
            assert [item["text"] for item in content[1:] if item["type"] == "text"] == [
                f"Page {number} of {page_count}" for number in range(1, page_count + 1)
            ]
        return {"choices": [{"message": {"content": '{"invoice_id": "INV001234", "total": 25000}'}}]}

    monkeypatch.setattr(main.extractors, "_post", model_response)
    response = client.post("/api/extract", files={
        "file": ("invoice.pdf", make_pdf(page_count), "application/octet-stream"),
    })
    assert response.status_code == 200, response.text
    assert response.json()["fields"]["invoice_id"] == "INV001234"
    assert response.json()["fields"]["total"] == 25000
    assert "order_id" in response.json()["missing_fields"]


def test_pdf_ocr_fallback_includes_later_pages(client, monkeypatch):
    import pytesseract

    monkeypatch.setattr(main.extractors, "_cfg_ready", lambda provider: provider in {"gemini", "groq-ocr"})
    recognized_pages = iter(["Invoice INV001234", "Toll: 500", "Final total: 25000"])
    monkeypatch.setattr(pytesseract, "image_to_string", lambda image, config: next(recognized_pages))

    def model_response(url, key, body):
        content = body["messages"][0]["content"]
        if isinstance(content, list):
            raise main.extractors.ExtractionError("Vision unavailable")
        assert "Page 1 of 3\nInvoice INV001234" in content
        assert "Page 2 of 3\nToll: 500" in content
        assert "Page 3 of 3\nFinal total: 25000" in content
        return {"choices": [{"message": {"content": '{"total": 25000}'}}]}

    monkeypatch.setattr(main.extractors, "_post", model_response)
    response = client.post("/api/audit", files={
        "file": ("invoice.pdf", make_pdf(3), "application/pdf"),
    })
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "needs_input"
    assert response.json()["extractor_used"] == "groq-ocr"
    assert response.json()["extracted_fields"]["total"] == 25000


@pytest.mark.parametrize("case, detail", [
    ("corrupt", "could not be read"),
    ("locked", "password-protected"),
    ("too_many_pages", f"up to {main.extractors.MAX_PDF_PAGES} pages"),
])
def test_pdf_rejected_before_model_call(client, monkeypatch, case, detail):
    def unexpected_model_call(*args):
        pytest.fail("Invalid PDF reached the extraction models")

    monkeypatch.setattr(main.extractors, "_extract_pages", unexpected_model_call)
    if case == "corrupt":
        pdf = b"%PDF-1.7\nInvalid PDF"
    elif case == "locked":
        pdf = make_pdf(1, password="test")
    else:
        pdf = make_pdf(main.extractors.MAX_PDF_PAGES + 1)

    response = client.post("/api/extract", files={"file": ("invoice.pdf", pdf, "application/pdf")})
    assert response.status_code == 422
    assert detail in response.json()["detail"]


def test_image_upload_still_reaches_vision(client, monkeypatch):
    monkeypatch.setattr(main.extractors, "_cfg_ready", lambda provider: provider == "gemini")

    def model_response(url, key, body):
        assert [item["type"] for item in body["messages"][0]["content"]] == ["text", "image_url"]
        return {"choices": [{"message": {"content": '{"invoice_id": "INV001234"}'}}]}

    monkeypatch.setattr(main.extractors, "_post", model_response)
    data = BytesIO()
    Image.new("RGB", (80, 100), "white").save(data, format="PNG")
    response = client.post("/api/extract", files={"file": ("invoice.png", data.getvalue(), "image/png")})
    assert response.status_code == 200
    assert response.json()["fields"]["invoice_id"] == "INV001234"
