"""Regenerate the checked-in PDF fixtures in this directory.

Run by hand, NOT at test time — the parser tests (2.15 determinism) rely on these
bytes being stable:

    python tests/fixtures/pdf/make_fixtures.py

Env requirements: ``pypdf`` (encrypted fixture) and ``Pillow`` (scanned fixture);
text-only fixtures are hand-rolled raw PDF syntax with no dependencies.
"""

from __future__ import annotations

import io
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Letter page, points. Origin bottom-left.
PAGE_W, PAGE_H = 612, 792


def _esc(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _text(x: int, y: int, size: int, s: str, font: str = "F1") -> str:
    return f"BT /{font} {size} Tf {x} {y} Td ({_esc(s)}) Tj ET"


def _rect(x: int, y: int, w: int, h: int) -> str:
    return f"{x} {y} {w} {h} re S"


def _build(objects: list[bytes]) -> bytes:
    """Assemble raw PDF objects into a complete file with a correct xref table."""
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_pos = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n"
    ).encode()
    return bytes(out)


def _stream_obj(data: bytes) -> bytes:
    return b"<< /Length " + str(len(data)).encode() + b" >>\nstream\n" + data + b"\nendstream"


_HELVETICA = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"


def _one_page_pdf(
    content: str | None,
    extra_resources: bytes = b"",
    extra_objs: list[bytes] | None = None,
) -> bytes:
    """1-page PDF. Object layout: 1 Catalog, 2 Pages, 3 Page, 4 Contents, 5 Helvetica,
    then any extra objects (e.g. images)."""
    objs: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            + b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R /F2 5 0 R >> "
            + extra_resources
            + b" >> >>"
        ),
        _stream_obj(content.encode() if content is not None else b""),
        _HELVETICA,
    ]
    objs.extend(extra_objs or [])
    return _build(objs)


def make_hello() -> bytes:
    content = "\n".join(
        [
            _text(72, 720, 24, "OpenRAG M5b Fixture"),
            _text(72, 690, 12, "Hello from the PDF parser fixture."),
            _text(72, 670, 12, "Second paragraph with deterministic text."),
        ]
    )
    return _one_page_pdf(content)


def make_empty() -> bytes:
    return _one_page_pdf(None)


def make_corrupt() -> bytes:
    return b"%PDF-1.4\n" + b"junk-not-a-pdf\n" * 20  # no xref, no %%EOF


def make_encrypted(hello: bytes) -> bytes:
    from pypdf import PdfWriter  # lazy: only needed to regenerate this fixture

    writer = PdfWriter()
    writer.append(io.BytesIO(hello))
    try:
        writer.encrypt(user_password="openrag", owner_password="openrag-owner", algorithm="AES-256")
    except Exception:  # AES needs `cryptography`; RC4-128 is pure-python in pypdf
        writer.encrypt(user_password="openrag", owner_password="openrag-owner", algorithm="RC4-128")
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def make_scanned() -> bytes:
    """One page containing only a raster image of text — forces the OCR path (edge 2.7)."""
    from PIL import Image, ImageDraw  # lazy: only needed to regenerate this fixture

    # Pillow's default bitmap font ignores font_size, so render at 1/8 scale and
    # upscale — deterministic, font-file-free, and big enough for OCR (~90px glyphs).
    small = Image.new("RGB", (212, 275), "white")
    dsmall = ImageDraw.Draw(small)
    y = 10
    for line in ("HELLO OCR 123", "SCANNED PAGE", "NO TEXT LAYER"):
        dsmall.text((10, y), line, fill="black")
        y += 80
    img = small.resize((1700, 2200), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    jpeg = buf.getvalue()
    image_obj = (
        b"<< /Type /XObject /Subtype /Image "
        + f"/Width {img.width} /Height {img.height} ".encode()
        + b"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode "
        + f"/Length {len(jpeg)} >>\nstream\n".encode()
        + jpeg
        + b"\nendstream"
    )
    content = f"q {PAGE_W} 0 0 {PAGE_H} 0 0 cm /Im0 Do Q"
    return _one_page_pdf(
        content, extra_resources=b"/XObject << /Im0 6 0 R >>", extra_objs=[image_obj]
    )


def make_twocol() -> bytes:
    """Two full-height columns (20 lines each at 18pt, clear gutter); the RIGHT column
    is drawn FIRST in the content stream, so naive draw-order extraction reverses the
    logical reading order (edge 2.8)."""
    lines = []
    for i in range(20):  # right column first = draw order
        lines.append(_text(360, 740 - 33 * i, 18, f"RIGHT-{i} paragraph words here {i}"))
    for i in range(20):
        lines.append(_text(72, 740 - 33 * i, 18, f"LEFT-{i} paragraph words here {i}"))
    return _one_page_pdf("\n".join(lines))


def make_table() -> bytes:
    """3x3 ruled table (headers + 2 rows). TableFormer must find the grid (edge 2.9)."""
    x0, y_top, cell_w, cell_h = 72, 640, 150, 40
    rows = [["Name", "Score", "Grade"], ["Alice", "95", "A"], ["Bob", "82", "B"]]
    parts: list[str] = [_text(72, 720, 20, "Fixture Table")]
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            y = y_top - r * cell_h
            parts.append(_rect(x0 + c * cell_w, y - cell_h, cell_w, cell_h))
            parts.append(_text(x0 + c * cell_w + 8, y - cell_h + 14, 14, cell))
    return _one_page_pdf("\n".join(parts))


def make_footnote() -> bytes:
    content = "\n".join(
        [
            _text(72, 700, 12, "Body text with a claim.1"),
            _text(72, 680, 12, "More body text on the same page."),
            _text(72, 80, 9, "1. The claim is trivially true."),
        ]
    )
    return _one_page_pdf(content)


def make_multi_page(n: int) -> bytes:
    """``n``-page PDF, 30 text lines per page — in-memory input for the memory test (2.3).

    Object layout: 1 Catalog, 2 Pages, then per page (Page, Contents) pairs at
    3+2i / 4+2i, and the Helvetica font at 3+2n.
    """
    font_num = 3 + 2 * n
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(n))
    objs: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode(),
    ]
    for i in range(n):
        page_num, content_num = 3 + 2 * i, 4 + 2 * i
        content = "\n".join(
            _text(72, 760 - 24 * line, 12, f"Page {i + 1} line {line + 1} of the large fixture.")
            for line in range(30)
        )
        objs.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Contents {content_num} 0 R /Resources << /Font << /F1 {font_num} 0 R >> >> >>"
            ).encode()
        )
        objs.append(_stream_obj(content.encode()))
    objs.append(_HELVETICA)
    return _build(objs)


def main() -> None:
    hello = make_hello()
    outputs = {
        "hello.pdf": hello,
        "empty.pdf": make_empty(),
        "corrupt.pdf": make_corrupt(),
        "encrypted.pdf": make_encrypted(hello),
        "scanned.pdf": make_scanned(),
        "twocol.pdf": make_twocol(),
        "table.pdf": make_table(),
        "footnote.pdf": make_footnote(),
    }
    for name, data in outputs.items():
        path = HERE / name
        path.write_bytes(data)
        print(f"{name}: {len(data)} bytes  sha256={sha256(data).hexdigest()[:12]}")


if __name__ == "__main__":
    main()
