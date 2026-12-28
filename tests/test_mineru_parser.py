"""Unit tests for the MinerU 4.x (`docvortex.middle`) parser adapter."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import fitz
import pytest

from peptide_extractor.mineru_parser import (
    _overlap_fraction_of_a,
    _parse_html_table,
    mineru_middle_json_to_tree,
)
from peptide_extractor.parsers import (
    ImageNode,
    ParagraphNode,
    SectionNode,
    TableNode,
    parse_document,
)


def _sample_middle_json() -> dict:
    return {
        "schema": "docvortex.middle",
        "schema_version": "2.1",
        "pages": [
            {
                "page_idx": 0,
                "blocks": [
                    {
                        "type": "header",
                        "bbox": [0.05, 0.02, 0.5, 0.05],
                        "content": [{"type": "text", "content": "Journal Header"}],
                    },
                    {
                        "type": "doc_title",
                        "level": 1,
                        "bbox": [0.1, 0.08, 0.9, 0.14],
                        "content": [{"type": "text", "content": "Peptide Self-Assembly"}],
                    },
                    {
                        "type": "paragraph_title",
                        "level": 2,
                        "bbox": [0.1, 0.16, 0.4, 0.19],
                        "content": [{"type": "text", "content": "Results"}],
                    },
                    {
                        "type": "text",
                        "bbox": [0.1, 0.2, 0.9, 0.28],
                        "content": [{"type": "text", "content": "Fmoc-FF formed hydrogels in water."}],
                    },
                    {
                        "type": "table",
                        "bbox": [0.1, 0.3, 0.9, 0.5],
                        "content": [
                            {
                                "type": "table_caption",
                                "content": [{"type": "text", "content": "Table 1. Screening results"}],
                            },
                            {
                                "type": "table_body",
                                "content": (
                                    "<table><thead><tr><th>Seq</th><th>Type</th></tr></thead>"
                                    "<tbody><tr><td>FF</td><td>tube</td></tr>"
                                    "<tr><td>Fmoc-FF</td><td>hydrogel</td></tr></tbody></table>"
                                ),
                            },
                            {
                                "type": "table_footnote",
                                "content": [{"type": "text", "content": "a Measured at 25 C."}],
                            },
                        ],
                    },
                    # Uncaptioned sub-chart strictly inside the captioned Fig. 1 below -> dropped
                    {
                        "type": "chart",
                        "bbox": [0.12, 0.56, 0.48, 0.78],
                        "content": [{"type": "chart_body", "content": ""}],
                    },
                    {
                        "type": "image",
                        "bbox": [0.1, 0.55, 0.9, 0.85],
                        "content": [
                            {"type": "image_body", "content": ""},
                            {
                                "type": "image_caption",
                                "content": [{"type": "text", "content": "Fig. 1 Phase diagram of Fmoc-FF."}],
                            },
                        ],
                    },
                    # Standalone uncaptioned image far away -> kept
                    {
                        "type": "image",
                        "bbox": [0.1, 0.87, 0.4, 0.95],
                        "content": [{"type": "image_body", "content": ""}],
                    },
                    {
                        "type": "footer",
                        "bbox": [0.1, 0.96, 0.9, 0.99],
                        "content": [{"type": "text", "content": "Page footer"}],
                    },
                    {
                        "type": "ref_text",
                        "bbox": [0.1, 0.96, 0.9, 0.99],
                        "content": [{"type": "text", "content": "1. Ref entry."}],
                    },
                ],
            }
        ],
    }


def _make_blank_pdf() -> bytes:
    doc = fitz.open()
    page = doc.new_page(width=600, height=800)
    page.insert_text((72, 100), "Peptide Self-Assembly")
    data = doc.tobytes()
    doc.close()
    return data


def test_parse_html_table_extracts_columns_rows_and_grid():
    html = (
        "<table><thead><tr><th>Seq</th><th colspan='2'>Cond</th></tr></thead>"
        "<tbody><tr><td>FF</td><td>25</td><td>7.0</td></tr></tbody></table>"
    )
    cols, rows, grid = _parse_html_table(html)
    assert cols == ["Seq", "Cond"]
    assert rows == [["FF", "25", "7.0"]]
    assert grid is not None
    assert grid[0][1]["colspan"] == 2
    assert grid[0][0]["is_header"] is True
    assert grid[1][0]["is_header"] is False


def test_overlap_fraction_basic():
    assert _overlap_fraction_of_a([0.2, 0.2, 0.4, 0.4], [0.1, 0.1, 0.5, 0.5]) == pytest.approx(1.0)
    assert _overlap_fraction_of_a([0.0, 0.0, 0.2, 0.2], [0.5, 0.5, 0.9, 0.9]) == 0.0


def test_mineru_middle_json_to_tree_structure_and_dedup():
    pdf_bytes = _make_blank_pdf()
    tree = mineru_middle_json_to_tree(
        _sample_middle_json(),
        pdf_content=pdf_bytes,
        crop_pdf_tables=True,
        crop_pdf_images=True,
    )

    sections = [c for c in tree.children if isinstance(c, SectionNode)]
    assert [s.id for s in sections] == ["sec-0", "sec-1"]
    assert [s.content for s in sections] == ["Peptide Self-Assembly", "Results"]

    results = sections[1]
    paras = [c for c in results.children if isinstance(c, ParagraphNode)]
    tables = [c for c in results.children if isinstance(c, TableNode)]
    images = [c for c in results.children if isinstance(c, ImageNode)]

    assert len(paras) == 1
    assert paras[0].id == "sec-1/p-0"
    assert "Fmoc-FF" in paras[0].content

    assert len(tables) == 1
    t = tables[0]
    assert t.id == "sec-1/table-0"
    assert t.caption == "Table 1. Screening results"
    assert t.footnotes == "a Measured at 25 C."
    assert t.columns == ["Seq", "Type"]
    assert t.rows == [["FF", "tube"], ["Fmoc-FF", "hydrogel"]]
    assert t.coords is not None
    assert t.image_bytes is not None and t.image_bytes.startswith(b"\x89PNG")

    # Overlapping uncaptioned chart sub-box merged into captioned Fig. 1; standalone uncaptioned kept.
    assert len(images) == 2
    assert images[0].id == "sec-1/fig-0"
    assert "Fig. 1" in images[0].caption
    assert images[0].image_bytes is not None and images[0].image_bytes.startswith(b"\x89PNG")
    assert images[1].id == "sec-1/fig-1"
    assert images[1].caption == ""


def test_mineru_merges_multipanel_blocks_above_caption():
    mj = {
        "pages": [
            {
                "page_idx": 0,
                "blocks": [
                    {
                        "type": "chart",
                        "bbox": [0.10, 0.10, 0.45, 0.25],
                        "content": [
                            {"type": "chart_body", "content": ""},
                            {"type": "chart_caption", "content": [{"type": "text", "content": "(a)"}]},
                        ],
                    },
                    {
                        "type": "chart",
                        "bbox": [0.50, 0.10, 0.85, 0.25],
                        "content": [{"type": "chart_body", "content": ""}],
                    },
                    {
                        "type": "chart",
                        "bbox": [0.10, 0.27, 0.85, 0.48],
                        "content": [
                            {"type": "chart_body", "content": ""},
                            {
                                "type": "chart_caption",
                                "content": [{"type": "text", "content": "Fig. 2 Combined panels."}],
                            },
                        ],
                    },
                ],
            }
        ]
    }
    tree = mineru_middle_json_to_tree(mj, pdf_content=None)
    images = [c for c in tree.children if isinstance(c, ImageNode)]
    assert len(images) == 1
    assert images[0].caption == "Fig. 2 Combined panels."
    assert images[0].coords is not None
    # Union spans from y0=0.10 to y1=0.48 (height 0.38)
    _, _, y0, _, h = images[0].coords.split(",")
    assert float(y0) == pytest.approx(0.10, abs=1e-3)
    assert float(h) == pytest.approx(0.38, abs=1e-3)


def test_parse_document_mineru_uses_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    pdf_bytes = _make_blank_pdf()
    sha = hashlib.sha256(pdf_bytes).hexdigest()
    (tmp_path / f"{sha}.json").write_text(
        json.dumps(_sample_middle_json()), encoding="utf-8"
    )
    monkeypatch.setenv("MINERU_CACHE_DIR", str(tmp_path))

    tree = parse_document(
        pdf_bytes,
        format="pdf",
        backend="mineru",
        add_sentence_nodes=False,
        crop_pdf_tables=True,
        crop_pdf_images=True,
    )
    tables = [c for s in tree.children for c in s.children if isinstance(c, TableNode)]
    assert len(tables) == 1
    assert tables[0].image_bytes is not None


def test_mineru_recovers_nearby_scheme_caption_for_uncaptioned_image():
    doc = fitz.open()
    page = doc.new_page(width=600, height=800)
    page.insert_text((72, 60), "SCHEME 1: Chemical Structures of Peptides 1-6")
    pdf_bytes = doc.tobytes()
    doc.close()

    mj = {
        "pages": [
            {
                "page_idx": 0,
                "blocks": [
                    {
                        "type": "image",
                        "bbox": [0.10, 0.10, 0.50, 0.30],
                        "content": [{"type": "image_body", "content": ""}],
                    }
                ],
            }
        ]
    }
    tree = mineru_middle_json_to_tree(
        mj, pdf_content=pdf_bytes, crop_pdf_images=True
    )
    images = [c for c in tree.children if isinstance(c, ImageNode)]
    assert len(images) == 1
    assert images[0].caption.startswith("SCHEME 1: Chemical Structures")
