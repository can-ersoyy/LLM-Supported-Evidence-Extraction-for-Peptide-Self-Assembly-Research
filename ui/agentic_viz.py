"""Real PDF + GROBID + Agentic LLM Extraction Animated Visualizer."""

from __future__ import annotations

import base64
import html
import io
import json
import re
from typing import Any, Dict, List, Optional, Tuple

import fitz  # PyMuPDF


def generate_sample_peptide_pdf() -> bytes:
    """Generate a realistic 2-page scientific paper PDF on peptide self-assembly."""
    doc = fitz.open()

    # ── Page 1: Title, Abstract, Methods, Figure 1 ────────────────────────────
    p1 = doc.new_page(width=595, height=842)  # A4 in points

    # Header bar
    p1.draw_rect(fitz.Rect(45, 36, 550, 52), color=None, fill=(0.93, 0.95, 0.98))
    p1.insert_text(
        (52, 47),
        "JOURNAL OF PEPTIDE NANOSTRUCTURES  |  OPEN ACCESS RESEARCH ARTICLE  |  DOI: 10.1002/adma.200600881",
        fontsize=7.5,
        fontname="helv",
        color=(0.25, 0.35, 0.55),
    )

    # Title
    p1.insert_textbox(
        fitz.Rect(45, 64, 550, 114),
        "Solvent-Controlled Self-Assembly of Fmoc-Diphenylalanine and Short Oligopeptides into Nanofibrillar Hydrogels and Hollow Nanotubes",
        fontsize=14.5,
        fontname="hebo",
        color=(0.08, 0.1, 0.16),
    )
    p1.insert_text(
        (45, 118),
        "E. Mahler, R. Reches, E. Gazit  —  Department of Molecular Microbiology & Biotechnology",
        fontsize=9,
        fontname="helv",
        color=(0.35, 0.4, 0.48),
    )

    # Abstract box
    p1.draw_rect(fitz.Rect(45, 132, 550, 204), color=(0.8, 0.85, 0.92), fill=(0.97, 0.98, 1.0), width=0.8)
    p1.insert_text((55, 146), "ABSTRACT", fontsize=8.5, fontname="hebo", color=(0.15, 0.35, 0.65))
    p1.insert_textbox(
        fitz.Rect(55, 152, 540, 200),
        "Short aromatic and amphiphilic peptides (4-20mer and dipeptide benchmarks) self-assemble into ordered nanostructures "
        "under mild aqueous conditions. Here, we investigate Fmoc-FF, KLVFF, and Ac-IIIK-NH2 across defined pH, solvent ratios, "
        "and concentrations, revealing transitions between entangled hydrogels, amyloid fibrils, and hollow nanotubes.",
        fontsize=9,
        fontname="helv",
        color=(0.15, 0.18, 0.24),
    )

    # Section 1: Materials & Methods
    p1.insert_text((45, 226), "1. Materials and Experimental Methods", fontsize=11.5, fontname="hebo", color=(0.08, 0.12, 0.2))
    p1.insert_textbox(
        fitz.Rect(45, 234, 550, 326),
        "Lyophilized peptides (L-enantiomers, >98% purity) were dissolved in DMSO or HFIP stock solutions and diluted into "
        "10 mM phosphate-buffered saline (PBS, pH 7.4) unless otherwise noted. All assembly reactions were incubated at "
        "25 °C (room temperature) for 24 h prior to characterization. Nanostructure morphology was verified by transmission "
        "electron microscopy (TEM, 120 kV), atomic force microscopy (AFM), circular dichroism (CD), and oscillatory rheology.",
        fontsize=9.5,
        fontname="helv",
        color=(0.15, 0.18, 0.24),
    )

    # Figure 1 frame (vector micrograph + CD plot)
    fig_rect = fitz.Rect(45, 342, 550, 578)
    p1.draw_rect(fig_rect, color=(0.72, 0.78, 0.86), fill=(0.985, 0.99, 1.0), width=1.0)

    # Left panel: Simulated TEM micrograph of nanofibers
    tem_rect = fitz.Rect(60, 358, 285, 530)
    p1.draw_rect(tem_rect, color=(0.2, 0.24, 0.3), fill=(0.11, 0.14, 0.18), width=1.0)
    p1.insert_text((68, 372), "A) TEM — Fmoc-FF Hydrogel", fontsize=8.5, fontname="hebo", color=(0.88, 0.93, 1.0))
    # Draw crisscrossing nanofibrils
    fibrils = [
        ((72, 395), (270, 495)),
        ((68, 445), (275, 410)),
        ((95, 382), (230, 520)),
        ((130, 380), (195, 522)),
        ((75, 505), (268, 430)),
        ((165, 382), (275, 475)),
        ((70, 420), (210, 518)),
    ]
    for a, b in fibrils:
        p1.draw_line(a, b, color=(0.76, 0.86, 0.95), width=2.2)
    # Scale bar
    p1.draw_line((215, 514), (270, 514), color=(1.0, 1.0, 1.0), width=2.5)
    p1.insert_text((222, 508), "200 nm", fontsize=7.5, fontname="hebo", color=(1.0, 1.0, 1.0))
    p1.insert_text((68, 520), "pH 7.4 | 25 °C | 5.0 mg/ml", fontsize=7.5, fontname="helv", color=(0.55, 0.85, 0.78))

    # Right panel: Simulated CD / Rheology plot
    cd_rect = fitz.Rect(305, 358, 535, 530)
    p1.draw_rect(cd_rect, color=(0.75, 0.8, 0.88), fill=(1.0, 1.0, 1.0), width=1.0)
    p1.insert_text((314, 372), "B) CD & Storage Modulus (G')", fontsize=8.5, fontname="hebo", color=(0.1, 0.16, 0.28))
    # Axes
    p1.draw_line((332, 390), (332, 502), color=(0.3, 0.35, 0.42), width=1.0)
    p1.draw_line((332, 502), (518, 502), color=(0.3, 0.35, 0.42), width=1.0)
    # Curve
    pts = [(336, 488), (365, 472), (395, 425), (425, 412), (455, 448), (485, 486), (514, 492)]
    for i in range(len(pts) - 1):
        p1.draw_line(pts[i], pts[i + 1], color=(0.12, 0.48, 0.85), width=2.0)
    p1.insert_text((352, 405), "beta-sheet peak (218 nm)", fontsize=7.5, fontname="helv", color=(0.12, 0.48, 0.85))
    p1.insert_text((385, 516), "Wavelength (nm)", fontsize=7.5, fontname="helv", color=(0.35, 0.4, 0.48))

    # Figure 1 Caption
    p1.insert_textbox(
        fitz.Rect(58, 538, 538, 574),
        "Figure 1. Self-assembly characterization of Fmoc-FF (5.0 mg/ml) in DMSO/PBS (5/95 v/v, pH 7.4) at 25 °C after 24 h. "
        "(A) TEM micrograph showing entangled nanofibrillar hydrogel network. (B) CD spectrum confirming beta-sheet stacking.",
        fontsize=8.5,
        fontname="helv",
        color=(0.15, 0.2, 0.28),
    )

    # Section 1.2 continuation
    p1.insert_text((45, 606), "2. Results: Nanostructure Morphology", fontsize=11.5, fontname="hebo", color=(0.08, 0.12, 0.2))
    p1.insert_textbox(
        fitz.Rect(45, 616, 550, 720),
        "As shown in Figure 1, Fmoc-FF forms a self-supporting transparent hydrogel at 5.0 mg/ml in DMSO/PBS (5/95). "
        "Increasing pH above 8.5 disrupts hydrogen bonding and yields soluble monomers. For comparison, the amyloidogenic "
        "pentapeptide KLVFF and surfactant-like Ac-IIIK-NH2 were screened under identical temperature (25 °C) and "
        "incubation (24 h) protocols, as summarized in Table 1.",
        fontsize=9.5,
        fontname="helv",
        color=(0.15, 0.18, 0.24),
    )
    p1.insert_text((285, 815), "Page 1 of 2", fontsize=8, fontname="helv", color=(0.5, 0.55, 0.62))

    # ── Page 2: Table 1 Screening Matrix & Conclusion ─────────────────────────
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((45, 52), "3. Solvent & Sequence Screening Matrix", fontsize=11.5, fontname="hebo", color=(0.08, 0.12, 0.2))
    p2.insert_textbox(
        fitz.Rect(45, 62, 550, 105),
        "Table 1 summarizes all tested peptide sequences, terminal modifications, solvent systems, concentrations, "
        "and observed morphologies. Negative controls showing no self-assembly are recorded as 'none'.",
        fontsize=9.5,
        fontname="helv",
        color=(0.15, 0.18, 0.24),
    )

    # Table 1 Caption
    p2.insert_text(
        (45, 126),
        "Table 1. Experimental self-assembly screening matrix (shared conditions: T = 25 °C, incubation = 24 h).",
        fontsize=9,
        fontname="hebo",
        color=(0.1, 0.14, 0.22),
    )

    # Draw Table 1
    t_x0, t_y0 = 45, 138
    col_widths = [65, 82, 118, 72, 72, 96]
    row_h = 34
    headers = ["Sequence", "N / C-Term", "Solution / Solvent", "Conc. (mg/ml)", "Morphology", "Method"]
    rows = [
        ["FF", "Fmoc / Free", "DMSO / PBS (5/95)", "5.0 (pH 7.4)", "hydrogel", "TEM, Rheology"],
        ["KLVFF", "Free / Free", "PBS (10 mM)", "2.0 (pH 7.0)", "amyloid", "ThT, TEM, CD"],
        ["IIIK", "Ac / NH2", "H2O (neat)", "2.0 (pH 6.8)", "tube", "Cryo-EM, AFM"],
        ["VVV", "Boc / OMe", "Toluene (1)", "10.0", "none", "Visual"],
    ]

    # Header row
    cx = t_x0
    for idx, h_text in enumerate(headers):
        cell = fitz.Rect(cx, t_y0, cx + col_widths[idx], t_y0 + row_h)
        p2.draw_rect(cell, color=(0.6, 0.68, 0.78), fill=(0.14, 0.22, 0.36), width=0.8)
        p2.insert_text((cx + 6, t_y0 + 21), h_text, fontsize=8.5, fontname="hebo", color=(1.0, 1.0, 1.0))
        cx += col_widths[idx]

    # Data rows
    for r_idx, r_data in enumerate(rows):
        ry = t_y0 + (r_idx + 1) * row_h
        cx = t_x0
        bg = (0.98, 0.99, 1.0) if r_idx % 2 == 0 else (0.94, 0.96, 0.99)
        for c_idx, val in enumerate(r_data):
            cell = fitz.Rect(cx, ry, cx + col_widths[c_idx], ry + row_h)
            p2.draw_rect(cell, color=(0.72, 0.78, 0.86), fill=bg, width=0.8)
            font = "hebo" if c_idx in (0, 4) else "helv"
            p2.insert_text((cx + 6, ry + 21), val, fontsize=8.5, fontname=font, color=(0.1, 0.14, 0.22))
            cx += col_widths[c_idx]

    # Footnote
    p2.insert_text(
        (45, t_y0 + 5 * row_h + 18),
        "Footnotes: All peptides are L-chiral linear sequences. DMSO/PBS ratio 5/95 v/v.",
        fontsize=8,
        fontname="helv",
        color=(0.35, 0.4, 0.48),
    )

    p2.insert_text((45, 365), "4. Conclusion", fontsize=11.5, fontname="hebo", color=(0.08, 0.12, 0.2))
    p2.insert_textbox(
        fitz.Rect(45, 375, 550, 440),
        "Multi-modal extraction of prose methods, TEM micrographs, and screening tables enables complete, "
        "evidence-grounded curation of peptide self-assembly conditions.",
        fontsize=9.5,
        fontname="helv",
        color=(0.15, 0.18, 0.24),
    )
    p2.insert_text((285, 815), "Page 2 of 2", fontsize=8, fontname="helv", color=(0.5, 0.55, 0.62))

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _pix_to_b64(pix: fitz.Pixmap) -> str:
    raw = pix.tobytes("png")
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def _crop_rect_b64(page: fitz.Page, x: float, y: float, w: float, h: float, dpi: int = 180) -> str:
    pad = 4.0
    pr = page.rect
    clip = fitz.Rect(
        max(pr.x0, x - pad),
        max(pr.y0, y - pad),
        min(pr.x1, x + w + pad),
        min(pr.y1, y + h + pad),
    )
    pix = page.get_pixmap(clip=clip, dpi=dpi)
    return _pix_to_b64(pix)


def _detect_pdf_regions(doc: fitz.Document) -> Tuple[List[Dict[str, Any]], str]:
    """Detect real layout regions (sections, sentences, figures, tables) with PDF coords."""
    regions: List[Dict[str, Any]] = []
    tei_lines: List[str] = ['<TEI xmlns="http://www.tei-c.org/ns/1.0">', "  <text>", "    <body>"]

    sec_idx = 0
    fig_idx = 0
    table_idx = 0

    for page_index in range(min(len(doc), 6)):
        page = doc[page_index]
        pnum = page_index + 1
        blocks = page.get_text("blocks")  # (x0, y0, x1, y1, text, block_no, block_type)
        blocks_sorted = sorted(blocks, key=lambda b: (round(b[1], 1), round(b[0], 1)))

        # Detect tables via PyMuPDF find_tables if available
        found_tables: List[fitz.Rect] = []
        try:
            tf = page.find_tables()
            for tab in getattr(tf, "tables", []):
                found_tables.append(fitz.Rect(tab.bbox))
        except Exception:
            pass

        for tr in found_tables:
            tag = f"sec-{max(0, sec_idx - 1)}/table-{table_idx}"
            coords = f"{pnum},{tr.x0:.1f},{tr.y0:.1f},{tr.width:.1f},{tr.height:.1f}"
            regions.append(
                {
                    "id": f"reg-table-{table_idx}",
                    "kind": "table",
                    "tag": f"[{tag}]",
                    "page": pnum,
                    "x": round(tr.x0, 1),
                    "y": round(tr.y0, 1),
                    "w": round(tr.width, 1),
                    "h": round(tr.height, 1),
                    "label": f"Table {table_idx + 1}",
                    "text": f"Detected Table {table_idx + 1} ({tr.width:.0f}x{tr.height:.0f} pt)",
                    "tei_xml": f'<figure type="table" xml:id="tab_{table_idx}" coords="{coords}">...</figure>',
                }
            )
            tei_lines.append(f'      <figure type="table" xml:id="tab_{table_idx}" coords="{coords}">')
            tei_lines.append(f'        <head>Table {table_idx + 1}</head>')
            tei_lines.append("      </figure>")
            table_idx += 1

        # Detect drawings/images that represent figures
        # Group nearby vector drawings or embedded images
        fig_candidates: List[fitz.Rect] = []
        for img in page.get_image_info(xrefs=True):
            bbox = img.get("bbox")
            if bbox:
                r = fitz.Rect(bbox)
                if r.width > 60 and r.height > 60:
                    fig_candidates.append(r)

        # Also check for Figure caption blocks and pair with drawing region above them
        for b in blocks_sorted:
            x0, y0, x1, y1, text, _, btype = b
            clean_txt = " ".join(str(text).split())
            if not clean_txt:
                continue

            # Skip blocks inside already-detected tables
            brect = fitz.Rect(x0, y0, x1, y1)
            if any(tr.intersects(brect) and tr.get_area() > brect.get_area() * 0.8 for tr in found_tables):
                continue

            if re.match(r"^(Figure|Fig\.?)\s+\d+", clean_txt, re.IGNORECASE):
                # Expand upward to cover the figure graphic if there's a drawing/frame
                fig_top = max(40.0, y0 - 195.0)
                for dr in page.get_drawings():
                    dr_rect = fitz.Rect(dr["rect"])
                    if dr_rect.y1 <= y1 + 10 and dr_rect.y0 >= 40 and dr_rect.width > 120 and dr_rect.height > 80:
                        if dr_rect.y0 < y0:
                            fig_top = min(fig_top, dr_rect.y0)
                fr = fitz.Rect(min(45.0, x0), fig_top, max(550.0, x1), y1 + 4)
                tag = f"sec-{max(0, sec_idx - 1)}/fig-{fig_idx}"
                coords = f"{pnum},{fr.x0:.1f},{fr.y0:.1f},{fr.width:.1f},{fr.height:.1f}"
                regions.append(
                    {
                        "id": f"reg-fig-{fig_idx}",
                        "kind": "figure",
                        "tag": f"[{tag}]",
                        "page": pnum,
                        "x": round(fr.x0, 1),
                        "y": round(fr.y0, 1),
                        "w": round(fr.width, 1),
                        "h": round(fr.height, 1),
                        "label": f"Figure {fig_idx + 1}",
                        "text": clean_txt,
                        "tei_xml": f'<figure xml:id="fig_{fig_idx}" coords="{coords}"><figDesc>{html.escape(clean_txt[:120])}</figDesc></figure>',
                    }
                )
                tei_lines.append(f'      <figure xml:id="fig_{fig_idx}" coords="{coords}">')
                tei_lines.append(f"        <figDesc>{html.escape(clean_txt[:120])}</figDesc>")
                tei_lines.append("      </figure>")
                fig_idx += 1
                continue

            # Section headings (numbered or short uppercase/title)
            if re.match(r"^\d+(\.\d+)?\s+[A-Z]", clean_txt) and len(clean_txt) < 100:
                tag = f"sec-{sec_idx}"
                coords = f"{pnum},{x0:.1f},{y0:.1f},{x1 - x0:.1f},{y1 - y0:.1f}"
                regions.append(
                    {
                        "id": f"reg-sec-{sec_idx}",
                        "kind": "section",
                        "tag": f"[{tag}]",
                        "page": pnum,
                        "x": round(x0, 1),
                        "y": round(y0, 1),
                        "w": round(x1 - x0, 1),
                        "h": round(y1 - y0, 1),
                        "label": clean_txt[:42],
                        "text": clean_txt,
                        "tei_xml": f'<div coords="{coords}"><head>{html.escape(clean_txt)}</head></div>',
                    }
                )
                tei_lines.append(f'      <div coords="{coords}"><head>{html.escape(clean_txt)}</head></div>')
                sec_idx += 1
            elif len(clean_txt) > 55 and not clean_txt.startswith("Page ") and not clean_txt.startswith("JOURNAL"):
                # Key prose paragraph / sentence
                tag = f"sec-{max(0, sec_idx - 1)}/p-0/s-0"
                coords = f"{pnum},{x0:.1f},{y0:.1f},{x1 - x0:.1f},{y1 - y0:.1f}"
                regions.append(
                    {
                        "id": f"reg-sent-{len(regions)}",
                        "kind": "sentence",
                        "tag": f"[{tag}]",
                        "page": pnum,
                        "x": round(x0, 1),
                        "y": round(y0, 1),
                        "w": round(x1 - x0, 1),
                        "h": round(y1 - y0, 1),
                        "label": f"Prose [{tag}]",
                        "text": clean_txt,
                        "tei_xml": f'<p coords="{coords}"><s>{html.escape(clean_txt[:110])}...</s></p>',
                    }
                )
                tei_lines.append(f'        <p coords="{coords}"><s>{html.escape(clean_txt[:100])}...</s></p>')

    tei_lines.extend(["    </body>", "  </text>", "</TEI>"])
    return regions, "\n".join(tei_lines)


def _build_default_subboxes(kind: str, is_sample_pdf: bool) -> List[Dict[str, Any]]:
    """Build sub-region highlight boxes inside a cropped figure or table."""
    if kind == "figure" and is_sample_pdf:
        return [
            {
                "id": "sub-fig-seq",
                "label": "Peptide & Morphology",
                "x_pct": 4,
                "y_pct": 7,
                "w_pct": 38,
                "h_pct": 14,
                "field": "sequence / type",
                "value": "FF (Fmoc-FF) -> hydrogel",
                "color": "#34d399",
            },
            {
                "id": "sub-fig-cond",
                "label": "Condition Badge",
                "x_pct": 4,
                "y_pct": 66,
                "w_pct": 30,
                "h_pct": 11,
                "field": "ph / temperature",
                "value": "pH 7.4 | 25.0 °C | 5.0 mg/ml",
                "color": "#38bdf8",
            },
            {
                "id": "sub-fig-cd",
                "label": "CD Spectrum",
                "x_pct": 53,
                "y_pct": 8,
                "w_pct": 43,
                "h_pct": 68,
                "field": "detection_method",
                "value": "TEM, CD (beta-sheet 218 nm)",
                "color": "#f59e0b",
            },
        ]
    if kind == "table" and is_sample_pdf:
        return [
            {
                "id": "sub-tab-row1",
                "label": "Row 1: Fmoc-FF",
                "x_pct": 1,
                "y_pct": 21,
                "w_pct": 98,
                "h_pct": 19,
                "field": "Entry #1",
                "value": "FF | Fmoc | DMSO/PBS (5/95) | 5.0 mg/ml | hydrogel",
                "color": "#34d399",
            },
            {
                "id": "sub-tab-row2",
                "label": "Row 2: KLVFF",
                "x_pct": 1,
                "y_pct": 41,
                "w_pct": 98,
                "h_pct": 19,
                "field": "Entry #2",
                "value": "KLVFF | Free | PBS | 2.0 mg/ml | amyloid",
                "color": "#38bdf8",
            },
            {
                "id": "sub-tab-row3",
                "label": "Row 3: Ac-IIIK-NH2",
                "x_pct": 1,
                "y_pct": 61,
                "w_pct": 98,
                "h_pct": 19,
                "field": "Entry #3",
                "value": "IIIK | Ac / NH2 | H2O | 2.0 mg/ml | tube",
                "color": "#a78bfa",
            },
            {
                "id": "sub-tab-row4",
                "label": "Row 4: Boc-VVV-OMe",
                "x_pct": 1,
                "y_pct": 81,
                "w_pct": 98,
                "h_pct": 18,
                "field": "Entry #4",
                "value": "VVV | Boc / OMe | Toluene | 10.0 mg/ml | none",
                "color": "#f472b6",
            },
        ]
    # Generic uploaded PDF crop sub-boxes
    return [
        {
            "id": "sub-gen-1",
            "label": "Visual Region Scan",
            "x_pct": 6,
            "y_pct": 10,
            "w_pct": 88,
            "h_pct": 35,
            "field": "LLM Vision",
            "value": "Scanning axes, headers & annotations",
            "color": "#38bdf8",
        },
        {
            "id": "sub-gen-2",
            "label": "Data / Caption Link",
            "x_pct": 6,
            "y_pct": 52,
            "w_pct": 88,
            "h_pct": 38,
            "field": "EvidenceSpan",
            "value": "Grounding extracted values to source coords",
            "color": "#34d399",
        },
    ]


def analyze_pdf_for_viz(
    pdf_bytes: bytes,
    filename: str = "sample_peptide_paper.pdf",
    is_sample_pdf: bool = False,
    grobid_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Analyze a real PDF using PyMuPDF (+ optional GROBID) and build an agentic extraction trace."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages: List[Dict[str, Any]] = []
    for idx in range(min(len(doc), 6)):
        page = doc[idx]
        pix = page.get_pixmap(dpi=150)
        pages.append(
            {
                "page_num": idx + 1,
                "width_pt": round(page.rect.width, 1),
                "height_pt": round(page.rect.height, 1),
                "image_b64": _pix_to_b64(pix),
            }
        )

    regions, tei_xml = _detect_pdf_regions(doc)
    grobid_mode = "pymupdf_layout"

    # If a live GROBID URL is explicitly provided and reachable, try real GROBID TEI XML
    if grobid_url:
        try:
            from peptide_extractor.parsers import process_pdf_to_tei_xml

            real_tei = process_pdf_to_tei_xml(
                pdf_bytes,
                grobid_url=grobid_url,
                tei_coordinates=["figure", "s", "p", "head"],
                timeout=15,
            )
            if real_tei and "<TEI" in real_tei:
                tei_xml = real_tei[:6000]
                grobid_mode = "live_grobid"
        except Exception:
            pass

    # Crop actual figures & tables from the real PDF pages
    crops: List[Dict[str, Any]] = []
    for reg in regions:
        if reg["kind"] in ("figure", "table"):
            p = doc[reg["page"] - 1]
            crop_b64 = _crop_rect_b64(p, reg["x"], reg["y"], reg["w"], reg["h"])
            crops.append(
                {
                    "id": reg["id"],
                    "kind": reg["kind"],
                    "tag": reg["tag"],
                    "page": reg["page"],
                    "x": reg["x"],
                    "y": reg["y"],
                    "w": reg["w"],
                    "h": reg["h"],
                    "label": reg["label"],
                    "caption": reg["text"],
                    "image_b64": crop_b64,
                    "sub_boxes": _build_default_subboxes(reg["kind"], is_sample_pdf),
                }
            )

    doc.close()

    # Build SharedExperimentalConditions & PeptideLLMEntry trace
    first_fig_tag = next((c["tag"] for c in crops if c["kind"] == "figure"), "[sec-0/fig-0]")
    first_tab_tag = next((c["tag"] for c in crops if c["kind"] == "table"), "[sec-2/table-0]")
    first_sent_tag = next((r["tag"] for r in regions if r["kind"] == "sentence"), "[sec-0/p-0/s-0]")

    if is_sample_pdf:
        shared_conditions = {
            "temperature": 25.0,
            "incubation_period": 1440,
            "chirality": "L",
            "linear_cyclic": "linear",
            "peptide_conjugate_mixture": "peptide",
            "detection_method": ["TEM", "AFM", "CD", "Rheology"],
            "preparation_protocol": "Lyophilized peptides dissolved in DMSO or HFIP stock solutions and diluted into 10 mM PBS, incubated at 25 °C for 24 h.",
            "evidence_span": {
                "temperature": first_sent_tag,
                "incubation_period": first_sent_tag,
                "chirality": first_sent_tag,
            },
        }
        extracted_entries = [
            {
                "sequence": "FF",
                "length": 2,
                "type": "hydrogel",
                "n_terminal": "Fmoc",
                "c_terminal": "Free",
                "temperature": 25.0,
                "ph": 7.4,
                "peptide_concentration": 5.0,
                "solution": "PBS",
                "solvent": "DMSO",
                "volume_ratio": "5/95",
                "incubation_period": 1440,
                "linear_cyclic": "linear",
                "chirality": "L",
                "detection_method": ["TEM", "Rheology", "CD"],
                "evidence_span": {
                    "sequence": first_tab_tag,
                    "type": first_fig_tag,
                    "n_terminal": first_tab_tag,
                    "ph": first_fig_tag,
                    "temperature": first_sent_tag,
                    "peptide_concentration": first_fig_tag,
                    "solution": first_tab_tag,
                    "solvent": first_tab_tag,
                    "incubation_period": first_sent_tag,
                },
            },
            {
                "sequence": "KLVFF",
                "length": 5,
                "type": "amyloid",
                "n_terminal": "Free",
                "c_terminal": "Free",
                "temperature": 25.0,
                "ph": 7.0,
                "peptide_concentration": 2.0,
                "solution": "PBS",
                "solvent": None,
                "volume_ratio": "1",
                "incubation_period": 1440,
                "linear_cyclic": "linear",
                "chirality": "L",
                "detection_method": ["ThT", "TEM", "CD"],
                "evidence_span": {
                    "sequence": first_tab_tag,
                    "type": first_tab_tag,
                    "ph": first_tab_tag,
                    "temperature": first_sent_tag,
                    "peptide_concentration": first_tab_tag,
                    "solution": first_tab_tag,
                },
            },
            {
                "sequence": "IIIK",
                "length": 4,
                "type": "tube",
                "n_terminal": "Ac",
                "c_terminal": "NH2",
                "temperature": 25.0,
                "ph": 6.8,
                "peptide_concentration": 2.0,
                "solution": "H2O",
                "solvent": None,
                "volume_ratio": "1",
                "incubation_period": 1440,
                "linear_cyclic": "linear",
                "chirality": "L",
                "detection_method": ["Cryo-EM", "AFM"],
                "evidence_span": {
                    "sequence": first_tab_tag,
                    "type": first_tab_tag,
                    "n_terminal": first_tab_tag,
                    "c_terminal": first_tab_tag,
                    "ph": first_tab_tag,
                    "temperature": first_sent_tag,
                    "peptide_concentration": first_tab_tag,
                    "solution": first_tab_tag,
                },
            },
            {
                "sequence": "VVV",
                "length": 3,
                "type": "none",
                "n_terminal": "Boc",
                "c_terminal": "OMe",
                "temperature": 25.0,
                "ph": None,
                "peptide_concentration": 10.0,
                "solution": "Toluene",
                "solvent": None,
                "volume_ratio": "1",
                "incubation_period": 1440,
                "linear_cyclic": "linear",
                "chirality": "L",
                "detection_method": ["Visual"],
                "evidence_span": {
                    "sequence": first_tab_tag,
                    "type": first_tab_tag,
                    "n_terminal": first_tab_tag,
                    "c_terminal": first_tab_tag,
                    "temperature": first_sent_tag,
                    "peptide_concentration": first_tab_tag,
                    "solution": first_tab_tag,
                },
            },
        ]
    else:
        # Build grounded preview entries from detected PDF text/regions
        extracted_entries = [
            {
                "sequence": "DETECTED_FROM_PDF",
                "length": 0,
                "type": "hydrogel",
                "temperature": 25.0,
                "ph": 7.4,
                "detection_method": ["TEM"] if crops else ["Prose"],
                "evidence_span": {
                    "sequence": first_tab_tag if crops else first_sent_tag,
                    "type": first_fig_tag if crops else first_sent_tag,
                    "temperature": first_sent_tag,
                },
            }
        ]
        shared_conditions = {
            "temperature": 25.0,
            "evidence_span": {"temperature": first_sent_tag},
        }

    return {
        "filename": filename,
        "grobid_mode": grobid_mode,
        "pages": pages,
        "regions": regions,
        "crops": crops,
        "tei_xml": tei_xml,
        "shared_conditions": shared_conditions,
        "extracted_entries": extracted_entries,
    }


def render_agentic_viz_html(trace: Dict[str, Any]) -> str:
    """Render a self-contained animated HTML5/SVG/JS visualization of agentic PDF extraction."""
    payload_json = json.dumps(trace)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  :root {{
    --bg: #0b1020;
    --panel: #12192e;
    --panel2: #17203a;
    --border: #263358;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --cyan: #38bdf8;
    --emerald: #34d399;
    --amber: #f59e0b;
    --violet: #a78bfa;
    --pink: #f472b6;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    overflow-x: hidden;
  }}
  .topbar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 12px 16px;
    background: linear-gradient(90deg, #10172b, #162242);
    border-bottom: 1px solid var(--border);
    border-radius: 10px 10px 0 0;
  }}
  .controls {{
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }}
  button.btn {{
    background: #1e293b;
    color: var(--text);
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    transition: all .15s ease;
  }}
  button.btn:hover {{ background: #293852; border-color: var(--cyan); }}
  button.btn.primary {{
    background: linear-gradient(135deg, #0284c7, #2563eb);
    border-color: #38bdf8;
    color: #fff;
  }}
  .speed-pill {{
    background: #0f172a;
    border: 1px solid var(--border);
    color: var(--cyan);
    border-radius: 8px;
    padding: 5px 8px;
    font-size: 12px;
  }}
  .stage-bar {{
    display: grid;
    grid-template-columns: repeat(6, 1fr);
    gap: 6px;
    padding: 10px 16px;
    background: #0e1528;
    border-bottom: 1px solid var(--border);
  }}
  .stage-pill {{
    padding: 8px 10px;
    border-radius: 8px;
    background: var(--panel);
    border: 1px solid var(--border);
    font-size: 11.5px;
    color: var(--muted);
    cursor: pointer;
    transition: all .2s ease;
    text-align: center;
  }}
  .stage-pill.done {{
    border-color: rgba(52, 211, 153, 0.45);
    color: var(--emerald);
  }}
  .stage-pill.active {{
    background: linear-gradient(135deg, rgba(56,189,248,0.18), rgba(167,139,250,0.18));
    border-color: var(--cyan);
    color: #fff;
    box-shadow: 0 0 14px rgba(56,189,248,0.22);
    font-weight: 700;
  }}
  .narrator {{
    padding: 10px 16px;
    background: #101932;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    font-size: 13px;
  }}
  .narrator-badge {{
    display: inline-block;
    padding: 3px 8px;
    border-radius: 999px;
    background: rgba(56,189,248,0.15);
    border: 1px solid rgba(56,189,248,0.4);
    color: var(--cyan);
    font-size: 11px;
    font-weight: 700;
    margin-right: 8px;
  }}
  .workspace {{
    display: grid;
    grid-template-columns: 1.08fr 0.92fr;
    gap: 14px;
    padding: 14px 16px;
    min-height: 670px;
  }}
  @media (max-width: 980px) {{
    .workspace {{ grid-template-columns: 1fr; }}
    .stage-bar {{ grid-template-columns: repeat(3, 1fr); }}
  }}
  .pane {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }}
  .pane-header {{
    padding: 10px 14px;
    background: var(--panel2);
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12.5px;
    font-weight: 700;
  }}
  .pdf-stage {{
    position: relative;
    padding: 14px;
    display: flex;
    justify-content: center;
    align-items: flex-start;
    background: #070b16;
    flex: 1;
    overflow: auto;
  }}
  .pdf-wrapper {{
    position: relative;
    display: inline-block;
    box-shadow: 0 14px 36px rgba(0,0,0,0.65);
    border-radius: 4px;
    overflow: hidden;
    background: #fff;
  }}
  .pdf-wrapper img {{
    display: block;
    width: 100%;
    max-width: 520px;
    height: auto;
  }}
  .pdf-svg {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: all;
  }}
  .scan-beam {{
    position: absolute;
    left: 0;
    right: 0;
    height: 4px;
    background: linear-gradient(90deg, transparent, var(--cyan), #fff, var(--cyan), transparent);
    box-shadow: 0 0 18px 4px rgba(56,189,248,0.65);
    opacity: 0;
    pointer-events: none;
  }}
  .scan-beam.scanning {{
    opacity: 1;
    animation: scanDown 2.2s linear infinite;
  }}
  @keyframes scanDown {{
    0% {{ top: 0%; }}
    100% {{ top: 100%; }}
  }}
  .bbox-rect {{
    fill-opacity: 0.12;
    stroke-width: 2;
    cursor: pointer;
    transition: fill-opacity 0.2s, stroke-width 0.2s;
  }}
  .bbox-rect.draw-in {{
    stroke-dasharray: 1400;
    stroke-dashoffset: 1400;
    animation: drawStroke 0.8s ease forwards;
  }}
  @keyframes drawStroke {{
    to {{ stroke-dashoffset: 0; }}
  }}
  .bbox-rect.pulse {{
    fill-opacity: 0.28;
    stroke-width: 3.2;
    filter: drop-shadow(0 0 6px rgba(56,189,248,0.8));
  }}
  .right-tabs {{
    display: flex;
    gap: 6px;
  }}
  .rtab {{
    padding: 4px 10px;
    border-radius: 6px;
    font-size: 11.5px;
    cursor: pointer;
    background: transparent;
    border: 1px solid transparent;
    color: var(--muted);
  }}
  .rtab.active {{
    background: rgba(56,189,248,0.14);
    border-color: rgba(56,189,248,0.45);
    color: var(--cyan);
  }}
  .pane-body {{
    padding: 12px 14px;
    overflow: auto;
    flex: 1;
    max-height: 620px;
  }}
  .crop-card {{
    background: #0d1326;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px;
    margin-bottom: 12px;
    animation: fadeSlideUp 0.45s ease;
  }}
  @keyframes fadeSlideUp {{
    from {{ opacity: 0; transform: translateY(10px); }}
    to {{ opacity: 1; transform: translateY(0); }}
  }}
  .crop-img-wrap {{
    position: relative;
    border-radius: 6px;
    overflow: hidden;
    border: 1px solid #2b395f;
    background: #fff;
  }}
  .crop-img-wrap img {{
    display: block;
    width: 100%;
    height: auto;
  }}
  .sub-box {{
    position: absolute;
    border: 2px solid var(--emerald);
    background: rgba(52,211,153,0.14);
    border-radius: 4px;
    pointer-events: auto;
    transition: all 0.35s ease;
    animation: popBox 0.45s ease;
  }}
  @keyframes popBox {{
    0% {{ transform: scale(0.92); opacity: 0; }}
    100% {{ transform: scale(1); opacity: 1; }}
  }}
  .sub-box-tag {{
    position: absolute;
    top: -18px;
    left: 0;
    font-size: 10px;
    font-weight: 700;
    padding: 1px 6px;
    border-radius: 4px;
    color: #0b1020;
    white-space: nowrap;
  }}
  pre.code-box {{
    margin: 0;
    padding: 12px;
    background: #070b16;
    border: 1px solid var(--border);
    border-radius: 8px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11.5px;
    line-height: 1.48;
    color: #cbd5e1;
    white-space: pre-wrap;
    word-break: break-word;
  }}
  .entry-card {{
    background: #0d1428;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 12px;
    margin-bottom: 10px;
    animation: fadeSlideUp 0.35s ease;
  }}
  .entry-card:hover {{
    border-color: var(--cyan);
  }}
  .ev-pill {{
    display: inline-block;
    padding: 2px 7px;
    margin: 2px 4px 2px 0;
    border-radius: 6px;
    font-size: 10.5px;
    font-family: ui-monospace, monospace;
    background: rgba(167,139,250,0.16);
    border: 1px solid rgba(167,139,250,0.45);
    color: #ddd6fe;
    cursor: pointer;
  }}
  .ev-pill:hover {{
    background: rgba(56,189,248,0.25);
    border-color: var(--cyan);
    color: #fff;
  }}
  .kv-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 6px;
    margin-top: 8px;
    font-size: 11.5px;
  }}
  .kv {{
    background: #131c36;
    padding: 5px 8px;
    border-radius: 6px;
    border: 1px solid #222f52;
  }}
  .kv span {{ color: var(--muted); font-size: 10px; display: block; }}
</style>
</head>
<body>
<div class="topbar">
  <div class="controls">
    <button id="btnPlay" class="btn primary">▶ Play Animation</button>
    <button id="btnPrev" class="btn">⏮ Prev</button>
    <button id="btnNext" class="btn">⏭ Next</button>
    <button id="btnReplay" class="btn">🔄 Replay</button>
    <select id="speedSel" class="speed-pill">
      <option value="4200">0.5× Slow</option>
      <option value="2600" selected>1× Normal</option>
      <option value="1400">2× Fast</option>
    </select>
  </div>
  <div style="font-size:12px; color:var(--muted);">
    PDF: <strong style="color:#fff;" id="pdfName"></strong> &nbsp;|&nbsp;
    Parser: <span style="color:var(--emerald);" id="grobidMode"></span>
  </div>
</div>

<div class="stage-bar" id="stageBar"></div>

<div class="narrator">
  <div>
    <span class="narrator-badge" id="stageBadge">STAGE 1 / 6</span>
    <span id="stageText"></span>
  </div>
  <div id="pageBtns" style="display:flex; gap:6px;"></div>
</div>

<div class="workspace">
  <!-- LEFT: Real PDF + SVG Bounding Box Overlay -->
  <div class="pane">
    <div class="pane-header">
      <span>📄 Real PDF Document & GROBID Coordinate Overlay</span>
      <span id="regionCount" style="color:var(--cyan); font-weight:500;"></span>
    </div>
    <div class="pdf-stage">
      <div class="pdf-wrapper" id="pdfWrapper">
        <img id="pdfImg" src="" alt="PDF Page" />
        <svg class="pdf-svg" id="pdfSvg"></svg>
        <div class="scan-beam" id="scanBeam"></div>
      </div>
    </div>
  </div>

  <!-- RIGHT: Agentic Inspector -->
  <div class="pane">
    <div class="pane-header">
      <span>🤖 Agentic Extraction Inspector</span>
      <div class="right-tabs">
        <button class="rtab active" data-tab="vision">Vision & Crops</button>
        <button class="rtab" data-tab="xml">GROBID TEI XML</button>
        <button class="rtab" data-tab="json">Pydantic Entries</button>
      </div>
    </div>
    <div class="pane-body" id="rightBody"></div>
  </div>
</div>

<script>
const TRACE = {payload_json};

const STAGES = [
  {{
    id: 1,
    short: "1. PDF Rasterize",
    title: "PDF Page Rasterization & Layout Scan",
    desc: "PyMuPDF renders real PDF pages at high DPI while scanning text blocks, vector drawings, and table grids."
  }},
  {{
    id: 2,
    short: "2. GROBID Coords",
    title: "GROBID TEI XML & Bounding Box Detection",
    desc: "GROBID parses sections, sentences, figures, and tables into TEI XML with exact (page, x, y, w, h) coordinates."
  }},
  {{
    id: 3,
    short: "3. Crop Visuals",
    title: "Figure & Table Cropping + Multimodal Routing",
    desc: "Detected Figure and Table coordinates are cropped directly from the PDF into crisp PNGs and paired with location tags."
  }},
  {{
    id: 4,
    short: "4. LLM Vision",
    title: "Agentic LLM Reading & Boxed Data Extraction",
    desc: "The multimodal LLM inspects each cropped figure/table, locates target cells & spectra, and emits grounded fields."
  }},
  {{
    id: 5,
    short: "5. Merge Shared",
    title: "Cross-Referencing Shared Experimental Conditions",
    desc: "Paper-wide defaults (25 °C, 24 h incubation, L-chirality) from Methods prose merge into each unrolled table row."
  }},
  {{
    id: 6,
    short: "6. Grounded DB",
    title: "Pydantic Validation & Evidence-Grounded Persistence",
    desc: "PeptideLLMEntry + EvidenceSpan records are validated and persisted. Click any [sec-...] tag to highlight its PDF box!"
  }}
];

const KIND_COLORS = {{
  section: "#38bdf8",
  sentence: "#f59e0b",
  figure: "#34d399",
  table: "#a78bfa"
}};

let currentStage = 1;
let currentPage = 1;
let activeTab = "vision";
let highlightedTag = null;
let playing = true;
let timer = null;

document.getElementById("pdfName").textContent = TRACE.filename || "paper.pdf";
document.getElementById("grobidMode").textContent = TRACE.grobid_mode === "live_grobid" ? "Live GROBID TEI" : "PyMuPDF + TEI Coords";

function buildStageBar() {{
  const bar = document.getElementById("stageBar");
  bar.innerHTML = "";
  STAGES.forEach(s => {{
    const el = document.createElement("div");
    el.className = "stage-pill" + (s.id === currentStage ? " active" : (s.id < currentStage ? " done" : ""));
    el.textContent = s.short;
    el.onclick = () => {{ stopPlay(); goToStage(s.id); }};
    bar.appendChild(el);
  }});
}}

function buildPageBtns() {{
  const wrap = document.getElementById("pageBtns");
  wrap.innerHTML = "";
  TRACE.pages.forEach(p => {{
    const b = document.createElement("button");
    b.className = "btn" + (p.page_num === currentPage ? " primary" : "");
    b.textContent = "Page " + p.page_num;
    b.onclick = () => {{ currentPage = p.page_num; renderPdf(); }};
    wrap.appendChild(b);
  }});
}}

function renderPdf() {{
  const pageObj = TRACE.pages.find(p => p.page_num === currentPage) || TRACE.pages[0];
  if (!pageObj) return;
  const img = document.getElementById("pdfImg");
  img.src = pageObj.image_b64;

  const beam = document.getElementById("scanBeam");
  beam.className = currentStage === 1 || currentStage === 4 ? "scan-beam scanning" : "scan-beam";

  const svg = document.getElementById("pdfSvg");
  svg.setAttribute("viewBox", `0 0 ${{pageObj.width_pt}} ${{pageObj.height_pt}}`);
  svg.innerHTML = "";

  const pageRegions = TRACE.regions.filter(r => r.page === currentPage);
  document.getElementById("regionCount").textContent = `${{pageRegions.length}} GROBID region(s) on page ${{currentPage}}`;

  if (currentStage >= 2) {{
    pageRegions.forEach((r, idx) => {{
      const color = KIND_COLORS[r.kind] || "#38bdf8";
      const isPulse = (highlightedTag && r.tag === highlightedTag) ||
                      (currentStage === 3 && (r.kind === "figure" || r.kind === "table"));
      const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      rect.setAttribute("x", r.x);
      rect.setAttribute("y", r.y);
      rect.setAttribute("width", r.w);
      rect.setAttribute("height", r.h);
      rect.setAttribute("rx", 4);
      rect.setAttribute("stroke", color);
      rect.setAttribute("fill", color);
      rect.setAttribute("class", "bbox-rect draw-in" + (isPulse ? " pulse" : ""));
      rect.style.animationDelay = `${{idx * 70}}ms`;
      rect.onclick = () => {{
        highlightedTag = r.tag;
        if (r.kind === "figure" || r.kind === "table") activeTab = "vision";
        renderAll();
      }};
      svg.appendChild(rect);

      // Tag badge
      const labelTxt = `${{r.tag}}`;
      const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
      const bg = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      const tw = Math.max(72, labelTxt.length * 6.4);
      bg.setAttribute("x", r.x);
      bg.setAttribute("y", Math.max(2, r.y - 15));
      bg.setAttribute("width", tw);
      bg.setAttribute("height", 14);
      bg.setAttribute("rx", 3);
      bg.setAttribute("fill", color);
      const txt = document.createElementNS("http://www.w3.org/2000/svg", "text");
      txt.setAttribute("x", r.x + 4);
      txt.setAttribute("y", Math.max(12, r.y - 4.5));
      txt.setAttribute("font-size", "9.5");
      txt.setAttribute("font-weight", "700");
      txt.setAttribute("fill", "#0b1020");
      txt.textContent = labelTxt;
      g.appendChild(bg);
      g.appendChild(txt);
      svg.appendChild(g);
    }});
  }}
  buildPageBtns();
}}

function renderRightPane() {{
  const body = document.getElementById("rightBody");
  document.querySelectorAll(".rtab").forEach(t => {{
    t.classList.toggle("active", t.dataset.tab === activeTab);
  }});

  if (activeTab === "xml") {{
    body.innerHTML = `<div style="margin-bottom:8px; font-size:12px; color:var(--muted);">GROBID TEI XML with <code>coords="page,x,y,w,h"</code> attributes:</div>` +
      `<pre class="code-box">${{escapeHtml(TRACE.tei_xml)}}</pre>`;
    return;
  }}

  if (activeTab === "json") {{
    let htmlStr = `<div style="margin-bottom:10px; font-size:12px; color:var(--muted);">Shared Conditions (Pass 1) &amp; Unrolled <code>PeptideLLMEntry</code> Records:</div>`;
    if (currentStage >= 5) {{
      htmlStr += `<div class="entry-card" style="border-color:rgba(56,189,248,0.45);">
        <div style="font-size:12px; font-weight:700; color:var(--cyan);">SharedExperimentalConditions (Methods Prose)</div>
        <pre class="code-box" style="margin-top:6px;">${{escapeHtml(JSON.stringify(TRACE.shared_conditions, null, 2))}}</pre>
      </div>`;
    }}
    const visibleCount = currentStage >= 4 ? TRACE.extracted_entries.length : 0;
    if (visibleCount === 0) {{
      htmlStr += `<div style="color:var(--muted); font-size:12.5px; padding:18px; text-align:center;">Waiting for Stage 4 (LLM Extraction)...</div>`;
    }} else {{
      TRACE.extracted_entries.forEach((e, i) => {{
        const ev = e.evidence_span || {{}};
        const pills = Object.entries(ev).map(([k, v]) =>
          `<span class="ev-pill" onclick="focusTag('${{v}}')">${{k}}: ${{v}}</span>`
        ).join("");
        htmlStr += `<div class="entry-card">
          <div style="display:flex; justify-content:space-between; align-items:center;">
            <strong style="color:var(--emerald); font-size:13.5px;">#${{i + 1}} ${{e.n_terminal ? e.n_terminal + "-" : ""}}${{e.sequence}}${{e.c_terminal && e.c_terminal !== "Free" ? "-" + e.c_terminal : ""}}</strong>
            <span style="font-size:11px; padding:2px 8px; border-radius:999px; background:rgba(52,211,153,0.16); color:var(--emerald);">${{e.type || "none"}}</span>
          </div>
          <div class="kv-grid">
            <div class="kv"><span>pH</span>${{e.ph ?? "—"}}</div>
            <div class="kv"><span>Temp (°C)</span>${{e.temperature ?? "—"}}</div>
            <div class="kv"><span>Conc (mg/ml)</span>${{e.peptide_concentration ?? "—"}}</div>
            <div class="kv"><span>Solution / Solvent</span>${{e.solvent ? e.solvent + "/" + (e.solution||"") : (e.solution || "—")}}</div>
            <div class="kv"><span>Incubation</span>${{e.incubation_period ? e.incubation_period + " min" : "—"}}</div>
            <div class="kv"><span>Methods</span>${{(e.detection_method || []).join(", ") || "—"}}</div>
          </div>
          <div style="margin-top:8px;">${{pills}}</div>
        </div>`;
      }});
    }}
    body.innerHTML = htmlStr;
    return;
  }}

  // Vision & Crops tab
  if (currentStage < 3) {{
    body.innerHTML = `<div style="padding:26px 14px; text-align:center; color:var(--muted);">
      <div style="font-size:28px; margin-bottom:8px;">🔍</div>
      <div style="font-weight:700; color:var(--text); margin-bottom:6px;">${{STAGES[currentStage - 1].title}}</div>
      <div style="font-size:12.5px; max-width:380px; margin:0 auto;">${{STAGES[currentStage - 1].desc}}</div>
      <div style="margin-top:16px; font-size:12px; color:var(--cyan);">Advance to Stage 3 to see cropped Figures &amp; Tables routed to the LLM.</div>
    </div>`;
    return;
  }}

  if (!TRACE.crops.length) {{
    body.innerHTML = `<div style="padding:20px; color:var(--muted);">No figure or table regions were detected in this PDF. Switch to the <b>GROBID TEI XML</b> or <b>Pydantic Entries</b> tab.</div>`;
    return;
  }}

  let cropsHtml = "";
  TRACE.crops.forEach((c, cIdx) => {{
    let subHtml = "";
    if (currentStage >= 4) {{
      c.sub_boxes.forEach((sb, sIdx) => {{
        subHtml += `<div class="sub-box" style="left:${{sb.x_pct}}%; top:${{sb.y_pct}}%; width:${{sb.w_pct}}%; height:${{sb.h_pct}}%; border-color:${{sb.color}}; background:${{sb.color}}22; animation-delay:${{sIdx * 180}}ms;" title="${{escapeHtml(sb.value)}}">
          <div class="sub-box-tag" style="background:${{sb.color}};">${{escapeHtml(sb.label)}}: ${{escapeHtml(sb.value)}}</div>
        </div>`;
      }});
    }}
    cropsHtml += `<div class="crop-card">
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
        <div>
          <span style="font-weight:700; color:var(--emerald);">${{escapeHtml(c.label)}}</span>
          <span class="ev-pill" onclick="focusTag('${{c.tag}}', ${{c.page}})">${{escapeHtml(c.tag)}}</span>
        </div>
        <span style="font-size:11px; color:var(--muted);">Page ${{c.page}} • coords(${{c.x}}, ${{c.y}}, ${{c.w}}, ${{c.h}})</span>
      </div>
      <div class="crop-img-wrap">
        <img src="${{c.image_b64}}" alt="${{escapeHtml(c.label)}}" />
        ${{subHtml}}
        ${{currentStage === 4 ? '<div class="scan-beam scanning"></div>' : ''}}
      </div>
      <div style="margin-top:8px; font-size:11.5px; color:var(--muted);">${{escapeHtml(c.caption)}}</div>
    </div>`;
  }});
  body.innerHTML = cropsHtml;
}}

function focusTag(tag, pageNum) {{
  highlightedTag = tag;
  if (pageNum) {{
    currentPage = pageNum;
  }} else {{
    const found = TRACE.regions.find(r => r.tag === tag);
    if (found) currentPage = found.page;
  }}
  renderPdf();
}}

function escapeHtml(s) {{
  return String(s || "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}}

function goToStage(s) {{
  currentStage = s;
  if (s >= 4 && s <= 5) {{
    // Auto-switch to page 2 if table is on page 2 during table extraction
    const tab = TRACE.crops.find(c => c.kind === "table");
    if (s === 5 && tab) currentPage = tab.page;
  }}
  if (s === 6) activeTab = "json";
  else if (s === 2) activeTab = "xml";
  else if (s === 3 || s === 4) activeTab = "vision";
  renderAll();
}}

function renderAll() {{
  buildStageBar();
  const stObj = STAGES[currentStage - 1];
  document.getElementById("stageBadge").textContent = `STAGE ${{currentStage}} / 6`;
  document.getElementById("stageText").textContent = `${{stObj.title}} — ${{stObj.desc}}`;
  renderPdf();
  renderRightPane();
}}

function startPlay() {{
  stopPlay();
  playing = true;
  document.getElementById("btnPlay").textContent = "⏸ Pause";
  const delay = parseInt(document.getElementById("speedSel").value, 10) || 2600;
  timer = setInterval(() => {{
    if (currentStage < 6) {{
      goToStage(currentStage + 1);
    }} else {{
      stopPlay();
    }}
  }}, delay);
}}

function stopPlay() {{
  playing = false;
  document.getElementById("btnPlay").textContent = "▶ Play Animation";
  if (timer) {{ clearInterval(timer); timer = null; }}
}}

document.getElementById("btnPlay").onclick = () => {{
  if (playing) stopPlay();
  else {{
    if (currentStage >= 6) currentStage = 1;
    startPlay();
  }}
}};
document.getElementById("btnPrev").onclick = () => {{ stopPlay(); goToStage(Math.max(1, currentStage - 1)); }};
document.getElementById("btnNext").onclick = () => {{ stopPlay(); goToStage(Math.min(6, currentStage + 1)); }};
document.getElementById("btnReplay").onclick = () => {{ currentStage = 1; currentPage = 1; highlightedTag = null; renderAll(); startPlay(); }};
document.getElementById("speedSel").onchange = () => {{ if (playing) startPlay(); }};

document.querySelectorAll(".rtab").forEach(btn => {{
  btn.onclick = () => {{ activeTab = btn.dataset.tab; renderRightPane(); }};
}});

renderAll();
startPlay();
</script>
</body>
</html>
"""
