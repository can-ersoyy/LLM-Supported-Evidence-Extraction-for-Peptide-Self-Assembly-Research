"""Parse MinerU 4.x (`docvortex.middle`) JSON into the unified `RootNode` tree."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

from peptide_extractor.parsers import (
    ImageNode,
    Node,
    ParagraphNode,
    RootNode,
    SectionNode,
    TableNode,
    construct_node_id,
)

logger = logging.getLogger(__name__)

_SKIP_BLOCK_TYPES = frozenset(
    {"header", "footer", "page_number", "ref_text", "page_footnote", "aside_text"}
)
_PANEL_LABEL_ONLY_RE = re.compile(
    r"^(?:[\(\[]?[a-hA-H][\)\]]?(?:\s*[—\-–,;&]\s*|\s+))*[\(\[]?[a-hA-H][\)\]]?\.?$"
)
_NEARBY_CAPTION_RE = re.compile(
    r"\b(?:SCHEME|Scheme|FIGURE|Figure|FIG\.?|Fig\.?|CHART|Chart)\s*\d+[A-Za-z]?\s*[\.\:\-—|][^\n]{0,220}"
)
_DEFAULT_CACHE_DIR = Path("data/cache/mineru")


def _read_pdf_bytes(pdf_content: bytes | str | Path) -> bytes:
    if isinstance(pdf_content, bytes):
        return pdf_content
    return Path(pdf_content).read_bytes()


def get_mineru_cache_dir(cache_dir: Path | str | None = None) -> Path:
    if cache_dir is not None:
        return Path(cache_dir)
    env_dir = os.environ.get("MINERU_CACHE_DIR")
    return Path(env_dir) if env_dir else _DEFAULT_CACHE_DIR


def load_or_fetch_mineru_json(
    pdf_content: bytes | str | Path,
    *,
    cache_dir: Path | str | None = None,
    mineru_url: str | None = None,
    mineru_bin: str | None = None,
    tier: str = "basic",
    timeout: int = 300,
) -> dict[str, Any]:
    """Load cached MinerU middle JSON for a PDF, or invoke MinerU CLI / HTTP if configured."""
    pdf_bytes = _read_pdf_bytes(pdf_content)
    sha = hashlib.sha256(pdf_bytes).hexdigest()
    target_dir = get_mineru_cache_dir(cache_dir)
    cache_path = target_dir / f"{sha}.json"

    if cache_path.exists():
        logger.info("MinerU cache hit: %s", cache_path)
        return json.loads(cache_path.read_text(encoding="utf-8"))

    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_bin = mineru_bin or os.environ.get("MINERU_BIN")
    resolved_url = mineru_url or os.environ.get("MINERU_URL")

    if resolved_url:
        import requests

        url = resolved_url.rstrip("/")
        endpoint = url if url.endswith("/file_parse") else f"{url}/v1/file_parse"
        resp = requests.post(
            endpoint,
            files={"file": (f"{sha}.pdf", pdf_bytes, "application/pdf")},
            data={"tier": tier, "format": "middle_json"},
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return payload

    if resolved_bin:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_pdf = Path(tmpdir) / f"{sha}.pdf"
            tmp_pdf.write_bytes(pdf_bytes)
            subprocess.run(
                [
                    resolved_bin,
                    "parse",
                    str(tmp_pdf),
                    "-o",
                    str(cache_path),
                    "-f",
                    "middle_json",
                    "--tier",
                    tier,
                ],
                check=True,
                timeout=timeout,
            )
        return json.loads(cache_path.read_text(encoding="utf-8"))

    raise FileNotFoundError(
        f"MinerU middle JSON not cached at {cache_path} and neither MINERU_BIN nor MINERU_URL is set."
    )


def _extract_inline_text(obj: Any) -> str:
    """Recursively collect plain text from MinerU/docvortex content structures."""
    if obj is None:
        return ""
    if isinstance(obj, str):
        return obj
    if isinstance(obj, list):
        return " ".join(part for item in obj if (part := _extract_inline_text(item))).strip()
    if isinstance(obj, dict):
        content = obj.get("content")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            return _extract_inline_text(content)
        if isinstance(obj.get("text"), str):
            return obj["text"].strip()
    return ""


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split()).strip()


def _parse_html_table(html: str) -> tuple[list[str], list[list[str]], list[list[dict[str, Any]]] | None]:
    """Parse MinerU inline HTML `<table>` into `(columns, rows, grid)`."""
    if not html or "<" not in html:
        return [], [], None
    soup = BeautifulSoup(html, "lxml")
    table = soup.find("table") or soup
    tr_tags = table.find_all("tr")
    if not tr_tags:
        return [], [], None

    columns = [
        cell.get_text(separator=" ", strip=True)
        for cell in tr_tags[0].find_all(["th", "td"])
    ]
    rows = [
        [cell.get_text(separator=" ", strip=True) for cell in tr.find_all(["td", "th"])]
        for tr in tr_tags[1:]
    ]
    grid: list[list[dict[str, Any]]] = []
    has_thead = table.find("thead") is not None
    for r_idx, tr in enumerate(tr_tags):
        in_thead = tr.find_parent("thead") is not None
        grid_row: list[dict[str, Any]] = []
        for cell in tr.find_all(["th", "td"]):
            try:
                colspan = max(1, int(cell.get("colspan") or 1))
            except (TypeError, ValueError):
                colspan = 1
            try:
                rowspan = max(1, int(cell.get("rowspan") or 1))
            except (TypeError, ValueError):
                rowspan = 1
            is_header = in_thead or cell.name == "th" or (r_idx == 0 and not has_thead)
            grid_row.append(
                {
                    "text": cell.get_text(separator=" ", strip=True),
                    "colspan": colspan,
                    "rowspan": rowspan,
                    "is_header": is_header,
                }
            )
        if grid_row:
            grid.append(grid_row)
    return columns, rows, (grid or None)


def _bbox_area(bbox: list[float] | tuple[float, ...]) -> float:
    if not bbox or len(bbox) != 4:
        return 0.0
    return max(0.0, float(bbox[2]) - float(bbox[0])) * max(0.0, float(bbox[3]) - float(bbox[1]))


def _overlap_fraction_of_a(a: list[float], b: list[float]) -> float:
    area_a = _bbox_area(a)
    if area_a <= 0.0 or not b or len(b) != 4:
        return 0.0
    ix0 = max(float(a[0]), float(b[0]))
    iy0 = max(float(a[1]), float(b[1]))
    ix1 = min(float(a[2]), float(b[2]))
    iy1 = min(float(a[3]), float(b[3]))
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    return inter / area_a


def _block_caption_and_footnotes(block: dict[str, Any], kind: str) -> tuple[str, str, str]:
    """Extract `(caption, footnotes, html_body)` from a MinerU table/image/chart block."""
    content = block.get("content")
    if not isinstance(content, list):
        return "", "", ""
    captions: list[str] = []
    footnotes: list[str] = []
    html_body = ""
    for sub in content:
        if not isinstance(sub, dict):
            continue
        stype = str(sub.get("type", ""))
        if "caption" in stype:
            txt = _normalize_whitespace(_extract_inline_text(sub.get("content")))
            if txt and txt not in captions:
                captions.append(txt)
        elif "footnote" in stype:
            txt = _normalize_whitespace(_extract_inline_text(sub.get("content")))
            if txt and txt not in footnotes:
                footnotes.append(txt)
        elif kind == "table" and stype == "table_body":
            raw_html = sub.get("content")
            if isinstance(raw_html, str) and "<table" in raw_html.lower():
                html_body = raw_html
    return " — ".join(captions), "\n".join(footnotes), html_body


def _crop_normalized_bbox(
    doc: Any,
    page_idx: int,
    bbox: list[float],
    *,
    dpi: int = 200,
    padding: float = 6.0,
) -> tuple[str, bytes] | tuple[None, None]:
    """Convert normalized `[x0, y0, x1, y1]` bbox to PDF coords string and PNG crop bytes."""
    import fitz  # PyMuPDF

    if doc is None or not bbox or len(bbox) != 4 or page_idx < 0 or page_idx >= len(doc):
        return None, None
    page = doc[page_idx]
    rect = page.rect
    x0 = max(rect.x0, rect.x0 + float(bbox[0]) * rect.width - padding)
    y0 = max(rect.y0, rect.y0 + float(bbox[1]) * rect.height - padding)
    x1 = min(rect.x1, rect.x0 + float(bbox[2]) * rect.width + padding)
    y1 = min(rect.y1, rect.y0 + float(bbox[3]) * rect.height + padding)
    if x1 <= x0 or y1 <= y0:
        return None, None

    clip = fitz.Rect(x0, y0, x1, y1)
    coords = f"{page_idx + 1},{x0:.2f},{y0:.2f},{x1 - x0:.2f},{y1 - y0:.2f}"
    zoom = dpi / 72.0
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=clip, alpha=False)
    buf = io.BytesIO(pix.tobytes("png"))
    return coords, buf.getvalue()


def _find_nearby_caption(doc: Any, page_idx: int, bbox: list[float]) -> str:
    """Look directly below (then above) an uncaptioned visual bbox for a Scheme/Figure/Chart caption."""
    import fitz  # PyMuPDF

    if doc is None or not bbox or len(bbox) != 4 or page_idx < 0 or page_idx >= len(doc):
        return ""
    page = doc[page_idx]
    r = page.rect
    x0 = max(r.x0, r.x0 + float(bbox[0]) * r.width - 30.0)
    y0 = r.y0 + float(bbox[1]) * r.height
    x1 = min(r.x1, r.x0 + float(bbox[2]) * r.width + 30.0)
    y1 = r.y0 + float(bbox[3]) * r.height

    search_rects = [
        fitz.Rect(x0, max(r.y0, y1 - 5.0), x1, min(r.y1, y1 + 60.0)),  # below first
        fitz.Rect(x0, max(r.y0, y0 - 50.0), x1, min(r.y1, y0 + 5.0)),  # then above (e.g. SCHEME 1)
    ]
    for clip in search_rects:
        txt = _normalize_whitespace(page.get_text("text", clip=clip))
        m = _NEARBY_CAPTION_RE.search(txt)
        if m:
            return m.group(0).strip()
    return ""


def _coords_only_from_bbox(doc: Any, page_idx: int, bbox: list[float]) -> str | None:
    if not bbox or len(bbox) != 4:
        return None
    if doc is not None and 0 <= page_idx < len(doc):
        rect = doc[page_idx].rect
        x0 = rect.x0 + float(bbox[0]) * rect.width
        y0 = rect.y0 + float(bbox[1]) * rect.height
        w = max(0.0, (float(bbox[2]) - float(bbox[0])) * rect.width)
        h = max(0.0, (float(bbox[3]) - float(bbox[1])) * rect.height)
        return f"{page_idx + 1},{x0:.2f},{y0:.2f},{w:.2f},{h:.2f}"
    x0, y0, x1, y1 = (float(v) for v in bbox)
    return f"{page_idx + 1},{x0:.4f},{y0:.4f},{max(0.0, x1 - x0):.4f},{max(0.0, y1 - y0):.4f}"


def _is_panel_label_only(caption: str) -> bool:
    stripped = caption.strip()
    if not stripped:
        return True
    return bool(_PANEL_LABEL_ONLY_RE.match(stripped))


def _x_overlaps(a: list[float], b: list[float], min_frac: float = 0.2) -> bool:
    if not a or not b or len(a) != 4 or len(b) != 4:
        return False
    overlap = max(0.0, min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0])))
    width_a = max(1e-6, float(a[2]) - float(a[0]))
    width_b = max(1e-6, float(b[2]) - float(b[0]))
    return (overlap / min(width_a, width_b)) >= min_frac


def _union_bbox(boxes: list[list[float]]) -> list[float]:
    return [
        min(float(b[0]) for b in boxes),
        min(float(b[1]) for b in boxes),
        max(float(b[2]) for b in boxes),
        max(float(b[3]) for b in boxes),
    ]


def _merge_multipanel_blocks(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge contiguous uncaptioned / panel-label-only visual blocks into the following captioned figure."""
    out: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []

    def _flush_pending() -> None:
        nonlocal pending
        if pending:
            out.extend(pending)
            pending = []

    for block in blocks:
        btype = str(block.get("type", ""))
        if btype in _SKIP_BLOCK_TYPES:
            continue
        if btype in ("image", "chart"):
            cap, _, _ = _block_caption_and_footnotes(block, "image")
            bbox = block.get("bbox")
            if _is_panel_label_only(cap) and bbox and len(bbox) == 4:
                pending.append(block)
                continue
            if pending and bbox and len(bbox) == 4:
                to_merge: list[dict[str, Any]] = []
                keep_separate: list[dict[str, Any]] = []
                for p in pending:
                    pb = p.get("bbox")
                    if pb and _x_overlaps(pb, bbox) and float(pb[1]) <= float(bbox[3]):
                        to_merge.append(p)
                    else:
                        keep_separate.append(p)
                if keep_separate:
                    out.extend(keep_separate)
                pending = []
                if to_merge:
                    merged_bbox = _union_bbox([*(p["bbox"] for p in to_merge), bbox])
                    merged = dict(block)
                    merged["bbox"] = merged_bbox
                    out.append(merged)
                    continue
            _flush_pending()
            out.append(block)
        else:
            _flush_pending()
            out.append(block)

    _flush_pending()
    return out


def _filter_overlapping_uncaptioned_visuals(
    blocks: list[dict[str, Any]],
    overlap_threshold: float = 0.70,
) -> set[int]:
    """Return indices of uncaptioned image/chart blocks mostly contained in a captioned visual."""
    visual_indices: list[tuple[int, list[float], bool]] = []
    for idx, b in enumerate(blocks):
        btype = str(b.get("type", ""))
        if btype not in ("image", "chart", "table"):
            continue
        bbox = b.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        cap, _, _ = _block_caption_and_footnotes(b, "table" if btype == "table" else "image")
        has_cap = bool(cap)
        visual_indices.append((idx, bbox, has_cap))

    skip: set[int] = set()
    for idx_a, bbox_a, has_cap_a in visual_indices:
        if has_cap_a:
            continue
        if blocks[idx_a].get("type") == "table":
            continue
        for idx_b, bbox_b, has_cap_b in visual_indices:
            if idx_a == idx_b or not has_cap_b:
                continue
            if _overlap_fraction_of_a(bbox_a, bbox_b) >= overlap_threshold:
                skip.add(idx_a)
                break
    return skip


def mineru_middle_json_to_tree(
    middle_json: dict[str, Any],
    pdf_content: bytes | str | Path | None = None,
    *,
    crop_pdf_tables: bool = False,
    crop_pdf_images: bool = False,
    dpi: int = 200,
    padding: float = 6.0,
) -> RootNode:
    """Convert MinerU `docvortex.middle` JSON into a unified `RootNode` tree."""
    doc = None
    if pdf_content is not None and (crop_pdf_tables or crop_pdf_images):
        import fitz  # PyMuPDF

        doc = fitz.open(stream=_read_pdf_bytes(pdf_content), filetype="pdf")

    root = RootNode(id="", content="")
    current_section: SectionNode | None = None
    sec_count = 0
    p_counts: dict[str, int] = {}
    t_counts: dict[str, int] = {}
    f_counts: dict[str, int] = {}

    def _active_parent() -> tuple[Node, str]:
        if current_section is not None:
            return current_section, current_section.id
        return root, ""

    try:
        pages = middle_json.get("pages") or []
        for p_i, page in enumerate(pages):
            page_idx = int(page.get("page_idx", p_i))
            raw_blocks = page.get("blocks") or []
            blocks = _merge_multipanel_blocks(raw_blocks)
            skip_visuals = _filter_overlapping_uncaptioned_visuals(blocks)

            for b_i, block in enumerate(blocks):
                if b_i in skip_visuals:
                    continue
                btype = str(block.get("type", ""))
                if btype in _SKIP_BLOCK_TYPES:
                    continue

                if btype in ("doc_title", "paragraph_title"):
                    title = _normalize_whitespace(_extract_inline_text(block.get("content")))
                    if not title:
                        continue
                    sec_id = construct_node_id("", f"sec-{sec_count}")
                    sec_count += 1
                    current_section = SectionNode(id=sec_id, content=title, parent_id="")
                    root.children.append(current_section)
                    continue

                parent, pid = _active_parent()

                if btype in ("text", "equation"):
                    text = _normalize_whitespace(_extract_inline_text(block.get("content")))
                    if not text:
                        continue
                    idx = p_counts.get(pid, 0)
                    p_counts[pid] = idx + 1
                    p_node = ParagraphNode(
                        id=construct_node_id(pid, f"p-{idx}"),
                        content=text,
                        parent_id=pid,
                    )
                    parent.children.append(p_node)
                    continue

                if btype == "table":
                    caption, footnotes, html_body = _block_caption_and_footnotes(block, "table")
                    columns, rows, grid = _parse_html_table(html_body)
                    bbox = block.get("bbox")
                    coords: str | None = None
                    img_bytes: bytes | None = None
                    if crop_pdf_tables and doc is not None and bbox:
                        coords, img_bytes = _crop_normalized_bbox(
                            doc, page_idx, bbox, dpi=dpi, padding=padding
                        )
                    elif bbox:
                        coords = _coords_only_from_bbox(doc, page_idx, bbox)
                    idx = t_counts.get(pid, 0)
                    t_counts[pid] = idx + 1
                    t_node = TableNode(
                        id=construct_node_id(pid, f"table-{idx}"),
                        content=caption,
                        parent_id=pid,
                        caption=caption,
                        columns=columns,
                        rows=rows,
                        footnotes=footnotes,
                        grid=grid,
                        coords=coords,
                        image_bytes=img_bytes,
                    )
                    parent.children.append(t_node)
                    continue

                if btype in ("image", "chart"):
                    caption, footnotes, _ = _block_caption_and_footnotes(block, "image")
                    bbox = block.get("bbox")
                    if not caption and doc is not None and bbox:
                        caption = _find_nearby_caption(doc, page_idx, bbox)
                    full_caption = " — ".join(p for p in (caption, footnotes) if p)
                    coords = None
                    img_bytes = None
                    if crop_pdf_images and doc is not None and bbox:
                        coords, img_bytes = _crop_normalized_bbox(
                            doc, page_idx, bbox, dpi=dpi, padding=padding
                        )
                    elif bbox:
                        coords = _coords_only_from_bbox(doc, page_idx, bbox)
                    idx = f_counts.get(pid, 0)
                    f_counts[pid] = idx + 1
                    f_node = ImageNode(
                        id=construct_node_id(pid, f"fig-{idx}"),
                        content=full_caption,
                        parent_id=pid,
                        caption=full_caption,
                        coords=coords,
                        image_bytes=img_bytes,
                    )
                    parent.children.append(f_node)
    finally:
        if doc is not None:
            doc.close()

    return root
