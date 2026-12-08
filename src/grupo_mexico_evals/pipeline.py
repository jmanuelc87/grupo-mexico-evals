"""Pipeline scaffolding: PDFs -> pages -> layout detection -> region extraction -> (markdown, TBD)."""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import itertools
import logging
import re
import unicodedata
import sys
import warnings
from collections.abc import Iterable, Iterator
from concurrent.futures import Executor
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TypeVar

try:  # Python 3.14+: sub-interpreters, no GIL sharing between workers
    from concurrent.futures import InterpreterPoolExecutor as PoolExecutor
except ImportError:  # Python 3.13: separate processes
    from concurrent.futures import ProcessPoolExecutor as PoolExecutor

import easyocr
import numpy as np
import pypdfium2 as pdfium
import torch
from dotenv import load_dotenv
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    TextBlock,
    query,
)
from chonkie import TableChunker as ChonkieTableChunker
from PIL import Image, ImageDraw
from tqdm import tqdm
from transformers import AutoImageProcessor
from transformers.utils import logging as hf_logging
from transformers.models.detr import DetrForSegmentation

T = TypeVar("T")

LAYOUT_MODEL = "cmarkea/detr-layout-detection"
DEFAULT_THRESHOLD = 0.4
# Per-class minimum detection score; regions below it are dropped.
TABLE_MIN_SCORE = 0.70
OTHER_MIN_SCORE = 0.50
CROP_PADDING = 25  # pixels added on every side of a region before OCR / vision
GRID_MAX_X = 10  # lattice columns run 0..10
GRID_MAX_Y = 25  # lattice rows run 0..25
IOU_THRESHOLD = 0.4  # boxes overlapping more than this are duplicates, within or across classes
MIN_DPI = 300
MIN_RENDER_SCALE = MIN_DPI / 72  # PDF points are 72 per inch
RENDER_SCALE = MIN_RENDER_SCALE
TABLE_CHUNK_ROWS = 20  # max data rows per table chunk; each chunk repeats the header
TEST_PAGES = 10  # pages processed by --test
DEFAULT_BATCH_SIZE = 1  # pages per layout-detection forward pass; the DETR mask head scales with batch size, so raise with care on GPUs
OCR_BATCH_SIZE = 8  # text segments per EasyOCR recognition batch
VISION_CONCURRENCY = 4  # Claude vision requests in flight at once
OCR_LANGUAGES = ["es", "en"]
VISION_MODEL = "claude-haiku-5-5"
# Layout classes whose content is plain text, handled by OCR.
OCR_LABELS = frozenset(
    {
        "Caption",
        "Footnote",
        "List-item",
        "Page-footer",
        "Page-header",
        "Section-header",
        "Text",
        "Title",
    }
)

# Layout classes OCR can't handle, extracted by Claude (Haiku, via the Agent SDK).
VISION_PROMPTS = {
    "Table": "Extract this table as a GitHub-flavored markdown table. Output only the table.",
    "Picture": "Describe this image concisely: what it shows and any text or data it conveys.",
    "Formula": "Transcribe this math formula as plain text (no LaTeX). Output only the formula.",
}
VISION_SYSTEM_PROMPT = (
    "You extract content from a cropped region of a document page. "
    "Answer with the requested content only, no preamble."
)


@dataclass
class Page:
    """A single rendered PDF page."""

    source: Path
    number: int  # 1-based
    image: Image.Image


@dataclass
class LayoutBox:
    label: str
    score: float
    bbox: tuple[float, float, float, float]  # x_min, y_min, x_max, y_max (pixels)
    text: str | None = None  # filled by the OCR / vision step
    chunks: list[str] = field(default_factory=list)  # filled by the table chunking step
    grid_id: tuple[int, int, int] | None = None  # (x, y, z) lattice cell, set by assign_grid_ids


@dataclass
class PageLayout:
    page: Page
    boxes: list[LayoutBox] = field(default_factory=list)
    discarded: list[LayoutBox] = field(default_factory=list)  # detections removed by the filters


def list_pdfs(folder: Path) -> list[Path]:
    """Step 1: every PDF in the folder."""
    return sorted(folder.glob("*.pdf"))


def split_pages(pdf_path: Path, scale: float = RENDER_SCALE) -> Iterator[Page]:
    """Step 2: split a PDF into rendered pages."""
    pdf = pdfium.PdfDocument(pdf_path)
    try:
        for index in range(len(pdf)):
            image = pdf[index].render(scale=scale).to_pil().convert("RGB")
            yield Page(source=pdf_path, number=index + 1, image=image)
    finally:
        pdf.close()


def batched(items: Iterable[T], size: int) -> Iterator[list[T]]:
    """Group an iterable into lists of at most ``size`` items, preserving order."""
    if size < 1:
        raise ValueError("batch size must be at least 1")
    iterator = iter(items)
    while chunk := list(itertools.islice(iterator, size)):
        yield chunk


def count_pages(pdfs: list[Path]) -> int:
    """Total page count across the given PDFs, for the progress bar."""
    total = 0
    for pdf_path in pdfs:
        pdf = pdfium.PdfDocument(pdf_path)
        try:
            total += len(pdf)
        finally:
            pdf.close()
    return total


def pick_device() -> str:
    """CUDA if present, else Apple Metal (MPS) on macOS, else CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def assign_grid_ids(boxes: list[LayoutBox], width: float, height: float) -> list[LayoutBox]:
    """Give each box an id (x, y, z) from the lattice cell its centre falls in.

    The page is split into a lattice where x runs 0..GRID_MAX_X (left to right)
    and y runs 0..GRID_MAX_Y (top to bottom). Boxes sharing a cell get z = 0, 1,
    ... in descending score order. Boxes are updated in place.
    """
    counts: dict[tuple[int, int], int] = {}
    for box in sorted(boxes, key=lambda b: b.score, reverse=True):
        x_min, y_min, x_max, y_max = box.bbox
        cx = (x_min + x_max) / 2
        cy = (y_min + y_max) / 2
        x = min(GRID_MAX_X, max(0, int(cx / width * (GRID_MAX_X + 1))))
        y = min(GRID_MAX_Y, max(0, int(cy / height * (GRID_MAX_Y + 1))))
        z = counts.get((x, y), 0)
        counts[(x, y)] = z + 1
        box.grid_id = (x, y, z)
    return boxes


def min_score_for(label: str) -> float:
    """Minimum score a region of this layout class needs to be kept."""
    return TABLE_MIN_SCORE if label == "Table" else OTHER_MIN_SCORE


def iou_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pairwise IoU between two sets of (x_min, y_min, x_max, y_max) boxes.

    ``a`` is (N, 4) and ``b`` is (M, 4); the result is (N, M).
    """
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])  # intersection top-left
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])  # intersection bottom-right
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return torch.where(union > 0, inter / union, torch.zeros_like(inter))


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Intersection over union of two (x_min, y_min, x_max, y_max) boxes."""
    boxes_a = torch.tensor([a], dtype=torch.float32)
    boxes_b = torch.tensor([b], dtype=torch.float32)
    return float(iou_matrix(boxes_a, boxes_b)[0, 0])


def dedupe_boxes(boxes: list[LayoutBox], iou_threshold: float = IOU_THRESHOLD) -> list[LayoutBox]:
    """Drop boxes that overlap a higher-scoring kept box by more than the IoU threshold.

    Boxes are compared across all layout classes, so a duplicate is removed even
    when its class differs from the box it overlaps. Surviving boxes keep their
    original order.
    """
    if len(boxes) < 2:
        return list(boxes)
    order = sorted(range(len(boxes)), key=lambda i: boxes[i].score, reverse=True)
    coords = torch.tensor([boxes[i].bbox for i in order], dtype=torch.float32)
    overlaps = iou_matrix(coords, coords) > iou_threshold
    suppressed = torch.zeros(len(boxes), dtype=torch.bool)
    kept_ids: set[int] = set()
    for rank, index in enumerate(order):
        if suppressed[rank]:
            continue
        kept_ids.add(id(boxes[index]))
        suppressed |= overlaps[rank]  # higher-scoring boxes are already decided
    return [box for box in boxes if id(box) in kept_ids]


class LayoutDetector:
    """Step 3: layout detection with cmarkea/detr-layout-detection."""

    def __init__(
        self,
        model_name: str = LAYOUT_MODEL,
        threshold: float = DEFAULT_THRESHOLD,
        device: str | None = None,
    ) -> None:
        self.threshold = threshold
        self.device = device or pick_device()
        # fp16 on CUDA halves activation memory; CPU and MPS stay in fp32.
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        # The checkpoint is a DetrForSegmentation. Only its detection heads are used
        # here, so keep the inner DetrForObjectDetection and drop the mask head, which
        # is the memory-heavy part and whose output is never read.
        segmentation = DetrForSegmentation.from_pretrained(model_name)
        self.detector = segmentation.detr.to(self.device, dtype=self.dtype).eval()
        self.id2label: dict[int, str] = self.detector.config.id2label

    @torch.inference_mode()
    def detect_batch(self, pages: list[Page]) -> list[PageLayout]:
        """Detect layout on several pages with one model forward pass."""
        if not pages:
            return []
        images = [page.image for page in pages]
        inputs = self.processor(images, return_tensors="pt")
        output = self.detector(
            pixel_values=inputs["pixel_values"].to(self.device, dtype=self.dtype),
            pixel_mask=inputs["pixel_mask"].to(self.device),
        )
        output.logits = output.logits.float()
        output.pred_boxes = output.pred_boxes.float()
        results = self.processor.post_process_object_detection(
            output,
            threshold=self.threshold,
            target_sizes=[image.size[::-1] for image in images],
        )
        return [
            self._to_layout(page, result) for page, result in zip(pages, results, strict=True)
        ]

    def detect(self, page: Page) -> PageLayout:
        return self.detect_batch([page])[0]

    def _to_layout(self, page: Page, result: dict) -> PageLayout:
        """Filter, dedupe and grid-assign the raw detections of one page."""
        width, height = page.image.size
        boxes = [
            LayoutBox(
                label=self.id2label[int(label)],
                score=float(score),
                bbox=tuple(float(v) for v in box),  # type: ignore[arg-type]
            )
            for score, label, box in zip(
                result["scores"], result["labels"], result["boxes"]
            )
        ]
        kept = [box for box in boxes if box.score >= min_score_for(box.label)]
        kept = dedupe_boxes(kept)
        assign_grid_ids(kept, width, height)
        kept_ids = {id(box) for box in kept}
        discarded = [box for box in boxes if id(box) not in kept_ids]
        return PageLayout(page=page, boxes=kept, discarded=discarded)


def crop_region(page: Page, box: LayoutBox) -> Image.Image:
    """Crop a detected region out of its page image, padded by CROP_PADDING pixels on every side."""
    width, height = page.image.size
    x_min, y_min, x_max, y_max = box.bbox
    return page.image.crop(
        (
            max(0, int(x_min) - CROP_PADDING),
            max(0, int(y_min) - CROP_PADDING),
            min(width, int(x_max) + 1 + CROP_PADDING),
            min(height, int(y_max) + 1 + CROP_PADDING),
        )
    )


class TextOCR:
    """Step 4: OCR of the text regions with EasyOCR."""

    def __init__(
        self,
        languages: list[str] | None = None,
        use_gpu: bool | None = None,
    ) -> None:
        self.reader = easyocr.Reader(
            languages or OCR_LANGUAGES,
            gpu=torch.cuda.is_available() if use_gpu is None else use_gpu,
        )

    def read(self, image: Image.Image) -> str:
        # paragraph=True merges lines into blocks in reading order
        lines = self.reader.readtext(
            np.asarray(image), detail=0, paragraph=True, batch_size=OCR_BATCH_SIZE
        )
        return "\n".join(lines)

    def run(self, layout: PageLayout) -> PageLayout:
        """OCR every text-like region of the page, in place."""
        for box in layout.boxes:
            if box.label in OCR_LABELS:
                box.text = self.read(crop_region(layout.page, box))
        return layout


class VisionExtractor:
    """Step 4b: Table / Picture / Formula extraction with Claude (Agent SDK)."""

    def __init__(self, model: str = VISION_MODEL, concurrency: int = VISION_CONCURRENCY) -> None:
        if concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        self.concurrency = concurrency
        self.options = ClaudeAgentOptions(
            model=model,
            system_prompt=VISION_SYSTEM_PROMPT,
            tools=[],  # no built-in tools: pure vision call
            max_turns=1,
            setting_sources=[],  # ignore user/project settings and CLAUDE.md
        )

    async def _extract(self, image: Image.Image, label: str) -> str:
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        content = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": base64.b64encode(buffer.getvalue()).decode(),
                },
            },
            {"type": "text", "text": VISION_PROMPTS[label]},
        ]

        async def prompt():
            yield {
                "type": "user",
                "message": {"role": "user", "content": content},
                "parent_tool_use_id": None,
            }

        parts: list[str] = []
        async for message in query(prompt=prompt(), options=self.options):
            if isinstance(message, AssistantMessage):
                parts.extend(b.text for b in message.content if isinstance(b, TextBlock))
        return "".join(parts).strip()

    async def _run(self, layouts: list[PageLayout]) -> None:
        # Every vision region across the batch, with at most `concurrency` in flight.
        limit = asyncio.Semaphore(self.concurrency)

        async def extract_one(layout: PageLayout, box: LayoutBox) -> None:
            async with limit:
                box.text = await self._extract(crop_region(layout.page, box), box.label)

        await asyncio.gather(
            *(
                extract_one(layout, box)
                for layout in layouts
                for box in layout.boxes
                if box.label in VISION_PROMPTS
            )
        )

    def run_batch(self, layouts: list[PageLayout]) -> list[PageLayout]:
        """Extract every Table / Picture / Formula region of the batch, in place."""
        asyncio.run(self._run(layouts))
        return layouts

    def run(self, layout: PageLayout) -> PageLayout:
        """Extract every Table / Picture / Formula region of the page, in place."""
        return self.run_batch([layout])[0]


class TableSplitter:
    """Step 4c: split extracted markdown tables into row-based chunks with chonkie."""

    def __init__(self, rows: int = TABLE_CHUNK_ROWS) -> None:
        self.chunker = ChonkieTableChunker(tokenizer="row", chunk_size=rows)

    def run(self, layout: PageLayout) -> PageLayout:
        """Chunk every Table region of the page, in place. Each chunk keeps the header."""
        for box in layout.boxes:
            if box.label == "Table" and box.text and "|" in box.text:
                box.chunks = [chunk.text for chunk in self.chunker.chunk(box.text)]
        return layout


@dataclass
class Stages:
    """The models and steps one worker needs to process pages."""

    detector: LayoutDetector
    ocr: TextOCR
    vision: VisionExtractor
    tables: TableSplitter


def build_stages(threshold: float, table_rows: int) -> Stages:
    return Stages(
        detector=LayoutDetector(threshold=threshold),
        ocr=TextOCR(),
        vision=VisionExtractor(),
        tables=TableSplitter(rows=table_rows),
    )


def pages_of(pdf_path: Path, scale: float, max_pages: int | None) -> Iterator[Page]:
    return itertools.islice(split_pages(pdf_path, scale=scale), max_pages)


def process_pages(
    pages: Iterable[Page],
    stages: Stages,
    batch_size: int,
    output_dir: Path | None,
) -> Iterator[PageLayout]:
    """Run layout, OCR, vision and table steps over ``pages`` in batches, yielding in order."""
    for batch in batched(pages, batch_size):
        layouts = stages.detector.detect_batch(batch)
        layouts = [stages.ocr.run(layout) for layout in layouts]
        layouts = stages.vision.run_batch(layouts)
        for layout in layouts:
            layout = stages.tables.run(layout)
            if output_dir is not None:
                write_markdown(layout, output_dir)
                draw_layout(layout, output_dir)
            yield layout


# Set once per worker by _init_worker, so models load once per worker, not once per PDF.
_worker_stages: Stages | None = None


def _init_worker(threshold: float, table_rows: int) -> None:
    global _worker_stages
    _worker_stages = build_stages(threshold, table_rows)


def _process_pdf(
    pdf_path: Path,
    scale: float,
    max_pages: int | None,
    batch_size: int,
    output_dir: Path | None,
) -> list[PageLayout]:
    if _worker_stages is None:
        raise RuntimeError("worker was not initialised")
    return list(
        process_pages(pages_of(pdf_path, scale, max_pages), _worker_stages, batch_size, output_dir)
    )


def make_pool(workers: int, threshold: float, table_rows: int) -> Executor:
    return PoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(threshold, table_rows),
    )


def run(
    pdfs: list[Path],
    output_dir: Path | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    scale: float = RENDER_SCALE,
    table_rows: int = TABLE_CHUNK_ROWS,
    max_pages: int | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    workers: int = 1,
) -> Iterator[PageLayout]:
    """Run the pipeline over each PDF in ``pdfs``.

    Pages are processed in batches of ``batch_size``: layout detection runs one
    model forward pass per batch, and vision calls for the whole batch run
    concurrently. Results are still yielded one page at a time, in order.

    If ``workers`` is greater than 1, whole PDFs are processed in parallel, one per
    worker, each worker loading its own models. The pool is an InterpreterPoolExecutor
    when available (Python 3.14+), otherwise a ProcessPoolExecutor.

    If ``output_dir`` is set, each page is also written there as
    ``<pdf-stem>_p<page>.md``, with the extracted regions in reading order.
    If ``max_pages`` is set, only the first that many pages of each PDF are processed.
    """
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    if workers <= 1:
        stages = build_stages(threshold, table_rows)
        pages = (page for pdf_path in pdfs for page in pages_of(pdf_path, scale, max_pages))
        yield from process_pages(pages, stages, batch_size, output_dir)
        return

    task = partial(
        _process_pdf,
        scale=scale,
        max_pages=max_pages,
        batch_size=batch_size,
        output_dir=output_dir,
    )
    with make_pool(workers, threshold, table_rows) as pool:
        # pool.map yields results in input order, so the output order matches the serial run.
        for layouts in pool.map(task, pdfs):
            yield from layouts


# One outline colour per layout class, so regions of the same kind match.
DISCARDED_COLOR = "#9e9e9e"
LABEL_COLORS = [
    "#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
    "#42d4f4", "#f032e6", "#bfef45", "#469990", "#9a6324",
]


def draw_layout(layout: PageLayout, output_dir: Path) -> Path:
    """Save the page image with the kept bounding boxes and the discarded ones.

    Kept regions are drawn in their class colour, thick. Regions removed by the
    score and IoU filters are drawn in grey, thin, labelled "(removed)".
    """
    page = layout.page
    image = page.image.copy()
    draw = ImageDraw.Draw(image)
    for box in layout.discarded:
        draw.rectangle(box.bbox, outline=DISCARDED_COLOR, width=1)
        draw.text(
            (box.bbox[0] + 4, box.bbox[1] + 2),
            f"{box.label} {box.score:.2f} (removed)",
            fill=DISCARDED_COLOR,
        )
    colors: dict[str, str] = {}
    for box in layout.boxes:
        color = colors.setdefault(box.label, LABEL_COLORS[len(colors) % len(LABEL_COLORS)])
        draw.rectangle(box.bbox, outline=color, width=3)
        grid = "" if box.grid_id is None else " ({},{},{})".format(*box.grid_id)
        draw.text(
            (box.bbox[0] + 4, box.bbox[1] + 2),
            f"{box.label} {box.score:.2f}{grid}",
            fill=color,
        )
    path = output_dir / f"{page.source.stem}_p{page.number:03d}_layout.png"
    image.save(path)
    return path


# Leading bullet (-, *, •, ...) or number ("1.", "2)") that OCR keeps on list items.
LIST_MARKER = re.compile(r"^\s*(?:[-*•·●▪◦‣–—]\s*|(\d{1,3})[.)]\s+)")
# Running headers/footers repeat on every page and are noise in the markdown.
SKIPPED_LABELS = frozenset({"Page-header", "Page-footer"})


def one_line(text: str) -> str:
    """Collapse OCR line breaks and repeated spaces into a single line."""
    return " ".join(text.split())


def list_item_line(text: str) -> str:
    """One markdown list line; numbered items stay numbered, the rest become bullets."""
    text = one_line(text)
    match = LIST_MARKER.match(text)
    marker = f"{match.group(1)}." if match and match.group(1) else "-"
    body = text[match.end():] if match else text
    return f"{marker} {body}"


def render_box(box: LayoutBox) -> list[str]:
    """Markdown blocks for one region, chosen from its layout class."""
    if box.chunks:  # table, already split into header-preserving chunks
        return box.chunks
    text = (box.text or "").strip()
    if not text or box.label in SKIPPED_LABELS:
        return []
    match box.label:
        case "Title":
            return [f"# {one_line(text)}"]
        case "Section-header":
            return [f"## {one_line(text)}"]
        case "Caption":
            return [f"*{one_line(text)}*"]
        case "Footnote":
            return [f"<sub>{one_line(text)}</sub>"]
        case "Formula":
            return [f"`{one_line(text)}`"]
        case "Picture":
            return [f"> **Image:** {one_line(text)}"]
        case _:  # Text, or a Table that came back without table syntax
            return [text]


def reading_order(boxes: list[LayoutBox]) -> list[LayoutBox]:
    """Sort boxes top-to-bottom, then left-to-right, by their grid_id (x, y, z).

    Rows (y) are compared before columns (x), so a row is read in full before the
    next one starts. Boxes without a grid_id keep their place at the end.
    """
    def key(box: LayoutBox) -> tuple[int, int, int, int]:
        if box.grid_id is None:
            return (1, 0, 0, 0)
        x, y, z = box.grid_id
        return (0, y, x, z)

    return sorted(boxes, key=key)


def render_blocks(boxes: list[LayoutBox]) -> list[str]:
    """Markdown blocks for a page in reading order; consecutive list items merge into one list."""
    blocks: list[str] = []
    items: list[str] = []
    for box in reading_order(boxes):
        if box.label == "List-item" and box.text and box.text.strip():
            items.append(list_item_line(box.text))
            continue
        if items:
            blocks.append("\n".join(items))
            items = []
        blocks.extend(render_box(box))
    if items:
        blocks.append("\n".join(items))
    return blocks


# Unicode general categories treated as unreadable: control (Cc), format (Cf, e.g.
# zero-width spaces), surrogate (Cs), private use (Co), unassigned (Cn).
UNREADABLE_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Co", "Cn"})


def clean_text(text: str) -> str:
    """Remove characters that can't be read: control codes, invisible format marks,
    private-use and unassigned code points, and U+FFFD replacement characters.

    Newlines and tabs are kept. Letters, digits, punctuation and accents are kept.
    """
    cleaned: list[str] = []
    for char in text:
        if char in "\n\t":
            cleaned.append(char)
            continue
        if char == "�":
            continue
        if unicodedata.category(char) in UNREADABLE_CATEGORIES:
            continue
        cleaned.append(char)
    return "".join(cleaned)


def write_markdown(layout: PageLayout, output_dir: Path) -> Path:
    """Write one page as markdown to ``output_dir``, formatted by layout class.

    The final text is cleaned with ``clean_text`` before it is written.
    """
    page = layout.page
    path = output_dir / f"{page.source.stem}_p{page.number:03d}.txt"
    content = "\n\n".join(render_blocks(layout.boxes)) + "\n"
    path.write_text(clean_text(content), encoding="utf-8")
    return path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect layout regions in PDF pages.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "-i",
        "--input-dir",
        type=Path,
        default=None,
        help="folder containing the PDFs (default: data/raw)",
    )
    source.add_argument(
        "-f",
        "--file",
        type=Path,
        default=None,
        help="process a single PDF instead of a folder",
    )
    parser.add_argument(
        "-t",
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="minimum detection score to keep a region (default: %(default)s)",
    )
    parser.add_argument(
        "-s",
        "--scale",
        type=float,
        default=RENDER_SCALE,
        help=f"render scale for PDF pages, 1.0 = 72 dpi, minimum {MIN_RENDER_SCALE:.2f} = {MIN_DPI} dpi (default: %(default).2f)",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help="folder to write one markdown file per page (default: none, print only)",
    )
    parser.add_argument(
        "--table-rows",
        type=int,
        default=TABLE_CHUNK_ROWS,
        help="max data rows per table chunk, header repeated (default: %(default)s)",
    )
    parser.add_argument(
        "-b",
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="pages per layout-detection batch (default: %(default)s)",
    )
    parser.add_argument(
        "-w",
        "--workers",
        type=int,
        default=1,
        help="PDFs processed in parallel, each worker loads its own models; "
        "1 runs serially (default: %(default)s)",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help=f"test run: only the first {TEST_PAGES} pages of the file given with -f",
    )
    args = parser.parse_args(argv)
    if args.test and args.file is None:
        parser.error("--test requires -f/--file")
    if args.scale < MIN_RENDER_SCALE:
        parser.error(f"--scale must be at least {MIN_RENDER_SCALE:.2f} ({MIN_DPI} dpi)")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    return args


def configure_logging() -> None:
    """Send logging and Python warnings to stderr, keeping stdout for results."""
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
    logging.captureWarnings(True)
    warnings.simplefilter("default")
    # Known noise from EasyOCR / PyTorch that we can't fix from here.
    # Filters added later take precedence over the "default" rule above.
    warnings.filterwarnings("ignore", message=r"torch\.ao\.quantization is deprecated")
    warnings.filterwarnings("ignore", message=r"torch\.quantize_per_tensor")
    warnings.filterwarnings("ignore", message=r"'pin_memory' argument is set as true")
    logging.getLogger("easyocr").setLevel(logging.ERROR)  # silences "Using CPU"
    hf_logging.disable_progress_bar()  # silences the "Loading weights" bar


def main(argv: list[str] | None = None) -> int:
    load_dotenv()  # read API keys (e.g. ANTHROPIC_API_KEY) from .env into the environment
    configure_logging()
    args = parse_args(argv)
    if args.file is not None:
        if not args.file.is_file() or args.file.suffix.lower() != ".pdf":
            raise FileNotFoundError(f"PDF file not found: {args.file}")
        pdfs = [args.file]
    else:
        input_dir = args.input_dir or Path("data/raw")
        if not input_dir.is_dir():
            raise NotADirectoryError(f"input folder not found: {input_dir}")
        pdfs = list_pdfs(input_dir)

    max_pages = TEST_PAGES if args.test else None
    results = run(
        pdfs,
        output_dir=args.output_dir,
        threshold=args.threshold,
        scale=args.scale,
        table_rows=args.table_rows,
        max_pages=max_pages,
        batch_size=args.batch_size,
        workers=args.workers,
    )
    total =count_pages(pdfs) if max_pages is None else min(count_pages(pdfs), max_pages)
    with tqdm(total=total, desc="Pages", unit="page", file=sys.stdout) as progress:
        for result in results:
            progress.update(1)
            if args.output_dir is None:
                print(f"{result.page.source.name} p{result.page.number}: {len(result.boxes)} regions")
                for box in result.boxes:
                    if box.text:
                        print(f"  [{box.label}] {box.text!r}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
