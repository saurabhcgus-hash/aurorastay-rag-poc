"""Offline step: turn the policy PDFs into page-aware, table-aware blocks and chunks."""
import re
from pathlib import Path
import pdfplumber

FOOTER = re.compile(r"AuroraStay Hotels \| (AS-0\d) \| Internal operating policy\s+Page \d+")

def read_table(page, table):
    """Return table rows as lists of cell strings, using the header row to locate each column."""
    boxes = [row.bbox for row in table.rows]
    header = sorted(page.crop(boxes[0]).extract_words(x_tolerance=1.5), key=lambda w: w["x0"])
    # A gap wider than 6 points between header words marks the start of a new column.
    starts = [header[0]["x0"]] + [b["x0"] for a, b in zip(header, header[1:]) if b["x0"] - a["x1"] > 6]
    rows = []
    for bbox in boxes:
        cells = [[] for _ in starts]
        for word in page.crop(bbox).extract_words(x_tolerance=1.5):
            column = max(i for i, x in enumerate(starts) if word["x0"] >= x - 2)
            cells[column].append(word)
        rows.append([" ".join(w["text"] for w in sorted(c, key=lambda w: (round(w["top"]), w["x0"]))) for c in cells])
    return rows

def extract_blocks(path):
    """Read one PDF and return (title, policy code, blocks). A block is a heading, label, paragraph line or table."""
    blocks, code = [], None
    with pdfplumber.open(path) as pdf:
        title = pdf.metadata["Title"]
        for page_no, page in enumerate(pdf.pages, 1):
            tables, items = page.find_tables(), []
            for table in tables:
                items.append({"top": table.bbox[1], "kind": "table", "rows": read_table(page, table), "page": page_no})
            for line in page.extract_text_lines(return_chars=True):
                if any(t.bbox[1] - 1 <= line["top"] <= t.bbox[3] + 1 for t in tables):
                    continue                                   # already captured as a table
                footer = FOOTER.match(line["text"])
                if footer:
                    code = footer.group(1); continue           # the only text removed: the repeated page footer
                char = line["chars"][0]
                kind = "heading" if char["size"] >= 11 else "label" if "Bold" in char["fontname"] else "line"
                items.append({"top": line["top"], "kind": kind, "text": line["text"], "page": page_no})
            blocks += sorted(items, key=lambda b: b["top"])
    return title, code, blocks


def split_sentences(text):
    """Split text at sentence ends that are followed by a capital letter."""
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text) if s]

def split_text(paragraphs, count, max_tokens, overlap, min_tokens=30):
    """One chunk per paragraph. Very short paragraphs are joined to the next one; long ones are split at sentences with overlap."""
    joined = []
    for paragraph in paragraphs:
        if joined and count(joined[-1]) < min_tokens:
            joined[-1] += " " + paragraph
        else:
            joined.append(paragraph)
    chunks = []
    for paragraph in joined:
        current = []
        for sentence in split_sentences(paragraph):
            if current and count(" ".join(current + [sentence])) > max_tokens:
                chunks.append(" ".join(current))
                carried = []
                for previous in reversed(current):              # whole sentences are carried over, never fragments
                    if count(" ".join([previous] + carried)) > overlap:
                        break
                    carried.insert(0, previous)
                current = carried
            current.append(sentence)
        chunks.append(" ".join(current))
    return chunks

def row_to_text(header, row, note=""):
    """Write a table row as 'header: value' pairs, splitting the combined check-in / check-out column."""
    parts = [f"{header[0]}: {row[0]}"]
    for name, value in zip(header[1:], row[1:]):
        if name == "Check-in / out":
            check_in, check_out = value.split(" / ")
            parts += [f"Check-in: {check_in}", f"Check-out: {check_out}"]
        else:
            parts.append(f"{name}: {value}")
    return " | ".join(parts) + (f" | Table note: {note}" if note else "")

def chunk_document(title, code, file, blocks, count, max_tokens=200, overlap=40):
    """Turn the blocks of one policy into citation-ready chunks."""
    chunks, section, buffer, buffer_page, last_top = [], "Cover page: scope and use of the policy", [], 1, None

    def add(kind, text, page, prop=None):
        chunks.append({"chunk_id": f"{code}-p{page}-{len(chunks):02d}", "policy_code": code, "document": title, "file": file, "section": section,
                       "page": page, "kind": kind, "property": prop, "text": text, "embed_text": f"{title} ({code}) | {section}\n{text}"})

    def flush():
        for text in split_text(buffer, count, max_tokens, overlap) if buffer else []:
            add("text", text, buffer_page)
        buffer.clear()

    for block in blocks:
        page = block["page"]
        if block["kind"] == "table":
            note = " ".join(buffer) if block["rows"][0][0] == "Property" else ""      # the caution printed above the matrix
            flush(); header, rows = block["rows"][0], block["rows"][1:]
            if header[0] == "Policy code":
                add("metadata", " | ".join(f"{a}: {b}" for a, b in block["rows"]), page)
            elif header[0] != "Navigation":                                             # the document map holds no policy content
                for row in rows:
                    prop = re.match(r"ASH-[A-Z]{3} \w+", row[0])
                    add("property_row" if prop else "table_row", row_to_text(header, row, note), page, prop.group() if prop else None)
            last_top = None
        elif block["kind"] == "heading":
            if re.match(r"\d+\. ", block["text"]):
                flush(); section = "Section " + block["text"].replace(". ", ", ", 1)
            last_top = None
        elif block["kind"] == "label":
            flush(); buffer.append(block["text"] + ":"); buffer_page = page; last_top = block["top"]
        elif not block["text"].isupper():                                               # skip the all-caps brand line on the cover
            if not buffer: buffer_page = page
            if buffer and last_top is not None and 0 < block["top"] - last_top < 15:
                buffer[-1] += " " + block["text"]                                       # same paragraph, next line
            else:
                buffer.append(block["text"])
            last_top = block["top"]
    flush()
    return chunks
