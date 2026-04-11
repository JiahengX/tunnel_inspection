from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import pdfplumber

from config import RAW_DATA_DIR, PDF_GLOB, TABLE_PARSE_MODE, TABLE_TO_TEXT


@dataclass
class ParsedChunk:
    doc_id: str
    source: str
    page: int
    chunk_id: str
    content_type: str
    content: str
    metadata: dict[str, Any]


class PDFParser:
    def __init__(self, table_parse_mode: str = TABLE_PARSE_MODE, table_to_text: bool = TABLE_TO_TEXT) -> None:
      
        self.table_parse_mode = table_parse_mode
        self.table_to_text = table_to_text

    def parse_pdf(self, pdf_path: str | Path) -> list[ParsedChunk]:
        
        pdf_path = Path(pdf_path)
        doc_id = pdf_path.stem         # 取不带后缀的文件名
        parsed_chunks: list[ParsedChunk] = []

        with pdfplumber.open(pdf_path) as pdf:
            for page_index, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""
                cleaned_text = self._clean_text(text)
        
                if cleaned_text:
                    parsed_chunks.append(
                        ParsedChunk(
                            doc_id=doc_id,
                            source=str(pdf_path),
                            page=page_index,
                            chunk_id=f"{doc_id}_page_{page_index}_text",
                            content_type="text",
                            content=cleaned_text,
                            metadata={
                                "file_name": pdf_path.name,
                                "page": page_index,
                                "type": "text",
                            }
                        )
                    )

                tables = page.extract_tables() or []
                for table_index, table in enumerate(tables, start=1):
                    normalized_table = self._normalize_table(table)
                    if not normalized_table:
                        continue

                    if self.table_parse_mode == "structured":
                        table_chunks = self._table_to_structured_chunks(
                            normalized_table,
                            doc_id=doc_id,
                            pdf_path=pdf_path,
                            page_index=page_index,
                            table_index=table_index,
                        )
                    else:
                        table_chunks = self._table_to_raw_chunk(
                            normalized_table,
                            doc_id=doc_id,
                            pdf_path=pdf_path,
                            page_index=page_index,
                            table_index=table_index,
                        )

                    parsed_chunks.extend(table_chunks)

        return parsed_chunks

    def parse_all_pdfs(self, raw_data_dir: str | Path = RAW_DATA_DIR) -> list[ParsedChunk]:
        raw_data_dir = Path(raw_data_dir)
        all_chunks: list[ParsedChunk] = []

        for pdf_path in sorted(raw_data_dir.glob(PDF_GLOB)):
            all_chunks.extend(self.parse_pdf(pdf_path))

        return all_chunks

    def save_to_jsonl(self, chunks: list[ParsedChunk], output_path: str | Path) -> None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open("w", encoding="utf-8") as f:
            for chunk in chunks:
                f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")

    def _clean_text(self, text: str) -> str:
        text = text.replace("\u3000", " ")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{2,}", "\n", text)
        return text.strip()

    def _normalize_table(self, table: list[list[Any]]) -> list[list[str]]:
        normalized: list[list[str]] = []

        for row in table:
            if row is None:
                continue

            cleaned_row = []
            for cell in row:
                if cell is None:
                    cleaned_row.append("")
                else:
                    cleaned_row.append(self._clean_text(str(cell)))

            if any(cell for cell in cleaned_row):
                normalized.append(cleaned_row)

        return normalized

    def _table_to_structured_chunks(
        self,
        table: list[list[str]],
        doc_id: str,
        pdf_path: Path,
        page_index: int,
        table_index: int,
    ) -> list[ParsedChunk]:

        if len(table) < 2:
            return self._table_to_raw_chunk(table, doc_id, pdf_path, page_index, table_index)

        headers = table[0]
        rows = table[1:]
        chunks: list[ParsedChunk] = []

        for row_index, row in enumerate(rows, start=1):
            if len(row) < len(headers):
                row = row + [""] * (len(headers) - len(row))
            elif len(row) > len(headers):
                row = row[: len(headers)]

            kv_pairs = []
            cleaned_headers = []
            for col_index, (header, value) in enumerate(zip(headers, row), start=1):
                cleaned_header = header.strip() or f"字段{col_index}"
                cleaned_headers.append(cleaned_header)
                value = value.strip()
                kv_pairs.append(f"{cleaned_header}: {value}")

            content = "；".join(kv_pairs)
            if not content.strip("； "):
                continue

            chunks.append(
                ParsedChunk(
                    doc_id=doc_id,
                    source=str(pdf_path),
                    page=page_index,
                    chunk_id=f"{doc_id}_page_{page_index}_table_{table_index}_row_{row_index}",
                    content_type="table",
                    content=content,
                    metadata={
                        "file_name": pdf_path.name,
                        "page": page_index,
                        "type": "table",
                        "table_index": table_index,
                        "row_index": row_index,
                        "headers": cleaned_headers,
                    },
                )
            )

        return chunks

    def _table_to_raw_chunk(
        self,
        table: list[list[str]],
        doc_id: str,
        pdf_path: Path,
        page_index: int,
        table_index: int,
    ) -> list[ParsedChunk]:
      
        lines = []
        for row in table:
            line = " | ".join(cell.strip() for cell in row)
            if line.strip(" |"):
                lines.append(line)

        if not lines:
            return []

        content = "\n".join(lines) if self.table_to_text else json.dumps(table, ensure_ascii=False)

        return [
            ParsedChunk(
                doc_id=doc_id,
                source=str(pdf_path),
                page=page_index,
                chunk_id=f"{doc_id}_page_{page_index}_table_{table_index}",
                content_type="table",
                content=content,
                metadata={
                    "file_name": pdf_path.name,
                    "page": page_index,
                    "type": "table",
                    "table_index": table_index,
                },
            )
        ]


def main() -> None:
  
    parser = PDFParser()
    chunks = parser.parse_all_pdfs()

    print(f"共解析出 {len(chunks)} 个 chunk")
    for chunk in chunks[:5]:
        print(asdict(chunk))


if __name__ == "__main__":
    main()