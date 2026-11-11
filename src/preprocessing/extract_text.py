"""
extract_text.py - Complete PDF Text Extraction Module for LawLingo Phase 2.

This module extracts complete text page-by-page from Supreme Court judgment PDFs
using PyMuPDF (fitz). It preserves complete original document content without any
summarization, shortening, or removal of legal sections.

Page boundaries are preserved using strict markers:
===== PAGE 1 =====

[text from page 1]

===== PAGE 2 =====

[text from page 2]
"""

import os
import fitz  # PyMuPDF


def extract_pdf_text(pdf_path, output_txt_path):
    """
    Extract complete text from a PDF file page by page and save it to an output text file.

    Parameters:
        pdf_path (str): Absolute or relative path to the input PDF file.
        output_txt_path (str): Path where the extracted .txt file will be saved.

    Returns:
        dict: Summary statistics and health warnings for the PDF extraction.
    """
    if not os.path.exists(pdf_path):
        return {
            "status": "MISSING_FILE",
            "page_count": 0,
            "extracted_characters": 0,
            "extracted_words": 0,
            "pages_with_text": 0,
            "pages_without_text": 0,
            "table_pages": [],
            "warnings": ["PDF file not found locally."]
        }

    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        return {
            "status": "CORRUPT",
            "page_count": 0,
            "extracted_characters": 0,
            "extracted_words": 0,
            "pages_with_text": 0,
            "pages_without_text": 0,
            "table_pages": [],
            "warnings": [f"Failed to open PDF: {str(e)}"]
        }

    page_count = len(doc)
    if page_count == 0:
        doc.close()
        return {
            "status": "CORRUPT",
            "page_count": 0,
            "extracted_characters": 0,
            "extracted_words": 0,
            "pages_with_text": 0,
            "pages_without_text": 0,
            "table_pages": [],
            "warnings": ["PDF has 0 pages."]
        }

    pages_text_list = []
    pages_with_text_cnt = 0
    pages_without_text_cnt = 0
    total_chars = 0
    total_words = 0
    table_pages = []
    warnings = []

    for page_num in range(1, page_count + 1):
        try:
            page = doc.load_page(page_num - 1)
            text = page.get_text("text") or ""
            clean_text = text.strip()

            # Check if page has images or drawings (potential scanned tables/exhibits)
            images = page.get_images()
            drawings = page.get_drawings()

            word_count = len(clean_text.split())
            char_count = len(clean_text)

            total_chars += char_count
            total_words += word_count

            if char_count > 20:
                pages_with_text_cnt += 1
            else:
                pages_without_text_cnt += 1
                warnings.append(f"Page {page_num} has sparse text ({char_count} chars).")

            # Detect potential tables (presence of vector drawings/images with sparse text)
            if len(images) > 0 or len(drawings) > 5 or ("\t" in text or "  " in text):
                table_pages.append(page_num)

            # Build page section string with required page marker
            page_content = f"===== PAGE {page_num} =====\n\n{clean_text}\n"
            pages_text_list.append(page_content)

        except Exception as pe:
            warnings.append(f"Error processing page {page_num}: {str(pe)}")
            pages_text_list.append(f"===== PAGE {page_num} =====\n\n[ERROR EXTRACTING PAGE {page_num}]\n")
            pages_without_text_cnt += 1

    doc.close()

    # Save extracted text to output file
    os.makedirs(os.path.dirname(output_txt_path), exist_ok=True)
    with open(output_txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(pages_text_list))

    # Determine status
    if pages_with_text_cnt == page_count:
        status = "VALID"
    elif pages_with_text_cnt > 0:
        status = "PARTIAL_TEXT"
    else:
        status = "IMAGE_ONLY"

    return {
        "status": status,
        "page_count": page_count,
        "extracted_characters": total_chars,
        "extracted_words": total_words,
        "pages_with_text": pages_with_text_cnt,
        "pages_without_text": pages_without_text_cnt,
        "table_pages": table_pages,
        "warnings": warnings
    }
