from src.document_loader import extract_pdf
from src.text_processor import preprocess_pages
from src.token_counter import count_tokens
from src.redundancy_detector import detect_redundancy
from src.semantic_detector import detect_semantic_redundancy
from src.semantic_compressor import compress_text

from compressor import compress, create_report


PDF_PATH = "data/input/pythonNote.pdf"


def main():

    # 1. Extract PDF text (OCR is handled by document_loader)
    raw_pages = extract_pdf(PDF_PATH)

    # Preserve original extracted text for lossless compression
    original_text = "\n".join(
        page["text"] for page in raw_pages
    )

    # 2. Preprocess text for analysis
    processed_pages = preprocess_pages(raw_pages)

    total_pages = len(processed_pages)
    total_words = sum(
        len(page["text"].split())
        for page in processed_pages
    )

    # 3. Count original tokens
    original_tokens, _ = count_tokens([
        {"page": 1, "text": original_text}
    ])

    # 4. Detect lexical redundancy
    repeated_content = detect_redundancy(processed_pages)

    # 5. Detect semantic redundancy
    semantic_matches = detect_semantic_redundancy(
        processed_pages,
        threshold=0.75
    )

    # 6. Experimental semantic compression
    semantic_pages = compress_text(processed_pages)
    semantic_tokens, _ = count_tokens(semantic_pages)

    # 7. Lossless dictionary compression
    final_package, dictionary = compress(original_text)

    # 8. Generate compression report and validate reconstruction
    create_report(
        original_text,
        final_package,
        dictionary
    )

    # 9. Final pipeline report
    print("\n========== TOKEN ZIPPER ==========")

    print("Total pages:", total_pages)
    print("Total words:", total_words)
    print("Original tokens:", original_tokens)

    print("\n========== REDUNDANCY ANALYSIS ==========")
    print("Similar sentence pairs:", len(repeated_content))
    print("Semantic matches:", len(semantic_matches))

    print("\n========== SEMANTIC COMPRESSION ==========")
    print("Tokens after semantic compression:", semantic_tokens)
    print(
        "Tokens saved:",
        original_tokens - semantic_tokens
    )

    print("\n========== LOSSLESS COMPRESSION ==========")
    print("Dictionary entries:", len(dictionary))
    print("Output: compressed.txt")
    print("Report: compression_report.txt")

    print("\nPipeline completed.")


if __name__ == "__main__":
    main()