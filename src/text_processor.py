import re


def preprocess_pages(pages):

    processed_pages = []

    for page in pages:

        original_text = page["text"]

        # 1. Normalize line endings
        text = original_text.replace("\r\n", "\n")

        # 2. Remove unwanted null characters
        text = text.replace("\x00", "")

        # 3. Remove excessive spaces
        text = re.sub(r"[ \t]+", " ", text)

        # 4. Reduce excessive blank lines
        text = re.sub(r"\n{3,}", "\n\n", text)

        # 5. Remove leading and trailing whitespace
        text = text.strip()

        processed_pages.append({
            "page": page["page"],
            "original_text": original_text,
            "text": text
        })

    return processed_pages




def clean_ocr_noise(pages):

    cleaned_pages = []

    for page in pages:

        lines = page["text"].splitlines()
        retained_lines = []

        for line in lines:

            line = line.strip()

            # Remove empty lines
            if not line:
                continue

            # Remove lines containing almost exclusively symbols
            if sum(c.isalnum() for c in line) / len(line) < 0.35:
                continue

            retained_lines.append(line)

        cleaned_pages.append({
            "page": page["page"],
            "text": "\n".join(retained_lines)
        })

    return cleaned_pages