from src.validator import validate_reconstruction
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import tiktoken
from pypdf import PdfReader


# ============================================================
# CONFIGURATION
# ============================================================

PDF_PATH = Path("data/input/pythonNote.pdf")

OUTPUT_PATH = Path("compressed.txt")
REPORT_PATH = Path("compression_report.txt")

TOKENIZER = tiktoken.get_encoding("o200k_base")

MIN_OCCURRENCES = 2
MIN_NET_SAVING = 3
MIN_SUBSTRING_LENGTH = 4

# Used only to prevent excessively expensive candidate searches.
MAX_PHRASE_LENGTH = 512

SEED_LENGTHS = (4, 6, 8, 12, 16, 24, 32, 48)


# ============================================================
# TOKEN COUNTING
# ============================================================

@lru_cache(maxsize=100000)
def token_count(text):
    return len(TOKENIZER.encode(text, disallowed_special=()))


def count_tokens(text):
    return token_count(text)


# ============================================================
# PDF EXTRACTION
# ============================================================

def extract_text(path):
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    reader = PdfReader(str(path))

    pages = []

    for page in reader.pages:
        pages.append(page.extract_text() or "")

    # Do not normalize or compress whitespace.
    return "\n".join(pages)


# ============================================================
# REPLACEMENT CODE GENERATION
# ============================================================

def generate_codes(original_text):
    candidates = []

    for token_id in range(TOKENIZER.n_vocab):
        try:
            raw = TOKENIZER.decode_single_token_bytes(token_id)
            value = raw.decode("utf-8")
        except (KeyError, UnicodeDecodeError, ValueError):
            continue

        if not value or len(value) > 4:
            continue

        if not value.isprintable():
            continue

        if any(char.isspace() or char.isalnum() for char in value):
            continue

        if value in original_text:
            continue

        try:
            encoded = TOKENIZER.encode(
                value,
                disallowed_special=()
            )
        except Exception:
            continue

        if encoded != [token_id]:
            continue

        candidates.append(value)

    candidates.sort(key=lambda x: (len(x), x))

    # Prevent one replacement code from being part of another.
    safe_codes = []

    for code in candidates:
        if any(
            code in existing or existing in code
            for existing in safe_codes
        ):
            continue

        safe_codes.append(code)

    return safe_codes


# ============================================================
# OCCURRENCE COUNTING
# ============================================================

def occurrence_count(text, phrase):
    count = 0
    position = 0

    while True:
        position = text.find(phrase, position)

        if position == -1:
            break

        count += 1
        position += len(phrase)

    return count


# ============================================================
# CANDIDATE DISCOVERY: WORDS AND PHRASES
# ============================================================

def find_word_phrases(text):
    candidates = set()

    words = list(re.finditer(r"\S+", text))

    for start in range(len(words)):
        for size in range(1, 13):
            end = start + size - 1

            if end >= len(words):
                break

            phrase = text[words[start].start():words[end].end()]

            if len(phrase) <= MAX_PHRASE_LENGTH:
                candidates.add(phrase)

    return candidates


# ============================================================
# CANDIDATE DISCOVERY: REPEATED CHARACTER SUBSTRINGS
# ============================================================

def find_character_substrings(text):
    candidates = set()
    text_length = len(text)

    for seed_length in SEED_LENGTHS:
        positions = defaultdict(list)

        for i in range(text_length - seed_length + 1):
            seed = text[i:i + seed_length]

            if "\n" in seed or "\r" in seed or "\t" in seed:
                continue

            if not any(char.isalnum() for char in seed):
                continue

            positions[seed].append(i)

        for seed, locations in positions.items():

            if len(locations) < MIN_OCCURRENCES:
                continue

            candidates.add(seed)

            # Extend the repeated sequence to the right.
            extension = 0

            while len(seed) + extension < MAX_PHRASE_LENGTH:
                indexes = [
                    position + seed_length + extension
                    for position in locations
                ]

                if any(index >= text_length for index in indexes):
                    break

                next_chars = {text[index] for index in indexes}

                if len(next_chars) != 1:
                    break

                char = next(iter(next_chars))

                if char in "\r\n\t":
                    break

                extension += 1

            if extension:
                candidates.add(
                    seed + text[
                        locations[0] + seed_length:
                        locations[0] + seed_length + extension
                    ]
                )

    return candidates


# ============================================================
# COMBINED CANDIDATE DISCOVERY
# ============================================================

def discover_candidates(text):
    candidates = find_word_phrases(text)
    candidates.update(find_character_substrings(text))

    profitable_candidates = []

    for phrase in candidates:

        if len(phrase) < MIN_SUBSTRING_LENGTH:
            continue

        if "\n" in phrase or "\r" in phrase or "\t" in phrase:
            continue

        occurrences = occurrence_count(text, phrase)

        if occurrences < MIN_OCCURRENCES:
            continue

        phrase_tokens = count_tokens(phrase)

        # Estimated upper-bound filter.
        # Actual profitability is checked later using the
        # complete dictionary + instructions + payload.
        estimated_saving = (
            occurrences * (phrase_tokens - 1)
            - phrase_tokens
            - 2
        )

        if estimated_saving < MIN_NET_SAVING:
            continue

        profitable_candidates.append(
            (phrase, occurrences, estimated_saving)
        )

    profitable_candidates.sort(
        key=lambda item: item[2],
        reverse=True
    )

    return profitable_candidates


# ============================================================
# PACKAGE FORMAT
# ============================================================

HEADER = (
    "TZ1\n"
    "Decode: expand D codes in P, in reverse D order. "
    "Each D line is code<TAB>text.\n"
    "D\n"
)


def build_package(dictionary, payload):

    entries = "".join(
        code + "\t" + phrase + "\n"
        for code, phrase in dictionary
    )

    return HEADER + entries + "P\n" + payload


# ============================================================
# DECOMPRESSION / RECONSTRUCTION
# ============================================================

def decompress(package):

    if not package.startswith(HEADER):
        raise ValueError("Invalid Token Zipper package.")

    content = package[len(HEADER):]

    dictionary_text, payload = content.split("P\n", 1)

    dictionary = []

    for line in dictionary_text.splitlines():

        if not line:
            continue

        code, phrase = line.split("\t", 1)

        dictionary.append((code, phrase))

    # Reverse order restores nested replacements correctly.
    for code, phrase in reversed(dictionary):
        payload = payload.replace(code, phrase)

    return payload


# ============================================================
# COMPRESSION ENGINE
# ============================================================

def compress(original_text):

    codes = generate_codes(original_text)

    if not codes:
        raise RuntimeError(
            "No safe single-token replacement codes were found."
        )

    payload = original_text
    dictionary = []

    original_tokens = count_tokens(original_text)

    iteration = 0

    while len(dictionary) < len(codes):

        iteration += 1

        candidates = discover_candidates(payload)

        if not candidates:
            break

        current_package = build_package(dictionary, payload)
        current_cost = count_tokens(current_package)

        best_candidate = None
        best_payload = None
        best_saving = 0

        code = codes[len(dictionary)]

        for phrase, occurrences, _ in candidates:

            # Replace only non-overlapping exact occurrences.
            new_payload = payload.replace(phrase, code)

            if new_payload == payload:
                continue

            new_dictionary = dictionary + [(code, phrase)]

            new_package = build_package(
                new_dictionary,
                new_payload
            )

            new_cost = count_tokens(new_package)

            saving = current_cost - new_cost

            if saving > best_saving:
                best_saving = saving
                best_candidate = (phrase, occurrences)
                best_payload = new_payload

        if (
            best_candidate is None
            or best_saving < MIN_NET_SAVING
        ):
            break

        phrase, occurrences = best_candidate

        dictionary.append((code, phrase))
        payload = best_payload

    final_package = build_package(dictionary, payload)

    return final_package, dictionary


# ============================================================
# REPORT
# ============================================================

def create_report(original, compressed, dictionary):

    original_tokens = count_tokens(original)
    final_tokens = count_tokens(compressed)

    saved = original_tokens - final_tokens

    percentage = (
        (saved / original_tokens) * 100
        if original_tokens
        else 0
    )

    reconstructed = decompress(compressed)

    validation = validate_reconstruction(
        original,
        reconstructed
    )

    exact_match = validation["valid"]

    report = f"""
TOKEN ZIPPER - COMPRESSION REPORT
=================================

Original extracted characters: {len(original):,}
Final compressed characters: {len(compressed):,}

Original tokens: {original_tokens:,}
Final representation tokens: {final_tokens:,}

Tokens saved: {saved:,}
Token reduction: {percentage:.2f}%

Dictionary entries: {len(dictionary)}

Whitespace normalization: DISABLED
Word repetition compression: ENABLED
Phrase compression: ENABLED
Character substring compression: ENABLED

Exact reconstruction: {"PASS" if exact_match else "FAIL"}

=================================
"""

    print(
        f"Compression complete | "
        f"{original_tokens:,} -> {final_tokens:,} tokens | "
        f"Saved: {saved:,} ({percentage:.2f}%) | "
        f"Dictionary: {len(dictionary)} | "
        f"Reconstruction: {'PASS' if exact_match else 'FAIL'}"
    )

    REPORT_PATH.write_text(report, encoding="utf-8")
    OUTPUT_PATH.write_text(compressed, encoding="utf-8")

    if not exact_match:
        raise RuntimeError(
            "Reconstruction failed. Compression is not lossless."
        )


# ============================================================
# MAIN
# ============================================================

def main():

    original_text = extract_text(PDF_PATH)

    final_package, dictionary = compress(original_text)

    create_report(
        original_text,
        final_package,
        dictionary
    )


if __name__ == "__main__":
    main()
