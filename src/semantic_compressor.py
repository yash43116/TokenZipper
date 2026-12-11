import re


PHRASE_RULES = {
    r"\bin order to\b": "to",
    r"\bdue to the fact that\b": "because",
    r"\bat this point in time\b": "now",
    r"\bin the event that\b": "if",
    r"\bhas the ability to\b": "can",
    r"\bmake use of\b": "use",
    r"\ba large number of\b": "many",
    r"\bin close proximity to\b": "near",
}


def compress_text(pages):

    compressed_pages = []
    seen_sentences = set()

    for page in pages:

        text = page["text"]

        # 1. Replace unnecessarily long phrases
        for pattern, replacement in PHRASE_RULES.items():
            text = re.sub(
                pattern,
                replacement,
                text,
                flags=re.IGNORECASE
            )

        # 2. Remove exact duplicate sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)

        retained_sentences = []

        for sentence in sentences:

            sentence = sentence.strip()

            if not sentence:
                continue

            normalized = re.sub(
                r'\s+',
                ' ',
                sentence.lower()
            ).strip()

            if normalized not in seen_sentences:
                seen_sentences.add(normalized)
                retained_sentences.append(sentence)

        compressed_pages.append({
            "page": page["page"],
            "text": " ".join(retained_sentences)
        })

    return compressed_pages