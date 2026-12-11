import tiktoken


TOKENIZER = tiktoken.get_encoding("o200k_base")


def count_tokens(pages):

    total_tokens = 0
    page_counts = []

    for page in pages:

        tokens = TOKENIZER.encode(
            page["text"],
            disallowed_special=()
        )

        token_count = len(tokens)
        total_tokens += token_count

        page_counts.append({
            "page": page["page"],
            "tokens": token_count
        })

    return total_tokens, page_counts