def validate_reconstruction(original, reconstructed):

    exact_match = original == reconstructed

    return {
        "valid": exact_match,
        "original_characters": len(original),
        "reconstructed_characters": len(reconstructed)
    }