from app.services.preprocess import normalize_text


def test_lowercase_punctuation_and_slang():
    assert normalize_text("Brp HRG snare drum, Kak??") == "berapa harga snare drum kakak"


def test_repeated_letters_and_negation_kept():
    assert normalize_text("barangnya gak sampaiii") == "barang tidak sampai"


def test_numbers_kept_and_phone_removed():
    out = normalize_text("ukuran 14 inch, hubungi 0812-3456-7890")
    assert "14" in out and "0812" not in out


def test_empty():
    assert normalize_text("") == "" and normalize_text("   ") == ""
