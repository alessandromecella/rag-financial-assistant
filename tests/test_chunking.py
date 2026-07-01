"""
Test unitari per il chunking. Non richiedono API key né servizi esterni:
si possono lanciare in CI ad ogni commit.

Esecuzione: python -m pytest tests/test_chunking.py -v
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.chunking import chunk_text, split_sentences


def test_split_sentences_basic():
    text = "Questo è un test. Funziona bene? Speriamo di sì!"
    sentences = split_sentences(text)
    assert len(sentences) == 3
    assert sentences[0] == "Questo è un test."


def test_split_sentences_empty():
    assert split_sentences("") == []
    assert split_sentences("   ") == []


def test_chunk_text_respects_sentence_boundaries():
    text = "Prima frase qui. Seconda frase qui. Terza frase qui. Quarta frase qui."
    chunks = chunk_text(text, source="t.md", chunk_size=30, chunk_overlap=5)
    for c in chunks:
        # nessun chunk deve terminare a metà parola/frase (deve finire con punteggiatura)
        assert c.text.strip()[-1] in ".!?"


def test_chunk_text_creates_overlap():
    text = "Frase uno qui presente. Frase due qui presente. Frase tre qui presente. Frase quattro qui presente."
    chunks = chunk_text(text, source="t.md", chunk_size=50, chunk_overlap=20)
    assert len(chunks) > 1
    first_words = set(chunks[0].text.split())
    second_words = set(chunks[1].text.split())
    assert len(first_words & second_words) > 0


def test_chunk_text_empty_input():
    assert chunk_text("", source="t.md") == []


def test_chunk_text_single_short_sentence():
    chunks = chunk_text("Una sola frase corta.", source="t.md", chunk_size=800)
    assert len(chunks) == 1
    assert chunks[0].text == "Una sola frase corta."


def test_chunk_text_preserves_table_as_atomic_chunk():
    text = (
        "Testo introduttivo prima della tabella.\n\n"
        "| Regione | Fatturato |\n|---------|-----------|\n| Nord | 1.8M |\n| Sud | 0.7M |\n\n"
        "Testo di commento dopo la tabella."
    )
    chunks = chunk_text(text, source="t.md", chunk_size=40, chunk_overlap=5)
    table_chunks = [c for c in chunks if c.is_table]
    assert len(table_chunks) == 1
    assert "| Nord | 1.8M |" in table_chunks[0].text
    assert "| Sud | 0.7M |" in table_chunks[0].text


if __name__ == "__main__":
    test_split_sentences_basic()
    test_split_sentences_empty()
    test_chunk_text_respects_sentence_boundaries()
    test_chunk_text_creates_overlap()
    test_chunk_text_empty_input()
    test_chunk_text_single_short_sentence()
    test_chunk_text_preserves_table_as_atomic_chunk()
    print("Tutti i test sono passati")
