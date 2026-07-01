import re
from dataclasses import dataclass

@dataclass
class Chunk:
    text: str
    source: str
    chunk_id: int
    is_table: bool = False

_SENT_RE = re.compile(r'(?<=[.!?])\s+(?=[A-ZÀ-Ý0-9])')
_TABLE_RE = re.compile(r'^\s*\|.*\|\s*$')

def split_sentences(text):
    text = text.strip()
    return [s.strip() for s in _SENT_RE.split(text) if s.strip()] if text else []

def _segments(text):
    """
    Divide il testo in segmenti alternati 'text' / 'table'.
    Le righe con pattern Markdown | ... | vengono raggruppate in segmenti
    'table' separati, cosi il chunker le tratta come blocchi atomici.
    """
    segs, buf, in_table = [], [], False
    for line in text.split('\n'):
        is_t = bool(_TABLE_RE.match(line))
        if is_t != in_table and buf:
            segs.append(('table' if in_table else 'text', '\n'.join(buf)))
            buf = []
        in_table = is_t
        buf.append(line)
    if buf:
        segs.append(('table' if in_table else 'text', '\n'.join(buf)))
    return segs

def chunk_text(text, source, chunk_size=800, chunk_overlap=150):
    """
    Chunking sentence-aware: accumula frasi intere fino a chunk_size,
    poi costruisce l'overlap riprendendo le ultime frasi del chunk precedente
    (non caratteri fissi) per non spezzare mai una frase a meta.
    Le tabelle vengono emesse come chunk atomici (is_table=True)
    indipendentemente da chunk_size.
    """
    chunks, cid = [], 0
    cur, cur_len = [], 0
    def flush(carry=None):
        nonlocal cur, cur_len, cid
        if cur:
            chunks.append(Chunk(' '.join(cur), source, cid))
            cid += 1
        cur, cur_len = list(carry or []), sum(len(s) + 1 for s in (carry or []))
    for kind, content in _segments(text):
        if kind == 'table':
            if content.strip():
                flush() # chiude il chunk di testo aperto prima della tabella
                chunks.append(Chunk(content.strip(), source, cid, is_table=True))
                cid += 1
            continue
        for s in split_sentences(content):
            slen = len(s) + 1
            if cur_len + slen > chunk_size and cur:
                # overlap: riprende le ultime frasi intere, non un numero fisso di caratteri
                overlap, olen = [], 0
                for prev in reversed(cur):
                    if olen + len(prev) > chunk_overlap:
                        break
                    overlap.insert(0, prev)
                    olen += len(prev) + 1
                flush(overlap)
            cur.append(s)
            cur_len += slen
    flush()
    return chunks