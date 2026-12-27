"""Sentence splitting for Mandarin inference.

Regex look-behind splitting after 。！？!? leaves closing quotation marks as separate tiny
fragments (for example a final `。”` becomes a one-character `”` sentence). Keep terminal
punctuation, repeated punctuation, and closing quotes/brackets with the sentence they close.
"""

END = set("。！？!?…")
CLOSE = set("”’\"'」』）)]〉》")

def sentence_parts(text):
    s = text.strip()
    if not s: return []
    parts = []; start = 0; n = len(s); i = 0
    while i < n:
        if s[i] not in END:
            i += 1; continue
        j = i + 1
        while j < n and (s[j] in END or s[j] in CLOSE):
            j += 1
        part = s[start:j].strip()
        if part: parts.append(part)
        start = j; i = j
    tail = s[start:].strip()
    if tail: parts.append(tail)
    return parts or [s]
