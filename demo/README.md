# Pure browser demo

Open this folder with any static file server:

```bash
cd demo
python3 -m http.server 8000
```

Then open <http://127.0.0.1:8000/>.

Everything loads automatically when the page opens — no click needed (the
model selector can still switch precision, which reloads the model). The page
runs the real misaki Chinese frontend inside the browser:

1. **Pyodide** (v0.28.3, from the jsDelivr CDN) boots a Python runtime.
2. `micropip` installs the bundled pure-Python wheels from `pyodide-packages/`
   (jieba is hand-built because jieba on PyPI is sdist-only; the rest are
   misaki's `zh` extra dependencies). Nothing is fetched from PyPI at runtime,
   so the demo also works where PyPI is slow or unreachable.
3. `misaki.zh.ZHG2P(version="1.1")` is constructed, then a curated two-layer
   override table (mirrors `paradee_zh/polyphone_overrides.py`) is layered on
   top: word-level readings for `large_pinyin` gaps/errors, plus single-char
   default priority pins (为/佛/切/炸/倒/塞/勒/葛/耶/椎 match pypinyin's
   data; 差→chà puts the bad-sense reading first). The order matters —
   `ZHG2P()` construction re-runs `large_pinyin.load()`, which overwrites
   phrase entries, so overrides must come after. Phonemized text then goes to
   ONNX Runtime Web; the same frontend as the Python package, including
   polyphone disambiguation.
4. ONNX Runtime Web (also from jsDelivr) runs the selected ONNX model from
   `models/`; the page encodes, plays, and downloads the WAV.

## UI

- **Interface language**: Simplified Chinese / Traditional Chinese / English.
  The default is detected from `navigator.language` (`zh-TW`/`zh-HK`/`zh-Hant`
  → Traditional, other `zh*` → Simplified, else English) and a manual choice is
  persisted in `localStorage`.
- **Polyphone badge**: a chip under the lede states the polyphone
  optimization (curated override table + g2pM benchmark) in all three
  interface languages.
- **Player gate**: before the first synthesis the native controls can only
  hang (play() on an empty src fires nothing), so a transparent gate over
  the player turns any click into a generate request; it disappears once
  audio exists and the native controls take over.
- **VocabDict banner**: a small ad card above the footer (bottom of the
  page) — the whole card is one link to
  [VocabDict](https://vocabplayer.com/download) — the dictionary whose
  built-in Chinese pronunciation paradee-zh powers — in all three
  languages, with a download link.
- **Phoneme display**: the model consumes Bopomofo + tone digits; the page shows
  them as **Pinyin with tone marks** by default (e.g. `kōng qì zhá guō`), with
  **Pinyin (tone numbers)** and **Zhuyin (Bopomofo)** as alternatives. The
  Pinyin is a faithful reverse-mapping of the exact phonemes the model ran, so
  it always matches the audio.

The models are kept beside the page because GitHub release asset downloads do
not send the CORS headers needed for a direct browser `fetch`.

Files:

- `index.html` — UI, i18n, Pyodide bootstrap, phoneme→Pinyin display, and ONNX
  Runtime Web inference.
- `pyodide-packages/` — pure-Python wheels installed via micropip (~21 MB).
- `vocabdict-icon.png` — VocabDict logo for the header ad banner (same icon
  the README banner uses).
- `data/config.json` — model vocabulary and voice configuration.
- `models/` — ONNX model artifacts (same files as the `v1.0.0` release).

This demo is a convenience front end. The Python package remains the
reference implementation.