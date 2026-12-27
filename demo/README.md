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
3. A curated polyphone / modern-compound override table is registered with
   jieba + pypinyin (mirrors `paradee_zh/polyphone_overrides.py`), then
   `misaki.zh.ZHG2P(version="1.1")` phonemizes the typed text — the same
   frontend as the Python package, including polyphone disambiguation.
4. ONNX Runtime Web (also from jsDelivr) runs the selected ONNX model from
   `models/`; the page encodes, plays, and downloads the WAV.

## UI

- **Interface language**: Simplified Chinese / Traditional Chinese / English.
  The default is detected from `navigator.language` (`zh-TW`/`zh-HK`/`zh-Hant`
  → Traditional, other `zh*` → Simplified, else English) and a manual choice is
  persisted in `localStorage`.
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
- `data/config.json` — model vocabulary and voice configuration.
- `models/` — ONNX model artifacts (same files as the `v1.0.0` release).

This demo is a convenience front end. The Python package remains the
reference implementation.