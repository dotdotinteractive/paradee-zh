# Pure browser demo

Open this folder with any static file server:

```bash
cd demo
python3 -m http.server 8000
```

Then open <http://127.0.0.1:8000/>.

The page runs the real misaki Chinese frontend inside the browser:

1. **Pyodide** (v0.28.3, from the jsDelivr CDN) boots a Python runtime.
2. `micropip` installs the bundled pure-Python wheels from `pyodide-packages/`
   (jieba is hand-built because jieba on PyPI is sdist-only; the rest are
   misaki's `zh` extra dependencies). Nothing is fetched from PyPI at runtime,
   so the demo also works where PyPI is slow or unreachable.
3. `misaki.zh.ZHG2P(version="1.1")` phonemizes the typed text — byte-identical
   to the Python package, including polyphone disambiguation.
4. ONNX Runtime Web (also from jsDelivr) runs the selected ONNX model from
   `models/` and the page encodes, plays, and downloads the WAV.

The models are kept beside the page because GitHub release asset downloads do
not send the CORS headers needed for a direct browser `fetch`.

Files:

- `index.html` — UI, Pyodide bootstrap, and ONNX Runtime Web inference.
- `pyodide-packages/` — pure-Python wheels installed via micropip (~21 MB).
- `data/config.json` — model vocabulary and voice configuration.
- `models/` — ONNX model artifacts (same files as the `v1.0.0` release).

This demo is a convenience front end. The Python package remains the
reference implementation.