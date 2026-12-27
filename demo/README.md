# Pure browser demo

Open this folder with any static file server:

```bash
cd demo
python3 -m http.server 8000
```

Then open <http://127.0.0.1:8000/>.

The page loads ONNX Runtime Web from the jsDelivr CDN, loads the selected
ONNX model from `models/`, and converts Chinese text to Bopomofo phonemes in
the browser. It does not need Python, Kokoro, or a backend. The models are
kept beside the page because GitHub release asset downloads do not send the
CORS headers needed for a direct browser `fetch`.

Files:

- `index.html` — UI and ONNX Runtime Web inference.
- `g2p.js` — browser-side Mandarin G2P.
- `data/g2p_dict.json` — generated compact pinyin dictionary.
- `data/config.json` — model vocabulary and voice configuration.
- `generate_g2p_dict.py` — regenerates `data/g2p_dict.json` from `pypinyin`.

This demo is a convenience front end. The Python package remains the
reference implementation and uses misaki's full Chinese frontend.