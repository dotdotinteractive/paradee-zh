"""Benchmark-oriented Mandarin teacher generation for Paradee training.

Adapted from gen_teacher.py, but parameterized for hexgrad/Kokoro-82M-v1.1-zh.
Writes the same row schema as gen_teacher.py so the stock trainers can consume it.
usage: gen_teacher_zh.py [n_sentences] [voice] [device]
"""
import sys, os, json, time, warnings, torch
warnings.filterwarnings("ignore")
from kokoro import KPipeline

N = int(sys.argv[1]) if len(sys.argv) > 1 else 250
VOICE = sys.argv[2] if len(sys.argv) > 2 else "zf_001"
DEV = sys.argv[3] if len(sys.argv) > 3 else "cuda"
SHARD = 500
sents = json.load(open("data/zh_sents.json", encoding="utf-8"))[:N]
pipe = KPipeline(lang_code="z", device=DEV, repo_id="hexgrad/Kokoro-82M-v1.1-zh")
m = pipe.model.eval()
ref = pipe.load_voice(VOICE)
os.makedirs("data/teacher", exist_ok=True)

@torch.no_grad()
def run(ps):
    ids = torch.LongTensor([[0, *[m.vocab[c] for c in ps if c in m.vocab], 0]]).to(m.device)
    T = ids.shape[1]
    r = ref[T - 3].to(m.device)
    L = torch.full((1,), T, device=m.device)
    mask = torch.zeros(1, T, dtype=torch.bool, device=m.device)
    bert_dur = m.bert(ids, attention_mask=(~mask).int())
    d_en = m.bert_encoder(bert_dur).transpose(-1, -2)
    s = r[:, 128:]
    d = m.predictor.text_encoder(d_en, s, L, mask)
    x, _ = m.predictor.lstm(d)
    dur = torch.sigmoid(m.predictor.duration_proj(x)).sum(-1)
    pred_dur = torch.round(dur).clamp(min=1).long().squeeze(0)
    idx = torch.repeat_interleave(torch.arange(T, device=m.device), pred_dur)
    aln = torch.zeros(T, idx.shape[0], device=m.device)
    aln[idx, torch.arange(idx.shape[0])] = 1
    aln = aln[None]
    en = d.transpose(-1, -2) @ aln
    F0, Nn = m.predictor.F0Ntrain(en, s)
    t_en = m.text_encoder(ids, L, mask)
    asr = t_en @ aln
    audio = m.decoder(asr, F0, Nn, r[:, :128]).squeeze()
    c = lambda t: t.squeeze(0).cpu()
    return dict(ids=c(ids), dur=c(dur), pred_dur=pred_dur.cpu(), d=c(d).half(), t_en=c(t_en).half(),
                F0=c(F0), N=c(Nn), audio=(audio.cpu().clamp(-1, 1) * 32767).short())

t0 = time.time(); secs = 0.0; rows_written = 0; skipped = []
for sh in range(0, len(sents), SHARD):
    path = f"data/teacher/shard_{sh // SHARD:04d}.pt"
    if os.path.exists(path): continue
    rows = []
    for text in sents[sh:sh + SHARD]:
        ps, _ = pipe.g2p(text)
        usable = sum(1 for c in ps if c in m.vocab)
        unknown = len(ps) - usable
        if not ps or usable == 0 or usable > 400 or unknown:
            skipped.append((text, ps, usable, unknown)); continue
        r = run(ps)
        r["text"] = text; r["ps"] = ps; r["voice"] = VOICE
        rows.append(r); secs += len(r["audio"]) / 24000
    tmp = path + ".tmp"; torch.save(rows, tmp); os.replace(tmp, path)
    rows_written += len(rows)
    el = time.time() - t0
    print(f"{path} {len(rows)} sents  {secs/3600:.3f} h audio  {el:.1f}s elapsed  {secs/el:.2f}x RT  {len(rows)/el:.2f} sent/s", flush=True)
print(json.dumps({"done": True, "rows": rows_written, "audio_sec": secs, "elapsed_sec": time.time() - t0,
                  "xrt": secs / (time.time() - t0), "skipped": len(skipped), "voice": VOICE, "device": DEV}, ensure_ascii=False), flush=True)
if skipped:
    print("SKIPPED", skipped[:5], flush=True)
