"""Recompute Mandarin shard waveforms with the CPU teacher decoder (device-canonical).
Adapted from regen_audio.py for hexgrad/Kokoro-82M-v1.1-zh. usage: regen_audio_zh.py [voice]
"""
import sys, glob, os, time, torch, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "scripts")
from kokoro import KPipeline
from student import alignment

VOICE = sys.argv[1] if len(sys.argv) > 1 else "zf_001"
pipe = KPipeline(lang_code="z", device="cpu", repo_id="hexgrad/Kokoro-82M-v1.1-zh")
m = pipe.model.eval(); ref = pipe.load_voice(VOICE)
t0 = time.time(); secs = 0.0; rows_done = 0
for path in sorted(glob.glob("data/teacher/shard_*.pt")):
    rows = torch.load(path)
    if rows and rows[0].get("audio_cpu"): continue
    with torch.no_grad():
        for i, r in enumerate(rows):
            torch.manual_seed(i); aln = alignment(r["pred_dur"]); Fr = aln.shape[1]
            asr = r["t_en"].float()[None] @ aln; s = ref[len(r["ids"]) - 3]
            au = m.decoder(asr, r["F0"][None, :2*Fr], r["N"][None, :2*Fr], s[:, :128]).squeeze()
            r["audio_gpu"] = r["audio"]; r["audio"] = (au.clamp(-1, 1) * 32767).short(); r["audio_cpu"] = True
            secs += len(au) / 24000; rows_done += 1
    torch.save(rows, path + ".tmp"); os.replace(path + ".tmp", path)
    el = time.time() - t0
    print(f"{path} {secs/3600:.3f} h  {el:.1f}s  {secs/el:.2f}x RT  {rows_done/el:.2f} sent/s", flush=True)
print("done")
