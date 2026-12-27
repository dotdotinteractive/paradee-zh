"""Recompute Mandarin shard waveforms with the CPU teacher decoder, shard-parallel across workers.
usage: regen_audio_zh_parallel.py [voice] [worker] [workers] [threads]
Each worker processes shard indices worker, worker+workers, ... and rewrites each shard atomically.
Unlike regen_audio.py this discards the original device waveform instead of keeping audio_gpu, halving disk/RAM growth.
"""
import sys, glob, os, time, json, torch, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "scripts")
from kokoro import KPipeline
from student import alignment

VOICE = sys.argv[1] if len(sys.argv) > 1 else "zf_001"
WORKER = int(sys.argv[2]) if len(sys.argv) > 2 else 0
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 1
THREADS = int(sys.argv[4]) if len(sys.argv) > 4 else 0
if THREADS: torch.set_num_threads(THREADS)
pipe = KPipeline(lang_code="z", device="cpu", repo_id="hexgrad/Kokoro-82M-v1.1-zh")
m = pipe.model.eval(); ref = pipe.load_voice(VOICE)
t0 = time.time(); secs = 0.0; rows_done = 0; shards_done = 0; shards_skipped = 0
paths = sorted(glob.glob("data/teacher/shard_*.pt"))
for shard_index, path in enumerate(paths):
    if shard_index % WORKERS != WORKER: continue
    rows = torch.load(path)
    if rows and rows[0].get("audio_cpu"):
        shards_skipped += 1; continue
    with torch.no_grad():
        for i, r in enumerate(rows):
            torch.manual_seed(i); aln = alignment(r["pred_dur"]); Fr = aln.shape[1]
            asr = r["t_en"].float()[None] @ aln; s = ref[len(r["ids"]) - 3]
            au = m.decoder(asr, r["F0"][None, :2*Fr], r["N"][None, :2*Fr], s[:, :128]).squeeze()
            r.pop("audio_gpu", None); r.pop("audio_mps", None)
            r["audio"] = (au.clamp(-1, 1) * 32767).short(); r["audio_cpu"] = True
            secs += len(au) / 24000; rows_done += 1
    tmp = f"{path}.w{WORKER}.tmp"; torch.save(rows, tmp); os.replace(tmp, path)
    shards_done += 1
    el = time.time() - t0
    print(f"worker {WORKER} {path} {secs/3600:.3f} h  {el:.1f}s  {secs/el:.2f}x RT  {rows_done/el:.2f} sent/s", flush=True)
res = {"worker": WORKER, "workers": WORKERS, "threads": THREADS, "rows": rows_done, "shards_done": shards_done,
       "shards_skipped": shards_skipped, "audio_sec": secs, "elapsed_sec": time.time() - t0,
       "xrt": secs / max(time.time() - t0, 1e-9)}
with open(f"data/teacher/regen_worker_{WORKER}_of_{WORKERS}.done", "w") as f: json.dump(res, f)
print("REGEN_DONE " + json.dumps(res), flush=True)
