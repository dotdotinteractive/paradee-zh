"""Apply objective Mandarin text-candidate selection gates from the 2026-12-27 Sol review.
usage: select_text_candidate.py BASE_CONTROL_SUPP_PREFIXES...
Default input names are the standard logs/text_metrics_* and logs/text_ind_extended_* files.
"""
import argparse, json, os
TARGET = ["question", "exclamation", "short", "request"]

def load_pair(prefix):
    held = json.load(open(f"logs/text_metrics_{prefix}.json"))
    ind = json.load(open(f"logs/text_ind_extended_{prefix}.json"))
    return held, ind

def mean_target(ind, metric="tail_f0_l1_hz"):
    return sum(ind["by_cat"][c][metric] for c in TARGET) / len(TARGET)

def relnew(new, old): return (new - old) / max(old, 1e-9)

def summarize(prefix):
    held, ind = load_pair(prefix)
    wiki_ind = ind["by_cat"].get("wiki_independent", {})
    return {
        "prefix": prefix,
        "wiki": {k: held[k] for k in ("dur_mae_frames", "p95_abs_frame_ratio_error", "voiced_f0_rmse_hz", "asr_cos")},
        "ind_wiki": {"dur_mae_frames": wiki_ind.get("dur_mae_frames"), "f0_l1_voiced_hz": wiki_ind.get("f0_l1_voiced_hz")},
        "overall": {k: ind["overall"][k] for k in ("dur_mae_frames", "tail_f0_l1_hz", "tail_f0_signed_hz", "frame_ratio")},
        "target_tail_mean": mean_target(ind),
        "target": {c: {k: ind["by_cat"][c][k] for k in ("tail_f0_l1_hz", "tail_f0_signed_hz", "dur_mae_frames")} for c in TARGET},
    }

ap = argparse.ArgumentParser(); ap.add_argument("--base", default="lr2e4_step16000"); ap.add_argument("--control", default="control3k"); ap.add_argument("--supp", default="supp20")
A = ap.parse_args()
cs = {name: summarize(prefix) for name, prefix in (("base", A.base), ("control", A.control), ("supp", A.supp))}
print("CANDIDATE SUMMARY")
for n, x in cs.items():
    print(n, json.dumps({k: x[k] for k in ("wiki", "ind_wiki", "overall", "target_tail_mean")}, ensure_ascii=False))

base, control, supp = cs["base"], cs["control"], cs["supp"]
wiki_pass = {
    n: (x["wiki"]["dur_mae_frames"] <= 0.1123 and x["wiki"]["p95_abs_frame_ratio_error"] <= 0.0365 and
        x["wiki"]["voiced_f0_rmse_hz"] <= 8.88 and x["wiki"]["asr_cos"] >= 0.9757 and
        x["ind_wiki"]["dur_mae_frames"] <= 0.1164 and x["ind_wiki"]["f0_l1_voiced_hz"] <= 4.93)
    for n, x in cs.items()
}
print("wiki_pass", wiki_pass)

def target_improvement(new, old): return (old["target_tail_mean"] - new["target_tail_mean"]) / old["target_tail_mean"]
imp_vs_base = target_improvement(supp, base); imp_vs_control = target_improvement(supp, control)
cat_vs_base = [supp["target"][c]["tail_f0_l1_hz"] < base["target"][c]["tail_f0_l1_hz"] for c in TARGET]
cat_vs_control = [supp["target"][c]["tail_f0_l1_hz"] < control["target"][c]["tail_f0_l1_hz"] for c in TARGET]
cat_worse_base = [supp["target"][c]["tail_f0_l1_hz"] - base["target"][c]["tail_f0_l1_hz"] > 1.0 for c in TARGET]
cat_worse_control = [supp["target"][c]["tail_f0_l1_hz"] - control["target"][c]["tail_f0_l1_hz"] > 1.0 for c in TARGET]
def target_dur_mean(x): return sum(x["target"][c]["dur_mae_frames"] for c in TARGET) / len(TARGET)
better_target_dur = min(target_dur_mean(base), target_dur_mean(control))
supp_target_dur = target_dur_mean(supp)
dur_ok = supp_target_dur <= better_target_dur * 1.02
supp_adopt = (wiki_pass["supp"] and imp_vs_base >= 0.10 and imp_vs_control >= 0.10 and dur_ok and
              sum(a and b for a, b in zip(cat_vs_base, cat_vs_control)) >= 3 and not any(cat_worse_base) and not any(cat_worse_control))
print("supp_target_improvement", {"vs_base": imp_vs_base, "vs_control": imp_vs_control, "cats_vs_base": cat_vs_base, "cats_vs_control": cat_vs_control,
      "worse_gt1hz_base": cat_worse_base, "worse_gt1hz_control": cat_worse_control, "target_dur_mean": supp_target_dur, "better_comparator_target_dur": better_target_dur, "dur_ok": dur_ok, "adopt_gate": supp_adopt})

ctrl_dur_imp = (base["overall"]["dur_mae_frames"] - control["overall"]["dur_mae_frames"]) / base["overall"]["dur_mae_frames"]
ctrl_tail_imp = (base["target_tail_mean"] - control["target_tail_mean"]) / base["target_tail_mean"]
other_tail_within = control["target_tail_mean"] <= base["target_tail_mean"] * 1.02
other_dur_within = control["overall"]["dur_mae_frames"] <= base["overall"]["dur_mae_frames"] * 1.02
control_adopt = (wiki_pass["control"] and ((ctrl_dur_imp >= 0.03 and other_tail_within) or (ctrl_tail_imp >= 0.05 and other_dur_within)))
print("control_improvement", {"overall_dur": ctrl_dur_imp, "target_tail": ctrl_tail_imp, "adopt_gate": control_adopt})
recommendation = "supp20" if supp_adopt else ("control3k" if control_adopt else "base_step16000")
print("RECOMMENDATION", recommendation)
print("NOTE: confirm the winner in free-running audio with the same decoder before shipping; this is a text-side screen, not final proof.")
