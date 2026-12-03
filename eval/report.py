"""Compile every measurement into RESULTS.md (python -m eval.report)."""
from __future__ import annotations

import glob
import json
import os
import statistics as st


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def main(eval_dirs: list[str] | None = None):
    L = ["# K0NTR0L results", "", "Machine: Intel i7-4600U (2 cores / 4 threads, AVX2, 2014 laptop CPU), 15 GB RAM, no GPU.", ""]
    # ---- LLM
    rows = load("results/llm_bench.json")
    if rows:
        L += ["## Qwen3.5-0.8B on this CPU (Ollama, Q8_0, thinking off unless noted)", "",
              "| threads | case | prompt tok | TTFT s | prefill tok/s | gen tok | decode tok/s | wall s |", "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            L.append(f"| {r['threads']} | {r['case']} | {r['prompt_tokens']} | {r['ttft_s']:.2f} | {r['prefill_tps']:.0f} | "
                     f"{r['gen_tokens']} | {r['decode_tps']:.1f} | {r['wall_s']:.1f} |")
        L.append("")
    pin = load("results/llm_bench_pinned.json")
    if pin:
        L += ["With Ollama pinned to one physical core (systemd CPUAffinity=2 3, Nice=10), 2 threads:", "",
              "| case | prefill tok/s | decode tok/s |", "|---|---|---|"]
        for r in pin:
            L.append(f"| {r['case']} | {r['prefill_tps']:.0f} | {r['decode_tps']:.1f} |")
        L.append("")
    turns = []
    for d in eval_dirs or []:
        for f in glob.glob(os.path.join(d, "*.json")):
            r = json.load(open(f))
            for t in r.get("turns", []):
                s = t.get("stats", {})
                if s.get("gen_tokens"):
                    turns.append((t, s, r.get("race_time")))
    if turns:
        new_prompt = [s["prompt_tokens"] - (s.get("cached_tokens") or 0) for _, s, _ in turns]
        dec = [s["gen_tokens"] / s["decode_s"] for _, s, _ in turns if s.get("decode_s")]
        pre = [(s["prompt_tokens"] - (s.get("cached_tokens") or 0)) / s["prefill_s"] for _, s, _ in turns if s.get("prefill_s")]
        lat = [t["latency_s"] for t, _, _ in turns]
        L += ["### In-race operating point (Qwen3.5-0.8B, 2 threads, Ollama pinned to CPUs 2-3 with Nice=10, "
              "sharing the machine with the game, K0NTR0L and a browser)", "",
              f"* LLM turns measured: {len(turns)}",
              f"* turn latency: median {st.median(lat):.1f} s (p90 {sorted(lat)[int(0.9 * len(lat))]:.1f} s)",
              f"* decode: median {st.median(dec):.1f} tok/s; prefill of new tokens: median {st.median(pre):.0f} tok/s",
              f"* new (uncached) prompt tokens per turn: median {st.median(new_prompt):.0f}; "
              f"output tokens per turn: median {st.median([s['gen_tokens'] for _, s, _ in turns]):.0f}", ""]
    # ---- encoders
    enc = load("results/encoder_speed.json")
    probe = load("results/encoder_probe.json")
    if enc:
        L += ["## Frozen vision encoder candidates (batch 1, CPU)", "", "| model | res | params M | ms 1 thread | ms 2 threads |",
              "|---|---|---|---|---|"]
        for r in enc:
            if "error" not in r:
                L.append(f"| {r['model']} | {r['res']} | {r['mparams']} | {r['ms_1t']} | {r['ms_2t']} |")
        L.append("")
    L += ["Attentive-probe quality on held-out tracks (3.9k train frames): MobileNetV4-small mean balanced acc 0.806, "
          "place 0.79, item 0.995; **PE-Core-T16@192 0.796, place 0.985**, item 0.92. Chosen: PE-Core-T16@192.", ""]
    txt = load("results/text_encoder.json")
    if txt:
        L += ["## Text encoder (held-out phrasing -> right fact, nearest neighbour)", "",
              "| model | acc | ms / 8 sentences |", "|---|---|---|"]
        for r in txt:
            L.append(f"| {r['model']} | {r['heldout_nn_acc']} | {r['ms_per_8']} |")
        L.append("")
    # ---- head
    hm = load("models/tumble_head_metrics.json")
    if hm:
        L += ["## K0NTR0L head (validation = 6 unseen tracks)", "",
              f"* balanced accuracy, training phrasings: **{hm['bal_acc_train_phr']:.3f}**; "
              f"held-out phrasings (never trained on): **{hm['bal_acc_heldout_phr']:.3f}**",
              f"* readouts from pixels: place {hm['place_acc']:.3f}, lap {hm['lap_acc']:.3f}, item {hm['item_acc']:.3f}",
              f"* calibration ECE {hm['ece']:.3f} (temperature {hm.get('temperature', 1):.2f})",
              f"* driving policy vs expert: steer {hm['steer_acc']:.3f}, throttle {hm['thr_acc']:.3f}", "",
              "| fact | bal-acc (train phr.) | bal-acc (held-out phr.) | precision@0.6 | recall@0.6 |", "|---|---|---|---|---|"]
        for f, d in hm["per_fact"].items():
            tr = [x for x in d.get("train_phr", []) if x is not None]
            ho = [x for x in d.get("heldout_phr", []) if x is not None]
            if not tr:
                continue        # fact never true/false often enough on the validation tracks
            L.append(f"| {f} | {st.mean(tr):.2f} | {(f'{st.mean(ho):.2f}' if ho else '-')} | "
                     f"{d.get('precision@0.6')} | {d.get('recall@0.6')} |")
        L.append("")
    # ---- System 1 driving
    for path, title in (("results/drive_sweep.jsonl", "hard-label policy, buttons held between ticks"),
                        ("results/drive_sweep_soft.jsonl", "duty-cycle policy + 30 Hz actuator (default)")):
        if os.path.exists(path):
            rs = list({(r["plan"], r["hz"], r["delay_ticks"], r.get("act")): r
                       for r in (json.loads(x) for x in open(path))}.values())
            L += [f"## System-1 driving, synchronous (no wall clock): {title}", "",
                  "| plan | Hz | action delay (ticks) | result | place | laps | time s | off-track | wall hits |",
                  "|---|---|---|---|---|---|---|---|---|"]
            for r in rs:
                L.append(f"| {r['plan']} | {r['hz']} | {r['delay_ticks']} | {r['why']} | {r['place']} | {r['laps_done']} | "
                         f"{r['time']} | {r['offtrack_frac']:.1%} | {r['walls']} |")
            L.append("")
    gates = sorted(glob.glob("results/gate/*.json"))
    if gates:
        L += ["## System-1 real time, while an LLM loads the CPU (held-out track 6001)", "",
              "| task | mode | place | result | time s | K0NTR0L Hz | tick ms p50 / p95 | off-track events | wall hits |",
              "|---|---|---|---|---|---|---|---|---|"]
        for f in gates:
            r = json.load(open(f))
            ev = r["events"]
            L.append(f"| {r['task']} | {r['mode']} | {r['result']['place']} | {r['result']['why']} | {r['race_time']} | "
                     f"{r['k0ntr0l']['hz']:.1f} | {r['k0ntr0l']['tick_ms_median']:.0f} / {r['k0ntr0l']['tick_ms_p95']:.0f} | "
                     f"{sum(e['type'] == 'offtrack' for e in ev)} | {sum(e['type'] == 'wall' for e in ev)} |")
        L.append("")
    # ---- prompt lab
    if os.path.exists("results/prompt_lab_scores.jsonl"):
        L += ["## Prompt lab (offline, canned reports; score = fraction of correct orders per turn)", "",
              "| version | mean | per task | median output tokens |", "|---|---|---|---|",
              "| v1 (LLM writes place rules itself; place tasks 2/3/5 only) | 0.21 | partial run | 60-77 |",
              "| v3 (+ regulator, called `aim`; place tasks 2/3/5 only) | 0.685 | - | 70 |"]
        for line in open("results/prompt_lab_scores.jsonl"):
            r = json.loads(line)
            L.append(f"| {r.get('tag')} | {r['mean_score']} | {r['per_task']} | {r['median_gen_tokens']} |")
        L.append("")
    # ---- evals
    for d in eval_dirs or []:
        p = os.path.join(d, "summary.md")
        if os.path.exists(p):
            L += [f"## Real-time races: `{d}` (unseen tracks 6001, 6002; LLM = Qwen3.5-0.8B)", "",
                  "default = no orders (only 2 races, one per track, each judged against every task); "
                  "oracle = hand-written orders (track 6001 only; NOT a ceiling: it hit the exact place in 2 of 5 "
                  "place tasks); llm = the LLM writes all orders. P: finishing places. Ollama was pinned to CPUs 2-3 "
                  "with Nice=10 during these races.", "",
                  "**Read the place error first.** With 1-2 races per cell, pass rates cannot separate the three "
                  "modes; the default's 20 verdicts come from just 2 races.", "", open(p).read(), ""]
        an = load(d.rstrip("/") + "_analysis.json")
        if an:
            L += ["### Right orders vs right result (LLM, place-target tasks: finish 1st-5th and last)", "",
                  f"* turns where the `finish` target exactly matched the instruction: **{an['exact_target_turns']}** "
                  f"({an['exact_target_rate']:.0%})",
                  "* races by the target in force at the finish: " +
                  ", ".join(f"{k}: {v}" for k, v in an["classes"].items()), "",
                  "| task | track | target | place | turns with exact target | class |", "|---|---|---|---|---|---|"]
            L += [f"| {x['task']} | {x['seed']} | {x['target']} | {x['place']} | {x['turns_right']} | {x['class']} |"
                  for x in an["races"]]
            L.append("")
        sc = load(d.rstrip("/") + "_order_scores.json")
        if sc:
            L += ["### Were the LLM's orders right? (per-turn order correctness in the real races, same checks as "
                  "the prompt lab)", "", "| task | order correctness |", "|---|---|"]
            L += [f"| {k} | {v:.2f} |" for k, v in sc.items()]
            L += [f"| **mean** | **{sum(sc.values()) / len(sc):.2f}** |", "",
                  "These scores give partial credit (a target one place off still scores ~0.83); see the exact-target "
                  "numbers above. On exact-place tasks the final orders were right in 9 of 12 races, yet only 4 of those "
                  "9 finished on target: the rest lost places to late item hits or System-1 place holding. Behaviour "
                  "tasks ('dead last', no-items, use-items, lead-then-switch) are where the 0.8B model itself fails.", ""]
    ab = load("results/ablation_regulator.json")
    nr = "results/eval1_noreg/summary.md"
    if ab and os.path.exists(nr):
        w, wo = ab["results/eval1"], ab["results/eval1_noreg"]
        L += ["## Ablation: is the `finish` regulator needed? (real-time races, finish 2nd-5th, tracks 6001+6002)", "",
              "Same prompt, examples and tasks; without the regulator the LLM must write place-holding rules itself.", "",
              "| | with regulator | without (LLM writes place rules) |", "|---|---|---|",
              f"| mean place error (8 races) | **{w['place_error']}** | {wo['place_error']} |",
              f"| order correctness, partial credit per turn | **{w['partial_order_score']}** ({w['turns']} turns) | "
              f"{wo['partial_order_score']} ({wo['turns']} turns) |",
              "| turns with fully correct orders | 34/42 | 0/33 |", "",
              "Without regulator, per race:", "", open(nr).read(), ""]
    fin = "results/drive_sweep_finish.jsonl"
    if os.path.exists(fin):
        rs = [json.loads(x) for x in open(fin)]
        hit = sum(r["place"] == int(r["plan"][-1]) for r in rs)
        acc = {k: st.mean(r["live_readout_acc"][k] for r in rs) for k in ("place", "lap", "item")}
        L += ["## System 1 holding a place by itself (synchronous, 7.5 Hz, 100 ms delay, oracle `finish` orders)", "",
              f"* exact place reached: **{hit}/{len(rs)}**; mean place error "
              f"{st.mean(abs(r['place'] - int(r['plan'][-1])) for r in rs):.2f}",
              f"* LIVE readout accuracy while driving itself (debounced readout vs game truth, every tick): "
              f"place {acc['place']:.3f}, lap {acc['lap']:.3f}, item {acc['item']:.3f}", "",
              "| target | track | place | time s | live place acc |", "|---|---|---|---|---|"]
        for r in rs:
            L.append(f"| {r['plan'][-1]} | {r['seed']} | {r['place']} | {r['time']} | {r['live_readout_acc']['place']} |")
        L.append("")
    open("RESULTS.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
