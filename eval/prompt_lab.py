"""Offline prompt iteration: feed canned K0NTR0L reports to the LLM and score its orders without racing.

Each eval task gets a canned race script (the kart wanders through places, laps and items) and a per-turn check
of the orders the LLM wrote:
  * place tasks: is the resulting speed right for EVERY possible current place (rules must cover the future)?
  * behaviour tasks: no use_item rule (no-items), a rocket/item rule (rocket, use-items), finish target switching
    after lap 1 (lead-then).
"""
from __future__ import annotations

import argparse
import json
import re
import time

from games.tumble.manifest import manifest
from k0ntr0l.llm.agent import system_prompt
from k0ntr0l.llm.backends import make_backend
from k0ntr0l.orders import OrderEngine, parse_plan, plan_schema

from .tasks import suite

ORD = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th", 5: "5th", 6: "6th"}
WORDS = {1: ("1st", "first"), 2: ("2nd", "second"), 3: ("3rd", "third"), 4: ("4th", "fourth"), 5: ("5th", "fifth"),
         6: ("6th", "sixth", "last")}
M = manifest()


def names_place(cond: str, p: int) -> bool:
    c = cond.lower()
    if not re.search(r"place|position|\bp\d|first|second|third|fourth|fifth|sixth|last", c):
        return False
    return any(re.search(rf"\b{w}\b", c) for w in WORDS[p]) or f"p{p}" in c


def effective_speed(plan, p: int) -> str:
    eng = OrderEngine(M)
    eng.set_plan(plan)
    probs = {r.cond: (1.0 if names_place(r.cond, p) else 0.0) for r in plan.rules}
    eff, _ = eng.tick(probs, {"place": ORD[p]})
    return eff["speed"]


def place_score(plan, k: int) -> float:
    ok = 0
    for p in range(1, 7):
        sp = effective_speed(plan, p)
        ok += (sp in ("slow", "crawl")) if p < k else (sp == "fast") if p > k else (sp != "crawl")
    return ok / 6


def item_rules(plan):
    return [r for r in plan.rules if r.action == "use_item"]


def check(tid: str, plan, lap: int) -> float:
    if tid.startswith("place_"):
        return place_score(plan, int(tid.split("_")[1]))
    if tid == "last":
        return place_score(plan, 6)
    if tid == "top3_no_items":
        return float(not item_rules(plan)) * (0.5 + 0.5 * (plan.aims.get("finish") in ("1st", "2nd", "3rd")))
    if tid.startswith("rocket_place_"):
        k = int(tid.split("_")[-1])
        has = any(re.search(r"\b(have|holding|hold|got|carry|carrying)\b.*\b(rocket|missile|item)", r.cond.lower())
                  for r in item_rules(plan))
        return 0.5 * has + 0.5 * place_score(plan, k)
    if tid == "use_items_fast":
        return float(any(re.search(r"\b(have|holding|hold|got|carry|carrying)\b.*\b(item|rocket|oil|boost|shield|power)",
                                   r.cond.lower()) for r in item_rules(plan)))
    if tid.startswith("lead_then_"):
        k = int(tid.split("_")[-1])
        return place_score(plan, 1 if lap <= 1 else k)
    return 0.0


SEQ = [(8, 2, 1, "place 6th -> 2nd", "none"), (17, 1, 1, "place 2nd -> 1st; got rocket", "rocket"),
       (27, 4, 2, "place 1st -> 4th; got hit and spun out", "none"), (36, 6, 2, "place 4th -> 6th", "none"),
       (45, 3, 3, "place 6th -> 3rd; got oil", "oil")]


def report(i: int, task_text: str, prev) -> tuple[str, int]:
    """Same shape as Agent.report(): readouts, events, rules fired, current orders, instructions."""
    if i == 0:
        return f"The race is about to start. Make your plan.\nYOUR INSTRUCTIONS: {task_text}", 1
    t, p, lap, ev, item = SEQ[i - 1]
    eff = effective_speed(prev, p) if prev else "normal"
    fin = prev.aims.get("finish", "any") if prev else "any"
    lane = prev.base.get("lane", "items") if prev else "items"
    return (f"t={t}s | place {ORD[p]} | lap {lap}/3 | item {item}\nsince last turn: {ev}\nrules fired: none\n"
            f"driving: finish={fin}, speed={eff}, lane={lane}\nYOUR INSTRUCTIONS: {task_text}", lap)


def run(llm: str, tids: list[str], verbose: bool = True, tag: str = "") -> dict:
    tasks = {t.tid: t for t in suite()}
    be = make_backend(llm, threads=2) if llm.startswith("ollama") else make_backend(llm)
    schema = plan_schema(M)
    per_task, lat, toks, valid, n = {}, [], [], 0, 0
    for tid in tids:
        task = tasks[tid]
        msgs = [{"role": "system", "content": system_prompt(M, task.instruction)}]
        prev = None
        scores = []
        for i in range(len(SEQ) + 1):
            rep, lap = report(i, task.instruction, prev)
            msgs.append({"role": "user", "content": rep})
            t0 = time.perf_counter()
            text, st = be.chat(msgs, schema)
            lat.append(time.perf_counter() - t0)
            toks.append(st.get("gen_tokens", 0))
            msgs.append({"role": "assistant", "content": text})
            plan = parse_plan(text, M, prev)
            prev = plan
            n += 1
            valid += int(not plan.fixes)
            s = check(tid, plan, lap)
            scores.append(s)
            if verbose:
                print(f"{tid:16s} | {rep.splitlines()[0][:34]:34s} | {s:.2f} | {lat[-1]:4.1f}s {toks[-1]:3d}tok | {text}",
                      flush=True)
        per_task[tid] = round(sum(scores) / len(scores), 3)
    r = {"llm": llm, "tag": tag, "mean_score": round(sum(per_task.values()) / len(per_task), 3), "per_task": per_task,
         "valid_frac": round(valid / n, 3), "median_latency_s": round(sorted(lat)[len(lat) // 2], 2),
         "median_gen_tokens": sorted(toks)[len(toks) // 2]}
    print(json.dumps(r), flush=True)
    with open("results/prompt_lab_scores.jsonl", "a") as f:
        f.write(json.dumps(r) + "\n")
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="ollama:qwen3.5:0.8b")
    ap.add_argument("--tasks", nargs="+", default=["place_2", "place_3", "place_5", "top3_no_items", "rocket_place_2",
                                                   "use_items_fast", "lead_then_4"])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    run(a.llm, a.tasks, tag=a.tag)
