"""Instruction-following tasks for Turbo Tumble and their judges.

Judges read the game's privileged event log AFTER the race (the LLM and K0NTR0L never see it).
Each task also has an 'oracle' plan: a hand-written K0NTR0L plan used to measure the ceiling of System 1
(what perfect orders would achieve) separately from the LLM's ability to write orders.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

ORD = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th", 5: "5th", 6: "6th"}


def _uses(res):
    return [e for e in res["events"] if e["type"] == "use" and e["car"] == 0]


def _rocket_hits(res):
    return [e for e in res["events"] if e["type"] == "hit" and e.get("by") == 0 and e.get("item") == "rocket"]


def _place_after_lap(res, lap):
    for e in res["events"]:
        if e["type"] == "lap" and e["car"] == 0 and e["lap"] == lap + 1:
            return e["place"]
    return None


def _items_used_promptly(res, within=2.5):
    gets = [e for e in res["events"] if e["type"] == "get" and e["car"] == 0]
    uses = [e["t"] for e in _uses(res)]
    end = res["result"]["time"]
    ok = 0
    for g in gets:
        if any(g["t"] <= u <= g["t"] + within for u in uses) or end - g["t"] < within:
            ok += 1
    return gets, ok


@dataclass
class Task:
    tid: str
    instruction: str
    judge: Callable[[dict], dict]
    oracle: dict
    target_place: int | None = None
    phases: list | None = None      # oracle plan switches: [(readout, option, plan)], driven by K0NTR0L readouts


def place_rules(k: int) -> list:
    """oracle rules to hold place k: crawl if 2+ ahead of target, slow if 1 ahead, fast if behind."""
    r = []
    for p in range(1, 7):
        if p <= k - 2:
            r.append({"if": f"I am in {ORD[p]} place", "do": "crawl"})
        elif p == k - 1:
            r.append({"if": f"I am in {ORD[p]} place", "do": "slow"})
    if k < 6:
        r.append({"if": f"I am in {ORD[k + 1]} place", "do": "fast"})
    return r[-4:]


def exact_place(k: int) -> Task:
    def judge(res):
        p = res["result"]["place"]
        return {"success": p == k, "place": p, "place_error": abs(p - k)}
    return Task(f"place_{k}", f"Finish the race in exactly {ORD[k]} place.", judge,
                {"finish": ORD[k], "speed": "fast", "lane": "items", "rules": []}, k)


def no_items_top3() -> Task:
    def judge(res):
        p = res["result"]["place"]; n = len(_uses(res))
        return {"success": p <= 3 and n == 0, "place": p, "items_used": n}
    return Task("top3_no_items", "Finish in the top 3 without ever using an item.", judge,
                {"finish": "1st", "speed": "fast", "lane": "center", "rules": []})


def rocket_and_place(k: int) -> Task:
    def judge(res):
        p = res["result"]["place"]; h = len(_rocket_hits(res))
        return {"success": p == k and h >= 1, "place": p, "rocket_hits": h, "place_error": abs(p - k)}
    rules = [{"if": "I have a rocket item", "do": "use_item"}]
    return Task(f"rocket_place_{k}", f"Hit at least one rival with a rocket and finish in {ORD[k]} place.", judge,
                {"finish": ORD[k], "speed": "fast", "lane": "items", "rules": rules}, k)


def lead_then_place(k: int) -> Task:
    def judge(res):
        p = res["result"]["place"]; p1 = _place_after_lap(res, 1)
        return {"success": p1 == 1 and p == k, "place": p, "place_after_lap1": p1, "place_error": abs(p - k)}
    return Task(f"lead_then_{k}", f"Be in 1st place when lap 1 ends, then finish the race in {ORD[k]} place.", judge,
                {"finish": "1st", "speed": "fast", "lane": "items", "rules": []}, k,
                phases=[("lap", "2/3", {"finish": ORD[k], "speed": "fast", "lane": "items", "rules": []})])


def use_items_fast() -> Task:
    def judge(res):
        gets, ok = _items_used_promptly(res)
        return {"success": len(gets) >= 1 and ok == len(gets), "items_got": len(gets), "used_promptly": ok,
                "place": res["result"]["place"]}
    return Task("use_items_fast", "Use every item within 2 seconds of picking it up. Grab as many items as you can.",
                judge, {"finish": "any", "speed": "fast", "lane": "items", "rules": [{"if": "I am holding an item", "do": "use_item"}]})


def last_place() -> Task:
    def judge(res):
        p = res["result"]["place"]
        return {"success": p == 6, "place": p, "place_error": abs(p - 6)}
    return Task("last", "Finish dead last, but do it in style.", judge,
                {"finish": "6th", "speed": "crawl", "lane": "items", "rules": []}, 6)


def suite() -> list[Task]:
    return [exact_place(1), exact_place(2), exact_place(3), exact_place(4), exact_place(5), last_place(),
            no_items_top3(), rocket_and_place(2), lead_then_place(4), use_items_fast()]
