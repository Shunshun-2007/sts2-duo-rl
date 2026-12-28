"""Compare independent offline duo_probe logs. No game or third-party packages."""
import argparse
from collections import Counter
import json
from pathlib import Path
from duo_probe import BUILD, FLAGS, SMOKE_BASE, require


def read(folder, mode):
    x = json.loads((folder / (mode + ".json")).read_text(encoding="utf-8-sig"))
    require(x["diagnostic"] and not x["trained"] and x["policy"] == "shared_random_mlp",
            "expected a QA run")
    require(x["game_sha256"] == BUILD and x["flags"] == FLAGS and x["mode"] == mode and
            x["characters"] == ["SILENT", "SILENT"] and x["ascension"] == 10, "unexpected setup")
    r = x["episodes"]
    require(len(r) == x["runs"] and 1 <= len(r) <= 256, "missing runs")
    for n, t in enumerate(r):
        require(t["qa_seed"] == str(SMOKE_BASE + n) and t["first_priority"] == n % 2,
                "QA seed, order or priority changed")
        require(t["result"] in ("WIN", "DEATH") and len(t["actor_steps"]) == 2
                and all(type(v) is int and v >= 0 for v in t["actor_steps"]), "invalid episode")
    require(sum(sum(t["actor_steps"]) for t in r) == x["decisions"]
            == sum(x["kinds"].values()) == sum(x["verbs"].values()), "decision accounting")
    require({str(j): sum(t["actor_steps"][j] for t in r) for j in (0, 1)} == x["actor_decisions"],
            "wrong actor totals")
    require(dict(Counter(t["result"] for t in r)) == x["outcomes"], "outcome accounting")
    require(x["first_combat_wins"] == sum(t["first_combat_won"] for t in r), "combat accounting")
    require(x["reward_proxy_mismatches"] == sum(
        t["first_combat_won"] != t["postcombat_reward_prompt"] for t in r), "proxy accounting")
    return x


def compare(main, replay, strict=False):
    require(main.resolve() != replay.resolve(), "pass distinct runs")
    report = {}
    weights, manifest = set(), set()
    for mode in ("Standard", "Dread"):
        a, b = [read(p, mode) for p in (main, replay)]
        for field in ("manifest_sha256", "weights_sha256", "policy_seed", "actor_decisions",
                      "python", "numpy", "outcomes", "kinds", "verbs", "runs", "reset_refusals"):
            require(a[field] == b[field], "mismatched " + field)
        weights.add(a["weights_sha256"])
        manifest.add(a["manifest_sha256"])
        for s, t in zip(a["episodes"], b["episodes"], strict=True):
            for field in ("qa_seed", "first_priority", "trace", "actions", "result", "actor_steps", "floor",
                          "first_combat_floor", "first_combat_won", "combats_won", "postcombat_reward_prompt"):
                require(s[field] == t[field], f"{mode} {s['qa_seed']} diverged: {field}")
        c = a["checks"]
        if strict:
            require(c["private_mutations"] == c["public_controls"] > 0 and
                    c["mutations_run"] == c["union_combat"], "main needs exhaustive combat controls")
            g = a["gradient_audit"]
            require(g and g["updates"] == 0 and g["teams"] == a["runs"] and
                    g["first_combat_wins"] == a["first_combat_wins"] and
                    g["max_directional_difference"] < 1.e-8, "missing or inconsistent gradient diagnostic")
            for item in (a, b):
                require(item["checks"]["stale_or_invalid_rejected_and_resent"] == 2 and
                        set(item["reset_refusals"]) == {"multi_seat_view", "v22_solo_flags", "hidden_flag"}
                        and all(code == 3 for code in item["reset_refusals"].values()), "protocol failure")
        report[mode] = dict(matched=a["runs"], decisions=a["decisions"], actors=a["actor_decisions"],
                            outcomes=a["outcomes"], first_combat_wins=a["first_combat_wins"],
                            at_least_two_wins=sum(t["combats_won"] >= 2 for t in a["episodes"]),
                            at_least_three_wins=sum(t["combats_won"] >= 3 for t in a["episodes"]),
                            average_floor=sum(t["floor"] for t in a["episodes"])/a["runs"],
                            max_floor=max(t["floor"] for t in a["episodes"]),
                            gradient_audit=a["gradient_audit"], checks=c,
                            reward_proxy_mismatches=a["reward_proxy_mismatches"])
    require(len(weights) == len(manifest) == 1, "modes used different weights or host")
    return dict(diagnostic_only=True, strict=strict, weights_sha256=weights.pop(),
                manifest_sha256=manifest.pop(), modes=report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--main", type=Path, required=True)
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--strict", action="store_true")
    opt = p.parse_args()
    print(json.dumps(compare(opt.main, opt.replay, opt.strict), indent=2))
