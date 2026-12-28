"""Run version-locked offline regression checks. Never scores a trained agent."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from duo_probe import BUILD, EXPECTED, FLAGS, require


def check_build(stats):
    require(stats["driver_api_version"] == "h5-4p" and stats["sts2_sha256"] == BUILD,
            "game or API mismatch")
    require(tuple(int(stats[k], 16) for k in ("vocab_hash_hex", "catalog_hash_hex")) == EXPECTED,
            "vocabulary or catalog drift")


def run(args):
    dist = args.dist.resolve()
    out = args.out.resolve()
    exe = dist / "SpireHost.exe"
    require(exe.is_file() and (dist / "dist.json").is_file(), "pass --dist from build_host.ps1")
    out.mkdir(parents=True, exist_ok=False)
    suite = {"type": "offline_qa", "full": args.full, "tests": [],
             "manifest_sha256": hashlib.sha256((dist / "dist.json").read_bytes()).hexdigest()}
    env = dict(os.environ, DOTNET_gcServer="0", DOTNET_PROCESSOR_COUNT="3",
               DOTNET_CLI_TELEMETRY_OPTOUT="1")
    def invoke(name, cmd):
        tic = time.monotonic()
        with (out / (name + ".json")).open("xb") as log, (out / (name + ".err")).open("xb") as err:
            c = subprocess.run([str(exe), *cmd], stdout=log, stderr=err, cwd=dist,
                               timeout=args.timeout, env=env,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        suite["tests"].append(dict(name=name, args=cmd, exit=c.returncode,
                                   elapsed_s=round(time.monotonic()-tic, 3)))
        (out / "commands.json").write_text(json.dumps(suite, indent=2), encoding="utf-8")
        print(name, c.returncode, flush=True)
        require(c.returncode == 0, f"{name} failed, inspect {out}")
        result = json.loads((out / (name + ".json")).read_text(encoding="utf-8-sig"))
        require(result.get("ok", True) is True, f"negative {name} result")
        return result
    v = invoke("dist", ["--verify-dist"])
    check_build(v)
    require(v["ok"] and not v["differences"], "dist manifest drift")
    boot = invoke("boot", ["--boot"])
    check_build(boot)
    require(boot["game_errors"] == boot["save_store"]["writes"] == 0, "unclean boot")
    require(boot["profile"]["installed"], "ephemeral profile missing")
    for name, cases in (("protocol", "protocol_mp,serve_args,protocol"),
                        ("extra-obs", "vocab,keys,audit,calc_shiv,enemy_turn,sel_count")):
        d = invoke(name, ["obs", "--selftest", "--cases", cases, "--quick"])
        require(d["ok"] and set(cases.split(",")) <= {x["Name"] for x in d["cases"] if x["Ok"]},
                "missing requested case")
    for m in ("a10", "dread"):
        dread = m == "dread"
        extra = ["--dread"] if dread else []
        params = ["--lineup", "SILENT+SILENT", "--ascensions", "10", "--wire", "--team-votes",
                  "false", "--undo", "false", "--auto-gold", "false", "--auto-single", "false"]
        base = params + ["--seed-base", "517104400"] + extra
        x = invoke("leak-" + m, ["obs", "--leak-test", "--duo-audit", "--runs",
                                "24" if args.full else "4", "--every", "3"] + extra)
        require(x["ok"] and x["duo"] and x["dread"] == dread and x["seats"] == 2
                and x["episodesOk"] and x["duo_flags"] == FLAGS and x["not_restored"] == 0,
                "incorrect leak-test scope")
        for key in ("P01_draw_order", "P03_rng_streams", "C7_teammate_hand"):
            test = x["perturbations"][key]
            require(test["Passed"] == test["Applied"] > 0 and not test["Failed"], key)
        n = 12 if args.full else 2
        det = invoke("det-" + m, ["--determinism", "--runs", str(n)] + base)
        require(det["same_seed_same_policy"]["identical"] == n and not det["error_list"]
                and det["different_game_seed"]["trace_differs"] == n
                and det["different_policy_seed"]["trace_differs"] == n, "determinism control failed")
        n = 128 if args.full else 4
        d = invoke("fuzz-" + m, ["--fuzz-runs", "--runs", str(n)] + base)
        require(d["lineup"] == "SILENT+SILENT" and d["ascensions"] == [10] and d["dread"] == dread
                and d["wire_round_trip"] and d["strict_mode"] and d["options"]["DebugForcedHp"] == 0
                and not d["auto_advance"]["single_total"] and not d["auto_advance"]["gold"]
                and d["outcomes"]["Win"] + d["outcomes"]["Loss"] == d["clean_runs"] == n,
                "incomplete or modified random legal games")
        if args.include_fixtures:
            # Debug-only coverage. Do not treat truncations as loss or wins as evidence.
            f = invoke("fixture-" + m, ["--fuzz-runs", "--runs", "5", "--seed-base", "DUO-COVER-2712",
                                      "--hp", "99999", "--max-decisions", "24000"] + params + extra)
            require(f["options"]["DebugForcedHp"] == 99999 and not f["outcomes"]["Aborted"],
                    "fixture failure")
    if args.full:
        for name, cmd in (("mp-driver", ["--selftest-mp", "--seats", "2", "--episodes", "4", "--wire"]),
                          ("mp-obs", ["obs", "--selftest", "--cases", "frames_mp,protocol_mp,leak_team",
                                      "--seats", "2", "--quick"]),
                          ("driver", ["--selftest-driver"])):
            require(invoke(name, cmd)["ok"], name)
    suite["passed"] = True
    (out / "commands.json").write_text(json.dumps(suite, indent=2), encoding="utf-8")
    print("PASS: selected offline host checks. No live clients or trained policies.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dist", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path, help="new log directory")
    p.add_argument("--full", action="store_true")
    p.add_argument("--include-fixtures", action="store_true", help="separate altered-HP debug fixtures")
    p.add_argument("--timeout", type=int, default=900, help="seconds per subprocess")
    run(p.parse_args())
