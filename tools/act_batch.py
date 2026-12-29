"""Restore the registered queue after the arena sorts results for transport."""
from pathlib import Path
from act_base import ROOT,digest,load,normalized,require

RETIRED = {
    "rescue": ("8c30a4ef4f5d501ab77ad5fcc4e4de24380ebf74c21dc98cede16581126fe4db",
               {"act_rescue.py","act_rescue_train.py"}),
    "mirror": ("ce711081fea3e80ea00582082e32f6ee6c8ba2c40169391064fd70df66cedb4f",
               {"mirror","mirror_train","rescue_train"}),
    "visible": ("761defa7db0dfc17f40d5e5affaa73f099aa16fea6f4c95a1c58706d3bd0ba96",
                {"mirror","visible","rescue_train"})}


def revision(name,design):
    """Lock the three new source lists. Require the original experimental designs verbatim."""
    key = "files" if name=="rescue" else "sources"
    prev = load(ROOT/f"docs/evidence/acts-{name}.json")
    expected,edits = RETIRED[name]
    require(digest(prev["design"])==prev["identity"]==expected,"unknown original lock")
    old,new = prev["design"][key],design[key]
    require(old.keys()==new.keys() and {k for k in old if old[k]!=new[k]}==edits and
            dict(design,**{key:old})==prev["design"],"unexpected changes beyond receipt alignment")
    design.update(schema=f"acts-{name}/2",previous=expected,adapter=normalized(Path(__file__)),
                  correction="Join arena results by (training index, lane) in the original job order. "
                             "No change to the schedule, training or scoring. The failed first batch of "
                             "the prior rescue implementation contributed zero training updates.")


def in_queue_order(trials,jobs):
    have = {(t.row["index"],t.row["lane"]): t for t in trials}
    need = [(j.index,j.lane) for j in jobs]
    require(len(have)==len(trials)==len(need)==len(set(need)) and set(have)==set(need),
            "missing, duplicate or unexpected (training index, lane) receipt")
    ordered = [have[k] for k in need]
    require(all(t.row["seed"]==j.seed and t.row["split"]==j.split
                for t,j in zip(ordered,jobs,strict=True)),"receipt seed or partition mismatch")
    return ordered
