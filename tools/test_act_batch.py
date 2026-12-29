"""Run from tools with the standard library, without opening any game files."""
from types import SimpleNamespace as NS
from act_batch import in_queue_order


def main():
    jobs = [NS(index=i,lane=k,split="train",seed=f"t{i}") for i in (91,7,32,1) for k in range(8)]
    rows = [NS(row=vars(j).copy()) for j in jobs]
    arena = sorted(rows,key=lambda r:(r.row["index"],r.row["lane"]))
    assert arena!=rows and in_queue_order(arena,jobs)==rows
    assert in_queue_order(arena[::-1],jobs)==rows and in_queue_order(rows,jobs)==rows
    for alt,queue in ((arena[:-1],jobs),(arena+[arena[0]],jobs),([arena[1],*arena[1:]],jobs),
                      (arena,[jobs[1],*jobs[1:]]),*[
                       ([NS(row={**arena[0].row,key:bad}),*arena[1:]],jobs)
                       for key,bad in (("index",500),("lane",27),("seed","other"),("split","test"))]):
        try:
            in_queue_order(alt,queue)
        except RuntimeError:
            continue
        raise AssertionError("accepted a mismatched or ambiguous receipt")
    print("PASS queue order, 32 shuffled receipts, 8 rejected corrupt batches")


if __name__=="__main__":
    main()
