"""Local-only matched S5 control. Same full 400-step windows, including inactive pairs."""
import fcntl
import pandas as pd
import active_rank as experiment

experiment.OUT = experiment.OUT/"control"
experiment.BC = experiment.OUT/"s5"
experiment.DEST = experiment.OUT/"ranking"


if __name__=="__main__":
    experiment.OUT.mkdir(exist_ok=True)
    with (experiment.OUT/"rank.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        experiment.segments()
        experiment.fit(pd.read_csv(experiment.OUT/"segments.csv"))
        experiment.collect()
