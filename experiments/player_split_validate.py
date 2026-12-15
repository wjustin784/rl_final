import fcntl

import player_split as s

if __name__ == "__main__":
    with (s.OUT / ".validation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        info = s.split()
        s.validate(info, s.calibrate(info))
