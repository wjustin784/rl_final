"""Preserve official R weights and remove only their action mask in a diagnostic."""
import hashlib
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from ..evaluate import network_action
from ..research import run

reference = run.reference
reset_bot = run.reset_bot


def unmasked_reference(layout):
    actors, config = reference(layout)
    return {k:s|{"group":"R no mask","unmasked_control":True} for k,s in actors.items()}, config


def unmasked_reset(net, spec, seat, env, schedules):
    if not spec.get("unmasked_control"):
        return reset_bot(net,spec,seat,env,schedules)
    net.reset(1,2)
    net.register_control_agent(0,seat)
    return lambda state,t,obs,avail: (network_action(net,obs,np.ones_like(avail),seat),"")


def main():
    run.reference=unmasked_reference
    run.reset_bot=unmasked_reset
    run.main()
    target=Path(sys.argv[sys.argv.index("--out")+1])
    (target/"control_provenance.json").write_text(json.dumps(dict(
        command=shlex.join([sys.executable,"-m",__spec__.name,*sys.argv[1:]]),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        manipulation="Replace the R partner action mask with ones. Its current Ego anchor retains its original mask.",
    ),indent=2)+"\n")


if __name__=="__main__":
    main()
