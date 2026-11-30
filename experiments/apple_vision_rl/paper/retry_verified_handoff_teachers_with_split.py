"""Restore the signed held-tree exclusion contract before teacher retraction."""

import argparse
from pathlib import Path
from unittest.mock import patch

from . import retry_verified_handoff_teachers as retry
from .approach_capture import fingerprints
from .joint_stations import read


def register(a):
    signed = fingerprints([a.manifest, Path(__file__)])
    excluded = {r["tree"] for r in read(a.manifest)["rows"] if r["split"] != "train"}
    write = retry.save

    def checked(path, record):
        if (record["inputs"].get(str(a.manifest)) != signed[str(a.manifest)] or
                any(r["tree"] in excluded for r in record["tasks"])):
            raise ValueError("Require the same signed tree exclusion set as the original VLA observations")
        record |= dict(excluded=sorted(excluded), inputs=record["inputs"] | signed)
        return write(path,record)

    with patch.object(retry,"save",checked):
        retry.register(a)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("register","worker","campaign"))
    p.add_argument("--root",type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--prior",type=lambda s:Path(s).resolve(),action="append",default=[])
    p.add_argument("--manifest",type=lambda s:Path(s).resolve())
    p.add_argument("--key")
    a = p.parse_args()
    if a.mode=="register":
        if a.manifest is None:
            p.error("The original signed training set is required")
        register(a)
    elif a.mode=="campaign":
        with patch.object(retry.original,"__spec__",__spec__):
            retry.original.campaign(a)
    else:
        retry.retract.worker(a)
