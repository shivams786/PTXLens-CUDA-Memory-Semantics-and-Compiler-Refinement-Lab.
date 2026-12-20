"""Opt-in adapter for an independently validated model and translation."""

import hashlib
import json
import re
import subprocess

from .oracle import formal, target
from .runner import key


def observation(text, name):
    matches = re.findall(
        r"^Observation\s+(\S+)\s+(Sometimes|Never|Always)\s+(\d+)\s+(\d+)\s*$",
        text,
        re.MULTILINE,
    )
    if len(matches) != 1 or matches[0][0] != name:
        raise ValueError("ambiguous or missing Herd observation")
    _, status, positive, negative = matches[0]
    if (
        not int(positive) + int(negative)
        or (status == "Never") != (int(positive) == 0)
        or (status == "Always") != (int(negative) == 0)
    ):
        raise ValueError("inconsistent witness counts")
    return "forbidden" if status == "Never" else "allowed"


def evaluate(s, manifest, record=None):
    info = formal()
    if not manifest:
        return info
    config = json.loads(manifest.read_text())
    if (
        config["backend"] not in ("ptx", "cuda")
        or config["spec_sha256"] != s.digest
        or config["predicate"] != "exists target"
        or not config["provenance"]
        or not config["version"]
    ):
        raise ValueError("unverified model binding")
    s.supports(config["backend"])

    def checked(field):
        path = manifest.parent / config[field]
        if hashlib.sha256(path.read_bytes()).hexdigest() != config[field + "_sha256"]:
            raise ValueError("model or translation changed")
        return path

    model = checked("model")
    litmus = checked("litmus")
    info.update(model=str(model), version=config["version"], binding=config)
    if not info["tool"]:
        info["reason"] = "herd7 unavailable"
        return info

    def run(*args):
        return subprocess.check_output([info["tool"], *args], text=True, timeout=60)

    info["tool_version"] = run("-version").strip()
    raw = run("-model", model, litmus)
    label = observation(raw, s.name)
    info.update(
        raw=raw,
        classification=label,
        reason="User-supplied model and existential translation",
        outcome=target(s),
    )
    if record:
        if record["sha256"] != s.digest or record["backend"] != config["backend"]:
            raise ValueError("record does not match model binding")
        hits = record["counts"].get(key(target(s)), 0)
        info.update(hits=hits, alert=bool(hits and label == "forbidden"))
    return info
