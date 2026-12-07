#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Derive a bundle that replays a snapshot slice twice in one launch.

The second replay shares every read-only entry tensor and gets its own copy of
each writable device tensor, so the two replays run concurrently without any
dependency between them. `--copies 1` only repacks the current replay adapter.
"""

import argparse
import json
import subprocess
from pathlib import Path

WRITABLE = (2, 3)  # ArgDirection OUT, INOUT
OWN_FILES = ("callable.bin", "case.json", "copies.txt")


def prepare(source: Path, destination: Path, tools: Path, copies: int) -> None:
    if not (source / "snapshot.txt").exists():
        raise SystemExit(f"{source} is not a snapshot bundle")
    runner = tools / "native-runner"
    described = subprocess.run(
        [runner, "--describe-callable", source / "callable.bin"], check=True, capture_output=True, text=True
    )
    signature = json.loads(described.stdout)["signature"]
    lines = (source / "rank0.txt").read_text().splitlines()
    count = int(lines[2])
    if len(signature) != count:
        raise SystemExit("callable signature does not match the rank0 tensor manifest")
    writable = [i for i in range(count) if signature[i] in WRITABLE and lines[3 + i].split()[0] == "DEVICE"]
    destination.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        if path.name in OWN_FILES:
            continue
        target = destination / path.name
        if target.is_symlink():
            target.unlink()
        target.symlink_to(path.resolve())
    extra = len(writable) if copies == 2 else 0
    subprocess.run(
        [
            runner,
            "--repack-orchestration",
            source / "callable.bin",
            tools / "libreplay.so",
            destination / "callable.bin",
            str(extra),
        ],
        check=True,
    )
    listing = destination / "copies.txt"
    if copies == 2:
        listing.write_text(" ".join(map(str, writable)) + "\n")
    elif listing.exists():
        listing.unlink()
    case = json.loads((source / "case.json").read_text())
    case["copies"] = copies
    (destination / "case.json").write_text(json.dumps(case, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="snapshot bundle such as build/prepared/cases/<flavor>/swa")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--copies", type=int, choices=(1, 2), default=2)
    parser.add_argument("--tools", type=Path, default=Path(__file__).resolve().parents[1] / "build/portable/host")
    args = parser.parse_args()
    prepare(args.source.resolve(), args.destination, args.tools.resolve(), args.copies)
