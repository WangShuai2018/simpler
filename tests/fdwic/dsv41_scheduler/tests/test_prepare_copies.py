# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check the two-copy bundle derivation for concurrent snapshot replays."""

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.manual
PRODUCTION = Path(__file__).resolve().parents[1] / "production"
SPEC = importlib.util.spec_from_file_location("prepare_copies", PRODUCTION / "prepare_copies.py")
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def make_snapshot(path):
    path.mkdir()
    (path / "snapshot.txt").write_text("rank0\n")
    (path / "slice.txt").write_text("8 34\n")
    (path / "callable.bin").write_bytes(b"callable")
    (path / "case.json").write_text(json.dumps({"case": "swa"}))
    (path / "reference").mkdir()
    (path / "rank0.txt").write_text(
        "DSV41_NATIVE_V1\n1 0\n4\n"
        "DEVICE 5 2 1 1 REPEAT a.bin\n"
        "DEVICE 5 4 1 1 REPEAT b.bin\n"
        "HOST 5 1 1 1 RAW c.bin\n"
        "DEVICE 5 8 1 8 REPEAT zero.bin\n"
        "0\nVALIDATE_ZERO 0\n"
    )


@pytest.mark.parametrize("copies", [1, 2])
def test_prepare_links_inputs_and_repacks_writable_copies(monkeypatch, tmp_path, copies):
    source, destination, tools = tmp_path / "swa", tmp_path / "swa_x2", tmp_path / "tools"
    make_snapshot(source)
    commands = []

    def run(command, **kwargs):
        command = [str(part) for part in command]
        commands.append(command)
        if "--describe-callable" in command:
            return subprocess.CompletedProcess(command, 0, stdout=json.dumps({"signature": [1, 3, 2, 3]}))
        Path(command[4]).write_bytes(b"repacked")
        return subprocess.CompletedProcess(command, 0, stdout="")

    monkeypatch.setattr(MODULE.subprocess, "run", run)
    for _ in range(2):
        commands.clear()
        MODULE.prepare(source, destination, tools, copies)

    assert commands[1] == [
        str(tools / "native-runner"),
        "--repack-orchestration",
        str(source / "callable.bin"),
        str(tools / "libreplay.so"),
        str(destination / "callable.bin"),
        "2" if copies == 2 else "0",
    ]
    assert (destination / "callable.bin").read_bytes() == b"repacked"
    assert (destination / "rank0.txt").resolve() == (source / "rank0.txt").resolve()
    assert (destination / "reference").is_symlink()
    assert json.loads((destination / "case.json").read_text()) == {"case": "swa", "copies": copies}
    if copies == 2:
        assert (destination / "copies.txt").read_text() == "1 3\n"
    else:
        assert not (destination / "copies.txt").exists()


def test_prepare_rejects_a_bundle_without_snapshot_inputs(tmp_path):
    source = tmp_path / "swa"
    make_snapshot(source)
    (source / "snapshot.txt").unlink()
    with pytest.raises(SystemExit, match="snapshot"):
        MODULE.prepare(source, tmp_path / "out", tmp_path / "tools", 2)
