# Copyright 2026 LY Corporation
# Apache 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""Public WaveRVQ recipe checks."""

import argparse
import subprocess
from pathlib import Path

import torch
import yaml

from espnet2.tasks.gan_codec import GANCodecTask

ROOT = Path(__file__).resolve().parents[3]
PIPELINE = ROOT / "egs2/TEMPLATE/codec1/codec.sh"
MINI_AN4_RECIPE = ROOT / "egs2/mini_an4/codec1"


def test_mini_an4_wavervq_configuration_builds_the_registered_codec():
    config = yaml.safe_load(
        (MINI_AN4_RECIPE / "conf/train_wavervq_debug.yaml").read_text()
    )
    config["model_conf"] = {}
    with torch.device("meta"):
        model = GANCodecTask.build_model(argparse.Namespace(**config))
    info = model.meta_info()
    assert config["codec"] == "wavervq_soundstream"
    assert info["fs"] == 16000
    assert info["frame_shift"] == 320
    assert info["num_streams"] == 4
    assert info["code_size_per_stream"] == [16] * 4


def test_mini_an4_accepts_inference_conditions_before_running_stages():
    result = subprocess.run(
        [
            "bash",
            "./run.sh",
            "--target_iters",
            "1 2",
            "--target_bandwidths",
            "-1 3",
            "--help",
        ],
        cwd=MINI_AN4_RECIPE,
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert "Usage:" in result.stdout + result.stderr
    assert "--target_iters" in result.stdout + result.stderr


def test_shell_conditions_are_distinct_and_default_is_unchanged():
    # Exercise the production helper only; do not execute pipeline stages.
    functions = PIPELINE.read_text().split("SECONDS=0", 1)[0]
    script = """
for bw in 3 6; do
for iter in 1 3; do
    codec_inference_condition base "$bw" "$iter"
    printf '%s %s\\n' "$inference_tag" "${condition_args% }"
done
done
codec_inference_condition base default default
printf '%s %s\\n' "$inference_tag" "${condition_args% }"
codec_inference_condition base default 0
"""
    result = subprocess.run(
        ["bash", "-c", functions + script], text=True, capture_output=True
    )
    assert result.returncode == 1
    assert result.stdout.splitlines()[:5] == [
        "base_3kbps_1iters --target_bandwidth 3 --target_iter 1",
        "base_3kbps_3iters --target_bandwidth 3 --target_iter 3",
        "base_6kbps_1iters --target_bandwidth 6 --target_iter 1",
        "base_6kbps_3iters --target_bandwidth 6 --target_iter 3",
        "base ",
    ]
    assert "Invalid target iteration: 0" in result.stdout + result.stderr
