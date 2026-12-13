#!/usr/bin/env bash
set -euo pipefail

project_root=$(dirname "$0")
rm -rf "${project_root}/out"
mkdir "${project_root}/out"

cargo run --release -- \
  --epub downloads/Software_Engineering_at_Google.epub \
  --output-dir out \
  --llm-dir models \
  --ffmpeg "$(which ffmpeg)" \
  --model 'Qwen/Qwen3-TTS-12Hz-1.7B-Base' \
  --ref-audio reference/narrator.wav \
  --ref-text '@reference/narrator.txt'
