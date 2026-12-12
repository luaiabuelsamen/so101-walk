#!/usr/bin/env bash
# Fetches the SO-101 model from MuJoCo Menagerie (Apache-2.0) into third_party/.
set -e
cd "$(dirname "$0")/.."
mkdir -p third_party
if [ ! -d third_party/mujoco_menagerie ]; then
  git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie third_party/mujoco_menagerie
  git -C third_party/mujoco_menagerie sparse-checkout set robotstudio_so101
fi
echo "ok: third_party/mujoco_menagerie/robotstudio_so101"
