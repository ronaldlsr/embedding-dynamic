#!/usr/bin/env bash
# Fetch SleepFM-Clinical (code and pretrained weights, CC BY-NC 4.0) and install the readers.
set -e
SLEEPFM_ROOT=${SLEEPFM_ROOT:-/tmp/sleepfm-clinical}
[ -d "$SLEEPFM_ROOT" ] || git clone --depth 1 https://github.com/zou-group/sleepfm-clinical "$SLEEPFM_ROOT"
pip install -q torch numpy scipy pandas xlrd mne pyedflib einops loguru
echo "export SLEEPFM_DIR=$SLEEPFM_ROOT/sleepfm"
