#!/bin/bash
set -eu
git -C trial -c core.fsmonitor=false diff --check HEAD
git -C candidate -c core.fsmonitor=false diff --check HEAD
bash final-build.sh
caffeinate -i python3 -B compare_more.py integration SC117-plain Open-plain Open-two SC117-two SC117-draft Open-draft Open-auto SC117-auto > measured-m2.log 2>&1
caffeinate -i python3 -B compare_more.py priced SC117-plain Open-plain Open-auto SC117-auto > priced.log 2>&1
