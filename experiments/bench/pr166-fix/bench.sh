#!/bin/bash
set -e
cd /Users/USER/mac/splash-m2/build/pr166-fix
bash idle.sh
if [ ! -s runs/fixed-draft.ids ]; then bash verify-tokens.sh > trace-retry.log 2>&1; fi
bash idle.sh
bash bench-now.sh
