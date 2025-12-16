#!/bin/bash
set -e
##############standard setup above this line##############

python scripts/eval_metrics.py

##############standard setup after this line##############
echo "============================================================"
echo "End time: $(date)"
echo "============================================================"
