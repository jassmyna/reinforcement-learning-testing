#!/bin/bash
set -e

echo "=========================================="
echo " RL Comparative Study - GridWorld Runner"
echo "=========================================="
echo "Config:"
echo "  GRID_SIZE   = ${GRID_SIZE:-15}"
echo "  EPISODES    = ${EPISODES:-5000}"
echo "  TOTAL_RUNS  = ${TOTAL_RUNS:-30}"
echo "  MAX_STEPS   = ${MAX_STEPS:-300}"
echo "  GOAL_REWARD = ${GOAL_REWARD:-500.0}"
echo "  TRAP_REWARD = ${TRAP_REWARD:--100.0}"
echo "  STEP_COST   = ${STEP_COST:--1.0}"
echo "=========================================="

cd /app/output

echo ""
echo "[1/4] Running Q-Learning..."
python /app/test_masiv_q_learning.py

echo ""
echo "[2/4] Running SARSA..."
python /app/test_masiv_sarsa.py

echo ""
echo "[3/4] Running Expected SARSA..."
python /app/test_masiv_expected_sarsa.py

echo ""
echo "[4/4] Generating comparative plot..."
python /app/genereaza_grafice_lucrare.py

echo ""
echo "All done. Results saved to /app/output/"
ls -lh /app/output/
