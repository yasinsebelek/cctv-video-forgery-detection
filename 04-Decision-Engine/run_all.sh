#!/usr/bin/env zsh
set -e

# Anchor working directory to the 04-Decision-Engine directory containing this script
SCRIPT_DIR="${0:A:h}"
cd "$SCRIPT_DIR"

CMAKE_BIN="/opt/homebrew/bin/cmake"
if [ ! -x "$CMAKE_BIN" ]; then
  CMAKE_BIN="cmake"
fi

EVAL_DIR="../Dataset/evaluation"
mkdir -p "$EVAL_DIR/01_baseline_rule_tree" \
         "$EVAL_DIR/02_adaptive_rule_tree" \
         "$EVAL_DIR/03_loco_25fold_cv" \
         "$EVAL_DIR/04_group_5fold_cv"

# Automatically clean stale CMakeCache.txt errors if the project was moved to another path
ensure_clean_cmake_cache() {
  local mod_dir="$1"
  local cache_file="$mod_dir/build/CMakeCache.txt"
  if [ -f "$cache_file" ] && ! grep -q "$SCRIPT_DIR/$mod_dir" "$cache_file"; then
    rm -rf "$mod_dir/build"
  fi
}

echo "======================================================================"
echo " 04-Decision-Engine — BUILDING AND RUNNING ALL INDEPENDENT MODULES"
echo " Data Source  : ../Dataset/features/cameras"
echo " Output Dir   : $EVAL_DIR"
echo "======================================================================"

echo "\n>>> [1/4] Building Module 01 (01_baseline_rule_tree)..."
ensure_clean_cmake_cache modules/01_baseline_rule_tree
"$CMAKE_BIN" -S modules/01_baseline_rule_tree -B modules/01_baseline_rule_tree/build > /dev/null
"$CMAKE_BIN" --build modules/01_baseline_rule_tree/build -j4
./modules/01_baseline_rule_tree/bin/01_baseline_rule_tree | tee "$EVAL_DIR/01_baseline_rule_tree/run.log"

echo "\n>>> [2/4] Building Module 02 (02_adaptive_rule_tree)..."
ensure_clean_cmake_cache modules/02_adaptive_rule_tree
"$CMAKE_BIN" -S modules/02_adaptive_rule_tree -B modules/02_adaptive_rule_tree/build > /dev/null
"$CMAKE_BIN" --build modules/02_adaptive_rule_tree/build -j4
./modules/02_adaptive_rule_tree/bin/02_adaptive_rule_tree | tee "$EVAL_DIR/02_adaptive_rule_tree/run.log"

echo "\n>>> [3/4] Building Module 03 (03_loco_25fold_cv)..."
ensure_clean_cmake_cache modules/03_loco_25fold_cv
"$CMAKE_BIN" -S modules/03_loco_25fold_cv -B modules/03_loco_25fold_cv/build > /dev/null
"$CMAKE_BIN" --build modules/03_loco_25fold_cv/build -j4
./modules/03_loco_25fold_cv/bin/03_loco_25fold_cv | tee "$EVAL_DIR/03_loco_25fold_cv/run.log"

echo "\n>>> [4/4] Building Module 04 (04_group_5fold_cv)..."
ensure_clean_cmake_cache modules/04_group_5fold_cv
"$CMAKE_BIN" -S modules/04_group_5fold_cv -B modules/04_group_5fold_cv/build > /dev/null
"$CMAKE_BIN" --build modules/04_group_5fold_cv/build -j4
./modules/04_group_5fold_cv/bin/04_group_5fold_cv | tee "$EVAL_DIR/04_group_5fold_cv/run.log"

echo "\n======================================================================"
echo " OVERALL MODULE BENCHMARK SUMMARY (Dataset/evaluation/benchmark_summary.csv)"
echo "======================================================================"
column -t -s ',' "$EVAL_DIR/benchmark_summary.csv" || cat "$EVAL_DIR/benchmark_summary.csv"

echo "\n======================================================================"
echo " ALL STAGES DETAIL CSV (Dataset/evaluation/all_stages_details.csv — $(wc -l < "$EVAL_DIR/all_stages_details.csv" | tr -d ' ') lines)"
echo "======================================================================"
column -t -s ',' "$EVAL_DIR/all_stages_details.csv" || cat "$EVAL_DIR/all_stages_details.csv"
