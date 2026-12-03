#!/usr/bin/env bash
# Log RAM use while training runs, to see whether memory keeps growing (leak) or only peaks at some moments.
# Usage on the training PC, in a second terminal, before or during training:
#   bash tools/mem_monitor.sh                 # every 30 s, file ~/mem_monitor_<timestamp>.csv
#   bash tools/mem_monitor.sh 10              # every 10 s
# Stop with Ctrl+C. Columns:
#   used_gb / avail_gb / cache_gb / swap_used_gb   system RAM (free)
#   psi_some_avg10 / psi_full_avg10                memory pressure of the user session in % (what systemd-oomd watches, limit 50)
#   py_rss_gb / py_procs                           total RSS and count of python processes (train + dataloader workers + report)
#   main_rss_gb                                    RSS of the biggest python process (train.py main process)
#   pycharm_rss_gb / chrome_rss_gb                 RSS of PyCharm (java) and Chrome

INTERVAL="${1:-30}"
F="$HOME/mem_monitor_$(date +%Y%m%d_%H%M%S).csv"
PSI="/sys/fs/cgroup/user.slice/user-$(id -u).slice/user@$(id -u).service/memory.pressure"
[ -r "$PSI" ] || PSI="/proc/pressure/memory"

echo "time,used_gb,avail_gb,cache_gb,swap_used_gb,psi_some_avg10,psi_full_avg10,py_rss_gb,py_procs,main_rss_gb,pycharm_rss_gb,chrome_rss_gb" > "$F"
echo "writing $F every ${INTERVAL}s (pressure from $PSI)"

rss_gb() { ps -eo rss=,comm= | awk -v p="$1" '$2 ~ p {s+=$1} END {printf "%.2f", s/1048576}'; }

while true; do
  read -r used avail cache <<< "$(free -k | awk '/^Mem:/ {printf "%.2f %.2f %.2f", $3/1048576, $7/1048576, $6/1048576}')"
  swap=$(free -k | awk '/^Swap:/ {printf "%.2f", $3/1048576}')
  some=$(awk '/^some/ {split($2,a,"="); print a[2]}' "$PSI")
  full=$(awk '/^full/ {split($2,a,"="); print a[2]}' "$PSI")
  py=$(ps -eo rss=,comm= | awk '$2 ~ /^(python|pt_)/ {s+=$1; n++} END {printf "%.2f,%d", s/1048576, n}')
  main=$(ps -eo rss=,comm= | awk '$2 ~ /^(python|pt_)/ && $1>m {m=$1} END {printf "%.2f", m/1048576}')
  echo "$(date +%F\ %T),$used,$avail,$cache,$swap,$some,$full,$py,$main,$(rss_gb java),$(rss_gb chrome)" >> "$F"
  sleep "$INTERVAL"
done
