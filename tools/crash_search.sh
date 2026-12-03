#!/usr/bin/env bash
# Search system logs for why a training run (or PyCharm) died.
# Usage on the training PC:
#   sudo bash crash_search.sh                                  # default window: 2026-12-01 12:00 until now
#   sudo bash crash_search.sh "2026-11-30 00:00" "now"         # custom window
# Output: ~/crash_search_<timestamp>.txt (send this file back)

S="${1:-2026-12-01 17:30}"
U="${2:-2026-12-01 20:00}"
HOME_DIR="${SUDO_USER:+$(getent passwd "$SUDO_USER" | cut -d: -f6)}"
HOME_DIR="${HOME_DIR:-$HOME}"
F="$HOME_DIR/crash_search_$(date +%Y%m%d_%H%M%S).txt"

{
echo "Window: $S -> $U"
echo "== 1. kernel: out of memory / killed / GPU errors"
journalctl -k --since "$S" --until "$U" --no-pager | grep -iE "oom|out of memory|killed process|xid|nvrm|segfault|gpu has fallen"

echo "== 2. whole system journal: errors and kills"
journalctl --since "$S" --until "$U" --no-pager -p warning | grep -iE "oom|kill|pycharm|java|python|segfault|core dump|nvidia|memory|session|logout" | tail -300

echo "== 3. systemd-oomd (user-space OOM killer)"
journalctl -u systemd-oomd --since "$S" --until "$U" --no-pager

echo "== 4. core dumps"
coredumpctl list --since "$S" --until "$U" 2>/dev/null

echo "== 5. reboots / shutdowns / logins"
last -x -F | grep -E "Dec  [12] |reboot|shutdown" | head -30

echo "== 6. PyCharm own log"
for f in "$HOME_DIR"/.cache/JetBrains/*/log/idea*.log; do
  [ -f "$f" ] || continue
  echo "-- $f"
  grep -E "^2026-12-0[12]" "$f" | grep -iE "error|exception|exit|shutdown|memory|killed|crash" | tail -60
  echo "-- first lines after 19:00 on 2026-12-01"
  grep -E "^2026-12-01 (19|2)" "$f" | head -30
done

echo "== 7. PyCharm crash files"
ls -la --time-style=full-iso "$HOME_DIR"/java_error_in_pycharm*.log "$HOME_DIR"/.cache/JetBrains/*/log/*.log 2>/dev/null

echo "== 8. syslog fallback"
grep -hE "^(Dec  [12] |2026-12-0[12])" /var/log/syslog* 2>/dev/null | grep -iE "oom|killed|pycharm|java|python|nvidia|xid" | tail -100

echo "== 9. memory now"
free -h
nvidia-smi --query-gpu=name,memory.total --format=csv
} > "$F" 2>&1

echo "saved $F"
wc -l "$F"
