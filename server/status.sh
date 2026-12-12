#!/usr/bin/env bash
# On the SERVER:  ~/deform_quads/server/status.sh   -- what is running, how far, how much memory
DQ="$(cd "$(dirname "$0")/.." && pwd)"
echo "== machine";  uptime; free -g | head -2; nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader 2>/dev/null
echo "== my jobs";  ps -u "$USER" -o pid,etime,%cpu,rss:10,args --sort=-rss | grep -E "[r]ig_test|[f]ine_pilot|[N]eurCross|[t]rain" | cut -c1-160
echo "== tmux";     tmux ls 2>/dev/null || echo "(no tmux sessions)"
echo "== logs (last 3 lines each)"
for f in $(ls -t "$DQ"/cagefit/out/*.log 2>/dev/null | head -6); do echo "-- $(basename "$f")"; tail -3 "$f"; done
echo "== disk"; du -sh "$DQ"
