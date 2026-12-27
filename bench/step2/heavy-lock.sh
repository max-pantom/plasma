# Source me. Shared-machine lock from docs/step-2-contract.md: one heavy job at a time.
heavy_lock() {
    until mkdir /tmp/plasma-heavy.lock 2>/dev/null; do
        owner_pid=$(awk '{print $2}' /tmp/plasma-heavy.lock/owner 2>/dev/null || true)
        if [ -n "${owner_pid:-}" ] && ! kill -0 "$owner_pid" 2>/dev/null; then
            rm -rf /tmp/plasma-heavy.lock # owner is dead
            continue
        fi
        sleep 5
    done
    echo "D $$" > /tmp/plasma-heavy.lock/owner
    trap 'heavy_unlock' EXIT INT TERM
}
heavy_unlock() {
    if [ "$(awk '{print $2}' /tmp/plasma-heavy.lock/owner 2>/dev/null)" = "$$" ]; then rm -rf /tmp/plasma-heavy.lock; fi
}
