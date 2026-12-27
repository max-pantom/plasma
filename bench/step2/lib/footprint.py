#!/usr/bin/env python3
"""Sample the physical footprint (macOS phys_footprint: includes Metal buffers on unified memory) of a
process and all its descendants, until stdin closes. Prints one JSON object.
  peakMB          largest sum seen over the samples (every 100 ms)
  lifetimeMaxMB   sum of each process's own lifetime maximum (upper bound: peaks may not coincide)"""
import ctypes, json, select, subprocess, sys, time

libc = ctypes.CDLL("/usr/lib/libproc.dylib")


class Usage(ctypes.Structure):  # struct rusage_info_v4
    _fields_ = [("uuid", ctypes.c_uint8 * 16), ("v", ctypes.c_uint64 * 35)]


def usage(pid):
    u = Usage()
    if libc.proc_pid_rusage(pid, 4, ctypes.byref(u)) != 0:
        return None
    return u.v[7], u.v[28]  # phys_footprint, lifetime_max_phys_footprint


def tree(root):
    rows = subprocess.run(["ps", "-axo", "pid=,ppid="], capture_output=True, text=True).stdout.split()
    kids = {}
    for pid, ppid in zip(rows[::2], rows[1::2]):
        kids.setdefault(int(ppid), []).append(int(pid))
    out, todo = [], [root]
    while todo:
        p = todo.pop()
        out.append(p)
        todo += kids.get(p, [])
    return out


def main():
    root = int(sys.argv[1])
    pids, last_scan, peak, lifetime, samples = [], 0.0, 0, {}, 0
    while True:
        now = time.monotonic()
        if now - last_scan > 0.5:
            pids, last_scan = tree(root), now
        total = 0
        for p in pids:
            u = usage(p)
            if u:
                total += u[0]
                lifetime[p] = max(lifetime.get(p, 0), u[1], u[0])
        peak = max(peak, total)
        samples += 1
        if select.select([sys.stdin], [], [], 0.1)[0] and not sys.stdin.read(1):
            break
    mb = 1 / (1 << 20)
    print(json.dumps({"peakMB": round(peak * mb, 1), "lifetimeMaxMB": round(sum(lifetime.values()) * mb, 1),
                      "lastMB": round(total * mb, 1), "samples": samples, "processes": len(lifetime)}))


if __name__ == "__main__":
    main()
