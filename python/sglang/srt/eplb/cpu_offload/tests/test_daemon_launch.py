"""Worker-count auto resolution and cross-process daemon launch serialization."""

import multiprocessing as mp
import os
import tempfile
import time
import unittest

from sglang.srt.eplb.cpu_offload.config import CpuOffloadConfig


def _cfg(workers: int) -> CpuOffloadConfig:
    return CpuOffloadConfig(
        enable_cpu_offload_fast_loop=True,
        cpu_active_ranks=list(range(8)),
        cpu_offload_num_workers_per_numa=workers,
        cpu_offload_rank_to_numa_map={r: (0 if r < 5 else 1) for r in range(8)},
    )


class TestAutoWorkers(unittest.TestCase):
    def test_auto_resolves_to_busiest_numa(self):
        n = _cfg(-1).resolve_num_workers_per_numa(
            world_size=8, num_numa_nodes=2, num_workers_per_numa=-1
        )
        self.assertEqual(n, 5)

    def test_auto_gives_every_active_rank_a_slot(self):
        cfg = _cfg(-1)
        slots = [
            cfg.compute_worker_slot(r, world_size=8, num_numa_nodes=2, num_workers_per_numa=-1)
            for r in range(8)
        ]
        self.assertEqual(slots, [0, 1, 2, 3, 4, 0, 1, 2])

    def test_explicit_count_still_limits_slots(self):
        cfg = _cfg(2)
        slot = cfg.compute_worker_slot(4, world_size=8, num_numa_nodes=2, num_workers_per_numa=2)
        self.assertIsNone(slot)


def _hold_lock(path, log, delay):
    from sglang.srt.eplb.cpu_offload.engine_daemon import _file_lock

    with _file_lock(path):
        with open(log, "a") as f:
            f.write(f"in {os.getpid()}\n")
        time.sleep(delay)
        with open(log, "a") as f:
            f.write(f"out {os.getpid()}\n")


class TestLaunchLock(unittest.TestCase):
    def test_file_lock_serializes_processes(self):
        with tempfile.TemporaryDirectory() as d:
            lock, log = os.path.join(d, "x.lock"), os.path.join(d, "log")
            ps = [mp.Process(target=_hold_lock, args=(lock, log, 0.2)) for _ in range(4)]
            for p in ps:
                p.start()
            for p in ps:
                p.join(10)
            lines = open(log).read().split()
            kinds = lines[0::2]
            # Strictly alternating in/out means no two holders overlapped.
            self.assertEqual(kinds, ["in", "out"] * 4)

    def test_ready_file_with_dead_pid_is_stale(self):
        from sglang.srt.eplb.cpu_offload.engine_daemon import _daemon_ready

        with tempfile.TemporaryDirectory() as d:
            ready = os.path.join(d, "s0.ready")
            self.assertFalse(_daemon_ready(ready))
            with open(ready, "w") as f:
                f.write(f"{os.getpid()}\n")
            self.assertTrue(_daemon_ready(ready))
            p = mp.Process(target=time.sleep, args=(0,))
            p.start()
            p.join()
            with open(ready, "w") as f:
                f.write(f"{p.pid}\n")
            self.assertFalse(_daemon_ready(ready))


if __name__ == "__main__":
    unittest.main()
