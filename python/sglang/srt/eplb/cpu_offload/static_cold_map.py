"""静态冷专家表的校验，以及每卡独立的 CPU 守护进程地址。"""

import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExpertPartition:
    cold: tuple[int, ...]
    kept: tuple[int, ...]


@dataclass(frozen=True)
class StaticColdMap:
    num_experts: int
    topk: int
    ep_size: int
    layers: tuple[tuple[ExpertPartition, ...], ...]
    schema_version: int = 1

    @property
    def experts_per_rank(self) -> int:
        return self.num_experts // self.ep_size

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    def total_cold_for_rank(self, rank: int = 0) -> int:
        return sum(len(row[rank].cold) for row in self.layers)

    @classmethod
    def _load_v2(cls, data: dict) -> "StaticColdMap":
        """Validate schema_version=2 maps with per-(layer, rank) variable m[l, r]."""
        n, topk, ep, local, n_layers, total_cold = (
            data.get(name)
            for name in (
                "num_experts",
                "topk",
                "ep_size",
                "experts_per_rank",
                "num_layers",
                "total_cold_per_rank",
            )
        )
        if any(
            type(x) is not int for x in (n, topk, ep, local, n_layers, total_cold)
        ):
            raise ValueError(
                "Static cold map v2 requires integer num_experts, topk, ep_size, "
                "experts_per_rank, num_layers, and total_cold_per_rank"
            )
        if not (ep > 0 and local > 0 and n == ep * local and 0 < topk <= n):
            raise ValueError(
                "Static cold map v2 expert counts and EP configuration are inconsistent"
            )
        if not (n_layers > 0 and n_layers <= total_cold <= n_layers * (local - 1)):
            raise ValueError(
                "Static cold map v2 total_cold_per_rank is out of valid bounds "
                f"[{n_layers}, {n_layers * (local - 1)}]"
            )
        rows = data.get("layers")
        if not isinstance(rows, list) or len(rows) != n_layers:
            raise ValueError("Static cold map v2 layer count does not match num_layers")
        layers: dict[int, tuple[ExpertPartition, ...]] = {}
        rank_totals = [0] * ep
        min_cold = local
        max_cold = 0
        expected_rank_keys = {str(i) for i in range(ep)}
        for row in rows:
            layer_id = row.get("layer_id") if isinstance(row, dict) else None
            if (
                type(layer_id) is not int
                or not 0 <= layer_id < n_layers
                or layer_id in layers
            ):
                raise ValueError(
                    f"Static cold map v2 has invalid or duplicate layer_id {layer_id}"
                )
            ranks = row.get("ranks")
            if not isinstance(ranks, dict) or set(ranks) != expected_rank_keys:
                raise ValueError(
                    f"Static cold map v2 layer {layer_id} has incomplete rank entries"
                )
            partitions = []
            for rank in range(ep):
                entry = ranks[str(rank)]
                if not isinstance(entry, dict):
                    raise ValueError(
                        f"Static cold map v2 layer {layer_id} rank {rank} entry is invalid"
                    )
                cold = entry.get("cold_global_experts")
                kept = entry.get("kept_global_experts")
                if not (
                    isinstance(cold, list)
                    and isinstance(kept, list)
                    and 1 <= len(cold) <= local - 1
                    and len(cold) + len(kept) == local
                    and all(type(x) is int for x in cold)
                    and all(type(x) is int for x in kept)
                    and set(cold + kept) == set(range(rank * local, (rank + 1) * local))
                ):
                    raise ValueError(
                        f"Static cold map v2 layer {layer_id} rank {rank} has invalid "
                        "expert partition"
                    )
                n_cold = len(cold)
                rank_totals[rank] += n_cold
                if n_cold < min_cold:
                    min_cold = n_cold
                if n_cold > max_cold:
                    max_cold = n_cold
                partitions.append(ExpertPartition(tuple(cold), tuple(kept)))
            layers[layer_id] = tuple(partitions)

        for rank, observed in enumerate(rank_totals):
            if observed != total_cold:
                raise ValueError(
                    f"Static cold map v2 rank {rank} total cold count {observed} "
                    f"!= total_cold_per_rank {total_cold}"
                )

        if "cold_per_rank_min" in data and data["cold_per_rank_min"] is not None:
            val = data["cold_per_rank_min"]
            if type(val) is not int or val != min_cold:
                raise ValueError(
                    f"Static cold map v2 cold_per_rank_min {val!r} != actual {min_cold}"
                )
        if "cold_per_rank_max" in data and data["cold_per_rank_max"] is not None:
            val = data["cold_per_rank_max"]
            if type(val) is not int or val != max_cold:
                raise ValueError(
                    f"Static cold map v2 cold_per_rank_max {val!r} != actual {max_cold}"
                )
        if "cold_per_rank_avg" in data and data["cold_per_rank_avg"] is not None:
            val = data["cold_per_rank_avg"]
            expected_avg = total_cold / n_layers
            if (
                type(val) not in (int, float)
                or not math.isfinite(float(val))
                or abs(float(val) - expected_avg) > 1e-6
            ):
                raise ValueError(
                    f"Static cold map v2 cold_per_rank_avg {val!r} != "
                    f"expected {expected_avg:.6f}"
                )
        return cls(
            n,
            topk,
            ep,
            tuple(layers[i] for i in range(n_layers)),
            schema_version=2,
        )

    @classmethod
    def load(cls, path: str) -> "StaticColdMap":
        """Load and validate a schema_version=1 (uniform) or 2 (variable m[l, r]) map."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or type(data.get("schema_version")) is not int:
            raise ValueError("Static cold map requires integer schema_version 1 or 2")
        if data["schema_version"] == 2:
            return cls._load_v2(data)
        if data["schema_version"] != 1:
            raise ValueError("Static cold map requires schema_version 1 or 2")
        n, topk, ep, local, m, k, n_layers = (
            data.get(name)
            for name in (
                "num_experts",
                "topk",
                "ep_size",
                "experts_per_rank",
                "cold_per_rank",
                "kept_per_rank",
                "num_layers",
            )
        )
        if any(type(x) is not int for x in (n, topk, ep, local, m, k, n_layers)):
            raise ValueError("静态冷专家表的层数、专家数和并行数必须为整数")
        if not (ep > 0 and local > 0 and n == ep * local and 0 < topk <= n):
            raise ValueError("静态冷专家表的专家数与并行配置不一致")
        if not (n_layers > 0 and m >= 0 and k > 0 and m + k == local):
            raise ValueError("静态冷专家表的每卡权重数量不一致")
        rows = data.get("layers")
        if not isinstance(rows, list) or len(rows) != n_layers:
            raise ValueError("静态冷专家表的层数不一致")
        layers = {}
        for row in rows:
            layer_id = row.get("layer_id") if isinstance(row, dict) else None
            if (
                type(layer_id) is not int
                or not 0 <= layer_id < n_layers
                or layer_id in layers
            ):
                raise ValueError(f"静态冷专家表出现非法或重复层号 {layer_id}")
            ranks = row.get("ranks")
            if not isinstance(ranks, dict) or set(ranks) != {str(i) for i in range(ep)}:
                raise ValueError(f"静态冷专家表第 {layer_id} 层的卡号不完整")
            partitions = []
            for rank in range(ep):
                entry = ranks[str(rank)]
                if not isinstance(entry, dict):
                    raise ValueError(
                        f"静态冷专家表第 {layer_id} 层 rank {rank} 格式错误"
                    )
                cold = entry.get("cold_global_experts")
                kept = entry.get("kept_global_experts")
                if not (
                    isinstance(cold, list)
                    and len(cold) == m
                    and isinstance(kept, list)
                    and len(kept) == k
                    and all(type(x) is int for x in cold + kept)
                    and set(cold + kept) == set(range(rank * local, (rank + 1) * local))
                ):
                    raise ValueError(
                        f"静态冷专家表第 {layer_id} 层 rank {rank} 的专家分配错误"
                    )
                partitions.append(ExpertPartition(tuple(cold), tuple(kept)))
            layers[layer_id] = tuple(partitions)
        return cls(n, topk, ep, tuple(layers[i] for i in range(n_layers)))


def rank_shm_prefix(prefix: str, rank: int) -> str:
    return f"{prefix}.rank{rank}"
