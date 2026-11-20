"""静态冷专家表的校验，以及每卡独立的 CPU 守护进程地址。"""

import json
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

    @property
    def experts_per_rank(self) -> int:
        return self.num_experts // self.ep_size

    @classmethod
    def load(cls, path: str) -> "StaticColdMap":
        """读入后验证每层每卡的两组编号完整、不重叠且属于本卡。"""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("schema_version") != 1:
            raise ValueError("静态冷专家表需要 schema_version=1")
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
