# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib incremental suffix matcher for MLX adaptive n-gram speculation."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vllm.config import VllmConfig

_MAX_BUCKET = 16


class _SeqIndex:
    """Bounded O(1)-per-step incremental suffix hash index for one request."""

    __slots__ = ("indexed_len", "maps")

    def __init__(self, max_n: int) -> None:
        self.indexed_len = 0
        self.maps: list[dict[tuple[int, ...], list[int]]] = [
            {} for _ in range(max_n + 1)
        ]

    def update(self, tokens: Sequence[int], min_n: int, max_n: int) -> None:
        limit = len(tokens) - 1
        if limit + 1 < self.indexed_len:
            # Rebuild safely after preemption or streaming history replacement.
            self.indexed_len = 0
            for bucket_map in self.maps:
                bucket_map.clear()
        start = max(min_n, self.indexed_len)
        for end in range(start, limit + 1):
            for n in range(min_n, min(max_n, end) + 1):
                key = tuple(tokens[end - n : end])
                bucket = self.maps[n].get(key)
                if bucket is None:
                    self.maps[n][key] = [end]
                else:
                    bucket.append(end)
                    if len(bucket) > _MAX_BUCKET:
                        del bucket[0]
        if limit + 1 > self.indexed_len:
            self.indexed_len = limit + 1


class NgramMatcher:
    """Zero-dependency suffix matcher with uniqueness/consensus disambiguation."""

    def __init__(self, vllm_config: VllmConfig) -> None:
        spec = vllm_config.speculative_config
        assert spec is not None
        assert spec.prompt_lookup_min is not None
        assert spec.prompt_lookup_max is not None
        self.min_n = spec.prompt_lookup_min
        self.max_n = spec.prompt_lookup_max
        # The engine can shrink max_model_len after memory profiling.
        self._model_config = vllm_config.model_config
        self._indices: dict[str, _SeqIndex] = {}

    def clear(self, req_id: str) -> None:
        self._indices.pop(req_id, None)

    def match_indexed(
        self,
        req_id: str,
        token_ids: Sequence[int],
        *,
        min_req_n: int,
        max_k: int,
        single: bool,
    ) -> tuple[int, int, float, int]:
        """Return (match_n, pos, agree, consensus_len) or (0, -1, 0.0, 0)."""
        total = len(token_ids)
        avail_ctx = self._model_config.max_model_len - total
        eff_k = min(max_k, avail_ctx)
        if eff_k <= 0 or total < min_req_n + 1:
            return 0, -1, 0.0, 0

        idx = self._indices.get(req_id)
        if idx is None:
            idx = _SeqIndex(self.max_n)
            self._indices[req_id] = idx
        idx.update(token_ids, self.min_n, self.max_n)

        for n in range(min(self.max_n, total - 1), min_req_n - 1, -1):
            positions = idx.maps[n].get(tuple(token_ids[total - n : total]))
            if not positions:
                continue
            if len(positions) == 1:
                return n, positions[0], 1.0, eff_k

            counts: dict[int, int] = {}
            for p in positions:
                tok = token_ids[p]
                counts[tok] = counts.get(tok, 0) + 1
            best_tok = max(
                counts,
                key=lambda t: (
                    counts[t],
                    max(p for p in positions if token_ids[p] == t),
                ),
            )
            agree = counts[best_tok] / len(positions)
            req_agree = 1.0 if n == 2 else (0.75 if (single or n >= 6) else 1.0)
            if agree < req_agree:
                return 0, -1, 0.0, 0

            valid = [p for p in positions if token_ids[p] == best_tok]
            chosen = next((p for p in reversed(valid) if total - p >= eff_k), valid[0])
            cons = 1
            limit = min(eff_k, min(total - p for p in valid))
            while cons < limit and all(
                token_ids[p + cons] == token_ids[chosen + cons] for p in valid
            ):
                cons += 1
            return n, chosen, agree, max(cons, 2)
        return 0, -1, 0.0, 0

    def propose(
        self,
        num_speculative_tokens: int,
        token_ids_list: Sequence[Sequence[int]],
    ) -> list[list[int]]:
        """Stateless longest-suffix lookup returning up to k tokens per sequence."""
        results: list[list[int]] = []
        for raw in token_ids_list:
            tokens = raw if isinstance(raw, list) else list(raw)
            total = len(tokens)
            k = min(num_speculative_tokens, self._model_config.max_model_len - total)
            if k <= 0 or total < self.min_n + 1:
                results.append([])
                continue
            draft: list[int] = []
            for n in range(min(self.max_n, total - 1), self.min_n - 1, -1):
                suffix = tokens[total - n : total]
                for pos in range(0, total - n):
                    if tokens[pos : pos + n] == suffix:
                        start = pos + n
                        draft = tokens[start : start + min(k, total - start)]
                        break
                if draft:
                    break
            results.append(draft)
        return results
