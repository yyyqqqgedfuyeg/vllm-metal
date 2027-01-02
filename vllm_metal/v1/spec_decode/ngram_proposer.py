# SPDX-License-Identifier: Apache-2.0
"""Adaptive pure-stdlib n-gram speculative decoding proposer for MLX."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.v1.outputs import DraftTokenIds

from vllm_metal.v1.spec_decode.ngram_matcher import NgramMatcher
from vllm_metal.v1.spec_decode.proposer import NoOwnKVProposer

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vllm.config import VllmConfig

    from vllm_metal.v1.spec_decode import (
        PagedDecodeSegment,
        SpeculativeDecodeController,
    )
    from vllm_metal.v1.spec_decode.proposer import ProposeContext

logger = init_logger(__name__)


class NgramProposer(NoOwnKVProposer):
    """MetalProposer with disambiguated suffix matching and batch-aware width control."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        controller: SpeculativeDecodeController,
    ) -> None:
        self._controller = controller
        self._miss_streak: dict[str, int] = {}
        self._hit_streak: dict[str, int] = {}
        self._ngram = NgramMatcher(vllm_config)
        spec = vllm_config.speculative_config
        assert spec is not None

        logger.info(
            "Adaptive pure-stdlib n-gram speculative decoding enabled "
            "(prompt_lookup=[%d, %d], num_speculative_tokens=%d)",
            self._ngram.min_n,
            self._ngram.max_n,
            spec.num_speculative_tokens,
        )

    def needs_target_hidden_states(
        self,
        decode_segments: Sequence[PagedDecodeSegment],
        *,
        has_final_prefill: bool,
    ) -> bool:
        return False

    def release_requests(self, req_ids: set[str]) -> None:
        del req_ids

    def propose(self, ctx: ProposeContext) -> DraftTokenIds | None:
        self._update_feedback(ctx)
        max_k = ctx.num_speculative_tokens
        if max_k <= 0:
            return None

        eligible = list(self._controller.draft_eligible_requests(ctx))
        if not eligible:
            return None

        batch_sz = len(eligible)
        candidates: list[tuple[str, Sequence[int], int, int, int, float, int]] = []
        for req_id, state, limit in eligible:
            if limit <= 0:
                continue
            tokens = state.token_ids
            if len(tokens) < self._ngram.min_n + 1:
                continue
            misses = self._miss_streak.get(req_id, 0)
            req_min_n = min(
                self._ngram.max_n,
                self._ngram.min_n + (misses // (2 if batch_sz >= 4 else 3)),
            )
            match_n, pos, agree, cons = self._ngram.match_indexed(
                req_id,
                tokens,
                min_req_n=req_min_n,
                max_k=min(max_k, limit),
                single=(batch_sz == 1),
            )
            if pos >= 0:
                candidates.append((req_id, tokens, limit, match_n, pos, agree, cons))
            else:
                self._miss_streak[req_id] = min(misses + 1, 10)

        if not candidates:
            return None

        # Metal SDPA applies verify_window_q = max(draft_lens) + 1 across the batch.
        if batch_sz >= 4:
            strong = sum(1 for c in candidates if c[3] >= max(3, self._ngram.min_n))
            if strong == 0 and len(candidates) < 2:
                return None
            active_frac = len(candidates) / batch_sz
            if active_frac > 0.5:
                k_cap = max(1, (max_k * 9) // 10) if max_k >= 6 else max_k
            elif strong >= 2:
                k_cap = max(1, (max_k * 3) // 5) if max_k >= 5 else max_k
            else:
                k_cap = max(1, max_k // 2)
        elif batch_sz >= 2:
            k_cap = min(max_k, max(4, (max_k * 4) // 5))
        else:
            k_cap = max_k

        req_ids: list[str] = []
        draft_token_ids: list[list[int]] = []
        for req_id, tokens, limit, match_n, pos, agree, cons in candidates:
            dyn_k = self._choose_k(req_id, match_n, agree, cons, k_cap)
            k = min(dyn_k, limit, len(tokens) - pos)
            if k > 0:
                req_ids.append(req_id)
                draft_token_ids.append(list(tokens[pos : pos + k]))

        if not req_ids:
            return None
        return DraftTokenIds(req_ids=req_ids, draft_token_ids=draft_token_ids)

    def _choose_k(
        self, req_id: str, match_n: int, agree: float, cons: int, k_cap: int
    ) -> int:
        streak = self._hit_streak.get(req_id, 0)
        k = min(k_cap, match_n + 1 + streak)
        if agree < 0.99:
            k = min(k, 3)
        elif cons < k:
            k = max(cons, min(k, cons + 1))
        return min(k_cap, max(1, k))

    def _update_feedback(self, ctx: ProposeContext) -> None:
        for req_id in ctx.finished_req_ids:
            self._ngram.clear(req_id)
            self._miss_streak.pop(req_id, None)
            self._hit_streak.pop(req_id, None)

        for segment, tokens in zip(
            ctx.decode_segments, ctx.decode_token_ids, strict=True
        ):
            if not segment.draft_token_ids:
                continue
            acc = len(tokens) - 1
            if acc > 0:
                self._miss_streak.pop(segment.req_id, None)
                if acc >= max(2, len(segment.draft_token_ids) - 1):
                    self._hit_streak[segment.req_id] = min(
                        self._hit_streak.get(segment.req_id, 0) + 1, 6
                    )
                else:
                    self._hit_streak[segment.req_id] = max(
                        0, self._hit_streak.get(segment.req_id, 0) - 1
                    )
            else:
                self._hit_streak.pop(segment.req_id, None)
                self._miss_streak[segment.req_id] = min(
                    self._miss_streak.get(segment.req_id, 0) + 1, 10
                )
