"""Hold work in arrival order while the scheduler has any memory unmapped.

A request being tokenized on another worker can reach the scheduler after a
release. KV storage, weights and CUDA graph buffers may be released and
resumed independently. Dispatching while any one is missing can access
unmapped memory.

Keep pauses and continues in order with the held requests so a continue
cannot wake an existing waiting queue too soon. Other controls, in
particular resume, can still run. A held request starts its queue timeout
when dispatched.
"""

from __future__ import annotations

import logging
from collections import deque
from typing import Iterator, List, Set

from sglang.srt.managers.io_struct import (
    AbortReq,
    ContinueGenerationReqInput,
    PauseGenerationReqInput,
    tokenized_requests,
)
from sglang.srt.managers.utils import is_health_check_generate_req

logger = logging.getLogger(__name__)


class KVReleaseGate:
    def __init__(self, *, offload_tags: Set[str]) -> None:
        # Live view of the memory regions released through the admin API.
        self._offload_tags = offload_tags
        # Keep arrivals in order across partial resumes.
        self._held: List = []

    @property
    def closed(self) -> bool:
        """Wait for the last region, regardless of resume order."""
        return bool(self._offload_tags)

    def holds_inputs(self) -> bool:
        return bool(self._held)

    def admit(self, recv_reqs: List) -> Iterator:
        """Check the live tags between requests, including within a single batch."""
        pending = deque(recv_reqs)
        while pending or (self._held and not self.closed):
            if self._held and not self.closed:
                logger.info(
                    "All memory regions resumed. Dispatching %d held inputs",
                    len(self._held),
                )
                pending.extendleft(reversed(self._held))
                self._held = []
            req = pending.popleft()
            if not self.closed:
                yield req
            elif reqs := tokenized_requests(req):
                # A canary would access unmapped memory. Unanswered, it
                # times out at the server, which then reports unhealthy.
                if is_health_check_generate_req(req):
                    continue
                if not self._held:
                    logger.warning(
                        "Holding a request until all memory regions resume, rid=%s",
                        [r.rid for r in reqs],
                    )
                self._held.append(req)
            elif isinstance(req, (PauseGenerationReqInput, ContinueGenerationReqInput)):
                logger.warning(
                    "Holding %s until all memory regions resume",
                    type(req).__name__,
                )
                self._held.append(req)
            else:
                if isinstance(req, AbortReq) and self._held:
                    self._held.append(req)
                yield req
