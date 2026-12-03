"""Compliance-based dispatch list for a shared cobot (Section 3.3).

Each assistance request is identified by (request_id, workstation_id) and carries the
three dimension scores returned by the semantic task diagnosis. The compliance index
C_i = w_safety*s_safety + w_spatial*s_spatial + w_operation*s_operation is computed
when the request is added; the lower C_i, the higher the priority. Ties are broken by
arrival order (first come, first served). A workstation holds at most one pending
request: a new diagnosis from the same workstation replaces (updates) its pending
request but keeps the original arrival time. Requests leave the list when they are
dispatched, served, or dropped after failed localisation.
"""
from dataclasses import dataclass, field
from itertools import count
from typing import Dict, List, Optional

DEFAULT_WEIGHTS = {"safety": 0.4, "spatial": 0.3, "operation": 0.3}


@dataclass
class Request:
    request_id: int
    workstation_id: str
    scores: Dict[str, float]
    arrival: int
    compliance_index: float = 0.0
    status: str = "pending"          # pending | dispatched | served | dropped
    log: List[str] = field(default_factory=list)


class DispatchList:
    def __init__(self, weights: Optional[Dict[str, float]] = None):
        self.weights = dict(weights or DEFAULT_WEIGHTS)
        assert abs(sum(self.weights.values()) - 1.0) < 1e-9 and min(self.weights.values()) >= 0
        self._ids = count(1)
        self._arrivals = count(1)
        self.pending: Dict[str, Request] = {}     # workstation_id -> request
        self.active: Optional[Request] = None     # request currently served by the cobot
        self.history: List[Request] = []

    def compliance_index(self, scores: Dict[str, float]) -> float:
        return sum(self.weights[k] * float(scores[k]) for k in self.weights)

    def add(self, workstation_id: str, scores: Dict[str, float]) -> Request:
        ci = self.compliance_index(scores)
        if workstation_id in self.pending:                      # update, keep arrival order
            r = self.pending[workstation_id]
            r.scores, r.compliance_index = dict(scores), ci
            r.log.append(f"updated C={ci:.1f}")
            return r
        r = Request(next(self._ids), workstation_id, dict(scores), next(self._arrivals), ci)
        r.log.append(f"added C={ci:.1f}")
        self.pending[workstation_id] = r
        return r

    def order(self) -> List[Request]:
        return sorted(self.pending.values(), key=lambda r: (r.compliance_index, r.arrival))

    def dispatch_next(self) -> Optional[Request]:
        """Called when the cobot is free; returns the request to serve, or None."""
        if self.active is not None or not self.pending:
            return None
        r = self.order()[0]
        del self.pending[r.workstation_id]
        r.status = "dispatched"
        self.active = r
        return r

    def finish(self, localised: bool = True) -> Request:
        """Close the active request: served, or dropped after failed localisation."""
        r, self.active = self.active, None
        r.status = "served" if localised else "dropped"
        self.history.append(r)
        return r
