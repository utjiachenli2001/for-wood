"""Which networks are trained, with which seed and settings.

kind    bark or branch (see model.py)
seed    member number; the random seed of a run is 100 * seed + fold + 1, and
        100 * seed for a network that is trained without folds
width   standard deviation of a Norwegian label in the target density in metres"""
from __future__ import annotations

from dataclasses import dataclass

FOLDS = 5
STEPS = 2000


@dataclass(frozen=True)
class Member:
    kind: str
    seed: int
    width: float = 0.01

    @property
    def name(self):
        return f"{self.kind}_s{self.seed}"


# a: all Finnish and Swedish trees, no Norwegian label. They read the Norwegian clouds
#    in the Finnish mode for the first estimate of the shifts and take part in the
#    prediction of the Finnish and Swedish test trees.
STAGE_A = [Member("bark", 0), Member("branch", 0), Member("branch", 1)]
# b: five folds over all trees, Norwegian labels moved by the first estimate
STAGE_B = [Member("bark", 0), Member("branch", 0)]
# c: five folds over all trees, labels moved by the final estimate; the wider Norwegian
#    target allows for the remaining error of the shifts
STAGE_C = [Member("branch", 1, 0.02)]
