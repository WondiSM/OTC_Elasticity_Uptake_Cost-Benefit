"""Analytic subgroups used throughout the project.

Each subgroup is a named boolean filter on the respondent-level survey data.
Keeping the definitions in one place guarantees that the simulation "truth",
the RQ1 estimates, and the RQ2/RQ3 model all refer to the same people.
"""

from __future__ import annotations

from typing import Callable

import pandas as pd

SubgroupFilter = Callable[[pd.DataFrame], pd.Series]

SUBGROUPS: dict[str, SubgroupFilter] = {
    "overall": lambda d: pd.Series(True, index=d.index),
    # Insurance
    "uninsured": lambda d: d["insurance"] == "uninsured",
    "insured": lambda d: d["insurance"] != "uninsured",
    "medicaid": lambda d: d["insurance"] == "medicaid",
    "private": lambda d: d["insurance"] == "private",
    # Age
    "adolescent_15_19": lambda d: d["adolescent"] == 1,
    "adult_20_45": lambda d: d["adolescent"] == 0,
    # Race and ethnicity
    "people_of_color": lambda d: d["race_ethnicity"] != "white_nh",
    "white_nh": lambda d: d["race_ethnicity"] == "white_nh",
    "black_nh": lambda d: d["race_ethnicity"] == "black_nh",
    "hispanic": lambda d: d["race_ethnicity"] == "hispanic",
    # Method used before the index visit
    "prior_none": lambda d: d["prior_method"] == "none",
    "prior_less_effective": lambda d: d["prior_method"] == "less_effective",
    "prior_more_effective": lambda d: d["prior_method"] == "more_effective",
    # Geography
    "rural": lambda d: d["rural"] == 1,
}


def subgroup_mask(df: pd.DataFrame, name: str) -> pd.Series:
    """Boolean mask selecting the rows of ``df`` in subgroup ``name``."""
    try:
        return SUBGROUPS[name](df).astype(bool)
    except KeyError as exc:
        raise KeyError(f"Unknown subgroup {name!r}. Known: {sorted(SUBGROUPS)}") from exc
