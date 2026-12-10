"""Greater-than prompt variants: three framings of the year-range task.

The output is model-independent text; the filter later keeps rows whose most
probable two-digit continuation is at least YY on the clean prompt and below
YY on the corrupted one (data_generation.filtering.variants).

Example:
    pools = GreaterThanVariantGenerator(GreaterThanVariantConfig()).generate()
    pools["v1"].loc[0, "clean"]     # 'The war went on from the year 1616 until the year 16'
"""

import random
from typing import Dict

import pandas as pd

from .config import GreaterThanVariantConfig

VARIANT_COLUMNS = ["clean", "corrupted", "target_word", "incorrect_word",
                   "target_role", "base_id", "variant", "transform"]


class GreaterThanVariantGenerator:
    """Builds year-range prompts with a CCYY -> CC01 corruption.

    target_word is the two-digit label YY. incorrect_word is left empty: the
    filter takes the model's top two-digit continuation of the corrupted prompt.
    """

    def __init__(self, config: GreaterThanVariantConfig = None):
        self.config = config or GreaterThanVariantConfig()

    def generate(self) -> Dict[str, pd.DataFrame]:
        cfg = self.config
        rng = random.Random(cfg.seed)
        out = {}
        # One generator is shared by every variant; the draw order per row is
        # century, year, noun.
        for vkey, (name, template) in cfg.templates.items():
            rows = []
            for i in range(cfg.n_rows):
                century = rng.randint(cfg.century_min, cfg.century_max)
                yy = rng.randint(cfg.year_min, cfg.year_max)
                y_clean = century * 100 + yy
                y_corr = century * 100 + cfg.corrupted_year
                clean = template.format(noun=rng.choice(cfg.nouns), y=y_clean, cc=str(century))
                rows.append({
                    "clean": clean,
                    "corrupted": clean.replace(str(y_clean), str(y_corr).zfill(4)),
                    "target_word": str(yy).zfill(2),
                    "incorrect_word": "",
                    "target_role": "GreaterThan",
                    "base_id": f"gt_{i:04d}",
                    "variant": vkey,
                    "transform": name,
                })
            out[vkey] = pd.DataFrame(rows, columns=VARIANT_COLUMNS)
        return out
