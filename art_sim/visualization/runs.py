import json
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

from art_sim.utils.constants import EXPERIMENTS


def load_run_scores(experiments: Path = EXPERIMENTS) -> pd.DataFrame:
    rows = []
    for scores_path in sorted(experiments.glob("*/*/scores.json")):
        config = OmegaConf.load(scores_path.with_name("hparams.yaml"))
        scores = json.loads(scores_path.read_text())

        rows.append(
            {
                "run": config.run_name,
                "features": config.model.features,
                "num_blocks": config.model.front.num_blocks,
                "connection_dropout": config.model.front.connection_dropout,
                "num_neighbors": config.train.num_neighbors,
                "batch_size": config.train.batch_size,
                "ndcg": scores["test/ndcg"],
                "mrr": scores["test/mrr"],
            }
        )

    return pd.DataFrame(rows)
