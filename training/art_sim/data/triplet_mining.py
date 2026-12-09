import torch
from torch import Tensor
from torch.utils.data import WeightedRandomSampler
from torch_geometric.data import Data
from torch_geometric.utils import mask_to_index


def uniform_sampling(samples: Tensor, n_samples: int = 1) -> Tensor:
    """Return `n_samples` randomly chosen indices."""
    uniform = torch.ones(len(samples))
    sample_idx, *_ = WeightedRandomSampler(uniform, n_samples)

    return samples[sample_idx]


def distance_weight_sampling(anchor: Tensor, negatives: Tensor) -> Tensor:
    """Pick a negative sample, weighting candidates by inverse distance.

    Args:
        anchor: Anchor node embedding.
        negatives: Negative node embeddings.

    Returns:
        The chosen negative sample.
    """
    pdist = torch.nn.PairwiseDistance(p=2)  # euclidean distance
    assert anchor.shape == negatives[-1].shape

    # calculate pairwise distances for distance weighted sampling
    weights = pdist(anchor, negatives)

    # get negative sample based on inverse distance as weights
    negative_idx, *_ = WeightedRandomSampler(1 / weights, 1)

    return negatives[negative_idx]


# online triplet mining
def mine_triplets(batch: Data, x: Tensor) -> list[list[Tensor]]:
    """Form an (anchor, positive, negative) triplet for every input node.

    Positives are drawn uniformly, negatives by distance weighted sampling.
    Triplets are formed per batch from the positive and negative masks.

    Args:
        batch: A sampled batch carrying `positives` and `negatives` masks.
        x: Embeddings for every node in the batch.

    Returns:
        One [anchor, positive, negative] triplet per input node.
    """
    triplets = []
    for i, _ in enumerate(batch.input_id):
        anchor = x[i]  # features from input i

        # positive sampling
        pos_mask = batch.positives[i]  # positive mask
        positives = mask_to_index(pos_mask)  # local ids, first `batch_size` are the input ids
        positive_idx = uniform_sampling(positives)  # get positive sample from a uniform sampler
        positive = x[positive_idx]  # get corresponding features

        # negative sampling
        neg_mask = batch.negatives[i]  # negative mask
        negatives = mask_to_index(neg_mask)  # local ids
        negatives = x[negatives]  # get corresponding features
        negative = distance_weight_sampling(anchor, negatives)  # perform distance weight sampling

        triplets.append([anchor, positive, negative])

    return triplets
