import os

import numpy as np
import pytest

# app.py loads the model when it is imported. Point it at a missing file so that the
# tests never load real weights, even on a machine that has them.
os.environ["AQUASENSE_MODEL"] = "missing.ckpt"

from inference import EmbeddingClassifier  # noqa: E402

LABELS = ["Abramis brama", "Esox lucius", "Salmo trutta"]


@pytest.fixture
def classifier():
    """A classifier with a small database: two images each of three species.

    The embeddings of each species point along their own axis. The fourth axis is unused,
    so a query along it matches nothing.
    """
    clf = EmbeddingClassifier.__new__(EmbeddingClassifier)  # skip loading the weights
    clf.db_embeddings = np.repeat(np.eye(3, 4, dtype=np.float32), 2, axis=0)
    clf.db_labels = np.repeat(LABELS, 2)
    clf.image_ids = clf.annotation_ids = clf.drawn_fish_ids = list(range(6))
    clf.id_to_label = dict(enumerate(LABELS))
    clf.label_to_species_id = {label: 100 + i for i, label in enumerate(LABELS)}
    clf.dim = 4
    clf._prepare_centroids()
    return clf
