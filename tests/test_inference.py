import torch

from inference import StableEmbeddingModel


def classify(clf, embedding, arc_class=0, fc_class=1):
    """Run one embedding through the classifier with a stand-in for the network."""
    arc, fc = torch.zeros(1, 3), torch.zeros(1, 3)
    arc[0, arc_class] = fc[0, fc_class] = 1.0
    clf.model = lambda tensors: (torch.tensor([embedding]), arc, fc)
    return clf._inference_batch_tensor(torch.zeros(1))[0]


def test_match_is_marked_as_matched(classifier):
    results = {r.name: r for r in classify(classifier, [0.0, 0.0, 1.0, 0.0])}
    assert results["Salmo trutta"].matched
    assert results["Salmo trutta"].accuracy == 1.0
    assert results["Salmo trutta"].species_id == 102


def test_classifier_head_guesses_are_not_matches(classifier):
    results = classify(classifier, [0.0, 0.0, 0.0, 1.0])
    assert {r.name for r in results} == {"Abramis brama", "Esox lucius"}
    assert not any(r.matched for r in results)


def test_neighbors_of_the_same_species_are_grouped(classifier):
    neighbors = classifier.get_top_neighbors_from_embeddings(torch.tensor([[0.0, 1.0, 0.0, 0.0]]))[0]
    assert neighbors == {"Esox lucius": {"index": 2, "similarity": 2.0, "times": 2}}


def test_neighbors_do_not_depend_on_embedding_length(classifier):
    queries = torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 25.0, 0.0, 0.0]])
    short, long = classifier.get_top_neighbors_from_embeddings(queries)
    assert short == long


def test_species_near_the_centroid_but_not_the_images_gets_a_low_score(classifier):
    # cosine similarity 0.75: above the centroid threshold (0.7), below the neighbor threshold (0.8)
    query = torch.tensor([[0.75, 0.0, 0.0, (1 - 0.75 ** 2) ** 0.5]])
    neighbors = classifier.get_top_neighbors_from_embeddings(query)[0]
    assert neighbors == {"Abramis brama": {"index": None, "similarity": 0.1, "times": 1}}


def test_model_returns_normalised_embeddings():
    model = StableEmbeddingModel(embedding_dim=16, num_classes=5, pretrained=False).eval()
    with torch.inference_mode():
        embeddings, arc, fc = model(torch.rand(2, 3, 64, 64))
    assert embeddings.shape == (2, 16)
    torch.testing.assert_close(embeddings.norm(dim=1), torch.ones(2))
    for scores in (arc, fc):
        torch.testing.assert_close(scores.sum(dim=1), torch.ones(2))
