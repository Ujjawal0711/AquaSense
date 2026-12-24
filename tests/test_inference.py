import torch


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
