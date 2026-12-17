from evaluation.coco_objects import mentioned_objects
from evaluation.error_analysis import analyze


def test_object_matching_bigrams_and_synonyms():
    assert mentioned_objects("a man eating a hot dog".split()) == {"person", "hot dog"}
    assert mentioned_objects("two puppies and a dog".split()) == {"dog"}
    assert mentioned_objects("a cell phone on a desk".split()) == {"cell phone", "dining table"}


def test_chair_counts_hallucination_and_omission():
    preds = {1: "a dog on a couch", 2: "a cat on a bed"}
    refs = {1: ["a dog sleeping"] * 5, 2: ["a cat and a laptop on a bed"] * 3 + ["a cat"] * 2}
    gt = {1: {"dog"}, 2: {"cat", "bed", "laptop"}}
    s, ex = analyze(preds, refs, gt)
    assert s["CHAIR_i"] == 1 / 4 and s["CHAIR_s"] == 0.5
    assert ex["hallucinated_object"][0]["objects"] == ["couch"]
    assert ex["missed_salient_object"][0]["objects"] == ["laptop"]
