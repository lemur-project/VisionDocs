from types import SimpleNamespace
import unittest
import numpy as np

from evaluation import EmbeddingSpace, MODALITIES
from paper_evaluation import classification, piece_retrieval, select_k, validate_splits


def space(prefix, features, labels):
    y = np.asarray(labels, dtype=int)
    return EmbeddingSpace({m: np.asarray(features, dtype=float) for m in MODALITIES}, y,
                          [f"{prefix}{i}" for i in range(len(y))])


def split(prefix, label_names=None):
    features = np.array([[0., 1.], [1., 0.]])
    return SimpleNamespace(audio=features, image=features, score=features,
                           labels=np.array([0, 1]), ids=[prefix+"0", prefix+"1"],
                           label_names={0:"A", 1:"B"} if label_names is None else label_names)


class PaperEvaluationTests(unittest.TestCase):
    def test_classification_and_k_selection(self):
        gallery = space("train", [[0., 0.], [10., 10.]], [0, 1])
        val = space("val", [[0.1, 0.2], [9.9, 9.8]], [0, 1])
        k, scores = select_k(gallery, val, ks=(1, 3))
        self.assertEqual(k, 1)
        self.assertEqual(scores[1], 1.)
        self.assertEqual(classification(gallery, val, k)["avg"], 1.)

    def test_cross_modal_excludes_query_branch(self):
        gallery = EmbeddingSpace({"audio": np.array([[0.], [10.]]),
                                  "score": np.array([[0.], [10.]]),
                                  "image": np.array([[10.], [0.]])},
                                 np.array([0, 1]), ["a", "b"])
        queries = space("test", [[0.1], [9.9]], [0, 1])
        self.assertEqual(classification(gallery, queries, 1, cross_modal=True)["image"], 1.)

    def test_piece_retrieval(self):
        gallery = space("train", [[0.], [10.]], [0, 1])
        queries = space("test", [[0.1], [9.9]], [0, 1])
        results = piece_retrieval(gallery, queries)
        self.assertEqual(results[5]["avg"], 1.)
        self.assertEqual(results[10]["avg"], 1.)

    def test_disjoint_gallery_enforced(self):
        gallery = space("train", [[0.], [10.]], [0, 1])
        with self.assertRaises(ValueError):
            classification(gallery, gallery, 1)

    def test_validate_splits(self):
        validate_splits(split("train"), split("val"), split("test"))
        with self.assertRaises(ValueError):
            validate_splits(split("train"), split("train"), split("test"))
        with self.assertRaises(ValueError):
            validate_splits(split("train"), split("val", {0:"B", 1:"A"}), split("test"))
        with self.assertRaises(ValueError):
            validate_splits(split("train"), split("val", {}), split("test"))


if __name__ == "__main__":
    unittest.main()
