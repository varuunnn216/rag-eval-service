"""The cross-encoder frees the Mac GPU's cached memory and survives one out-of-memory error."""

from __future__ import annotations

import unittest
from unittest import mock

from app.retrieval import reranker

OOM = RuntimeError("MPS backend out of memory (MPS allocated: 2.03 GiB). Tried to allocate 119.97 MiB")
PAIRS = [("q", "d")]


class PredictTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.object(reranker, "_free_gpu_memory")
        self.free = patcher.start()
        self.addCleanup(patcher.stop)

    def model(self, *effects) -> mock.Mock:
        model = mock.Mock()
        model.predict.side_effect = list(effects)
        return model

    def test_memory_is_freed_after_every_batch(self) -> None:
        self.assertEqual(reranker._predict(self.model([0.5]), PAIRS), [0.5])
        self.assertEqual(self.free.call_count, 1)

    def test_out_of_memory_is_tried_once_more_with_the_same_pairs(self) -> None:
        model = self.model(OOM, [0.7])
        with self.assertLogs("app.retrieval.reranker", level="WARNING"):
            self.assertEqual(reranker._predict(model, PAIRS), [0.7])
        self.assertEqual(model.predict.call_args_list, [mock.call(PAIRS)] * 2)

    def test_second_out_of_memory_is_raised(self) -> None:
        model = self.model(OOM, OOM)
        with self.assertLogs("app.retrieval.reranker", level="WARNING"), self.assertRaises(RuntimeError):
            reranker._predict(model, PAIRS)
        self.assertEqual(model.predict.call_count, 2)

    def test_other_errors_are_not_retried(self) -> None:
        model = self.model(RuntimeError("shape mismatch"))
        with self.assertRaisesRegex(RuntimeError, "shape"):
            reranker._predict(model, PAIRS)
        self.assertEqual(model.predict.call_count, 1)


class FreeGpuMemoryTests(unittest.TestCase):
    def test_never_raises(self) -> None:
        reranker._free_gpu_memory()


if __name__ == "__main__":
    unittest.main()
