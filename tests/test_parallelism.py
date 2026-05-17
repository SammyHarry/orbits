import unittest

from parallelism import auto_batch_size, batches


class ParallelismTests(unittest.TestCase):
    def test_auto_batch_size_targets_several_batches_per_worker(self):
        self.assertEqual(auto_batch_size(37, 8), 2)
        self.assertEqual(auto_batch_size(287, 8), 9)

    def test_auto_batch_size_keeps_serial_runs_in_one_batch(self):
        self.assertEqual(auto_batch_size(37, 1), 37)

    def test_batches_preserve_order_and_include_tail(self):
        self.assertEqual(batches(range(5), 2), [[0, 1], [2, 3], [4]])


if __name__ == "__main__":
    unittest.main()
