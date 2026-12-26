import unittest

from eval.question_generator import MAX_PER_CHUNK, parse_per_chunk


class ParsePerChunkTests(unittest.TestCase):
    def test_missing_value_uses_default(self) -> None:
        self.assertEqual(parse_per_chunk(None), 2)
        self.assertEqual(parse_per_chunk(None, default=3), 3)

    def test_accepts_ints_and_integer_strings(self) -> None:
        self.assertEqual(parse_per_chunk(1), 1)
        self.assertEqual(parse_per_chunk(MAX_PER_CHUNK), MAX_PER_CHUNK)
        self.assertEqual(parse_per_chunk(" 4 "), 4)

    def test_rejects_non_integers(self) -> None:
        for bad in ("abc", "", "2.5", 2.5, True, [], {"n": 2}):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError) as ctx:
                    parse_per_chunk(bad)
                self.assertIn("per_chunk", str(ctx.exception))

    def test_rejects_out_of_range(self) -> None:
        for bad in (0, -1, "-3", MAX_PER_CHUNK + 1, 10**9):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError) as ctx:
                    parse_per_chunk(bad)
                self.assertIn(f"between 1 and {MAX_PER_CHUNK}", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
