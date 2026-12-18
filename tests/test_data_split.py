import unittest

from data_split import validate_split


class SplitTests(unittest.TestCase):
    def test_valid(self):
        validate_split([2, 0], [1], [3], num_graphs=4)

    def test_invalid(self):
        cases = [
            ([0, 1], [1], [2, 3]),  # sovrapposizione
            ([0, 0, 1], [2], [3]),  # duplicato interno
            ([0], [1], [2]),        # grafo mancante
            ([0, 1], [2], [4]),     # indice fuori intervallo
            ([0, 1], [], [2, 3]),   # validation vuota
        ]
        for train, validation, test in cases:
            with self.subTest(train=train, validation=validation, test=test):
                with self.assertRaises(ValueError):
                    validate_split(train, validation, test, num_graphs=4)
