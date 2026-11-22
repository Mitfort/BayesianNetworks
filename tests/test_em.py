import numpy as np
import pandas as pd

from src.em import ucz_em, uzupelnij


def test_krok_em_z_czesciowa_obserwacja():
    # Arrange: w ostatniej ankiecie znamy skutek Y=1, ale nie znamy przyczyny X.
    stany = {"X": ["0", "1"], "Y": ["0", "1"]}
    dane = pd.DataFrame([("0", "0"), ("1", "1"), (None, "1")], columns=stany)
    start, _ = ucz_em(dane, stany, [("X", "Y")], seed=7, limit=0)
    wagi = start.get_cpds("X").values * start.get_cpds("Y").values[1]
    q = (wagi / wagi.sum())[0]  # P(X=0 | Y=1)

    # Act
    model, historia = ucz_em(dane, stany, [("X", "Y")], seed=7, limit=1)

    # Assert: brakujący X wnosi q i 1-q do zliczeń dwóch rodzin.
    np.testing.assert_allclose(model.get_cpds("X").values, [(1 + q) / 3, (2 - q) / 3])
    np.testing.assert_allclose(model.get_cpds("Y").values, [[1 / (1 + q), 0], [q / (1 + q), 1]])
    assert len(historia) == 2 and historia[1] >= historia[0]


def test_imputacja_losuje_wspolna_konfiguracje():
    # Arrange: X i Y różnią się z prawdopodobieństwem zero.
    stany = {"X": ["a", "b"], "Y": ["a", "b"]}
    dane = pd.DataFrame([("a", None), (None, "b"), (None, None), ("b", "b")], columns=stany)
    laczny = np.diag([0.4, 0.6])

    # Act
    wynik = uzupelnij(dane, stany, laczny, seed=3)

    # Assert
    assert len(wynik) == len(dane)
    assert wynik["X"].equals(wynik["Y"])
    assert wynik["X"].iloc[[0, 1, 3]].tolist() == ["a", "b", "b"]
