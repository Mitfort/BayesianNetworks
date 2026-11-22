"""Eksperymenty 6.1 i 6.2. Uruchomienie: python -m src.prog6 data/zestawy/k11."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from pgmpy.causal_discovery import ExpertKnowledge, HillClimbSearch
from pgmpy.parameter_estimator import DiscreteEM

from src.em import ucz_em, uzupelnij
from src.ewaluacja import oblicz_prawdopodobienstwa_wierszy, przewiduj_g
from src.models import ZbiorDanych
from src.parser import Parser
from src.siec import zbuduj_siec_mle
from src.wnioskowanie import SilnikWnioskowania


def naucz_graf(dane, wiedza=None):
    hc = HillClimbSearch(scoring_method="bic-d", expert_knowledge=wiedza,
                         return_type="dag", show_progress=False)
    hc.fit(dane)
    return sorted(hc.causal_graph_.edges())


def najlepszy_em(dane, stany, krawedzie):
    najlepszy = None
    najlepsze_l = -np.inf
    for seed in range(5):
        model, historia = ucz_em(dane, stany, krawedzie, seed=seed)
        print(f"  seed={seed}  kroki M={len(historia)-1}  L0={historia[0]:.4f}"
              f"  L={historia[-1]:.4f}  min ΔL={min(np.diff(historia)):.8f}")
        if historia[-1] > najlepsze_l:
            najlepszy, najlepsze_l = model, historia[-1]
    return najlepszy, najlepsze_l


def ocen_test(model, zestaw):
    p = oblicz_prawdopodobienstwa_wierszy(model, zestaw.test)
    log_l = float(np.log(p).sum()) if np.all(p > 0) else -np.inf
    trafnosc = np.mean(przewiduj_g(model, zestaw.opis, zestaw.test) == zestaw.test.df["G"])
    print(f"  L_test={log_l:.4f}  średni log P={log_l/len(p):.5f}  P=0: {(p == 0).sum()}"
          f"  trafność G={trafnosc:.4f}")


def uruchom(katalog: Path):
    zestaw = Parser(katalog).wczytaj_zestaw()
    opis, dane = zestaw.opis, zestaw.dane.df
    stany = opis.states
    pelne = dane.dropna()
    if pelne.empty:
        raise ValueError("Brak pełnych wierszy do porównania MLE i uczenia struktury.")
    print(f"Zestaw {katalog.name}: trening {len(dane)}, pełne {len(pelne)}, test {len(zestaw.test.df)}")
    print("6.1  Graf ekspercki, pięć startów EM")
    ekspercki, l_eksperta = najlepszy_em(dane, stany, opis.expert_edges)
    mle_pelne = zbuduj_siec_mle(opis, ZbiorDanych(pelne, "pełne wiersze"))
    mle_rodziny = zbuduj_siec_mle(opis, zestaw.dane)

    kontrola = mle_pelne.copy()
    kontrola.fit(dane, estimator=DiscreteEM(state_names=stany, show_progress=False, seed=0))
    roznica = max(np.max(np.abs(cpd.values - kontrola.get_cpds(cpd.variable).values))
                  for cpd in mle_pelne.get_cpds())
    print(f"DiscreteEM pgmpy a MLE na pełnych wierszach: max |ΔCPD|={roznica:.10f}")
    for nazwa, model in [("MLE pełne", mle_pelne), ("MLE rodziny", mle_rodziny), ("EM", ekspercki)]:
        print(f"\n{nazwa}")
        ocen_test(model, zestaw)
        silnik = SilnikWnioskowania(model, opis)
        for x, etykiety in stany.items():
            czestosci = zestaw.test.df[x].value_counts(normalize=True).reindex(etykiety, fill_value=0)
            print(f"  {x}: model [{silnik.wykonaj_p([x])}], test {czestosci.round(4).to_dict()}")
        for z, wynik in silnik.odpowiedz_na_wszystkie(zestaw.zapytania):
            print(f"  {z} => {wynik}")

    print("\n6.2  Uczenie struktury")
    wiedza = ExpertKnowledge(required_edges=opis.required_edges, forbidden_edges=opis.forbidden_edges,
                             temporal_order=opis.tiers)
    bazowy = SilnikWnioskowania(ekspercki, opis)
    laczny = bazowy.wykonaj_p(list(stany)).tablica
    imputowane = uzupelnij(dane, stany, laczny, seed=0)
    grafy = {
        "ekspercki": sorted(opis.expert_edges),
        "pełne bez wiedzy": naucz_graf(pelne),
        "pełne z wiedzą": naucz_graf(pelne, wiedza),
        "wszystkie po imputacji z wiedzą": naucz_graf(imputowane, wiedza),
    }

    # Każdą unikalną strukturę porównujemy po identycznym EM na oryginalnych danych.
    dopasowane = {tuple(grafy["ekspercki"]): (ekspercki, l_eksperta)}
    najlepszy_bic = -np.inf
    for nazwa, krawedzie in grafy.items():
        print(f"\n{nazwa}: {krawedzie}")
        print("  Dodane:", sorted(set(krawedzie) - set(opis.expert_edges)),
              " Usunięte:", sorted(set(opis.expert_edges) - set(krawedzie)))
        klucz = tuple(krawedzie)
        if klucz not in dopasowane:
            dopasowane[klucz] = najlepszy_em(dane, stany, krawedzie)
        model, log_l = dopasowane[klucz]
        k = sum((len(cpd.values) - 1) * cpd.get_values().shape[1] for cpd in model.get_cpds())
        bic = log_l - 0.5 * k * np.log(len(dane))
        print(f"  k={k}  L_train={log_l:.4f}  BIC_obserwowane={bic:.4f}"
              f"  równoważny ekspertowi: {model.is_iequivalent(ekspercki)}")
        ocen_test(model, zestaw)
        if bic > najlepszy_bic:
            najlepszy_bic, koncowy, nazwa_koncowa = bic, model, nazwa

    print(f"\nModel końcowy: {nazwa_koncowa} (najwyższy BIC na obserwowanym treningu).")
    silnik = SilnikWnioskowania(koncowy, opis)
    zmiany = []
    for z in zestaw.zapytania:
        przed = bazowy.wykonaj_p(z.cele, z.warunki).tablica
        po = silnik.wykonaj_p(z.cele, z.warunki).tablica
        tv = 0.5 * np.abs(przed - po).sum()
        zmiany.append((tv, f"{z}: {bazowy.odpowiedz(z)} => {silnik.odpowiedz(z)}"))
    for tv, tekst in sorted(zmiany, key=lambda wpis: -wpis[0]):
        print(f"  TV={tv:.5f}  {tekst}")


if __name__ == "__main__":
    parser = ArgumentParser(description="Porównanie EM, MLE i struktur sieci dla zadań 6.1–6.2.")
    parser.add_argument("katalog", type=Path, help="Katalog zestawu z opis.json i plikami CSV")
    uruchom(parser.parse_args().katalog)
