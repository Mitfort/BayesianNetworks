"""Dokładny EM dla małych sieci dyskretnych, z enumeracją uzupełnień."""
import numpy as np
import pandas as pd
from pgmpy.factors.discrete import TabularCPD
from pgmpy.models import DiscreteBayesianNetwork


def wzorce(dane: pd.DataFrame, stany: dict[str, list[str]]):
    """Dla każdego wzorca obserwacji znajdź wszystkie zgodne pełne konfiguracje."""
    ksztalt = tuple(map(len, stany.values()))
    
    indeksy = np.arange(np.prod(ksztalt)).reshape(ksztalt)
    kody = np.column_stack([pd.Categorical(dane[x], categories=s).codes for x, s in stany.items()])
    
    rozne, liczebnosci = np.unique(kody, axis=0, return_counts=True)
    
    return [(indeksy[tuple(slice(None) if k == -1 else k for k in w)].ravel(), n)
            for w, n in zip(rozne, liczebnosci)]


def ucz_em(dane, stany, krawedzie, *, seed=0, limit=500):
    rng = np.random.default_rng(seed)
    model = DiscreteBayesianNetwork(krawedzie)
    model.add_nodes_from(stany)
    zmienne = list(stany)
    rozmiary = tuple(map(len, stany.values()))
    konfiguracje = np.indices(rozmiary).reshape(len(stany), -1)
    obserwacje = wzorce(dane, stany)
    rodziny = {}
    indeksy = {}
    tablice = {}
    
    for x in zmienne:
        rodzina = [x, *sorted(model.predecessors(x))]
        rodziny[x] = rodzina
        ksztalt = tuple(len(stany[v]) for v in rodzina)
        indeksy[x] = np.ravel_multi_index(konfiguracje[[zmienne.index(v) for v in rodzina]], ksztalt)
        losowe = rng.random(ksztalt)
        tablice[x] = losowe / losowe.sum(axis=0)

    historia = []
    for iteracja in range(limit + 1):
        # E: p[h] to iloczyn CPD; p_r to suma po zgodnych uzupełnieniach.
        laczny = np.ones(konfiguracje.shape[1])
        for x in zmienne:
            laczny *= tablice[x].ravel()[indeksy[x]]
        
        oczekiwane = np.zeros_like(laczny)
        log_l = 0.0
        
        for zgodne, n in obserwacje:
            p = laczny[zgodne]
            p_r = p.sum()
            
            if p_r <= 0:
                raise ValueError("Obserwowany wiersz ma zerowe prawdopodobieństwo w EM.")
            
            log_l += n * np.log(p_r)
            oczekiwane[zgodne] += n * p / p_r

        historia.append(float(log_l))
        
        if iteracja:
            zmiana = historia[-1] - historia[-2]
            if zmiana < -1e-10 * len(dane):
                raise ArithmeticError("Spadek log-wiarygodności w EM.")
            if abs(zmiana) < 1e-6 * len(dane):
                break
        
        if iteracja == limit:
            break

        # M: zsumuj wagi pełnych konfiguracji w komórkach każdej rodziny.
        for x, cpd in tablice.items():
            licz = np.bincount(indeksy[x], weights=oczekiwane, minlength=cpd.size).reshape(cpd.shape)
            suma = licz.sum(axis=0)
            
            tablice[x] = np.divide(licz, suma, where=suma > 0, out=np.full_like(licz, 1 / len(stany[x])))

    for x, rodzina in rodziny.items():
        model.add_cpds(TabularCPD(x, len(stany[x]), tablice[x].reshape(len(stany[x]), -1),evidence=rodzina[1:], evidence_card=[len(stany[v]) for v in rodzina[1:]],state_names={v: stany[v] for v in rodzina}))
    
    
    return model, historia


def uzupelnij(dane, stany, laczny, *, seed):
    """Wylosuj dokładnie jedno wspólne uzupełnienie na każdy niepełny wiersz."""
    rng = np.random.default_rng(seed)
    kody = np.column_stack([pd.Categorical(dane[x], categories=s).codes for x, s in stany.items()])
    
    for w in kody:
        brak = w == -1
        
        if brak.any():
            wycinek = laczny[tuple(slice(None) if k == -1 else k for k in w)]
            p = wycinek.ravel()
            wybor = rng.choice(p.size, p=p / p.sum())
            w[brak] = np.unravel_index(wybor, wycinek.shape)
    
    return pd.DataFrame({x: np.asarray(s)[kody[:, i]] for i, (x, s) in enumerate(stany.items())},index=dane.index)
