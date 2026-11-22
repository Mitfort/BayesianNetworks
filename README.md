# Projekt 3 — sieci bayesowskie

Raport dla zestawu **k11** wraz z interpretacją wyników znajduje się w [RAPORT-k11.md](RAPORT-k11.md). Pliki [wyniki-k11-4.txt](wyniki-k11-4.txt) i [wyniki-k11-6.txt](wyniki-k11-6.txt) zawierają pełny wydruk eksperymentów.

Polecenia dla PowerShell, z katalogu `BayesianNetworks`, w środowisku z Pythonem 3.15:

```powershell
python -m pip install -r requirements.txt
$env:PYTHONHASHSEED = "0"
python -m src.main data/zestawy/k11
python -m src.prog6 data/zestawy/k11
python -m pytest -q
```

Zestaw grupowy trzeba mieć lokalnie pod wskazaną ścieżką (katalog `data/zestawy` jest ignorowany przez Git). Pierwsze polecenie uruchamiające moduł wykonuje próg 4, drugie zadania 6.1 i 6.2. Ustawienie `PYTHONHASHSEED` przed startem interpretera pozwala odtworzyć rozstrzygnięcia remisów w wyszukiwaniu struktury.

[src/em.py](src/em.py) zawiera krok E, krok M oraz losowanie uzupełnień. [src/prog6.py](src/prog6.py) uruchamia pięć startów, porównuje estymatory i uczy trzy warianty struktury. Parametry i struktura są uczone wyłącznie z `dane.csv`.
