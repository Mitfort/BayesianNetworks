# Projekt 3 — zestaw k11, próg 6 punktów

Sieć opisuje dziewięć zmiennych dotyczących studenta i kursu. Uczenie wykorzystuje 8000 ankiet z `dane.csv`. Na końcu oceniamy modele na 2000 pełnych ankiet z `test.csv`. Najlepszy według treningowego BIC graf zachowuje wszystkie krawędzie eksperta i dodaje dwie zależności: trudność kursu → frekwencja oraz list polecający → oferta pracy.

## Dane i model wyjściowy (4.1–4.4)

W pełni obserwowanych jest 1488 ankiet (18,6%). Najczęściej brakuje zdolności studenta I (61,84%) i oceny G (18,71%). Trudność kursu D i wynik SAT S znamy zawsze. Największa tablica to P(G | D, I, M): 3 oceny × 8 konfiguracji rodziców, czyli 24 wpisy i 16 swobodnych parametrów. Każdą z ośmiu konfiguracji reprezentuje przynajmniej jedna pełna rodzina. Dla całkowicie pustej kolumny DiscreteMLE w pgmpy 1.1.2 ustawia wszystkie zliczenia tej kolumny na 1 przed normalizacją, co daje rozkład jednostajny.

Sieć ekspercka z MLE po rodzinach przewiduje G poprawnie w 78,40% przypadków. Model bez krawędzi i reguła większościowa uzyskują po 49,00%. Średni log P po obcięciu od dołu na poziomie 10⁻¹⁰ wynosi −5,3390 dla sieci i −6,7722 dla modelu bez krawędzi. Sieć nadała dwóm ankietom P=0, model bez krawędzi żadnej. Zależności pomagają więc przewidywać ocenę, choć niektóre kombinacje stanów mają zerowe zliczenia.

Wnioskowanie wzdłuż Q → A pokazuje wzrost P(niska frekwencja) z 0,320 do 0,745 po obserwacji niskiej jakości prowadzenia. W drugą stronę niska frekwencja podnosi P(niska jakość) z 0,384 do 0,894. W układzie D → G ← I ocena C podnosi P(trudny kurs) z 0,424 do 0,647. Jeśli dodatkowo znamy wysokie zdolności studenta, prawdopodobieństwo trudnego kursu rośnie do 0,934: wykluczenie jednego wyjaśnienia słabej oceny wzmacnia drugie. Przy znanym M zmienne D i I są d-oddzielone i zmiana trudności nie zmienia rozkładu zdolności. Obserwacja wspólnego skutku G otwiera ścieżkę: dla G=A zmiana D zmienia prawdopodobieństwo wysokich zdolności o 0,144.

[Pełne wyniki 4.1–4.4, statystyki braków, odpowiedzi i przykłady d-separacji](wyniki-k11-4.txt)

## EM dla ustalonej struktury (6.1)

Każdy start losuje dodatnie wartości CPD i normalizuje je oddzielnie dla każdej konfiguracji rodziców. W kroku E dla każdego wiersza enumerujemy wszystkie uzupełnienia braków. Dla uzupełnienia h mnożymy wpisy wszystkich CPD, otrzymując p[h]. Suma tych wartości daje prawdopodobieństwo obserwacji p_r. Do L dodajemy log(p_r), a do zliczeń wkład p[h]/p_r. Identyczne wiersze liczymy raz z ich krotnością. Implementacja najpierw sumuje wagi pełnych konfiguracji, a następnie zbiera je do komórek każdej rodziny. To te same składniki sumy N[x,u] co w pseudokodzie.

Krok M dzieli oczekiwane zliczenia przez ich sumę dla danej konfiguracji rodziców. Przy sumie zero przypisuje wszystkim stanom jednakowe prawdopodobieństwo. Kryterium stopu wynosi |ΔL| < 0,008 dla 8000 ankiet, z limitem 500 aktualizacji. Ostatnie L dotyczy zwracanych CPD.

| Ziarno | Aktualizacje M | Końcowe L | Najmniejszy przyrost L |
|---:|---:|---:|---:|
| 0 | 21 | −36982,3282 | 0,007340 |
| 1 | 23 | −36982,3239 | 0,006141 |
| 2 | 18 | −36982,3370 | 0,007858 |
| 3 | 23 | −36982,3263 | 0,006909 |
| 4 | 21 | −36982,3331 | 0,006872 |

W każdym starcie L rosła. Do dalszych obliczeń wybrano start 1 o najwyższej wiarygodności obserwowanych danych uczących. Dla kontroli uruchomiono biblioteczny DiscreteEM na tym samym grafie i danych. Maksymalna różnica jego CPD względem MLE na pełnych wierszach wyniosła 0,0000000000. W tej wersji pgmpy kolumny całkowicie puste są traktowane jako ukryte, a wiersze z częściowymi brakami są odrzucane. W k11 oznacza to utratę 6512 ankiet.

| Estymacja na grafie eksperta | Testowe L | Wiersze testowe z P=0 | Trafność G | P(I=Intelligent) | P(G=A) |
|---|---:|---:|---:|---:|---:|
| MLE, pełne ankiety | −∞ | 4 | 78,60% | 0,537 | 0,501 |
| MLE, pełna rodzina | −∞ | 2 | 78,40% | 0,552 | 0,485 |
| EM | −10107,35 | 0 | 78,80% | 0,311 | 0,327 |
| Częstości w teście | | | | 0,310 | 0,3235 |

L jest sumą logarytmów bez obcięcia. Jedno niemożliwe zdarzenie wystarcza, by suma wyniosła −∞. MLE po rodzinach wykorzystuje dla każdej tablicy inne podzbiory danych. Dla zmiennej I bez rodziców korzysta wyłącznie z ankiet z podanym I. EM wykorzystuje również ankiety bez I: m.in. obserwowany SAT i ocena różnicują prawdopodobieństwa możliwych uzupełnień. W tym zestawie wyraźnie poprawia to rozkłady brzegowe. Na przykład odpowiedź MAP(G) zmienia się z A w obu modelach MLE na C w EM, a C jest najczęstszą oceną testową. Zbliżone trafności G nie oddają całej różnicy w jakości rozkładów.

[Wszystkie rozkłady brzegowe, częstości testowe i odpowiedzi na 19 zapytań dla każdej metody](wyniki-k11-6.txt)

## Uczenie struktury i wybór modelu (6.2)

HillClimbSearch maksymalizuje dyskretny BIC. Pierwsze dwa przebiegi otrzymują 1488 pełnych rekordów, odpowiednio bez ograniczeń i z wymaganymi krawędziami, zakazami oraz warstwami czasowymi. W trzecim przebiegu używamy EM na grafie eksperta, losujemy po **jednym wspólnym uzupełnieniu** z rozkładu a posteriori dla każdej niepełnej ankiety i przekazujemy wszystkie 8000 rekordów do HillClimbSearch z tą samą wiedzą. Parametry każdego odrębnego grafu szacujemy ponownie na oryginalnych obserwacjach, identyczną procedurą pięciu startów EM.

| Źródło struktury | Swobodne parametry | L trening, obserwacje | L test | Trafność G | BIC na obserwowanym treningu |
|---|---:|---:|---:|---:|---:|
| Ekspert | 38 | −36982,32 | −10107,35 | 78,80% | −37153,08 |
| Pełne, bez wiedzy | 43 | −35999,49 | −9780,22 | 79,05% | −36192,71 |
| Pełne, z wiedzą | 45 | −35970,31 | −9775,78 | 79,55% | −36172,53 |
| Po imputacji, z wiedzą | 45 | −35970,31 | −9775,78 | 79,55% | −36172,53 |

Graf ekspercki ma krawędzie A→L, D→G, G→H, G→L, I→G, I→S, M→G, Q→A. Wariant bez wiedzy odwraca Q→A oraz I→G i dodaje D→A, D→I, D→Q i L→H. Oba warianty z wiedzą zachowują graf eksperta i dodają D→A oraz L→H. Żaden z dwóch nowych, odrębnych grafów nie jest równoważny ekspertowi w sensie Markowa: zmienił się już sam zbiór połączonych par. Samo odwrócenie strzałki może zachować równoważność, jeżeli zachowa szkielet i wszystkie nieosłonięte struktury V. Z danych obserwacyjnych nie wynika więc automatycznie przyczynowy kierunek każdej znalezionej krawędzi.

**Model końcowy** to wspólny wynik dwóch wariantów z wiedzą. Ma najwyższy wynik L_train − ½ k log(8000) po dopasowaniu EM do tych samych obserwacji. To kryterium wyboru policzono na treningu. Test daje o 0,75 punktu procentowego wyższą trafność G niż EM na grafie eksperckim.

Największa zmiana całego rozkładu dotyczy MAP(D,H | Q=Low,S=Bad), TV=0,03811. Najbardziej prawdopodobna para pozostaje ta sama (Hard, No), ale jej prawdopodobieństwo wzrasta z 0,356 do 0,367. Nowe krawędzie tworzą ścieżkę D→A→L→H, a H zależy teraz bezpośrednio także od listu. Spośród zapytań P największe TV ma P(G | D=Hard,I=Intelligent), 0,01107. Zbiór rodziców G jest ten sam, ale ponowne uczenie EM w zmienionym grafie daje inne oczekiwane zliczenia dla ankiet z brakami. Zmiana P(I | H=Yes), TV=0,01045, odpowiada zmianie informacji o zdolnościach niesionej przez ofertę pracy. Ranking wszystkich zapytań i pełne listy krawędzi znajdują się w wynikach 6.2.
