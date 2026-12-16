# SIGK Projekt 4 – Kompresja siatek 3D

## Cel projektu

Stworzenie sieci neuronowej do stratnej kompresji siatek trójkątnych 3D o stałej przepływności na zbiorze ModelNet10_small oraz porównanie jej z decymacją QEM (10% ścian).

## Zbiór danych i przygotowanie siatek

- Dataset: ModelNet10_small - 10 kategorii obiektów po 5 wariantów każda:
  - 40 modeli treningowych,
  - 10 modeli testowych (ostatni model w każdej kategorii).
- Wstępne przetwarzanie (`src/DatasetDecimator.py`, `src/MeshDataset.py`):
  - czyszczenie siatki,
  - normalizacja geometrii do sześcianu `[-1, 1]^3`,
  - referencyjna decymacja (`ratio = 0.10`),
  - augmentacja zbioru treningowego: subdywizja, decymacja, drobne transformacje.

## Architektura rozwiązania

| Komponent                    | Konfiguracja                                                                                                           |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| Wejście                     | Siatka trójkątna o zmiennej liczbie ścian, znormalizowana do `[-1, 1]^3`                                          |
| Graf siatki                  | Węzły = ściany (trójkąty), krawędzie = pary ścian współdzielących krawędź                                  |
| Cechy wejściowe (11D)       | Pole ściany (1), kąty wewnętrzne (3), normalna ściany (3), środek ściany (3), średnia długość krawędzi (1)  |
| Enkoder (`MeshEncoder`)    | 2 bloki *message passing* (`11 → 32 → 64`, `BatchNorm1d`, `ReLU`) w PyTorch + PyG                            |
| Agregacja globalna           | Konkatenacja `global_mean_pool` i `global_max_pool` (`128D`) → MLP → wektor latentny $z \in \mathbb{R}^{64}$ |
| Kwantyzacja (*fixed-rate*) | 8-bitowa kwantyzacja wektora latentnego (`64 B` / siatkę; warianty do testów: 6-bit, 4-bit)                        |
| Dekoder (`SDFDecoder`)     | Warunkowy MLP $f_\theta(z, \mathbf{x}) \to s$ (warstwy ukryte `128`) przewidujący znakowaną odległość SDF     |
| Rekonstrukcja siatki         | Ekstrakcja izopowierzchni $s = 0$ algorytmem **Marching Cubes**                                                |

- Globalny pooling w enkoderze obsługuje dowolną liczbę ścian wejściowych, a warunkowy dekoder SDF potrafi odtwarzać zróżnicowane topologie 10 kategorii z ModelNet10.
- Podczas treningu kwantyzacja jest symulowana szumem jednostajnym, a przy inferencji stosowane jest zaokrąglanie i przycinanie.

## Strategia treningu

1. Etap 1 (bez kwantyzacji): weryfikacja rekonstrukcji siatek treningowych i generalizacji na zbiorze walidacyjnym.
2. Etap 2 (Quantization-Aware Training): włączenie kwantyzacji 8-bitowej, a następnie eksperymenty z 6-bit / 4-bit i wariantami wymiaru latentnego (`32 / 64 / 128`).
3. Funkcja straty:

   $$
   \mathcal{L} = \lambda_{\mathrm{SDF}}\mathcal{L}_{\mathrm{SDF}} + \lambda_{\mathrm{surface}}\mathcal{L}_{\mathrm{surface}} + \lambda_{\mathrm{normal}}\mathcal{L}_{\mathrm{normal}} + \lambda_{\mathrm{eik}}\mathcal{L}_{\mathrm{eik}} + \beta\mathcal{L}_{\mathrm{rate}}
   $$

   (wprowadzana stopniowo: bazowo strata SDF i powierzchniowa, następnie składowa normalnych, regularyzacja Eikonala i człon przepływności).

## Ewaluacja i wizualizacja

Dla każdej z 10 siatek testowych porównujemy względem znormalizowanego oryginału:

1. siatkę po `decimate_mesh`,
2. siatkę zakodowaną i zrekonstruowaną przez sieć.

Metryki oceny:

- Stopień kompresji - stosunek rozmiaru pliku oryginalnego do skompresowanej siatki wynikowej,
- Odległość Chamfera,
- Kątowe RMSE - błąd orientacji normalnych,
- Wizualizacja 3D.

## Plan implementacji

1. Przygotowanie datasetu i podziału oraz ekstrakcji grafu ścian.
2. Implementacja enkodera grafowego oraz dekodera SDF + ekstrakcja siatki przez Marching Cubes.
3. Pętla treningowa z zapisem checkpointów i walidacją bez kwantyzacji.
4. Dodanie kwantyzacji stałobitowej (8-bit / 6-bit / 4-bit) i zapisu skompresowanego strumienia bajtów.
5. Moduł ewaluacji (stopień kompresji, Chamfer, kątowe RMSE), tabela wyników oraz wizualizacje do dokumentacji końcowej.
