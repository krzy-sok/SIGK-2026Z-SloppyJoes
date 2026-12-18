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

## Wartości funkcji starty
![dresser](./out_images/loss_curves_lat64_fp32.png)


## Ocena Rozwiązania
| Mesh | Metoda  | Kątowe RMSE | Chamfer | Stopień kompresji |
|------|---------|-------------|---------|-------------------|
desk_0255  | decymacja (0.1)     |      {'mean_angle_deg': 67.04830120533711, 'max_angle_deg': 180.0, 'rmse_angle_deg': 103.19912870811874}   |            0.11220303922891617     |       1.53508
desk_0255  |       model (rozdzielczość 64) |  {'mean_angle_deg': 114.48472167342068, 'max_angle_deg': 179.8072129545614, 'rmse_angle_deg': 128.42678501386095} |  0.28318238258361816    |        0.00380988
desk_0255 |  surowa reprezentacja SDF | - | - | 22.7287
chair_0984 | decymacja (0.1) |    {'mean_angle_deg': 9.918253355808012, 'max_angle_deg': 180.0, 'rmse_angle_deg': 27.938366055586798}| 0.02907394804060459|     1.23623
chair_0984 | model (rozdzielczość 64) |  {'mean_angle_deg': 84.85231890410533, 'max_angle_deg': 179.23485886003374, 'rmse_angle_deg': 98.6319313706334} |   0.3204852342605591|      0.00731338
chair_0984 | surowa reprezentacja SDF |  - | - | 36.186
dresser_0278  | decymacja (0.1)|    {'mean_angle_deg': 15.604349687619816, 'max_angle_deg': 180.0, 'rmse_angle_deg': 51.44078249334299}| 0.06694629788398743 |     6.46278
dresser_0278   |   model (rozdzielczość 64) | {'mean_angle_deg': 85.20971392557004, 'max_angle_deg': 179.65316888420082, 'rmse_angle_deg': 106.6499636976127}  | 0.120746910572052|0.284239
dresser_0278   |   surowa reprezentacja SDF |  -| -|      2366.28
bathtub_0154   |   decymacja (0.1) |    {'mean_angle_deg': 37.03404422903367, 'max_angle_deg': 180.0, 'rmse_angle_deg': 59.24515589262813}|  0.10628916323184967|     2.15302
bathtub_0154   |   model (rozdzielczość 64) | {'mean_angle_deg': 91.40977124398268, 'max_angle_deg': 179.2897406939401, 'rmse_angle_deg': 102.95270005619749} |  0.2884644567966461|      0.00915093
bathtub_0154   |   surowa reprezentacja SDF |  -| -| 61.9535
table_0490 | decymacja (0.1)|    {'mean_angle_deg': 87.27814446384579, 'max_angle_deg': 180.0, 'rmse_angle_deg': 109.05986402756253}| 0.606426477432251|1.74698
table_0490 | model (rozdzielczość 64) | {'mean_angle_deg': 89.3783328282588, 'max_angle_deg': 179.76698362886225, 'rmse_angle_deg': 107.16442962333294} |  0.46830058097839355|     0.0117566
table_0490 | surowa reprezentacja SDF |  -| -| 73.969
sofa_0778 |  decymacja (0.1) |    {'mean_angle_deg': 69.95183825868534, 'max_angle_deg': 179.99170133657668, 'rmse_angle_deg': 97.76051474211727}  | 0.09016333520412445|     9.44826
sofa_0778 |  model (rozdzielczość 64) | {'mean_angle_deg': 73.53182251014216, 'max_angle_deg': 179.8738492818759, 'rmse_angle_deg': 91.92733488626303} |   0.1251400262117386|      0.159163
sofa_0778 |  surowa reprezentacja SDF |  -| -|546.388
bed_0610 |   decymacja (0.1)|    {'mean_angle_deg': 20.143587681421597, 'max_angle_deg': 180.0, 'rmse_angle_deg': 49.02544510455307} | 0.042747169733047485 |    5.39821
bed_0610 |   model (rozdzielczość 64) | {'mean_angle_deg': 101.48642500949688, 'max_angle_deg': 179.7246524138998, 'rmse_angle_deg': 119.84683129017473} | 0.161039799451828 | 0.131482
bed_0610 | surowa reprezentacja SDF |  -| -|475.628
monitor_0557   |   decymacja (0.1) |    {'mean_angle_deg': 39.310208759859016, 'max_angle_deg': 179.99878902448276, 'rmse_angle_deg': 69.46063563469943} | 0.08461223542690277|     7.56126
monitor_0557   |   model (rozdzielczość 64) | {'mean_angle_deg': 71.90470676951685, 'max_angle_deg': 179.80846162585135, 'rmse_angle_deg': 85.14890533898017} |  0.3308200240135193|      0.0112474
monitor_0557   |   surowa reprezentacja SDF |  -| -| 88.9767
night_stand_0276 |  decymacja (0.1) |    {'mean_angle_deg': 7.188560974424847, 'max_angle_deg': 179.54325779935712, 'rmse_angle_deg': 25.696096613022316} | 0.04561391472816467|     9.50571
night_stand_0276 | model (rozdzielczość 64) | {'mean_angle_deg': 61.717192718103426, 'max_angle_deg': 179.83512789399234, 'rmse_angle_deg': 84.8652217183018} |  0.23148873448371887|     0.0684376
night_stand_0276 | surowa reprezentacja SDF |  -| -|593.628
toilet_0393 | decymacja (0.1) |    {'mean_angle_deg': 45.99083034667005, 'max_angle_deg': 180.0, 'rmse_angle_deg': 66.72657183395206}|  0.15529492497444153|     5.98958
toilet_0393 | model (rozdzielczość 64) | {'mean_angle_deg': 79.31471279682226, 'max_angle_deg': 179.28479616957725, 'rmse_angle_deg': 95.0867340170183}  |  0.25666409730911255|     0.00425954
toilet_0393 | surowa reprezentacja SDF |  - | - | 44.5736

## Wizualizacja 

![skibidi](./output/comparisontoilet_0393.png)
![dresser](./output/comparisondresser_0278.png)

## Wnioski

Przedstawiony autoenkoder nie potrafi nauczyć się odwzorowania kształtów.
Wykres funkcji straty wskazuje na niestabilność treningu, szczególnie w przypadku Surface-zero-level loss na danych walidacyjnych. 
Funkcja starty na danych walidacyjnych jest wyraźnie wyższa w stosunku do danych treningowych a testy pokazują zniekształcone meshe. 
Te objawy wskazują silny bias.

Problemy moga wynikać z niepoprawnego modelu, augmentacji, funkcji starty albo zbyt ograniczonego zbioru danych.
Można by dojść do konkretnej przyczyny przez sprawdzanie wyników z modyfikacjami w procesie uczenia: eliminacja augmentacji, stworzenie prostszego modelu, zmiana datasetu.  