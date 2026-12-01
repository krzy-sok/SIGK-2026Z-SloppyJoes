# SIGK Projekt 3 - Rendering

## Setup i przygotowanie danych

Współrzędne kamery zostały zmienione na `(0, 0, 0)`, żeby pozostałe współrzędne sceny były podawane względem niej.

Zbiór danych to 3000 obrazów `128 × 128` wygenerowanych przez dostarczony renderer OpenGL:
- 2200 obrazów treningowych + 200 walidacyjnych,
- 600 obrazów testowych.

Generacja sceny:
- odległość kuli od kamery ani od źródła światła nie może być mniejsza od jej promienia, żeby wykluczyć losowanie kuli na nie nachodzącej
- współrzędne kuli są przycinane do zakresu widzenia kamery,
- kolor `material_diffuse` jest normalizowany przed wysłaniem do shadera,
- wszystkie 10 parametrów sceny zapisywane są w nazwie pliku.

## Architektura i trening

Korzystamy z sieci cGAN z jawną reprezentacją cech fizycznych wejścia:
- Parametry cGAN: rzut perspektywiczny środka i pozornego promienia kuli na ekran, znormalizowana odległość obiektu, relatywne wektory jednostkowe kierunku światła i obserwatora, odwrotność odległości światła, znormalizowany kolor rozproszenia,  `shininess`.
- Generator `PhongGenerator`: U-Net z wejściem CoordConv (pozycje pikseli w przestrzeni) oraz modulacją FiLM (cechy wyglądu) w każdym bloku rezydualnym na podstawie cech sceny i szumu.
- Dyskryminator `PatchGANDiscriminator`: warunkowy PatchGAN (lepiej działa w przypadku czarne tło - mała kula, bo podaje wyniki w bloczkach 8x8 pikseli).
- Funkcja straty: Hinge GAN Loss + globalne L1 + foreground L1 na masce kuli rozszerzonej o 1 px (żeby małe kule też miały dobry gradient).
- Trening: 80 epok, optymalizator Adam.
- Połączenie z rendererem: okno `moderngl_window` renderuje naraz referencję OpenGL i obraz generowany przez cGAN dla tych samych parametrów sceny.

## Uruchomienie

### Generacja 3000 obrazów 128x128
```
uv run python generate_phong.py
```

### Trening modelu cGAN
```
uv run python main.py --train --epochs 80
```

### Ewaluacja na zbiorze testowym
```
uv run python main.py --eval
```

### Interaktywny renderer: Phong vs cGAN
```bash
# SPACE: losuj scenę 
# R: animacja światła 
# WASD: światło 
# strzałki: kula 
# C: kolor 
# P: zrzut
uv run python main.py --render
```

## Wyniki

### Metryki

| Metoda | ꟻLIP | LPIPS | SSIM | Hausdorff (Canny) |
|---|---:|---:|---:|---:|
| `neural_renderer` | 0.0034 | 0.0044 | 0.9981 | 2.9453 |

Inne statystyki: `FLIP std = 0.0050`, `LPIPS std = 0.0104`, `SSIM std = 0.0037`, `Hausdorff median = 1.71 px`, `Hausdorff std = 7.98 px`, 1 przypadek pustej mapy krawędzi Canny'ego.

### Funkcje straty

![Krzywe strat treningowych i walidacyjnych](./out_images/loss_curves.png)

### Wizualizacja

![Porównanie na próbkach testowych](./out_images/comparison_grid.png)

Przypadki ze zbioru testowego według metryki ꟻLIP; Najlepsze na górze, medianowe na środku i najtrudniejsze na dole.

![Najlepsze, medianowe i najgorsze próbki testowe](./out_images/best_median_worst.png)

Okno renderera: OpenGL Phong po lewej, cGAN po prawej.

![Podgląd renderera OpenGL vs cGAN](./out_images/neural_renderer_preview.png)

## Wnioski

Nie wszystkie metryki dobrze oddają jakość generowanych obrazów.

- SSIM = `0.9981` jest zawyżane przez czarne tło. Kula często zajmuje tylko kilka procent kadru, przez co SSIM dochodzi do `0.9999`.
- Odległość Hausdorffa po detektorze Canny'ego = `2.95 px` jest wrażliwa na pojedyncze piksele, bo mierzy maksymalną odległość między zbiorami krawędzi (wysokie odchylenie std = `7.98 px`). Na ciemnej stronie kuli gradient jasności jest bliski progów Canny'ego. Przez to, jeśli detektor pominie krótki fragment krawędzi na jednym z obrazów, to metryka może skoczyć z ok. `1–3 px` do ponad `20 px`, nawet jeśli nie widać różnicy gołym okiem. Jednocześnie, metryka ignoruje poprawność barwy i rozbłysku specular wewnątrz obiektu, bo patrzy tylko na jasność.
- ꟻLIP = `0.0034` i LPIPS = `0.0044` najlepiej pokazują jakość percepcyjną. ꟻLIP dobrze pokazuje drobne przesunięcia krawędzi, kształt rozbłysku specular i przejścia cienia, a LPIPS karze rozmycia i artefakty strukturalne. Przy uśrednianiu po całym kadrze obie metryki dają jednak niższe wartości dla małych obiektów (dużo tła w obrazie). Dobrym pomysłem jest więc zestawienie ꟻLIP + LPIPS i popatrzenie na mapy błędów.
