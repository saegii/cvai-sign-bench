# Aufgabenstellung: SignBench – Robustheits-Benchmark für Verkehrsschild-Klassifikation

## 1. Rahmenbedingungen

| Merkmal | Details |
| :--- | :--- |
| **Modul** | Computer Vision & AI (CVAI), 6 ECTS – HSLU (HS26) |
| **Projekttyp** | CVAI Homework (Kleinprojekt) |
| **Geschätzter Aufwand** | ca. 18–25 Stunden |
| **Bearbeitungszeitraum** | SeWo 8 (06.11.2026) bis SeWo 14 (17./18.12.2026) |
| **Datensatz** | [GTSRB – German Traffic Sign Recognition Benchmark (Kaggle)](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign) |
| **Abgabe & Abschluss** | Abschlusspräsentation in der letzten CVAI-Vorlesung (SeWo 14) und Upload der Präsentation auf ILIAS |

---

## 2. Zielsetzung & Fragestellung

Im Rahmen dieses Homework-Projekts wird ein strukturierter **Robustheits-Benchmark (`SignBench`)** für die Klassifikation deutscher Verkehrszeichen aufgebaut. Dabei treten drei zentrale Paradigmen der Computer Vision direkt gegeneinander an:

1. **Klassische Computer Vision:** SIFT-Deskriptoren + Bag of Visual Words (BoVW) + SVM
2. **Convolutional Neural Network (CNN)**
3. **Vortrainierter Vision Transformer (ViT)**

Neben der reinen Klassifikationsgenauigkeit auf sauberen Bildern steht die **Störanfälligkeit** im Fokus: Es wird systematisch gemessen, wie stark die Accuracy der einzelnen Modelle bei zunehmenden realistischen Bildstörungen (z. B. Rauschen, Unschärfe, schlechte Belichtung, Kompression oder Verdeckung) einbricht – und inwiefern klassische Vorverarbeitungsverfahren sowie Data Augmentation diesen Einbruch abmildern können.

### Leitfrage & Hypothese
> **Leitfrage:** *Welcher Klassifikator – klassisch (SIFT + SVM), CNN oder Vision Transformer – bleibt bei gestörten Bildern am robustesten?*
>
> **Hypothese:** In Anlehnung an Geirhos et al. (2018) stützen sich CNNs stark auf lokale **Texturen**, während Vision Transformer globalere **Forminformationen** erfassen. Entsprechend wird erwartet, dass texturzerstörende Störungen (Rauschen, Blur) CNNs stärker beeinträchtigen als lokale formbezogene Verdeckungen (Sticker) – und stärker als den vortrainierten ViT.

---

## 3. Bezug zu den CVAI-Vorlesungsinhalten

Das Projekt verknüpft gezielt Methoden aus den ersten sechs Semesterwochen des Moduls (gemäss `CVAI_Agenda_2026HS_v3.pdf`):

| Semesterwoche | Vorlesungsthema | Einsatz im Projekt |
| :--- | :--- | :--- |
| **SeWo 1** | Digital Photography, Grauwert-Operationen | Helligkeits-/Gamma-Störungen (Nachtsimulation) |
| **SeWo 2** | Kontrasterhöhung, Glättung, Entfernen von Rauschen, Farbe | Rausch- & Kontraststörungen sowie Gegenmassnahmen (Medianfilter, Gaussfilter, Histogrammausgleich) |
| **SeWo 3** | Kompression, Lineare Filter, Faltung | JPEG-Kompressionsartefakte, Gaussian Blur & Motion Blur |
| **SeWo 4** | Kanten-/Liniendetektion, Deskriptoren, SIFT | Merkmalsextraktion (Dense SIFT) für das klassische Modell |
| **SeWo 5** | Classical Image Classification (Features, SVM) & Deep Learning / Conv Nets | BoVW + SVM-Pipeline sowie CNN-Klassifikator |
| **SeWo 6** | Transformer Networks, Attention, Visual Transformer | Fine-Tuning eines vortrainierten ViT & Analyse der Attention Maps |

---

## 4. Aufgabenbeschreibung & Arbeitspakete

### AP 1: Datensatz & Datenaufbereitung
- Aufbau eines handlichen, repräsentativen Subsets aus dem **GTSRB-Datensatz** mit **8 Verkehrsschild-Klassen** (`ClassId`):
  - Geschwindigkeitsbegrenzungen: `Tempo 30` (1), `Tempo 50` (2), `Tempo 70` (4), `Tempo 80` (5)
  - Form- und Vorfahrtszeichen: `Vorfahrtsstrasse` (12), `Vorfahrt gewähren` (13), `Stop` (14), `Fahrverbot` (15)
- Einheitliche Skalierung aller Bilder auf **64×64 Pixel** (RGB).
- **Sauberer Daten-Split ohne Data Leakage:** Da GTSRB Bildsequenzen (Tracks) desselben physischen Schildes enthält, muss die Aufteilung in Trainings- und Validierungsdaten zwingend **pro Track** erfolgen (nicht bildweise), damit keine Fast-Duplikate in das Validierungsset gelangen. Evaluation erfolgt abschliessend auf dem offiziellen GTSRB-Testset.

### AP 2: Implementierung & Training der Modelle (Baseline auf sauberen Daten)
Vergleich dreier Modellfamilien auf identischen Daten-Splits:
- **Modell A – Klassische Pipeline:** Dense SIFT-Deskriptoren → Bag of Visual Words (BoVW mittels *k*-Means-Codebook) → Support Vector Machine (SVM).
- **Modell B – CNN:** Kompaktes CNN *from scratch* auf den GTSRB-Trainingsdaten trainiert.
  - *Optional:* Vortrainiertes `ResNet18` (Fine-Tuning) als Vergleich zu einem tiefen vortrainierten CNN.
- **Modell C – Vision Transformer:** Vortrainierter ViT, angepasst und *fine-tuned* auf die 8 Zielklassen.
  - *Optional:* ViT *from scratch* als Kontrollversuch, um zu zeigen, dass Transformer ohne Vortraining bei kleiner Datenmenge aufgrund des geringeren Inductive Bias schwach abschneiden.

Alle Modelle werden zunächst auf den ungestörten Testdaten evaluiert (Baseline-Accuracy und Konfusionsmatrizen).

### AP 3: Robustheits-Benchmark (Bildstörungen)
Systematische Evaluation aller trainierten Modelle unter kontrollierten Bildstörungen auf dem Testset:
- Implementierung von **8 Störungstypen** mit jeweils **5 ansteigenden Schweregraden (Severities 1–5)**:
  1. **Gaussian Noise** (Sensorrauschen)
  2. **Salt & Pepper Noise** (Impulsrauschen)
  3. **Gaussian Blur** (Defokus / Glättung)
  4. **Motion Blur** (Bewegungsunschärfe)
  5. **Kontrastreduktion** (flaues Bild / Nebel)
  6. **Nacht / schlechte Belichtung** (Gamma-Abdunklung)
  7. **JPEG-Kompression** (Kompressionsartefakte)
  8. **Sticker / partielle Verdeckung** (lokale Okklusion auf dem Schild)
- **Auswertung:**
  - Erstellung klarer **Accuracy-vs.-Severity-Messkurven** pro Störung und Modell.
  - Berechnung aggregierter Robustheitskennzahlen (z. B. mittlere Accuracy über alle Störungen / relativer Einbruch gegenüber der Clean-Baseline).
  - **Textur- vs. Form-Analyse:** Direkter Vergleich des Genauigkeitseinbruchs unter texturzerstörenden Störungen (Blur/Rauschen) gegenüber formbezogener Verdeckung (Sticker) zur Prüfung der Leit-Hypothese.

### AP 4: Gegenmassnahmen & Vorher-Nachher-Vergleich
Untersuchung zweier komplementärer Ansätze zur Steigerung der Robustheit:
1. **Klassische Bildvorverarbeitung (SeWo 2, Testzeit):**
   - Medianfilter gegen *Salt & Pepper Noise*
   - Gaussfilter gegen *Gaussian Noise*
   - Histogrammausgleich (Histogram Equalization / CLAHE) gegen *Nacht* und *niedrigen Kontrast*
2. **Trainingsseitige Robustheit (Data Augmentation):**
   - Nachtraining der Modelle mit gezielter Data Augmentation (**strikt nur auf den Trainingsdaten**, um Data Leakage auszuschliessen).
- **Auswertung:** Direkte **Vorher-Nachher-Messkurven**, die den Effekt der Vorverarbeitung und der Augmentation quantitativ sichtbar machen (inkl. möglicher Trade-offs auf sauberen Bildern).

### AP 5: Fehler- & Modellanalyse («Where does the model look?»)
Qualitative Ergänzung der quantitativen Messkurven anhand ausgewählter Beispiele (sauberes vs. gestörtes Bild):
- **Modell A:** Visualisierung detektierter SIFT-Keypoints auf sauberen und gestörten Bildern.
- **Modell C:** Visualisierung der ViT Attention Maps.
- **Modell B *(optional / über die Vorlesung hinaus)*:** Grad-CAM-Heatmaps für das CNN.

---

## 5. Erwartete Ergebnisse & Deliverables

1. **Reproduzierbare Codebasis & Notebooks** (Datenaufbereitung, Training, Benchmark-Evaluation, Visualisierungen).
2. **Benchmark-Ergebnisse & Plots:**
   - Baseline-Vergleich (Accuracy & Konfusionsmatrizen auf sauberen Daten)
   - Degradationskurven (Accuracy über 5 Schweregrade pro Störung und Modell)
   - Vorher-Nachher-Kurven für Vorverarbeitung und Data Augmentation
   - Gegenüberstellung Textur- vs. Form-Robustheit sowie qualitative Visualisierungen (Keypoints / Attention / optional Grad-CAM)
3. **Abschlusspräsentation (SeWo 14):** Präsentation der Fragestellung, Methodik, zentralen Messkurven und Erkenntnisse in der letzten Vorlesung sowie Upload der Folien auf ILIAS.

---

## 6. Zeitplan & Meilensteine (Aufwand: ca. 18–25 h)

Abgestimmt auf die CVAI-Agenda (HS26) und die Homework-Vorgaben:

| Zeitraum | Meilenstein / Aktivitäten | Richtaufwand |
| :--- | :--- | :--- |
| **SeWo 8–9** (ab 06.11.) | Thema fixieren, **Coach-Meeting 1** (Besprechung Aufgabenstellung & Scope), AP 1 (Datensatz, Track-Split, explorative Analyse) | ca. 3–4 h |
| **SeWo 10** (ab 19.11.) | AP 2: Implementierung & Baseline-Training (SIFT+BoVW+SVM, CNN, pretrained ViT) | ca. 5–7 h |
| **SeWo 11** (ab 26.11.) | AP 3: Störungspipeline (8 Corruptions × 5 Severities), erste Benchmark-Kurven, **Coach-Meeting 2** (Zwischenstand & Diskussion erster Resultate) | ca. 4–5 h |
| **SeWo 12** (ab 03.12.) | AP 4 & AP 5: Gegenmassnahmen (Filter & Augmentation), Vorher-Nachher-Kurven, qualitative Modellanalyse | ca. 4–5 h |
| **SeWo 13–14** (bis 17.12.) | Aufbereitung der Plots, Erstellung & Probe der Abschlusspräsentation, Upload auf ILIAS, Präsentation (SeWo 14) | ca. 2–4 h |
