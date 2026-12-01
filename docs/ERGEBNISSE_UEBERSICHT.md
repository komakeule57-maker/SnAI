# Ergebnisse: Übersicht der belegten Kernbefunde

> Stand: 2026-12-01. Die Zahlen gelten jeweils zum Datum ihrer Messreihe.

Wie gemessen wird, steht in [METHODIK.md](METHODIK.md). Jede Zeile nennt die Messbuch-Kennung der Reihe. † heißt: Das Kriterium wurde im Messbuch nachgetragen (es lag laut
Datei vor dem Lauf vor, wurde aber erst danach ins Messbuch übernommen). ‡ heißt: Das Kriterium wurde nach ersten
Vorab-Werten, aber vor dem Hauptlauf geändert.
„INT8“ heißt hier: Training komplett in 8-Bit-Ganzzahlen (`SNAI_INT8_FULL=1`), nicht nachträgliche Quantisierung.

## 1. INT8 lernt so gut wie Gleitkomma

| Befund | Aufbau | Saaten | Urteil | Kennung |
|---|---|---|---|---|
| Eine Zellwelt-Physik (Bild t → Bild t+1) wird in INT8 (gebunden) und FP32 (ungebunden) gleichermaßen gelernt; Kriterium: in ≥ 90 % der Fälle das ganze Bild exakt | Breite 32, 4 Schichten, zwei Welten (v1, v2) | 6 je Zelle (mit Vorreihe) | INT8 6/6 und FP32 6/6 in beiden Welten, zwei Läufe nur knapp an der Schwelle; Rot-Probe 0,0 % | `snai-evo/wdh4` (+ `snai-evo/tief4`) |
| INT8-Engine gegen PyTorch FP32, gleiche Startgewichte, Daten und Reihenfolge, auf Kindergeschichten | Breite 96, 2 Schichten, ~0,37 Mio. Parameter | 3 Paare | **Gleichstand** (PyTorch +0,55 % schlechter; SnAI in 3/3 Paaren knapp vorn; 25.000 Schritte) | `snai/geschichten-pytorch` † |
| Dasselbe auf der Zellwelt bei Breite 128 | Breite 128, 2 Schichten | 3 je Seite | **Gleichauf**, keine Rangtrennung (INT8 97,7 / 87,6 / 98,4; PyTorch 95,1 / 97,7 / 91,8 % ganzes Bild richtig; gelernt INT8 2/3, PyTorch 3/3); Unterschiede unter ~5 Punkten schließt die Messung nicht aus | `snai-evo/pytorch-gegenprobe128` ‡ |
| Mit diesem Rezept (LR 1e-4, 24.000 Fenster) lernen weder SnAI-INT8 noch PyTorch FP32 das Kopieren, bei keinem Abstand: das Scheitern liegt am Rezept, nicht an INT8 | 128/2/2, ctx 1024 | 3 × 2 Arme | **Kein Engine-Unterschied** (beide 0/6) | `snai/kopier-torch-v4` |

## 2. Was ein Mini-Modell kann

| Befund | Aufbau | Saaten | Urteil | Kennung |
|---|---|---|---|---|
| Ein INT8-Modell mit ~0,37 Mio. Parametern schreibt deutsche Kindergeschichten in Satzform, ohne wörtliche Kopien aus dem Training; inhaltlicher Zusammenhang nur stellenweise | 96×2, Wortschatz 1.500 Wörter | 3 | 98–100 % bestehen den Grundfilter (Satzzahl, Zeichen, Silbenpaare), 0 wörtliche Kopien, Held-out unter Trigramm | `snai/geschichten-tiefe` †, `snai/geschichten-d96-probe` † (Einzellauf) |
| 4 statt 2 Schichten bringen dabei kaum etwas (Tiefe und Parameterzahl ändern sich gemeinsam) | 96×4 gegen 96×2 | 3 | Gleichstand (−1,3 %) | `snai/geschichten-tiefe` † |

## 3. Modelle stapeln statt am Stück trainieren

| Befund | Aufbau | Saaten | Urteil | Kennung |
|---|---|---|---|---|
| Fertige Schichten fremder Modelle lassen sich **nicht** ohne Nachtraining zusammenstecken | 512×4 | 6 Paare | verfehlt | `snai/lego-stecken` |
| Mit einer gelernten Naht tragen zusammengesetzte Modellhälften ohne messbaren Verlust gegenüber dem ganzen Modell (Schwelle Q ≤ 1,07); eine Selbstnaht mit denselben Zusatzdaten ist 1–2 % besser | 512×4, Schnitt nach Schicht 2 | 3 Paare | erfüllt (Q 1,000–1,007); trainierte fremde Oberteile sind 36–38 % besser als untrainierte | `snai/multistack-naht-512` (+ `-gegenprobe`) |
| **Früh** stapeln (2 → 8 Schichten) holt den – hier kleinen, 5–6 % betragenden – Tiefengewinn ganz; **spät** stapeln mit kurzem Nachtraining holt nichts. Weniger Rechenaufwand folgt rechnerisch, gemessen ist er nicht | Breite 64 | 3 | teilweise: früh 3/3 „holt“, spät 3/3 „holt nicht“ | `snai/multistack-stapel-64` |

## 4. Hardware

| Befund | Aufbau | Urteil | Kennung |
|---|---|---|---|
| Ein Modell der Breite 4096 (2 Schichten) läuft im Training auf einer RTX 3050 (6 GB): max. 5,0 GB Karte, 7,6 GB RAM; Lerngüte damit nicht gemessen | d4096, ctx 1024 | machbar | `snai/multistack-4096-machbar` |
| SnAI braucht weniger RAM als PyTorch, aber nur durch den kleineren festen Sockel; je Parameter brauchen beide ~26 Byte (Richtwert aus zwei Größen, Stand Oktober) | 96×2 und 512×4 | −77 % bzw. −36 % | `snai/knirps-ram` † |

## Grenzen (Stand der jeweiligen Messung)

- **Tempo:** Im Vergleich vom Oktober war SnAI je Schritt 4–6× langsamer als PyTorch (`snai/geschichten-pytorch`,
  Knirps auf der CPU). Seitdem wurde vor allem der Kartenpfad optimiert: Bei Breite 2048, 2 Schichten, ctx 1024 auf
  der RTX 3050 stieg der Durchsatz an einem Tag von 194 auf 1.594 Zeichen/s (rund 8×), jede Stufe bitgleich zum
  vorherigen Rechenweg (`snai/multistack-durchsatz-ctx` → `snai/multistack-resident-bw`; die beiden Endwerte sind
  verschieden ermittelt: Mittel über Schritte 20–150 gegen Median über 30 Schritte). Der residente Pfad ist seit dem
  12.11. im Projekt übernommen (`snai/gpu-port-hauptbaum`, wirkt ab Breite 1024, ohne LoRA). Ein neuer Tempovergleich
  mit PyTorch steht aus; ein neuer Gütevergleich (`snai/torchref-512`) ergab keine Aussage, PyTorch war in keiner Saat
  besser.
- **Lange Läufe:** Im alten INT8-Pfad trat in einem Schachlauf (Breite 96) nach mehreren 100.000 Schritten ein
  Formkollaps auf, abhängig von Schrittzahl und Wiederholung, nicht von der Materialmenge
  (`snai/schach-kollaps-trennung` †). Ursache war die Rundungs-Ratsche im 8-Bit-Adam; mit zufälligem Runden beider
  Adam-Momente blieb derselbe Lauf über ~750.000 Schritte formtreu, in allen drei Saaten (`snai/merkmal-sr-lang` †,
  nur dieses Rezept geprüft). Lange INT8-Läufe anderer Geometrie werden weiter nur mit eigener Formmessung zitiert.
- **Tiefe:** Auf Zeichen-Text brachte mehr Tiefe bisher bei keiner geprüften Breite (32–2048) einen Gewinn im Text-Loss
  über der 10-%-Schwelle. Viele
  Stapel-Ergebnisse können deshalb nur „schadet nicht“ sagen.
- **Größe:** Alle Lernbefunde stammen von Modellen bis rund 0,1 Mrd. Parameter und je Befund einem Korpus. Was davon bei großen Modellen gilt, ist offen.
- **Getrennt trainierte Blöcke** (echtes Lego-Prinzip) sind noch nicht gemessen.

## Historische Dokumente

[INT8_FORK_ERGEBNISSE.md](INT8_FORK_ERGEBNISSE.md) beschreibt einen Lauf vom August 2026, der noch mit einem
inzwischen behobenen Clipping-Fehler trainiert wurde. Er ist als historischer Stand zu lesen, nicht als aktuelles Ergebnis.
