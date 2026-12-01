# Methodik: Wie in SnAI gemessen wird

> Stand: 2026-12-01.

SnAI ist ein Hobbyprojekt auf Heimrechnern. Gerade deshalb muss jede Zahl begründen können, warum man ihr trauen darf.
Diese Seite beschreibt, wie gemessen wird; welche Ergebnisse dabei herausgekommen sind, steht in
[ERGEBNISSE_UEBERSICHT.md](ERGEBNISSE_UEBERSICHT.md).

## Warum es diese Regeln gibt

Im Oktober 2026 wurden 14 frühe Aussagen des Projekts nachgeprüft. 13 davon hielten nicht. Typische Ursachen: Das
Erfolgsmaß wurde erst nach dem Ergebnis gewählt, eine Messung zeigte gar nicht, was sie zeigen sollte, oder ein
Einzellauf wurde für ein Muster gehalten. Seitdem gelten die folgenden Regeln für jede Messreihe.

## Der Kern (gilt immer)

1. **Kriterium vorher.** Was „besser“, „gelernt“ oder „Gleichstand“ heißt, steht schriftlich fest, bevor der erste
   Messwert gelesen wird. Die Kriteriendatei wird mit Prüfsumme (md5) festgehalten; spätere Fassungen bekommen eine
   neue Prüfsumme und werden als Änderung vermerkt.
2. **Rot-Probe.** Jede Messung wird einmal mit einem absichtlich eingebauten Fehler geprüft (z. B. gemischte Fenster,
   vertauschte Gewichte, falsche Datei). Schlägt sie dabei nicht an, ist die Messung ungültig.
3. **Mehrere Saaten.** In der Regel drei Zufallsstarts je Arm. Ein Urteil gilt nur, wenn alle Saaten dasselbe sagen;
   sonst heißt es „saatabhängig“.
4. **Unter 10 % ist Gleichstand.** Kleinere Unterschiede werden nicht als Sieg gewertet. Gleichstand ist ein
   vollwertiges Ergebnis.
5. **Befund und Deutung getrennt.** Die Zahl ist der Befund. Eine Erklärung dazu bleibt eine Vermutung, bis ein eigener
   Versuch sie bestätigt, und wird im Text als „Deutung, nicht gemessen“ gekennzeichnet.

## Weitere Sicherungen (je nach Reihe)

- **„Nicht gelernt“ immer mit Budget und Rezept.** „Klappt nicht“ heißt nur „nicht in N Schritten mit diesem Rezept“.
- **Fehlerkanal vor dem Urteil.** Trainings- und Messprotokolle werden auf Fehler, NaN und Warnungen gelesen, bevor
  irgendein Urteil gelesen wird.
- **Gegenprobe mit Standard-Framework.** Zentrale Aussagen werden mit einem PyTorch-Nachbau (float32) geprüft: gleiche
  Bauart, gleiche Startgewichte, gleiche Daten in gleicher Reihenfolge. Vorher wird der Nachbau geeicht (Logits bis auf
  Rundung gleich) und einer Rot-Probe unterzogen. Vollständig im Messbuch belegt ist das bisher für
  `snai-evo/pytorch-gegenprobe128`; bei `snai/geschichten-pytorch` ist die Eichung belegt, die Rot-Probe des Nachbaus
  nicht; bei `snai/kopier-torch-v4` stehen beide nicht im Messbuch.
- **Bitgleichheit bei Code-Änderungen.** Optimierungen der Engine müssen bei gleichem Eingang dieselbe Prüfsumme
  liefern wie vorher, sonst werden sie nicht übernommen.
- **Trockenlauf.** Bevor ein Kriterium festgeschrieben wird, läuft die Auswertung ohne Messung über alle geplanten
  Stände und meldet, wo eine Urteilsgröße undefiniert ist.
- **Zweitmeinungen.** Kriterien werden vor dem Start von unabhängigen Prüfern (andere KI-Modelle, separater
  Prüfer-Agent) gelesen; Einwände werden einzeln gegen Code und Daten geprüft und mit Begründung angenommen oder
  verworfen.
- **Grenzen offen benennen.** Jede Reihe nennt ihre Reichweite (Breite, Tiefe, Korpus, Saaten, Budget) und was
  ausdrücklich offen bleibt.

## Das Messbuch

Jede Reihe steht in einem Messbuch mit eindeutiger Kennung (z. B. `snai/geschichten-pytorch`): Frage, Kriterium mit
Zeitstempel, Rezept (Befehl, Quelltext-Prüfsummen, Rechner, Saaten), Messwerte, Urteil, Fazit und „Offen“. Das Messbuch
vermerkt auch selbst, wenn ein Kriterium nachgetragen oder nach ersten Werten geändert wurde. So lässt sich jede Aussage
in [ERGEBNISSE_UEBERSICHT.md](ERGEBNISSE_UEBERSICHT.md) bis zur Messreihe zurückverfolgen.

## Für andere Hobbyprojekte: der kleinste sinnvolle Kern

Wer nicht das ganze Netz will, nimmt diese drei Punkte. Sie kosten fast nichts:

1. Das Erfolgsmaß aufschreiben, bevor man misst.
2. Einmal absichtlich etwas kaputt machen und prüfen, ob die Messung es merkt.
3. Mehr als einen Zufallsstart laufen lassen.
