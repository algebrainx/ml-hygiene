# ml-hygiene

Ein Linter ohne Abhaengigkeiten (nur Python-Standardbibliothek, 3.8+) fuer Machine-Learning-Projekte. Er findet Reproduzierbarkeitsprobleme, Data Leakage und Hygiene-Maengel, bevor sie Ergebnisse verfaelschen.

## Installation

Nichts zu installieren: `mlhygiene.py` kopieren oder das Repo klonen.

```bash
git clone https://github.com/algebrainx/ml-hygiene.git
python ml-hygiene/mlhygiene.py pfad/zum/projekt
```

## Benutzung

```text
python mlhygiene.py [pfad] [--format text|json] [--fail-on error|warn|none] [--exclude GLOB] [--ignore IDS] [--select IDS]
```

- Exit-Code 1, wenn ein Fund mit mindestens der Schwere von `--fail-on` existiert (Standard: `error`), 2 bei ungueltigem Pfad.
- Einzelne Zeilen ausnehmen: `# mlhygiene:ignore` (optional mit Id, z. B. `# mlhygiene:ignore MLH-002`).
- Weitere Ausschluesse: `--exclude` oder Datei `.mlhygieneignore` im Projektstamm.
- Einzelne Pruefungen: `--ignore MLH-005,MLH-008` blendet Check-IDs aus (auch beim Exit-Code), `--select MLH-001` zeigt nur diese.
- Am Ende steht ein Hygiene-Score von 0-100.

## Pruefungen

| Id | Schwere | Befund |
| --- | --- | --- |
| MLH-001 | warn | Kein Zufalls-Seed im Projekt gesetzt |
| MLH-002 | warn | `train_test_split`, `RandomForest*`, `KMeans` usw. ohne `random_state` |
| MLH-003 | error | Leakage: Scaler/Encoder/PCA vor dem Split gefittet oder `fit_transform` auf Testdaten |
| MLH-004 | error | `torch.load` ohne `weights_only=True`, `pickle.load`, `joblib.load` |
| MLH-005 | warn | Fest eingetragene absolute Pfade |
| MLH-006 | info | Fest eingetragenes `.cuda()` / `.to("cuda")` |
| MLH-007 | warn | Ungepinnte ML-Pakete ohne Lockfile |
| MLH-008 | info | Keine Python-Version festgelegt |
| MLH-009 | warn | Notebooks mit Ausgaben, Ausfuehrungszaehlern oder > 1 MB |
| MLH-010 | warn/error | Grosse Binaerdateien in Git ohne LFS/DVC (error ab 50 MB) |
| MLH-011 | warn | `.gitignore` ohne `data/`, `checkpoints/`, `wandb/`, `mlruns/`, `*.ckpt`, `.ipynb_checkpoints` |
| MLH-012 | error | Fest eingetragene API-Schluessel (Werte werden maskiert) |
| MLH-013 | warn | Trainingsschleife ohne `model.eval` / `no_grad` / `inference_mode` |

## Grenzen

Heuristischer Linter, keine Datenflussanalyse: MLH-003 arbeitet pro Datei und anhand von Namen, MLH-004 meldet jedes `pickle.load`. Details stehen in der englischen [README.md](README.md).

## Lizenz

MIT, siehe [LICENSE](LICENSE).

## pre-commit

```yaml
repos:
  - repo: https://github.com/algebrainx/ml-hygiene
    rev: main   # im Ernstfall Tag oder Commit-SHA pinnen
    hooks:
      - id: ml-hygiene
```

Der Hook ruft `mlhygiene --files <gestagte Dateien>` auf: nur die genannten Dateien bekommen die Datei-Checks, Projekt-Checks
(Seed, `.gitignore`, Python-Version, große Dateien) laufen weiterhin per `python mlhygiene.py .` in der CI.
