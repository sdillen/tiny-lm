# tiny-lm

Ein Tiny Language Model (TLM) als reines Lernprojekt — kein produktiver Einsatz, sondern das Verstehen der wichtigsten Konzepte eines LLM durch eigene Implementierung.

## Philosophie

"Conceptual from Scratch" — nicht absolut alles selbst, aber alle wichtigen Konzepte selbst implementiert. PyTorch wird als Fundament verwendet (Autograd/GPU ist kein Lernziel). Alles andere wird selbst geschrieben.

## Erfolgskriterien (in Priorität)

1. **Verstehen** — jede Zeile Code kann ohne Nachschauen erklärt werden
2. **Lernen** — der Trainingsloss fällt konsistent, das Modell lernt nachweislich
3. **Generieren** — das Modell produziert erkennbar deutschen Text

## Architektur

| Parameter | Wert |
|---|---|
| Typ | Decoder-only Transformer (GPT-Stil) |
| Layer | 4 |
| Hidden Dim | 256 |
| Attention Heads | 4 (Head-Dim 64) |
| Feed-Forward Dim | 1.024 (4× Hidden Dim) |
| Positional Encoding | Learned Embeddings |
| Dropout | 0.1 |

## Tokenizer

Eigene BPE-Implementierung (kein externes Tokenizer-Paket).

| Parameter | Wert |
|---|---|
| Typ | Byte Pair Encoding (BPE) |
| Vokabulargröße | 2.500 |

## Training

| Parameter | Wert |
|---|---|
| Block Size (Kontextlänge) | 256 Tokens |
| Batch Size | 32 |
| Optimizer | Adam |
| Learning Rate | 3e-4 |
| Loss | Cross-Entropy (nächstes Token) |
| Train/Val Split | 90/10 |
| Ziel-Steps | 10.000 (erstes Ziel) |
| Device | MPS (Apple Silicon) |

### Monitoring

- Print-Ausgabe alle N Steps: `Step 500 | Train Loss: 3.42 | Val Loss: 3.61`
- Matplotlib Loss-Kurve (Train + Val) wird als PNG gespeichert

### Checkpointing

- `checkpoints/latest.pt` — wird alle 500 Steps überschrieben (Model-Weights + Optimizer-State + Step + Loss)
- `checkpoints/best.pt` — wird nur bei neuem Bestwert des Validation-Loss gespeichert

## Trainingsdaten

| Parameter | Wert |
|---|---|
| Quelle | Deutsche Wikipedia, Kategorie: Geschichte |
| Umfang | 10–50 MB sauberer Text |
| Crawler | Eigene Implementierung (requests + BeautifulSoup) |
| API | Wikipedia `action=query` |
| Artikelanzahl | Konfigurierbar via `--max-articles` |
| Mindestlänge | Stub-Artikel werden herausgefiltert |

## Projektstruktur

```
tiny-lm/
├── crawler.py        # Wikipedia-Crawler (M5)
├── tokenizer.py      # BPE-Tokenizer (M1)
├── model.py          # Transformer-Architektur (M2, M3)
├── train.py          # Trainingsloop + Checkpointing (M4, M6)
├── generate.py       # Inferenz + Sampling (M7)
├── data/             # Rohtexte + tokenisierte Daten
├── checkpoints/      # Gespeicherte Modellzustände
├── SPEC.md
└── README.md
```

## Implementierungs-Milestones

| # | Milestone | Exit-Kriterium |
|---|---|---|
| M1 | BPE Tokenizer | Encode/Decode-Roundtrip auf 1 Wikipedia-Absatz korrekt |
| M2 | Single Transformer Block | Forward-Pass mit Dummy-Tensor gibt erwartete Shape zurück |
| M3 | Vollständiges Modell (4 Layer) | Forward-Pass + Loss-Berechnung auf Dummy-Daten funktioniert |
| M4 | Trainingsloop | Loss fällt auf simplem Muster (z.B. "abcabc...") |
| M5 | Wikipedia-Crawler + Preprocessing | Sauberer Text fließt durch Tokenizer, Batches werden korrekt gebaut |
| M6 | Echtes Training | Loss fällt auf Wikipedia-Daten, erster Checkpoint gespeichert |
| M7 | Inferenz | Modell generiert deutschen Text mit Temperature/Top-k Sampling |

Kein Weitermachen zum nächsten Milestone bevor das Exit-Kriterium erfüllt ist.

## Inferenz

- Autoregressive Generation (Token für Token)
- Temperature Sampling
- Top-k Sampling

## Abhängigkeiten

Umgebung via `devenv.nix`. Kernabhängigkeiten:

- `torch` — Autograd, MPS-Backend
- `requests` + `beautifulsoup4` — Wikipedia-Crawler
- `matplotlib` — Loss-Visualisierung
