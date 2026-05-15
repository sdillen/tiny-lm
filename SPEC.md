# Projektzusammenfassung: Deutsches TLM from Scratch

## Projektziel
Ein Tiny Language Model (TLM) als reines Lernprojekt — kein produktiver Einsatz, sondern das Verstehen der wichtigsten Konzepte eines LLM durch eigene Implementierung. Das Projekt wird gemeinsam mit KI umgesetzt.

---

## Philosophie
- **"Conceptual from Scratch"** — nicht absolut alles selbst, aber alle wichtigen Konzepte selbst implementiert
- PyTorch wird als Fundament verwendet (Autograd ist kein Lernziel)
- Alles andere wird selbst geschrieben

---

## Komponenten & Entscheidungen

| Komponente | Entscheidung | Begründung |
|---|---|---|
| **Framework** | PyTorch | Autograd/GPU-Infrastruktur, kein Lernziel |
| **Tokenizer** | Selbst schreiben (character-level) | Lehrreich, verständlich |
| **Transformer** | Selbst schreiben | Das ist der Kern des Lernprojekts |
| **Trainingsloop** | Selbst schreiben | Gehört zum Verständnis |
| **Crawler** | Selbst schreiben (requests + BeautifulSoup) | Teil der Lernpipeline |
| **Trainingsdaten** | Wikipedia DE, via eigener Crawler | Sauber, kontrollierbar, deutsch |

---

## Trainingsdaten
- **Quelle:** Deutsche Wikipedia via offizielle API (`action=query`)
- **Umfang:** 1 Themenkategorie, ca. 10–50 MB sauberer Text
- **Thema:** Noch offen — muss noch festgelegt werden
- **Kein** OpenWebText (englisch, zu groß, kein Lernwert)
- **Kein** DE Dump (überdimensioniert, überspringt Lernschritt)

---

## Modellarchitektur
- Decoder-only Transformer (GPT-Stil)
- Klein gehalten: 2–4 Layer, Hidden-Dim 128–256
- Komponenten: Token Embedding, Positional Encoding, Multi-Head Self-Attention, Feed-Forward Layer, Layer Normalization

---

## Training
- Loss: Cross-Entropy (nächstes Token vorhersagen)
- Optimizer: Adam
- Trainingsloop selbst geschrieben

---

## Inferenz
- Autoregressive Generation (Token für Token)
- Temperature / Top-k Sampling

---

## Aufwand
- Geschätzt **3–4 Wochen** mit KI-Unterstützung
- Realistisch umsetzbar

---

## Noch offen
- Welches Wikipedia-Thema für die Trainingsdaten?
- Projektstruktur / Reihenfolge der Implementierung
