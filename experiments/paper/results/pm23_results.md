| Method | Model | n | Seq F1 | Asm R | None R | Cond P | Cond R | Cond F1 | PM cat. acc | Cond F1 (pm20) | $/paper | min/paper |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PeptideMiner (Yang et al.) | GPT-3.5 | – | 10.0 | 2.4 | 0.0 | 8.3 | 1.6 | 2.6 | 44.5 | 4.1 | n/a | n/a |
| PeptideMiner (Yang et al.) | GPT-3.5 fine-tuned | – | 67.4 | 30.3 | 5.5 | 40.0 | 21.9 | 28.3 | 76.9 | 30.2 | n/a | n/a |
| Agentic, latest | Gemini 3.5 Flash-Lite | 1 | 71.3 | 69.7 | 56.9 | 45.3 | 65.3 | 53.5 | 82.2 | 37.9 | 0.036 | 0.5 |

Values in %: mean ± sample sd over n independent runs, each scored on its own (F1 averaged per run). pm20 = pm_test23 without the 3 papers shared with dev10. $/paper = Gemini API cost (local GPU time not priced). * = most calls served from the LLM cache, so the time is not a fresh-run time.
