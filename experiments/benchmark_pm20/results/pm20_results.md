| Method | Model | n | Seq F1 | Asm R | None R | Cond P | Cond R | Cond F1 | PM cat. acc | Adj Cond P | Adj Cond R | Adj Cond F1 | $/paper | min/paper |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PeptideMiner (Yang et al.) | GPT-3.5 | – | 11.2 | 4.0 | 0.0 | 9.6 | 2.6 | 4.1 | 46.4 | – | – | – | n/a | n/a |
| PeptideMiner (Yang et al.) | GPT-3.5 fine-tuned | – | 65.1 | 36.8 | 8.7 | 34.7 | 26.8 | 30.2 | 77.0 | – | – | – | n/a | n/a |
| Single pass, text only | Gemini 3.5 Flash-Lite | 3 | 80.8 ± 1.9 | 45.6 ± 0.8 | 21.7 ± 5.2 | 44.4 ± 2.2 | 37.1 ± 2.4 | 40.4 ± 2.3 | 76.9 ± 3.8 | 51.7 ± 4.3 | 40.3 ± 2.5 | 45.3 ± 3.2 | 0.011 | 0.3 |
| Single pass, text + images | Gemini 3.5 Flash-Lite | 3 | 79.0 ± 0.4 | 47.5 ± 0.5 | 18.4 ± 0.8 | 46.8 ± 2.7 | 37.1 ± 0.5 | 41.4 ± 1.4 | 79.5 ± 2.5 | 53.5 ± 1.9 | 39.8 ± 0.6 | 45.6 ± 1.0 | 0.013 | 0.4 |
| Agentic v0 | Gemini 3.5 Flash-Lite | 3 | 71.5 ± 2.1 | 41.9 ± 0.9 | 16.9 ± 3.3 | 35.8 ± 1.1 | 33.0 ± 1.0 | 34.3 ± 0.6 | 81.5 ± 0.7 | 43.2 ± 0.5 | 38.0 ± 1.1 | 40.5 ± 0.7 | 0.027 | 0.4 |
| Agentic v1 | Gemini 3.5 Flash-Lite | 3 | 73.8 ± 2.7 | 60.8 ± 13.6 | 15.5 ± 0.8 | 26.4 ± 1.0 | 44.7 ± 8.5 | 33.1 ± 2.9 | 80.6 ± 0.2 | 36.9 ± 1.9 | 51.9 ± 11.1 | 42.9 ± 4.5 | 0.037 | 0.5 |

Values in %: mean ± sample sd over n independent runs, each scored on its own (F1 averaged per run). Scored on pm_test20 = pm_test23 without the 3 papers shared with dev10. Adj = audit-adjusted with the gemma4_local audits in audits.yaml. $/paper = Gemini API cost (local GPU time not priced). * = most calls served from the LLM cache, so the time is not a fresh-run time.
