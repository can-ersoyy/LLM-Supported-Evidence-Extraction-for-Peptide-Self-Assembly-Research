| Method | Model | n | Seq F1 | Asm R | None R | Cond P | Cond R | Cond F1 | PM cat. acc | Adj Cond P | Adj Cond R | Adj Cond F1 | $/paper | min/paper |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PeptideMiner (Yang et al.) | GPT-3.5 | – | 11.2 | 4.0 | 0.0 | 9.6 | 2.6 | 4.1 | 46.7 | – | – | – | n/a | n/a |
| PeptideMiner (Yang et al.) | GPT-3.5 fine-tuned | – | 65.1 | 36.8 | 8.7 | 34.7 | 26.8 | 30.2 | 77.0 | – | – | – | n/a | n/a |
| Single pass, text only | Gemini 3.5 Flash-Lite | 3 | 80.8 ± 1.9 | 45.6 ± 0.8 | 21.7 ± 5.2 | 44.4 ± 2.2 | 37.1 ± 2.4 | 40.4 ± 2.3 | 76.9 ± 3.8 | 54.4 ± 2.7 | 40.3 ± 2.5 | 46.3 ± 2.6 | 0.011 | 0.3 |
| Single pass, text + images | Gemini 3.5 Flash-Lite | 3 | 79.0 ± 0.4 | 47.5 ± 0.5 | 18.4 ± 0.8 | 46.8 ± 2.7 | 37.1 ± 0.5 | 41.4 ± 1.4 | 79.5 ± 2.5 | 59.7 ± 5.6 | 39.8 ± 0.6 | 47.7 ± 2.2 | 0.013 | 0.4 |
| Agentic v0 | Gemini 3.5 Flash-Lite | 3 | 71.5 ± 2.1 | 41.9 ± 0.9 | 16.9 ± 3.3 | 35.8 ± 1.1 | 33.0 ± 1.0 | 34.3 ± 0.6 | 81.5 ± 0.7 | 64.9 ± 6.0 | 38.0 ± 1.1 | 47.9 ± 2.0 | 0.027 | 0.4 |
| Agentic v1 | Gemini 3.5 Flash-Lite | 3 | 73.8 ± 2.7 | 60.8 ± 13.6 | 15.5 ± 0.8 | 26.4 ± 1.0 | 44.7 ± 8.5 | 33.1 ± 2.9 | 80.6 ± 0.2 | 50.7 ± 3.9 | 51.9 ± 11.1 | 51.0 ± 6.9 | 0.037 | 0.5 |
| Agentic v3 | Gemini 3.5 Flash-Lite | 3 | 74.0 ± 1.9 | 66.7 ± 4.8 | 24.2 ± 8.9 | 26.3 ± 2.5 | 51.5 ± 6.2 | 34.8 ± 3.5 | 78.1 ± 0.4 | 41.4 ± 3.1 | 59.2 ± 6.3 | 48.7 ± 4.1 | 0.036 | 0.5 |
| Agentic v3 (hybrid) | gpt-6-luna + Flash-Lite (tables) | 3 | 79.8 ± 1.1 | 84.3 ± 1.2 | 31.9 ± 1.4 | 33.6 ± 2.4 | 65.6 ± 0.8 | 44.4 ± 2.1 | 81.5 ± 0.9 | 45.8 ± 3.7 | 71.1 ± 3.0 | 55.6 ± 2.7 | 0.019 | 1.6 |
| Agentic v3 (luna) | gpt-6-luna | 3 | 78.9 ± 0.9 | 69.3 ± 2.3 | 30.4 ± 0.0 | 29.5 ± 2.1 | 55.5 ± 1.5 | 38.5 ± 2.1 | 80.1 ± 2.2 | 41.4 ± 3.4 | 61.9 ± 2.3 | 49.6 ± 3.2 | 0.019 | 1.6 |
| Agentic v3 (GPT + Gemma) | gpt-6-luna + gemma4:26b (tables) | 3 | 78.2 ± 2.2 | 85.3 ± 2.6 | 30.4 ± 1.4 | 32.3 ± 3.1 | 65.8 ± 1.7 | 43.2 ± 2.3 | 80.0 ± 4.3 | 43.7 ± 2.4 | 72.0 ± 2.7 | 54.4 ± 1.0 | 0.018 | 1.9 |

Values in %: mean ± sample sd over n independent runs, each scored on its own (F1 averaged per run). Scored on pm_test20 = pm_test23 without the 3 papers shared with dev10. Adj = audit-adjusted with the gemma4_local audits in audits.yaml. $/paper = Gemini API cost (local GPU time not priced). * = most calls served from the LLM cache, so the time is not a fresh-run time.
