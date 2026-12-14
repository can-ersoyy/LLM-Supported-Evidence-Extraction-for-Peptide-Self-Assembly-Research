| Method | Model | n | Seq F1 | Asm R | None R | Cond P | Cond R | Cond F1 | PM cat. acc | Cond F1 (pm20) | $/paper | min/paper |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PeptideMiner (Yang et al.) | GPT-3.5 | – | 10.0 | 2.4 | 0.0 | 8.3 | 1.6 | 2.6 | 44.5 | 4.1 | n/a | n/a |
| PeptideMiner (Yang et al.) | GPT-3.5 fine-tuned | – | 67.4 | 30.3 | 5.5 | 40.0 | 21.9 | 28.3 | 76.9 | 30.2 | n/a | n/a |
| Single pass, text only | Gemini 3.5 Flash-Lite | 3 | 80.1 ± 1.7 | 36.0 ± 2.5 | 13.8 ± 3.3 | 46.9 ± 2.1 | 28.4 ± 2.5 | 35.4 ± 2.5 | 77.8 ± 3.2 | 40.4 ± 2.3 | 0.011 | 0.3 |
| Single pass, text + images | Gemini 3.5 Flash-Lite | 3 | 78.1 ± 0.4 | 38.1 ± 0.7 | 11.6 ± 0.5 | 48.1 ± 2.6 | 29.1 ± 0.3 | 36.2 ± 0.6 | 79.8 ± 3.4 | 41.4 ± 1.4 | 0.013 | 0.4 |
| Agentic, first version | Gemini 3.5 Flash-Lite | 3 | 71.2 ± 1.9 | 31.8 ± 2.2 | 10.7 ± 2.1 | 38.4 ± 1.8 | 24.6 ± 0.8 | 30.0 ± 0.8 | 82.5 ± 0.6 | 34.3 ± 0.6 | 0.027 | 0.4 |
| Agentic, latest | Gemini 3.5 Flash-Lite | 5 | 74.8 ± 2.4 | 67.7 ± 13.4 | 17.6 ± 9.6 | 36.0 ± 5.0 | 50.6 ± 10.9 | 41.9 ± 7.1 | 83.3 ± 1.2 | 34.8 ± 4.7 | 0.037 | 0.5 |

Values in %: mean ± sample sd over n independent runs, each scored on its own (F1 averaged per run). pm20 = pm_test23 without the 3 papers shared with dev10. $/paper = Gemini API cost (local GPU time not priced). * = most calls served from the LLM cache, so the time is not a fresh-run time. pm23_agentic: replayed repeat(s) 1797246600 (served from the cache) left out.
