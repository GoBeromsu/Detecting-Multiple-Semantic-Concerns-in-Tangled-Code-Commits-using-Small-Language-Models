# Table A — diff lines and changed LOC inside the first 1,024 cl100k tokens

Source: `CCS Dataset.csv` (2,000 commits). Language = Linguist v9.8.2 programming language with the most changed LOC in the commit. Line counts are measured on commits whose diff exceeds 1,024 tokens (the window is full); values are median (p25–p75).

| Language | #commits | #repos | #commits > 1,024 tokens | diff lines within first 1,024 tokens | changed LOC within first 1,024 tokens |
|---|---:|---:|---:|---:|---:|
| TypeScript | 506 | 57 | 231 | 101 (90–114) | 43 (28–64) |
| Java | 246 | 2 | 101 | 93 (84–104) | 45 (29–70) |
| Rust | 210 | 23 | 103 | 101 (89–110) | 44 (29–70) |
| Python | 119 | 7 | 37 | 107 (91–119) | 47 (26–63) |
| JavaScript | 113 | 33 | 43 | 102 (90–118) | 45 (28–66) |
| Go | 93 | 18 | 42 | 104 (88–115) | 46 (26–74) |
| Shell | 34 | 18 | 5 | 102 (92–117) | 67 (54–74) |
| Other programming languages (n < 30 each) | 58 | 19 | 12 | 80 (73–103) | 28 (21–45) |
| No programming-language file | 621 | 100 | 115 | 86 (67–106) | 35 (22–58) |
| All | 2,000 | 132 | 689 | 98 (84–112) | 43 (26–66) |
