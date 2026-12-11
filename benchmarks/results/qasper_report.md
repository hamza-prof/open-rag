# OpenRAG Retrieval Evaluation (177 cases)

- Dataset hash: `6fd73d4f25e7`

| Setup | Mode | Chunks | Avg Tok | Split Rate | Hit@Budget | MRR@Budget | nDCG@Budget | Tok IoU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| recursive@512/64 \| openai:text-embedding-3-large | in_memory | 1121 | 262 | 0.0% | 0.345 [0.27,0.41] | 0.224 [0.17,0.27] | 0.225 [0.17,0.28] | 0.066 |
| fixed@512/64 \| openai:text-embedding-3-large | in_memory | 1122 | 262 | 0.0% | 0.345 [0.27,0.41] | 0.224 [0.17,0.27] | 0.225 [0.17,0.28] | 0.066 |
| fixed@256/32 \| openai:text-embedding-3-large | in_memory | 1831 | 162 | 5.7% | 0.401 [0.33,0.47] | 0.219 [0.17,0.27] | 0.224 [0.18,0.27] | 0.064 |
| recursive@256/32 \| openai:text-embedding-3-large | in_memory | 1808 | 165 | 5.7% | 0.390 [0.32,0.46] | 0.216 [0.17,0.26] | 0.219 [0.17,0.27] | 0.061 |
| section@256 \| openai:text-embedding-3-large | in_memory | 1692 | 171 | 6.8% | 0.345 [0.28,0.42] | 0.216 [0.17,0.27] | 0.218 [0.17,0.27] | 0.056 |
| section@512 \| openai:text-embedding-3-large | in_memory | 1059 | 273 | 1.1% | 0.311 [0.25,0.38] | 0.213 [0.16,0.27] | 0.214 [0.17,0.27] | 0.056 |
| recursive@512/64 \| openai:text-embedding-3-small | in_memory | 1121 | 262 | 0.0% | 0.249 [0.19,0.31] | 0.200 [0.15,0.26] | 0.191 [0.14,0.24] | 0.045 |
| fixed@512/64 \| openai:text-embedding-3-small | in_memory | 1122 | 262 | 0.0% | 0.249 [0.19,0.31] | 0.200 [0.15,0.26] | 0.191 [0.14,0.24] | 0.045 |
| section@256 \| openai:text-embedding-3-small | in_memory | 1692 | 171 | 6.8% | 0.288 [0.23,0.36] | 0.184 [0.14,0.23] | 0.188 [0.14,0.24] | 0.048 |
| fixed@256/32 \| openai:text-embedding-3-small | in_memory | 1831 | 162 | 5.7% | 0.299 [0.24,0.36] | 0.180 [0.13,0.23] | 0.186 [0.14,0.23] | 0.049 |
| recursive@256/32 \| openai:text-embedding-3-small | in_memory | 1808 | 165 | 5.7% | 0.299 [0.24,0.36] | 0.176 [0.13,0.22] | 0.182 [0.14,0.23] | 0.047 |
| section@512 \| openai:text-embedding-3-small | in_memory | 1059 | 273 | 1.1% | 0.243 [0.18,0.31] | 0.180 [0.13,0.23] | 0.179 [0.13,0.23] | 0.045 |
