# OpenRAG Retrieval Evaluation (300 cases)

- Dataset hash: `f5c889130902`

| Setup | Mode | Chunks | Avg Tok | Split Rate | Hit@Budget | MRR@Budget | nDCG@Budget | Tok IoU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| recursive@512/64 \| openai:text-embedding-3-large | in_memory | 1195 | 282 | n/a | 0.903 [0.87,0.94] | 0.861 [0.83,0.90] | 0.864 [0.83,0.90] | n/a |
| section@512 \| openai:text-embedding-3-large | in_memory | 1087 | 283 | n/a | 0.913 [0.88,0.94] | 0.845 [0.81,0.88] | 0.856 [0.82,0.89] | n/a |
| recursive@512/64 \| openai:text-embedding-3-small | in_memory | 1195 | 282 | n/a | 0.873 [0.84,0.91] | 0.808 [0.77,0.85] | 0.818 [0.78,0.86] | n/a |
| section@512 \| openai:text-embedding-3-small | in_memory | 1087 | 283 | n/a | 0.880 [0.85,0.92] | 0.804 [0.77,0.84] | 0.817 [0.78,0.85] | n/a |
