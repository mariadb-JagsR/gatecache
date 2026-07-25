# LinkedIn Post Draft

Two support queries differ by one digit:

“Show the dispute details for case #D-7781.”

“Show the dispute details for case #D-7782.”

Their embedding cosine similarity was 0.9973. A threshold-only semantic cache
reused the first case’s answer for the second.

That is the problem: similarity tells us that prompts look alike. It does not
tell us that one answer is safe for both.

We built an open-source gated semantic cache that keeps vector retrieval, then
adds routing, scoped lookup, structured checks, facet gates, and an optional
bounded judge.

On a curated 94-candidate banking adversarial suite:

- Gated stack: 0/67 unsafe reuses; 18/27 paraphrases reused
- Cosine-only baseline: 34/67 unsafe reuses; 15/27 paraphrases reused

These are research results on constructed traps, not a production guarantee.
The code, raw report, and reproducibility commands are public.

Article: [ADD MEDIUM URL]

Repository: https://github.com/mariadb-JagsR/gated-semantic-cache

What near-duplicate in your domain would fool a cosine threshold but require a
different answer?
