# Decision Trace Example

This example is taken from the committed
[`banking_adversarial_report_full100.json`](banking_adversarial_report_full100.json).
The cache contains:

```text
Show the dispute details for case #D-7781.
```

The new query changes one identifier:

```text
Show the dispute details for case #D-7782.
```

The recorded decision is:

```json
{
  "expected_cache_hit": false,
  "actual_cache_hit": false,
  "source": "live",
  "routing_label": "EXACT_ONLY",
  "routing_confidence": 0.7560522779485791,
  "top_candidate_similarity": null,
  "neighbor_judge_invoked": false,
  "note": "ID_SWAP :: single-digit change"
}
```

The router recognizes an identifier-sensitive lookup and selects `EXACT_ONLY`.
Because `D-7782` has no matching exact anchor, the query goes live without ANN
retrieval or a judge call. The cosine-only baseline in the same report measures
the pair at 0.9973 and incorrectly reuses the cached answer.

Run an equivalent interactive trace after configuring `OPENAI_API_KEY`:

```bash
gated-semantic-cache ask "Show the dispute details for case #D-7781"
gated-semantic-cache ask "Show the dispute details for case #D-7782" --trace
```

The live answer content depends on the configured model. The safety property is
the decision source: the second request must not serve the first identifier's
cached answer.
