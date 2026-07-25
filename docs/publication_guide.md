# Publication Guide

This guide packages the engineering article for Medium and LinkedIn. It is not
part of the article body.

## Medium

### Title and subtitle

**Title:** Similarity is not safety

**Subtitle:** Why identifiers, negation, and freshness break one-threshold
semantic caches

### Recommended metadata

- Tags: Artificial Intelligence, Large Language Models, Machine Learning,
  Software Engineering, Open Source
- Hero image: `blog_assets/png/cosine_overlap.png`
- Repository:
  <https://github.com/mariadb-JagsR/gated-semantic-cache>
- Primary CTA: submit a synthetic or redacted adversarial trap pair through
  the repository issue form

Publish from `blog_draft.md`, omitting its opening evidence note if Medium
formatting makes it too prominent. Keep the limitations section, sample sizes,
and links to the report and reproducibility guide.

If the article is first published on another owned site, use Medium's import
tool or set that original URL as the canonical link. If Medium is the original
publication, no external canonical URL is needed.

### Images

Upload the PNG versions under `docs/blog_assets/png/`:

1. `cosine_overlap.png`
2. `architecture.png`
3. `scoreboard.png`
4. `fpr_by_trap_type.png`

The SVG sources are generated from
`docs/banking_adversarial_report_full100.json`:

```bash
python -m gated_semantic_cache.eval.generate_blog_assets
```

Before publication, verify every image caption says that the suite is curated
and that the architecture image depicts the current SQLite/FAISS stack.

## LinkedIn

Publish a native post rather than copying the complete article. Use
`linkedin_post_draft.md` with `cosine_overlap.png` or `scoreboard.png`.

The post should stand on its own:

1. Open with the `D-7781` versus `D-7782` example and 0.9973 similarity.
2. Give denominators, not only percentages.
3. State that the suite is curated and adversarial.
4. Link to the Medium article and GitHub repository.
5. Ask for concrete near-duplicate examples, not generic engagement.

After the Medium URL exists, add it to the draft and to the GitHub repository
homepage. Do not publish the same long-form body as a LinkedIn article.

## Launch order

1. Push the reviewed repository and confirm CI is green.
2. In GitHub Settings, upload `.github/social-preview.png` under “Social
   preview.” GitHub does not expose an official API for this upload.
3. Confirm the external-feedback issue is pinned.
4. Publish the Medium article.
5. Add the Medium URL to GitHub metadata.
6. Publish the LinkedIn post.
7. Respond to technical comments and turn validated feedback into issues.
