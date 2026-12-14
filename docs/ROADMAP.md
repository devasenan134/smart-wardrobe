# Roadmap

## Phases

| Phase | Feature | Planned deliverables | Key metrics | Status |
|---|---|---|---|---|
| 0 | Foundations | Repository, API skeleton, and experiment tracking | — | In progress |
| 1 | Garment understanding | Detect and segment each garment or accessory, assign categories and attributes, and generate embeddings for retrieval | Mask mAP, per-attribute macro-F1, retrieval recall@k | In progress |
| 2 | Shop-style catalog image | V1: garment cutout and image cleanup. V2: diffusion-based virtual try-off | Human preference, FID | Planned |
| 3 | Outfits and occasions | Score outfit compatibility and classify occasions | Compatibility AUC, FITB accuracy, occasion F1 | Planned |
| 4 | Daily recommendations | Suggest outfits using weather and calendar context. Start with rules, then learn to rank suggestions from feedback | NDCG@k, hit rate, online acceptance rate | Planned |
| 5 | Stylist chat | Conversational outfit advice using the capabilities from phases 1–4 | Task success on scripted evaluations | Planned |
| 6 | Virtual try-on | Preview garments on a body photo using a diffusion model | Human evaluation, FID/KID | Planned |

## Across phases

- Track experiments and maintain a model card for each model. Evaluate on a held-out golden set of photos representative of user uploads.
- Set inference latency budgets and monitor model quality and drift.
- Protect user photos with consent, encryption, and deletion controls. Run photo processing on self-hosted models.
