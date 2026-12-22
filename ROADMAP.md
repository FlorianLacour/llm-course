# Roadmap

[Roadmap Notion de référence](https://app.notion.com/p/436f7a415437816885f9e025459edf39).
Cette liste est un repère local, pas une synchronisation automatique des statuts Notion.

## V1 — Transformer original

- [x] V1.1 Tokenisation et embeddings : lookup, one-hot × E, interprétation et apprentissage.
- [ ] V1.2 Projections QKV.
- [x] V1.3 Scaled dot-product attention et softmax stable.
- [x] V1.4 Multi-head attention et projection de sortie.
- [x] V1.5 Positions sinusoïdales et permutations.
- [x] V1.6 FFN, LayerNorm, résidus, dropout et Post-Norm.
- [x] V1.7 Encodeur/décodeur, cross-attention, masques et logits.
- [ ] V1.8 Gradients manuels, Autograd minimal et optimiseurs — en cours : perte quadratique, backward linéaire, ReLU et FFN vérifiés ; squelette Autograd scalaire préparé, calculs et optimiseurs à implémenter, compréhension du FFN à consolider.
- [ ] V1.9 Entraînement sur tâche synthétique.

## Ensuite, à la demande

V2 GPT et CPU/GPU ; V3 KV Cache ; V4 RoPE ; V5 MQA/GQA ; V6 RMSNorm/Pre-Norm/SwiGLU ;
V7 MoE ; V8 MLA ; V9 MTP ; V9.1 mini DeepSeek-V3 ; V10 FlashAttention ;
V11 quantification ; V12 prefix caching/PagedAttention ; V13 speculative decoding ;
V14 LoRA/QLoRA ; V15 distillation ; V16 post-training ; V17 mini DeepSeek-R1 ;
V18 Mamba/SSM ; V19 Mixture of Agents ; futures publications.

Une étape exige compréhension confirmée, calcul reproductible, code testé, expérience réelle et limites explicites.

Jalon technique `v1.4` : projections QKV, softmax stable, attention et multi-head testés. V1.2 conserve une comparaison expérimentale distincts/partagés en attente ; aucun entraînement à ce stade.
