# Progression

## Noms mathématiques des méthodes — 22 décembre 2026

- À la demande de Florian, les noms suivent le vocabulaire des LLM : blocs/encodeur/décodeur `forward`, LayerNorm `normalize`, résidu Post-Norm `addAndNorm`, projection vocabulaire `projectToLogits`, ajout X + P `addPositionalEncoding`.
- Appels, tests et fiches pédagogiques locales actualisés ; calculs inchangés. Convention ajoutée à AGENTS.md.
- Vérification après renommage : `mvn clean verify` sous JDK 25, 70 tests réussis, aucun échec ni ignoré. Commit et push demandés par Florian ; aucun nouvel acquis pédagogique évalué.

## Optimisations locales — 22 décembre 2026

- MultiHeadAttention assemble les sorties dans une matrice préallouée, sans recopier les concaténations intermédiaires ; ordre des têtes conservé et nombre de lignes vérifié.
- Positions sinusoïdales : un calcul de puissance par paire de dimensions, partagé entre sinus/cosinus et toutes les positions. Aucun cache persistant ajouté.
- Vérification : `mvn clean verify` sous JDK 25 réussi. Aucun benchmark exécuté ; aucun gain de temps chiffré établi.
- État pédagogique inchangé : V1.7 techniquement terminée, compréhension partielle ; V1.8 non commencée. Dernières révisions Notion du 21 décembre : KV Cache, GQA/MQA et quantification partiels, FlashAttention introduit uniquement.
- Prochaine étape proposée : dérivées scalaires puis chain rule/backward en V1.8, sur demande, avec révisions self/cross et dimensions en parallèle. Publication des optimisations et renommages demandée par Florian.

## Clôture v1.7 demandée

- Implémentation terminée, 70 tests actifs réussis ; commit, tag v1.7 et push demandés. Compréhension explicitement partielle selon Florian ; révisions renforcées requises.
- Les rôles self/cross, memory et origine de Q/K/V restent prioritaires à réviser, avec schéma et questions une à la fois.
- Aucun entraînement, loss, backward, padding, cache ni boucle de génération ; prochain chapitre V1.8 non commencé.
- Une ancienne copie locale Embeddings.kt réapparue, non référencée, est conservée hors du commit ; implémentation de référence : adapter/embedding/EmbeddingTable.kt.


## V1.7 — Forward complet vérifié

- Forward assemblé par Florian : embeddings/positions source, encodeur vers memory, embeddings/positions cible, décodeur puis logits vocabulaire.
- Validations des séquences non vides et longueur du masque ajoutées par l'agent ; calculs conservés.
- Suite complète clean verify réussie : 70 tests actifs, aucun échec ni ignoré. Tests de causalité et dépendance à la source inclus.
- Aucun TODO restant dans les sources principales. Modèle non entraîné ; loss, backward et génération hors périmètre actuel. Aucun commit/push de V1.7 effectué.

## V1.7 — Résidu Post-Norm commun

- À la demande de Florian, PostNormResidual regroupe dropout de la transformation, addition de l’entrée et normalisation. Encodeur/décodeur réutilisent ce composant.
- Assemblage du décodeur déjà écrit par Florian conservé ; appel causalMask.generate corrigé en create pour correspondre au composant existant.
- Une passe pédagogique globale est souhaitée par Florian en fin de parcours, pas une réécriture anticipée des mécanismes.


## V1.7 — Multi-head commun

- À la demande de Florian, MultiHeadCrossAttention est supprimée : MultiHeadAttention possède un seul assemblage têtes/concaténation/WO pour self et cross.
- Self : compute(input, mask) ; cross : compute(queryInput, memory, null). Les instances restent configurées avec leurs propres têtes et poids.
- Port AttentionHeadComputation partagé ; AttentionHead et CrossAttentionHead conservent leurs projections respectives. Bloc décodeur et tests adaptés.
- Vingt tests ciblés attention/encodeur réussis, aucun ignoré. Prochaine implémentation : PostNormDecoderBlock.compute.

## V1.7 — Masque transmis aux têtes

- À la demande de Florian, AttentionHead et MultiHeadAttention propagent le masque jusqu'au calcul commun d'attention. Les appels sans masque délèguent avec null, sans dupliquer les calculs.
- Le masque agit sur les scores avant softmax ; les projections QKV restent identiques.

## V1.7 — Schéma et projections cross-attention

- Schéma ajouté à la page Notion Encoder et Decoder : self-attention du décodeur sur la réponse, cross-attention vers la requête encodée ; memory est la sortie encodeur H.
- Validations ajoutées à LinearCrossAttentionProjection à la demande de Florian ; produits écrits par Florian conservés.
- Ancienne copie réapparue et corrompue de domain/model/LinearQkvProjection supprimée ; l'implémentation actuelle reste dans adapter/projection.
- Prochaine méthode pédagogique : CrossAttentionHead.compute, projection puis attention rectangulaire sans masque causal de source.

## V1.7 — Calcul d'attention commun

- À la demande de Florian, l'appel compute(qkv) délègue à compute(qkv, null). Un seul calcul pour attention carrée/rectangulaire et masque optionnel.
- Ajout du masque après scaling, avant softmax ; scaledScores conserve les scores avant masque. Validation de la taille/valeurs du masque et compatibilité K/V.
- L'ancienne attente rejetant Q/K de longueurs différentes est supprimée ; tests rectangulaires et délégation explicitent le nouveau contrat.

## V1.7 — Softmax unifié

- À la demande de Florian, une seule méthode RowWiseSoftmax.compute traite les scores finis ou déjà masqués par −∞. computeMasked supprimée ; calcul privé commun conservé.
- Validations conservées : NaN/+∞ interdits et au moins un score fini par ligne ; masque appliqué par l’attention, pas par softmax.


## V1.7 — Squelette encodeur/décodeur préparé

- Compréhension cross-attention clarifiée progressivement : D côté réponse produit Q, mémoire encodeur H produit K/V ; chaque attention possède ses propres poids. Q n'est pas la projection finale vocabulaire.
- Florian a reformulé query/recherche dans le message ; le point avait été laissé ouvert puis repris avec une seule position début. Réévaluer plus tard sans déclarer une maîtrise exhaustive.
- Masque causal, calcul token par token et logits expliqués. Génération sans cache d'abord, KV cache en V3.
- Nouvelles méthodes laissées en TODO ; anciennes méthodes V1.6 conservées. Ordre d'exercice dans docs/V1.7-ENCODER-DECODER.md.
- Vérification du squelette : compilation réussie ; 45 tests précédents passent, 20 nouveaux tests actifs échouent sur les TODO ; aucun test ignoré.
- Périmètre : masques, cross-attention, bloc décodeur, empilements, projection vocabulaire et forward. Aucun entraînement, padding ou boucle de génération dans ce squelette.

## Clôture et publication v1.6

- Florian a assemblé les deux chemins Post-Norm ; LayerNorm/dropout fournis par l’agent à sa demande.
- Vérification : 45 tests actifs réussis, aucun ignoré ; commit/tag v1.6 et push explicitement demandés.
- Résidus, normalisation, paramètres gamma/beta, dropout et distinction têtes/blocs expliqués, compréhension confirmée. Gradient présenté qualitativement ; dérivation/backward en V1.8.
- Limites : forward encodeur non masqué, sans dropout interne de l’attention, sans entraînement ni empilement.
- Prochaine leçon autorisée : V1.7 encodeur/décodeur, commencer par leurs rôles avant toute génération de code.


## V1.6 — Résidus, LayerNorm et dropout

- Florian confirme le principe : H inclut déjà X plus attention(X), puis la seconde connexion ajoute FFN(H) à H. Les résidus ne sont pas une nouvelle matrice apprise.
- LayerNorm et ses gamma/beta entraînables expliqués ; distinction avec la température clarifiée. Florian délègue l'implémentation.
- Dropout expliqué : masque aléatoire à chaque application, remise à l'échelle, désactivé à l'évaluation ; 0,5 utilisé pour l'exemple, 0,1 pour le bloc.
- LayerNorm et Dropout implémentés par l'agent avec tests ; PostNormEncoderBlock.compute laissé en TODO à Florian.
- V1.6 toujours en cours. Aucun commit/push supplémentaire demandé.

## V1.6 — FFN/ReLU validés

- Florian a implémenté ReLU et le calcul du FFN ; l’agent a corrigé le broadcasting des biais et ajouté les validations sur demande.
- Compréhension exprimée : attention = mélange pondéré, FFN = combinaison non linéaire de caractéristiques pour chaque token, sans sélection de nouveaux tokens. À réviser à distance.
- Vérification : clean verify réussi, 37 tests actifs, zéro échec/ignoré. Aucun entraînement.
- Commit FFN demandé ; prochaine leçon : connexions résiduelles, puis LayerNorm/dropout/Post-Norm. V1.6 reste en cours.


## Publication v1.5 et préparation V1.6

- v1.5 publié : commit f5ac023 ; v1.4 également poussé. Mini README demandé puis publié dans fab5119, après le tag v1.5.
- Vérification du jalon : 32 tests actifs réussis, dont deux comparaisons de permutations. Notion actualisé, V1.5 clôturée et sept séries de questions ajoutées.
- Squelette FFN/ReLU V1.6 préparé après publication : méthodes TODO, cinq nouveaux tests actifs ; ce travail reste local et n'appartient pas au tag v1.5.
- Prochaine action : Florian implémente Relu puis PositionWiseFeedForward ; broadcasting des biais explicite, sans mélange entre lignes.

## Jalon v1.5

- Positions sinusoïdales et ajout X+P implémentés par Florian ; validations et types complétés par l’agent sur demande.
- Deux tests de permutation ajoutés pour comparer avant/après positions fixes ; aucun entraînement ni généralisation longue portée démontré.
- Commit, tag v1.5 et push demandés ; prochain exercice FFN V1.6 à préparer après publication du jalon.


## V1.5 — Exercice des positions préparé

- Florian confirme comprendre pos = ligne, k = indice de paire sinus/cosinus ; la notation i avait été confondue avec l'unité imaginaire. Utiliser k et des exemples explicites.
- Ajout X+P expliqué : même dimension, informations mélangées ; si P est connu, X se retrouve par soustraction. La multiplication n'est pas l'opération utilisée ici.
- Squelette : port PositionalEncoding, adaptateurs SinusoidalPositionalEncoding et PositionalEmbedding, méthodes en TODO à Florian.
- Sept tests actifs préparés : valeurs fixes, invariance à la longueur totale, normes des paires, arguments invalides, séquence vide, ajout et préservation de X.
- V1.5 reste en cours ; expérience permutations avant/après positions non exécutée.

## Jalon Git v1.4 — 15 décembre 2026

- Implémentation multi-head terminée ; 23 tests actifs réussis, aucun ignoré, après réorganisation et renommages.
- Commit et tag annoté v1.4 demandés par Florian, sans demande de push. Le jalon inclut V1.2 à V1.4 et le nettoyage port/adapter/model.
- Florian a identifié quatre têtes de dimension 2 sur trois tokens comme une concaténation 3 × 8. Rôle de WO expliqué ; rétention à vérifier plus tard.
- Limites : forward CPU pédagogique sans position, masque, dropout ou entraînement ; aucune spécialisation de tête démontrée.
- Prochaine partie : V1.5 positions, à commencer sur demande.


## Noms clarifiés après réorganisation

- Port Attention renommé SelfAttention, résultat Qkv renommé QkvProjectionResult, RowSoftmax renommé RowWiseSoftmax.
- Références, noms de fichiers, tests et documentation actualisés ; calculs conservés.
- Les noms présents dans les entrées historiques ci-dessous correspondent aux noms utilisés à leur date de rédaction.

## Convention de packages corrigée

- Florian précise que MultiHeadAttention est un adaptateur. Organisation retenue : port = interfaces, adapter = implémentations, model = données.
- Suppression du niveau domain ; déplacement des classes et tests, imports et documentation actualisés, calculs conservés.


## Organisation des packages après V1.4

- Code multi-head validé : 23 tests actifs réussis avant réorganisation.
- Classes et ports regroupés en sous-packages embedding, projection et attention ; RowSoftmax déplacé dans domain.math. Tests déplacés avec leurs sujets.
- Imports et chemins de documentation actualisés ; aucun calcul pédagogique modifié.
- Ce nettoyage ne constitue pas une clôture pédagogique de V1.4 ni une autorisation de commit/push.

## V1.4 — Squelette multi-head préparé

- Florian a correctement identifié la concaténation de quatre sorties 3 × 2 comme une matrice 3 × 8.
- Tête = projection QKV suivie d'une attention complète ; WO = transformation apprise après concaténation. Ces rôles ont été expliqués et Florian indique avoir compris.
- AttentionHead.compute et MultiHeadAttention.compute laissés en TODO. Réutilisation des ports et composants existants, sans nouveau framework.
- Six tests actifs préparés : tête seule, concaténation, WO, indépendance des contributions, dimensions invalides, entrées/poids préservés.
- Prochaine action : implémentation par Florian, d'abord AttentionHead puis MultiHeadAttention.

## V1.3 clôturée — Début V1.4

- Complément RNN/complexité expliqué ; Florian confirme sa compréhension et autorise explicitement la clôture V1.3 et le passage à V1.4.
- Roadmap Notion : V1.3 Terminé, V1.4 En cours. Cinq séries de questions RNN/complexité ajoutées aux révisions ; rétention non évaluée indépendamment.
- Limites conservées : gradients plus tard, comparaison empirique de variance et projections partagées non exécutées. Aucun nouveau commit ni push.
- V1.4 : commencer par plusieurs projections QKV du même X, attentions indépendantes, concaténation et WO ; aucun acquis multi-head encore évalué.

## V1.3 — Code validé et suivi Notion actualisé

- RowSoftmax et ScaledDotProductAttention implémentés par Florian ; retour et validations complétés par l'agent sur demande.
- `mvn clean verify` réussi : 17 tests actifs, aucun échec ni test ignoré, dont 7 tests V1.3.
- Scaling expliqué comme stabilisation de l'échelle avant softmax ; origine de la racine via variance/écart-type présentée sous hypothèses, sans évaluation indépendante de la dérivation.
- Notion actualisé : roadmap En cours, connaissances Bases acquises sur le forward, journal, expériences numériques, questions ouvertes et huit séries de questions de révision avec corrections repliées.
- Avant clôture complète : traiter limites des RNN et complexité prévues dans la fiche V1.3. Mesure empirique de variance et comparaison Q/K partagés non exécutées.
- Les changements V1.2/V1.3 restent locaux ; aucun commit ni push de cette session.

## V1.3 — Squelette préparé

- Florian déclare connaître softmax. Terminologie précisée : normalisation continue, pas discrétisation.
- Scaling par racine de dk et soustraction du maximum expliqués ; compréhension non encore évaluée indépendamment.
- RowSoftmax et ScaledDotProductAttention laissés en TODO ; sept tests actifs préparés. Aucune implémentation d'attention écrite par l'agent.
- La comparaison expérimentale Q/K partagés ou distincts proposée en V1.2 n'a pas été exécutée ; ne pas la déclarer terminée.

## V1.2 — Exercice QKV préparé

- Discussion : projections XWQ/XWK/XWV, rôle de Q/K dans les scores et de V dans le mélange ; transposition de K explicitée.
- Florian a correctement identifié une sortie 3 × 8 quand V est de taille 3 × 8. Distinction paramètres WQ et activations Q expliquée.
- Classes préparées : port QkvProjection, résultat Qkv, LinearQkvProjection avec méthode project laissée en TODO à Florian.
- Vérification du squelette : compilation réussie ; cinq tests QKV actifs échouent à cause du TODO, comme attendu ; cinq tests existants passent, aucun test ignoré.
- Prochaine étape : Florian implémente project, y compris les validations de dimensions. Scores et softmax restent en V1.3.

## 15 décembre 2026 — Initialisation locale

- Source : [LLM Research Lab](https://app.notion.com/p/436f7a4154378161b663cccc2a553956) et Master Prompt.
- Socle Maven/Kotlin/JDK 25, EJML et JUnit préparé dans ce dossier.
- Aucun mécanisme LLM implémenté ; aucune étape pédagogique marquée terminée.
- Profil déclaré dans Notion : bases matricielles acquises, Raschka lu, QKV partiel.
- Les connaissances n'ont pas été réévaluées pendant cette initialisation.
- Vérification technique : `mvn clean verify` réussi sous JDK 25 ; un test Kotlin/EJML/JUnit exécuté, zéro échec. Cache de dépendances de vérification : `/private/tmp/llm-course-m2`.
- Dépôt Git local initialisé sur `main`, sans commit ni dépôt distant.

## V1.1 — Discussion et préparation de l'exercice

- Florian a confirmé la distinction tokenizer/table d'embeddings.
- Exemple « chat le chat » correctement restitué : `[0, 2]`, `[1, 0]`, `[0, 2]`.
- Dimension de la table correctement identifiée : 1 000 tokens × 64 coordonnées.
- Équivalence lookup/one-hot × E expliquée ; apprentissage des embeddings présenté qualitativement, sans dérivation des gradients.
- Préférence explicite : Florian implémente les méthodes critiques ; l'agent prépare le boilerplate.
- Signature `lookupEmbeddings` préparée avec `TODO` ; tests d'exercice désactivés en attendant l'implémentation. V1.1 reste en cours.

## Prochaine étape : écrire le lookup

Suivre `docs/V1.1-EMBEDDINGS.md`, implémenter la fonction puis activer les tests.

Reprendre [Tokenisation et embeddings](https://app.notion.com/p/436f7a41543781c29fd8ff5959010972).
Faire un rappel bref, dériver lookup = one-hot × E avec les dimensions,
puis calculer un exemple de deux ou trois tokens avant d'implémenter et tester.
Les poids fictifs devront être distingués de poids entraînés.

Questions à conserver : comment les embeddings sont appris ; motivations et apprentissage des projections QKV.
Ne pas passer à QKV sans demande de Florian.

## V1.1 — Structuration en classes

- Le code fourni par Florian calcule le lookup par produit one-hot × E ; il est conservé dans `EmbeddingTable.lookup`.
- Le `TODO` resté avant ce code et la désactivation des tests empêchaient de vérifier le comportement. Ils ont été retirés ; une validation explicite des identifiants a été ajoutée.
- Organisation : port `EmbeddingLookup`, domaine `EmbeddingTable`, adaptateur console `Main`. EJML reste la bibliothèque numérique du domaine.
- Préférence confirmée : classes et séparation hexagonale, tests actifs ; Florian continue d'écrire les méthodes pédagogiques critiques.
- L'apprentissage des poids et les gradients ne sont pas encore implémentés. V1.1 n'est pas déclarée maîtrisée dans son ensemble.
