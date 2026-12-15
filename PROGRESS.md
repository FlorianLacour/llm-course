# Progression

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
