# LLM Research Lab

## Sources et continuité

- [Projet Notion](https://app.notion.com/p/436f7a4154378161b663cccc2a553956).
- [Master Prompt](https://app.notion.com/p/436f7a41543781a29777ca46cde49b1f) : référence pédagogique.
- Avant une session, lire le Master Prompt, la Roadmap, la Knowledge Base, les Open Questions et les dernières entrées du Learning Journal dans Notion ; lire aussi PROGRESS.md.
- Git porte le code ; Notion porte l'apprentissage. Ne pas inventer une progression ou une maîtrise. Préserver les anciennes expériences.
- En fin de session pédagogique, consigner les concepts abordés, les questions ouvertes, les expériences réellement exécutées et la prochaine étape. Ne pas considérer une vérification du build comme une validation pédagogique.

## Pédagogie

- Florian est développeur backend Java expérimenté. Bases matricielles acquises, livre de Raschka lu ; compréhension QKV partielle.
- Mathématiques juste à temps : motivation, intuition, équations avec dimensions, exemple manuel minuscule, Kotlin, expérience reproductible, tests numériques.
- Priorité à la compréhension et à la lisibilité. Ne pas reconstruire PyTorch.
- Commencer par V1.1 tokenisation/embeddings. Passer à QKV uniquement sur demande. Ne pas continuer automatiquement le cours sans accord.
- Aucune notion n'est maîtrisée du seul fait que les tests passent.
- Florian écrit lui-même les méthodes critiques pour l'apprentissage. Préparer uniquement le boilerplate, les signatures, les jeux de données et les tests ; ne pas remplir ces méthodes sans demande explicite. Donner des indices progressivement, sans dévoiler la solution.

## Technique

- Un module Maven, Kotlin/JVM, JDK 25, EJML et JUnit 5. Voir docs/DEMARRAGE.md.
- Organiser le code en classes avec trois packages racines : port pour les interfaces, adapter pour les implémentations et les entrées/sorties, model pour les objets de données. Les ports ne dépendent pas des adaptateurs. Pas de fonctions métier au niveau fichier.
- Regrouper port, adapter et model par sujet : embedding, projection, attention et math si pertinent. MultiHeadAttention, AttentionHead et ScaledDotProductAttention sont des adaptateurs ; QkvProjectionResult et AttentionResult sont des modèles ; RowWiseSoftmax est dans adapter.math. Les tests reflètent les packages du code testé. Cette convention est explicitement choisie par Florian.
- Les tests des comportements implémentés restent actifs. Pour les exercices futurs, préparer des tests exécutables qui signalent explicitement ce qui reste à faire, sans masquer le travail par `@Disabled`.
- EJML reste une dépendance numérique assumée des contrats, modèles et implémentations ; ne pas créer un framework de matrices pour l'isoler.
- Code et commentaires techniques anglais ; documentation pédagogique française. Types explicites pour privilégier la lisibilité.
- Noms des méthodes proches du vocabulaire mathématique des LLM : `forward` pour les blocs et modèles, `normalize` pour LayerNorm, `addAndNorm` pour le résidu Post-Norm, `projectToLogits` pour la projection vocabulaire et `addPositionalEncoding` pour X + P. Conserver `project` pour QKV et `compute` pour l'attention et le FFN.
- EJML pour les opérations matricielles de base. Implémenter les mécanismes étudiés soi-même au moment utile.
- Pas de packages vides, DSL complexe, abstraction anticipée, Autograd, GPU ou UI au démarrage.
- Méthodes privées après les membres publics/protégés. Commentaires réservés aux raisons, contraintes et comportements non évidents.
- Préfixer les commandes shell par `rtk` (ou `rtk proxy` pour une commande non prise en charge).
- Ne jamais créer, modifier ou supprimer de README sans autorisation explicite de Florian.
- Avant un commit, actualiser les AGENTS.md existants concernés si le changement le justifie. Ne pas créer de commit ni de publication sans demande.
- Ce projet est personnel et destiné à un dépôt public : ne pas ajouter de références, de configurations ou de données d'entreprise.

## Clôture de sous-partie

- Actualiser Notion (roadmap, journal, connaissances, expériences et questions ouvertes) ainsi que la progression locale. Enrichir systématiquement la page Révisions avec les acquis observés, points à consolider et exemples de questions avec corrections repliées ; ne pas attendre un rappel.
- Les tags pédagogiques comme v1.4 identifient un jalon de cours, pas la version finale d’un modèle entraîné.

- Pour les positions sinusoïdales, la version initiale accepte une dimension strictement positive et paire ; cette restriction est pédagogique, pas universelle. Tester les permutations en gardant les positions attachées aux indices de séquence.

- Dans le FFN, les biais sont des lignes ajoutées explicitement à chaque token ; SimpleMatrix.plus ne diffuse pas une ligne sur plusieurs lignes. Relu expose apply, le FFN expose compute.

- Le bloc Post-Norm actuel normalise après chaque addition résiduelle ; transmettre training aux deux dropouts. C’est un forward encodeur non masqué : pas encore de dropout sur les poids d’attention, d’entraînement ou de backward.

## Contrats de V1.7

- Un seul calcul d'attention et un seul assemblage MultiHeadAttention pour self/cross : les instances utilisent leurs propres projections et poids. Les masques s'ajoutent aux scores après scaling, avant softmax.
- RowWiseSoftmax.compute accepte moins l'infini pour les positions masquées ; rejeter NaN, plus l'infini et une ligne entièrement masquée.
- PostNormResidual partage le motif dropout, addition de l'entrée et LayerNorm entre encodeur et décodeur.
- Dans le décodeur, memory est la sortie finale de l'encodeur ; queryInput est l'état côté réponse. Cross-attention : Q depuis queryInput, K/V depuis memory. Le forward retourne des logits, sans génération, loss ou entraînement.
- Florian indique une compréhension partielle de V1.7 malgré les tests réussis : privilégier les schémas avec requête/réponse, questions une par une et révisions différées. Ne pas marquer cette compréhension Maîtrisé.
