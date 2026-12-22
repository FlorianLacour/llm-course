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

## V1.8 — Gradients

- Florian indique être prêt à recevoir des questions sur les mathématiques déjà abordées en V1, notamment dérivées, règle de chaîne, gradients matriciels et backward FFN. Poser une question à la fois pour évaluer et consolider à partir de ses réponses ; cette disponibilité ne constitue pas une déclaration de maîtrise et ne clôt aucune lacune sans vérification.

- Exercice courant : adapter/autograd/Scalar. add, multiply, relu, backward et le parcours topologique restent en TODO à Florian. Un Scalar est un nœud identifié par référence, avec valeur immuable et gradient modifiable par ses opérations. backward(seed=1) remet à zéro tous les gradients atteignables puis recalcule ce graphe : accumulation entre branches, pas entre appels. Aucun opérateur Kotlin, tenseur, optimiseur ni intégration au Transformer dans cet exercice.

- PositionWiseFeedForward.backward(pass, outputGradient) est vérifié : Florian a écrit l'assemblage avec guidage ligne par ligne ; l'agent a ajouté le return nommé et dX à sa demande explicite. forward retourne un FeedForwardPass avec X copié, Z avant ReLU, H après ReLU et Y ; compute conserve sa sortie matricielle. FeedForwardGradients regroupe dX/dW1/db1/dW2/db2. Traiter le pass en lecture seule et conserver les poids du forward jusqu'au backward ; pas de cache global du dernier appel ni de mise à jour des poids dans backward. Compréhension partielle : reprendre progressivement les rôles de X/Z/H/G et des cinq gradients.

- Relu.backward(input, outputGradient) implémenté par Florian et vérifié. input est Z avant activation ; dérivée conventionnelle nulle à zéro. Différences finies hors zéro uniquement car ReLU n'y est pas dérivable.

- V1.8 commencée : dérivées, règle de chaîne, gradients scalaires/matriciels et backward FFN abordés avec guidage. Réactiver les automatismes progressivement ; ne pas présumer une maîtrise durable.
- Garder x pour l'entrée, w pour un poids, y pour la cible et ŷ pour la prédiction. Le chapeau ne désigne pas une dérivée. z/h sont les valeurs avant/après activation, pas deux couches distinctes.
- HalfMeanSquaredError.compute et backward sont implémentés par Florian et vérifiés, gradient checking inclus. Perte = somme des erreurs au carré divisée par 2N, N = nombre total de cases. Le backward retourne le gradient des prédictions sans modifier les entrées ; pas de seconde moyenne en aval. Le diviseur N vient de la réduction choisie par la perte, pas du fait d'utiliser une matrice ; point à réactiver après un premier oubli dans backward.
- Les backward de la perte, de la projection, de ReLU et du FFN sont vérifiés ; Autograd est préparé en squelette uniquement, optimiseur et backward Transformer complet non implémentés. Voir docs/V1.8-GRADIENTS.md et docs/V1.8-AUTOGRAD-SCALAIRE.md.
- VocabularyProjection.backward(input, outputGradient) implémenté par Florian et vérifié par différences finies sur X/W/b. Réutiliser le forward existant ; LinearProjectionGradients regroupe dX/dW/db. Le gradient reçu G inclut déjà la réduction de la perte : ne pas diviser une seconde fois ni mettre à jour les paramètres dans backward.
