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
- Organiser le code en classes et selon les responsabilités hexagonales : domaine, ports et adaptateurs. Les adaptateurs dépendent des ports du domaine. Pas de fonctions métier au niveau fichier. Ajouter une couche application seulement lorsqu'une orchestration le justifie.
- Les tests des comportements implémentés restent actifs. Pour les exercices futurs, préparer des tests exécutables qui signalent explicitement ce qui reste à faire, sans masquer le travail par `@Disabled`.
- EJML reste une dépendance numérique assumée du domaine ; ne pas créer un framework de matrices pour l'isoler.
- Code et commentaires techniques anglais ; documentation pédagogique française. Types explicites pour privilégier la lisibilité.
- EJML pour les opérations matricielles de base. Implémenter les mécanismes étudiés soi-même au moment utile.
- Pas de packages vides, DSL complexe, abstraction anticipée, Autograd, GPU ou UI au démarrage.
- Méthodes privées après les membres publics/protégés. Commentaires réservés aux raisons, contraintes et comportements non évidents.
- Préfixer les commandes shell par `rtk` (ou `rtk proxy` pour une commande non prise en charge).
- Ne jamais créer, modifier ou supprimer de README sans autorisation explicite de Florian.
- Avant un commit, actualiser les AGENTS.md existants concernés si le changement le justifie. Ne pas créer de commit ni de publication sans demande.
- Ce projet est personnel et destiné à un dépôt public : ne pas ajouter de références, de configurations ou de données d'entreprise.
