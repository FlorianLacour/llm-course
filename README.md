# LLM Research Lab

Un laboratoire pédagogique pour comprendre les mécanismes des Transformers en les implémentant progressivement en Kotlin/JVM.

## Démarrer

Prérequis : **JDK 25** et **Maven**.

```sh
mvn clean verify
mvn compile exec:java
```

Sur macOS, sélectionner le JDK 25 si nécessaire :

```sh
export JAVA_HOME="$(/usr/libexec/java_home -v 25)"
export PATH="$JAVA_HOME/bin:$PATH"
```

## Progression

Le tag **v1.5** couvre les embeddings, les projections QKV, le softmax stable, la self-attention, le multi-head et les positions sinusoïdales. **32 tests actifs passent** sur ce jalon.

Les exemples utilisent des poids fictifs ; aucun modèle n'est encore entraîné. Prochaine étape : FFN, normalisation et connexions résiduelles.

## Organisation

- `port` : interfaces.
- `adapter` : implémentations regroupées par sujet et entrée console.
- `model` : objets de données.

Les calculs matriciels utilisent EJML et les tests JUnit 5. Voir [le guide de démarrage](docs/DEMARRAGE.md), [la roadmap](ROADMAP.md) et les exercices dans [docs](docs).
