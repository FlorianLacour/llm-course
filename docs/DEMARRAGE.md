# Démarrage

Projet Maven à module unique, Kotlin 2.3.21, JDK 25, EJML 0.44.0 et JUnit 5.13.4.
Le programme console exécute le lookup de « chat le chat » avec les poids fictifs du cours.

## Terminal macOS

Le Java par défaut de cette machine est actuellement Java 17. Sélectionner le JDK 25 installé pour le terminal courant :

```sh
export JAVA_HOME="$(/usr/libexec/java_home -v 25)"
export PATH="$JAVA_HOME/bin:$PATH"
rtk mvn --version
rtk mvn clean verify
rtk mvn compile exec:java
```

Le build exige un JDK 25 pour éviter une compilation avec une version sélectionnée par erreur.
Maven est déjà installé sur cette machine. Le premier build télécharge les dépendances depuis Maven Central.
La configuration `.mvn/settings.xml` utilise Maven Central sans modifier la configuration globale de la machine.

## IntelliJ IDEA

Ouvrir `pom.xml` comme projet Maven. Choisir JDK 25 comme Project SDK et comme JRE du Maven Runner/importeur.
Exécuter `adapter/input/console/Main.kt` ou les tests directement depuis l'IDE.

## Organisation

Les chemins suivants sont relatifs à `src/main/kotlin/dev/florian/llm` :

- `port/embedding`, `port/projection`, `port/attention` : interfaces des calculs.
- `adapter/embedding` : implémentation de la table d'embeddings.
- `adapter/projection` : implémentation des projections QKV.
- `adapter/attention` : attention simple, tête et multi-head.
- `adapter/math` : softmax par ligne.
- `adapter/input/console` : assemblage manuel et exemple exécutable.
- `model/projection` : résultat QkvProjectionResult.
- `model/attention` : résultat AttentionResult.

Convention choisie pour ce laboratoire : les implémentations de calcul sont des adaptateurs ; les modèles sont les objets de données.
Les ports utilisent les modèles sans dépendre des adaptateurs. Les tests reflètent les packages des implémentations.
EJML est utilisé directement, sans framework matriciel supplémentaire.

`ROADMAP.md` donne les étapes, `PROGRESS.md` le suivi et `AGENTS.md` les règles de travail.

## Références techniques

- [Kotlin et Maven](https://kotlinlang.org/docs/maven-configure-project.html).
- [Support du bytecode Java 25 depuis Kotlin 2.3](https://kotlinlang.org/docs/whatsnew23.html).
- [EJML](https://ejml.org/wiki/index.php?title=Download).
- [JUnit 5](https://docs.junit.org/5.13.4/user-guide/).
