# Sécurité — FinancialGuard

- Aucun secret, token ou identifiant n'est versionné (`.env`, `.streamlit/secrets.toml` exclus par `.gitignore`).
- Les identifiants de compte (`nameOrig`, `nameDest`) sont hachés (SHA-256 salé) avant tout affichage ou export ; le sel provient d'une variable d'environnement, jamais codé en dur.
- Les logs applicatifs ne contiennent aucune donnée sensible.
- Les fichiers de données bruts et intermédiaires (`data/raw`, `data/bronze`, `data/silver`) ne sont jamais commités — seuls les agrégats du bundle de démonstration (`data/demo/`) le sont, sous la limite de taille configurée.
- Les artefacts modèle (`.ubj`, `.json`) chargés par l'application proviennent uniquement du dossier `models/` produit par le pipeline du projet ; aucune désérialisation d'un fichier fourni par un utilisateur.
- L'application publique ne permet aucune écriture persistante côté serveur (pas de base de données partagée).
