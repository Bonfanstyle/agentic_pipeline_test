# Cahier des charges : API de gestion de taches (To-Do)

## Objectif

Fournir une API HTTP simple permettant de gerer une liste de taches (creation, consultation,
mise a jour, suppression).

## Fonctionnalites requises

- `POST /tasks` : creer une tache (titre obligatoire, description optionnelle). Retourne la tache
  creee avec un identifiant unique et un statut `done=false` par defaut.
- `GET /tasks` : lister toutes les taches.
- `GET /tasks/{id}` : recuperer une tache par son identifiant (404 si absente).
- `PATCH /tasks/{id}` : mettre a jour le titre, la description et/ou le statut `done` d'une tache.
- `DELETE /tasks/{id}` : supprimer une tache.

## Contraintes techniques

- L'API doit exposer un endpoint `GET /health` qui retourne `200 OK`.
- Le stockage peut etre en memoire (pas besoin de base de donnees persistante pour cette v1).
- Le projet doit pouvoir se lancer localement avec une seule commande apres installation des
  dependances.

## Criteres d'acceptation

- On peut creer une tache puis la retrouver via `GET /tasks/{id}`.
- Mettre a jour `done` a `true` sur une tache la fait apparaitre comme terminee dans `GET /tasks`.
- Supprimer une tache la fait disparaitre de `GET /tasks` et renvoie 404 ensuite sur son id.
- `GET /health` repond 200.
