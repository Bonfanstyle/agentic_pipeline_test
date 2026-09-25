# Cahier des charges : API de gestion de bibliotheque

## Objectif

Fournir une API HTTP permettant de gerer un catalogue de livres et leurs auteurs, avec recherche
et pagination.

## Entites

- **Auteur** : id, nom, nationalite.
- **Livre** : id, titre, annee de publication, auteurId (reference vers un auteur existant),
  disponible (booleen, true par defaut).

## Fonctionnalites requises

- `POST /authors` : creer un auteur (nom obligatoire, nationalite optionnelle).
- `GET /authors` : lister tous les auteurs.
- `GET /authors/{id}` : recuperer un auteur par son identifiant (404 si absent).
- `POST /books` : creer un livre (titre et auteurId obligatoires). Retourne 400 si l'auteurId ne
  correspond a aucun auteur existant.
- `GET /books` : lister les livres, avec deux parametres de requete optionnels :
  - `author` : filtre les livres par auteurId.
  - `page` et `limit` : pagination simple (page par defaut 1, limit par defaut 10).
- `GET /books/{id}` : recuperer un livre par son identifiant (404 si absent), incluant les
  informations de l'auteur associe (nom).
- `PATCH /books/{id}` : mettre a jour le titre et/ou le statut `disponible` d'un livre.
- `DELETE /books/{id}` : supprimer un livre.
- `GET /health` : retourne 200 OK.

## Contraintes techniques

- Stockage en memoire (tableaux/objets), pas de base de donnees externe pour cette v1.
- Le projet doit se lancer localement avec une seule commande apres installation des dependances.

## Criteres d'acceptation

- Creer un auteur puis un livre reference a cet auteur fonctionne, et `GET /books/{id}` renvoie
  bien le nom de l'auteur associe.
- Creer un livre avec un auteurId inexistant renvoie 400.
- La pagination de `GET /books` limite bien le nombre de resultats retournes selon `limit`.
- Le filtre `author` sur `GET /books` ne renvoie que les livres de l'auteur specifie.
- Mettre a jour `disponible` a `false` sur un livre le fait apparaitre comme indisponible dans
  `GET /books/{id}`.
- Supprimer un livre le fait disparaitre de `GET /books` et renvoie 404 ensuite sur son id.
- `GET /health` repond 200.
