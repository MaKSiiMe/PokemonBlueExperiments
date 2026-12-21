"""L'élève : un seul modèle qui joue toute la partie, bouton par bouton.

Objectif final du projet (décidé le 21/12) : plus d'orchestrateur ni de skills au
moment de jouer. L'agent scripté devient le **professeur** :
1. `record`  : le professeur joue, on enregistre (observation, bouton voulu), avec du
               bruit d'exécution (DART) pour montrer comment se rattraper ;
2. `train`   : imitation supervisée (GPU) ;
3. `dagger`  : l'élève joue, le professeur étiquette les états où l'élève passe ;
4. renforcement (PPO, récompenses d'événements et de jalons) pour dépasser le professeur.

L'élève ne voit que le jeu (`obs`) : jamais les plans, chemins ou objectifs du script.
"""
