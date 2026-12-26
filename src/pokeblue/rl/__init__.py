"""Apprentissage des skills (Phase 4 et suivantes).

Chaque skill appris remplace un skill scripté derrière le même contrat : l'orchestrateur
ne change pas, et la version apprise est comparée à la scriptée par le même banc.

- `bank`      : banque de départs (savestates enregistrés pendant les parties de la baseline) ;
- `features`  : encodage du GameState en vecteur d'observation (sans torch) ;
- `battle_env`: environnement gymnasium du combat, décisions de haut niveau ;
- `policy`    : politique de combat apprise, branchable dans BattleSkill ;
- `train`     : entraînement MaskablePPO (environnements parallèles, checkpoints, reprise) ;
- `bench`     : banc scripté contre appris sur des départs jamais vus à l'entraînement.
"""
