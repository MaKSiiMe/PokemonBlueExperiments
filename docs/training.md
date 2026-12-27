# Entraînement des skills (Phase 4 : combat)

Objectif du projet : un agent qui finit le jeu. Architecture retenue (décision du 01/10,
confirmée le 20/12) : l'orchestrateur et les connaissances tirées de pokered restent ;
chaque skill scripté est remplacé par une version apprise **derrière le même contrat**,
et la version apprise doit battre la scriptée au même banc. Le combat est le premier
skill appris.

## Vue d'ensemble

```
parties de la baseline ──► banque de départs ──► BattleEnv ──► MaskablePPO ──► best.zip
 (pokeblue collect-battles)  data/battles/…      (gymnasium)    (pokeblue train)     │
                                                                                     ▼
              pokeblue battle-bench (scripté vs appris)   pokeblue eval --battle-policy
```

### Décisions, pas boutons — `skills/battle.py`

`BattleSkill` sépare la décision de l'exécution. À chaque point de décision (menu
principal du combat, ou choix du remplaçant après un K.O.), il demande à une
`BattlePolicy` une action parmi 12 :

| actions | sens |
|---|---|
| 0-3 | attaque n° 0-3 du Pokémon actif (sans PP : l'action 0 lance Lutte) |
| 4-9 | envoyer le Pokémon n° 0-5 de l'équipe |
| 10 | meilleur objet de soin sur le Pokémon actif |
| 11 | fuir (combat sauvage) |

`action_mask()` donne les actions légales (PP, Entrave, dresseur, objets, K.O.).
Le skill traduit ensuite la décision en boutons, et gère seul les messages,
l'apprentissage d'attaques et les évolutions. `ScriptedBattlePolicy` reprend les règles
de la baseline. La refonte a été vérifiée pas à pas contre l'ancien skill : boutons
identiques sur 6 graines × 15 000 actions. Le modèle appris ne lit donc jamais les
menus : il apprend la tactique.

### Banque de départs — `rl/bank.py`

`pokeblue collect-battles --runs 12` joue 12 parties avec la baseline et sauvegarde
chaque début de combat (savestate gzip d'environ 6 Ko, plus une ligne de
`index.jsonl`). Au 20/12 : 2 097 combats (1 354 sauvages, 743 dresseurs), du début du
jeu jusqu'au 4ᵉ badge, en 7,5 min. L'entraînement utilise les graines 0 à 9 ; le banc,
les graines 10 et 11, dont aucun combat n'a été vu à l'entraînement.

### Environnement — `rl/battle_env.py`

Un épisode est un combat réel dans PyBoy. `reset()` charge un départ et règle les
options du jeu comme un joueur pressé : animations coupées et texte rapide
(`wOptions`, constantes pokered). Les états de combat restent identiques, seule la
vitesse change. `step(action)` fait jouer la décision jusqu'au point de décision
suivant. La récompense est cumulée action par action, en lisant la RAM à chaque
action :

| terme | valeur par défaut |
|---|---|
| dégâts infligés (par PV adverse entier) / subis (par fraction des PV de l'équipe) | +0,3 / −0,3 |
| K.O. adverse / K.O. d'un de ses Pokémon | +0,2 / −0,3 |
| par décision | −0,005 |
| victoire / défaite | +1 / −1 |
| fuite non demandée / fuite demandée | −0,1 / +0,5 |
| victoire alors que la fuite était demandée | −0,3 |

Pour 30 % des combats sauvages, l'épisode demande de fuir, comme `flee_wild` de la
stratégie quand l'équipe est assez forte. Ce bit fait partie de l'observation.

### Observation — `rl/features.py`

163 valeurs, ramenées vers [0, 1] :
- les deux Pokémon actifs : PV, niveau, statut, types, stats, modificateurs ;
- les 4 attaques du joueur : PP, puissance, précision, efficacité contre l'adversaire,
  STAB, catégorie, score de la baseline, Entrave ;
- l'équipe : PV, K.O., meilleure efficacité offensive, faiblesse face aux types adverses ;
- le contexte : sauvage ou dresseur, Pokémon adverses restants, objets de soin,
  remplaçant imposé, plus rapide ou non, Lutte, écart de niveau, fuite demandée.

Les attaques de l'adversaire, pourtant présentes en RAM, ne sont pas lues : on joue
« en joueur informé », comme pour l'énigme des poubelles.

### Entraînement — `rl/train.py`

MaskablePPO (sb3-contrib), MLP de 256 × 256 sur CPU. Les instances PyBoy tournent dans
des sous-processus qui n'importent pas torch (`rl/vec_worker.py`, environ 110 Mo
chacune au lieu de 650).

| environnements | décisions/s | RAM totale |
|---|---|---|
| 8 (worker SB3) | 75 | 5,2 Go |
| 16 | 106 | 3,1 Go |
| 20 (défaut) | ~115 | ~3,3 Go |
| 24 | 118 | 3,5 Go |

Les environnements avancent au pas : un combat qui s'éternise fait attendre les autres.
Au-delà de 20, le gain est faible.

## Commandes

Depuis la racine du dépôt :

```bash
# 1. Banque de départs (une fois ; à refaire quand la baseline progresse)
pokeblue collect-battles --runs 12 --workers 6 --out data/battles/baseline

# 2. Entraînement (~5 h pour 2 M décisions) ; reprise automatique si relancé
scripts/train_overnight.sh configs/train/battle.yaml
#    ou sans le script : pokeblue train battle --config configs/train/battle.yaml
tensorboard --logdir runs/battle        # battle/win|loss|escape, bench/*, rollout/*

# 3. Banc sur les parties de test (mêmes combats pour chaque politique)
pokeblue battle-bench --policy scripted --policy runs/battle/battle-v1/best.zip

# 4. Partie complète avec le modèle appris, comparée à la baseline
pokeblue eval --runs 8 --battle-policy runs/battle/battle-v1/best.zip
```

`scripts/train_overnight.sh` garde Windows éveillé pendant le run
(`SetThreadExecutionState` depuis WSL) et reprend depuis le modèle le plus récent.
Windows Update peut toutefois redémarrer hors des heures d'activité : laisser le PC
sur secteur et finir avant la fenêtre de redémarrage.

Dossier d'un run (`runs/battle/<nom>/`) : `config.yaml`, `tb/`, `checkpoints/`,
`latest.zip`, `best.zip` (meilleure récompense au banc), `bench.jsonl`,
`baseline_bench.json` (référence scriptée, calculée au premier lancement).

## Premiers chiffres (fumée du 20/12, 60 combats de test)

| politique | victoires | défaites | fuites | dresseurs gagnés | récompense |
|---|---|---|---|---|---|
| baseline scriptée | 78 % | 2 % | 20 % | 95 % | +1,47 |
| appris, 20 000 décisions (~5 min) | 93 % | 7 % | 0 % | 81 % | +1,53 |

Ce run de fumée valide la chaîne, pas le modèle. Il ne fuyait jamais, d'où la
récompense « victoire alors que la fuite était demandée ». Le vrai critère est le banc
après un run complet : faire au moins aussi bien que la baseline contre les dresseurs
avec plus de PV restants, puis une partie complète (`pokeblue eval`) avec moins de K.O.
et de blackouts.

## Palier « avant Pierre » (20/12)

`configs/train/battle-badge1.yaml` : uniquement les combats commencés sans badge
(607 pour l'entraînement, 109 pour le test, dont 8 dresseurs), 150 000 décisions,
environ 25 min. Le modèle plafonne dès 50 000 à 75 000 décisions.

Banc (109 combats de test, mêmes départs pour chaque politique) :

| politique | dresseurs gagnés | défaites | objets de soin utilisés | récompense |
|---|---|---|---|---|
| baseline scriptée | 62 % | 3 % | 7 | +1,10 |
| v1 (sans coût des objets) | 75 % | 2 % | **90** | +1,21 |
| v2 (objet = −0,15) | 75 % | 2 % | 4 | +1,17 |

Partie complète jusqu'à Pierre (`pokeblue eval --runs 8 --first-seed 20 --stop-at
beat_brock`, graines 20 à 27 jamais vues) :

| politique | Pierre battu | actions : médiane (min–max) | K.O. (8 parties) |
|---|---|---|---|
| baseline scriptée | 8/8 | 9 470 (7 970–10 170) | 7 |
| v1 | 8/8 | 9 185 (8 430–11 330) | 12 |
| v2 | 8/8 | 8 930 (8 190–11 270) | 8 |

Enseignements :
- **Le banc seul peut tromper.** v1 gardait ses PV en buvant des Potions : excellent au
  banc, mais plus de K.O. en partie complète, faute d'objets. Toute ressource
  consommée doit avoir un coût dans la récompense, et chaque palier se juge en partie
  complète.
- v2 arrive à Pierre environ 6 % plus vite, pour autant de K.O. que la baseline. Sur
  8 parties, l'écart reste dans le bruit : un gain modeste, pas une démonstration. Le
  début du jeu laisse peu de marge (Bulbizarre seul, Fouet Lianes contre Pierre).
- À vérifier : le compteur de blackouts du runner dépasse celui des K.O. (15 contre 7
  pour la baseline). Il compte probablement plusieurs fois le même blackout.

## L'élève : un seul modèle qui joue toute la partie (21/12)

Nouveau cap : à terme, un seul modèle appris joue tout, bouton par bouton.
L'orchestrateur et les skills scriptés deviennent le **professeur** (`pokeblue.student`).

- **Observation** (`student/obs.py`), uniquement ce que montre le jeu : les 360 tuiles de
  l'écran, la carte, la position, le mode, l'équipe, les badges, l'argent, les objets,
  les 507 drapeaux d'événements, l'action précédente, et en combat les 163 valeurs de
  combat. Rien du script : ni objectif, ni chemin.
- **Actions** : les 8 boutons, plus « attendre ». Réseau CNN sur les tuiles, plongement
  de la carte et couches denses (~1 M de paramètres). Imitation sur la RTX 3060.
- **Professeur** (`student-record`) : bruit DART (10 % d'actions au hasard, étiquette =
  bouton voulu), parties sans le jalon écartées.
- **DAgger** (`student-record --student --beta`, `scripts/student_dagger.sh`) :
  l'élève joue une part des actions, le professeur étiquette chaque état.

Jusqu'à Pierre, l'élève **joue seul**, sur 16 puis 32 parties neuves :

| étape | données | Pokédex | Pierre |
|---|---|---|---|
| imitation (sans infos de combat) | 30 parties | 9/16 | 0/16 |
| imitation (avec infos de combat) | 40 parties | 13/16 | 4/16 |
| DAgger 1 (β 0,5) | + 24 | 15/16 | 1/16 |
| DAgger 2 (β 0,25) | + 24 | 32/32 | 18/32 |
| **DAgger 3 (β 0,1)** | + 24 | 32/32 | **25/32**, et **31/32** sans coupure à 10 000 actions |
| DAgger 4 (β 0) | + 24 | 32/32 | 24/32 |

Précision de validation à 99 %, sur des parties jamais vues et sans écart avec
l'entraînement. Médiane de 8 470 actions jusqu'à Pierre (professeur : environ 8 000).
Prochaines tranches : jusqu'à Ondine, puis le 4ᵉ badge. Ensuite, le renforcement pour
dépasser le professeur.

### Tranche jusqu'à Ondine (21/12)

L'élève joue seul de l'écran titre jusqu'à Ondine. Évaluation sur les graines 600-631 :

| modèle | Pierre | Mont Sélénite | Ondine | actions (médiane) |
|---|---|---|---|---|
| imitation | 28/32 | 24/32 | 23/32 | 19 460 |
| DAgger 1 | 30/32 | 25/32 | 23/32 | 19 280 |
| DAgger 2 | 29/32 | 27/32 | 27/32 | 18 160 |
| DAgger 3 | 29/32 | 26/32 | 26/32 | 17 485 |
| **DAgger 4** (`misty-dag4`) | 32/32 | 32/32 | **28/32** | 16 995 |
| DAgger 5 | 29/32 | 29/32 | 27/32 | 17 330 |
| mémoire, imitation | 14/32 | 10/32 | 10/32 | 23 840 |
| mémoire, DAgger 1 | 30/32 | 28/32 | 27/32 | 20 510 |
| mémoire, DAgger 2 | 28/32 | 20/32 | 20/32 | 17 625 |

- `misty-dag4` a été choisi sur ces 32 parties, son score y est donc flatté. **Contrôle
  sur 32 parties vierges (graines 700-731) : 27/32**, médiane 18 250 (professeur :
  17 840). Les écarts de quelques parties entre tours sont du bruit.
- Le blocage dominant reste avant Pierre (4 des 5 échecs du contrôle, niveau 14-15).
- **La mémoire courte n'aide pas.** Elle a la meilleure précision de validation (99,5 %)
  et le plus mauvais jeu après imitation (10/32). Explication probable, non vérifiée :
  l'élève apprend à répéter ses actions passées, très prédictives chez le professeur
  (« copycat »). La précision de validation ne prédit donc pas la qualité du jeu ;
  seules les parties jouées comptent.

### Tranche Major Bob et observation en paliers (21/12 au soir)

- **DAgger corrigé.** Le professeur ignorait le bouton joué par l'élève : sa navigation
  se croyait bloquée et répondait « attendre » (21,5 % des états libres au pire). Corrigé,
  mais le plafond n'a pas bougé : Ondine 27/32 sur parties vierges.
- **Cause du plafond : l'observation.** Sur les sauvegardes bloquées, à 1 000 ¥ l'élève
  repart s'entraîner, à 2 600 ¥ il va acheter, à 1 465 ¥ il hésite sans fin (seuil du
  professeur : 1 500 ¥). Même chose pour 2 ou 3 Potions, et les PP hors combat
  manquaient. D'où `obs.EXTRAS`, les valeurs en paliers ; les parties sont rejouées pour
  recalculer l'observation (`student-reencode`, écran vérifié à chaque pas).
- **Résultats jusqu'à Major Bob** (élève seul, graines 600-631) :

| modèle | Ondine | Passe Bateau | Coupe | Major Bob |
|---|---|---|---|---|
| professeur (10 % de bruit) | 40/40 | 40/40 | 40/40 | 40/40 |
| imitation | 29/32 | 13/32 | 9/32 | 7/32 |
| DAgger 1 (β 0,5) | 31/32 | 22/32 | 16/32 | **16/32** |
| DAgger 2 (β 0) | 19/32 | 11/32 | 4/32 | 3/32 |
| DAgger 3 (β 0) | 30/32 | 30/32 | 13/32 | 13/32 |
| DAgger 3, parties vierges | 29/32 | 29/32 | 14/32 | 13/32 |

- DAgger a réglé le blocage d'Azuria comme prévu : avant le Passe Bateau, l'élève allait
  vers un passage qui n'ouvre qu'après (13 puis 30/32 obtiennent le Passe Bateau).
- **DAgger est instable** (DAgger 2 : 3/32, avec un recul jusqu'à Pierre). Les tours où
  l'élève joue seul apportent de longues séquences répétées sur ses impasses, et le
  modèle est réentraîné par-dessus le précédent. Pistes : dédoublonner les états
  répétés, réentraîner de zéro sur toutes les données à chaque tour, garder le meilleur
  modèle à l'évaluation.
- Nouveau blocage : entre la Rocket d'Azuria et le rival de l'Océane (15/32).

### Observation complète et professeur corrigé (26/12)

L'élève voit tout ce qu'un joueur voit (`student/obs.py`, 1 741 valeurs plus l'écran) :
personnages et objets affichés, objets déjà ramassés, espèces et attaques, baisses de
stats, et les poubelles de Carmin encore possibles, placées à l'écran. Rien ne vient du
script.

| Élève seul, 64 graines vierges (1400-1463) | Pierre | Ondine | Coupe | Major Bob |
|---|---|---|---|---|
| `surge-dag3`, meilleur modèle précédent | 56 | 55 | 23 | 20 |
| **`full-dag1`** | **63** | **62** | **58** | **57** |

Écart sur Major Bob : 31 % contre 89 %, p ≈ 10⁻¹¹ (test exact de Fisher).

Étapes, avec le score sur Major Bob :

1. **Observation seule** (`full-obs`, graines 600-631 et 1100-1131) : 29/64 contre 26/64
   avant, 15/64 pour un témoin réentraîné sans elle. L'Océane ne bloque plus (46/46).
2. **Professeur corrigé, mémoire des poubelles par numéro** (`fixed-teacher`, 96 parties) :
   43/96 contre 34/96, écart non démontré.
3. **Dernier bug du professeur, poubelles à l'écran et 64 parties DAgger** (`full-dag1`) :
   57/64 contre 20/64. Ces trois changements ont été faits ensemble : leur part
   respective n'est pas mesurée.

Rejouer les parties perdues avec l'avis du professeur à chaque pas a montré que l'élève
copiait des défauts du **professeur** :

- Forêt de Jade : A sans fin sur l'Antidote déjà ramassé (79 000 exemples, 190 parties) ;
- sac en combat : descente sans fin quand la ligne « S.S.TICKET » n'était pas reconnue ;
- Azuria, derrière la maison cambriolée : va-et-vient sur le trou du mur (32 500 exemples).

`student-reencode --relabel` rejoue les parties enregistrées et refait les étiquettes avec
le professeur actuel. Un accord de 99 % entre l'élève et le professeur dans une partie
bloquée désigne le professeur, pas l'élève.

Reproduire : `scripts/student_fixed_teacher.sh`, puis `scripts/student_full_dagger.sh`.
Les 7 défaites restantes sont dispersées (Azuria surtout) et pas encore analysées.

## Comparaison des récompenses (20/12)

`scripts/compare_rewards.sh` : 4 variantes × 2 graines × 75 000 décisions sur la
banque élargie (3 starters, 7 864 combats). Juges : un banc de 300 combats de test et
8 parties complètes jusqu'à Ondine (graines 60-67).

| modèle | dresseurs gagnés | objets | Pierre : médiane | Ondine : médiane | K.O. |
|---|---|---|---|---|---|
| baseline | 87 % | 32 | 9 810 | 18 225 | 27 |
| v2 (2 graines) | 87 / 86 % | 16 / 12 | 8 775 / 8 660 | 18 155 / 18 100 | 36 / 40 |
| v2-norm | 85 / 84 % | 14 / 12 | 8 445 / 8 815 | 18 665 / 17 850 | 38 / 33 |
| v3 (une seule monnaie) | 84 / 84 % | 0 / 0 | 8 640 / 8 420 | 18 210 / 17 585 | 42 / 38 |
| v3 + imitation (98 % de précision) | 84 / 85 % | 0 / 3 | 8 940 / 8 850 | 20 540 / 18 730 | 39 / 26 |

- Aucune variante ne bat nettement la baseline : le début de partie est saturé, et les
  écarts entre variantes valent ceux entre deux graines d'une même variante.
- Tous les modèles appris arrivent à Pierre environ 10 % plus vite, mais avec plus de K.O.
- v3 ne soigne jamais : le prix d'une Potion est calibré sur l'argent du début de
  partie, ce qui serait nuisible à la Ligue.
- **Retenue pour le run final : v2-norm + imitation** (`v2-norm-bc`). C'est sur les
  bancs de Ligue qu'il faudra trancher.

## Fin de jeu : forge, Ligue enchaînée, run final (20/12)

La baseline s'arrêtait alors au 4ᵉ badge, donc ni la banque ni l'agent ne voyaient la fin du
jeu. La **forge** (`rl/forge.py`) écrit une équipe en RAM, puis déclenche un combat
de dresseur par le chemin normal du moteur : la boucle de l'overworld lance
`NewBattle` dès que `wCurOpponent` est non nul (home/overworld.asm). L'adversaire est
exactement celui du jeu.
- Les formules CalcStat et GrowthRateTable de pokered sont vérifiées sur 599 Pokémon
  réels des sauvegardes.
- Une équipe de deux Pokémon a révélé deux boucles du BattleSkill, invisibles avec la
  baseline à un seul Pokémon : la question du style Alterné, et un soin dont le
  premier A est ignoré. Elles sont corrigées, et les parties de la baseline restent
  identiques pas à pas.

| banque (`data/battles/forged`) | lots | contenu |
|---|---|---|
| `forge-battles` | 100-139 entraînement, 140-147 test | Koga, Morgane, Auguste, Giovanni, Conseil 4, 3 équipes du Champion, PV pleins (722) |
| `forge-battles --league-only --fatigue` | 150-189 entraînement, 190-199 test | Conseil 4 et Champion avec l'équipe entamée : PV 30-100 %, PP dépensés, K.O. possible, sac variable (447) |

`pokeblue league-bench` joue **le Conseil 4 d'affilée** (Olga → Aldo → Agatha → Peter
→ Champion). PV, PP, statuts et sac passent d'un combat au suivant ; on ne soigne
qu'en combat, faute de skill pour le menu entre deux salles.

Baseline scriptée (référence) :

| banc | résultat |
|---|---|
| combats isolés à PV pleins (120, test) | 39 % de victoires ; Olga 1/13, Agatha 2/12, Peter 3/9, Champion 1/32 |
| combats de Ligue fatigués (91, test) | 16 % |
| Ligue enchaînée (40 équipes, graines 300-339) | Olga battue 30 %, Aldo 18 %, Agatha 5 %, Peter 0 %, **Champion 0 %** |

Run final : `scripts/gen_final_config.py --reward <variante gagnante>` génère
`configs/train/battle-final.yaml`.
- Banques : baseline et forgée, la fin de jeu pondérée ×6 (`milestone_weights`).
- Banc à trois volets (`bench.suites`) : début de partie, Ligue, Ligue fatiguée.
  `best.zip` garde le meilleur taux de victoire moyen des trois.
- Ensuite : `pokeblue league-bench --policy scripted --policy runs/battle/<nom>/best.zip`.

## Nuit du 20-21/12 : la Ligue, l'équipe et la tactique

**1. Équipe ou tactique ?** Script seul, Ligue enchaînée sur 40 équipes :

| réglage | Olga | Aldo | Agatha | Peter | Champion |
|---|---|---|---|---|---|
| A : niveau 60, 1 à 4 Pokémon | 30 % | 18 % | 5 % | 0 % | 0 % |
| B : niveau 65, 6 Pokémon, 5 Guérisons | 92 % | 90 % | 42 % | 10 % | 2 % |
| C : niveau 70, 6 Pokémon, 10 Guérisons | 88 % | 82 % | 70 % | 25 % | 2 % |

L'équipe change tout pour les premiers membres du Conseil 4. Mais Peter et le Champion
restent un mur, même au niveau 70.

**2. Pilotes sur la Ligue seule** (150 000 décisions) : avec ou sans imitation
(`pilot-bc`, `pilot-nobc`), mémoire des attaques adverses (`pilot-rev`, vérifiée sur 44
adversaires sans écart), imitation de la politique et de la valeur avec un PPO prudent
(`pilot-bcv`). Puis `night-long` : tout combiné, toute la banque de Ligue (équipes de
6 comprises), 500 000 décisions.
- Sans imitation, le PPO part de bas et n'atteint pas le script.
- Avec imitation de la politique seule, il dégrade le modèle (38 % → 34 % au banc).
  L'imitation de la valeur (84 % de variance expliquée) corrige cette dérive, mais le
  modèle reste au niveau du script.

**3. Évaluation solide** : Ligue enchaînée sur 120 équipes jamais vues (graines 400-519,
réglage B) :

| politique | Olga | Aldo | Agatha | Peter | Champion |
|---|---|---|---|---|---|
| script | 85 % | 82 % | 48 % | 7 % | 2 % |
| pilot-rev | **96 %** | **88 %** | 37 % | 5 % | 0 % |
| pilot-bcv | 88 % | 81 % | 42 % | 7 % | 2 % |
| night-long | 83 % | 78 % | 43 % | 9 % | 0 % |

**Conclusion.** Avec ces actions (attaque, changement, soin, fuite) et cette
observation, le renforcement ne dépasse pas la tactique gloutonne du script, sauf
contre Olga et Aldo (`pilot-rev`). Il perd alors un peu contre Agatha. Peter et le
Champion restent infranchissables (≤ 9 % et ≤ 2 %), quelle que soit la politique. Les
leviers suivants sont ailleurs :
- **La composition et le niveau de l'équipe**, c'est-à-dire la stratégie : passer du
  réglage A au réglage B fait gagner 60 points contre Olga.
- **La recherche à un ou deux coups** avec la formule de dégâts de pokered, et les
  changements de Pokémon selon les types. Le script n'en fait jamais, et le PPO ne les
  a pas découverts.
- **Analyser les défaites contre Peter et le Champion** (Dracolosse, Léviator,
  Ultralaser, Alakazam) pour savoir ce qui manque : types, objets, Rappels.

## Limites connues

- **La banque s'arrête au 4ᵉ badge** : elle a été collectée quand la baseline s'arrêtait
  là. La baseline bat maintenant le Champion (`docs/baseline.md`) : une nouvelle collecte
  couvrirait les badges 5 à 8 et le Conseil 4, jamais vus jusqu'ici.
- **Équipe de deux combattants au plus** dans la baseline (le starter, puis Électhor) :
  les changements (actions 4-9) sont rarement légaux, donc peu appris.
- Restent scriptés : l'apprentissage d'attaques, le choix de l'objet de soin, le
  Parc Safari.
- Les environnements avancent au pas (CPU à 50-80 %). Un vectoriseur asynchrone
  (pufferlib est installé) serait la prochaine optimisation.
- PyBoy est épinglé en 2.6.1 (2.9.1 disponible, possiblement plus rapide). Monter de
  version change les durées d'appui mesurées : à valider avant.

## Vers la partie complète

1. Fait : la baseline finit le jeu (10 parties sur 10). Reste à recollecter la banque et à
   réétiqueter les parties de l'élève, le professeur jouant désormais autrement.
2. Un run complet du combat, puis `pokeblue eval --battle-policy` sur 8 parties.
3. Skills suivants derrière le même contrat : stratégie (choix du prochain objectif :
   Phase 6), puis navigation. Chacun suit le même schéma : banque de départs,
   environnement à décisions de haut niveau, banc contre la version scriptée.
