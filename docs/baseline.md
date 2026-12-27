# Baseline scriptée (Phase 3)

Un agent entièrement scripté qui joue depuis la nouvelle partie, sans apprentissage.
Il sert de référence pour les modules appris des phases suivantes : chaque skill appris
devra faire mieux que sa version scriptée, mesurée par le même harnais (`pokeblue eval`).

## Architecture

```
GameState (RAM) ──► Orchestrateur ──► Skill actif ──► bouton (action de 24 frames)
                        ▲   │
                Stratégie   └─ interruptions : combat → BattleSkill,
               (objectif)      dialogue/menu → politique de dialogue,
                               capacité de terrain demandée → FieldMoveSkill
```

### Contrat des skills — `pokeblue/skills/base.py`

Un skill reçoit un `Goal(kind, params)`, puis à chaque pas le `GameState`, et renvoie un
bouton (ou `None` pour laisser le jeu avancer). `status()` vaut `RUNNING`, `SUCCESS`,
`FAILURE` (motif dans `failure`) ou `TIMEOUT` (au-delà de `budget_steps` actions).
Une version apprise d'un skill garde ce contrat : l'orchestrateur ne change pas.

| skill | fichier | rôle |
|---|---|---|
| `NavigationSkill` | `skills/navigation.py` | plus court chemin sur les grilles de la Phase 2 (warps, connexions, corniches, PNJ en direct), replanification, contournement d'un PNJ qui bloque, sortie d'un warp sur lequel on vient d'arriver, aborder un objet (y compris par-dessus un comptoir), demande de Coupe/Surf/Force ; portes à Carte Magnétique ou à quiz, rochers poussés jusqu'à leur interrupteur, barrières du Manoir, trous ; Vol, vélo et Repousse quand le trajet le mérite |
| `BattleSkill` | `skills/battle.py` | attaque = multiplicateur de type Gen 1 × puissance × STAB × coups critiques × précision × rapport de stats, PP et Entrave pris en compte ; soin avant le coup qui mettrait K.O. (plus gros coup déjà reçu de cet adversaire), avec l'objet le moins fort qui suffit ; changement si un remplaçant est nettement mieux placé ; Ball sur l'espèce visée par l'objectif ; fuite des combats sauvages inutiles ou mal engagés ; nouvelle attaque apprise si elle améliore la couverture de types |
| `DialogSkill` / `dialog_button` | `skills/dialog.py` | A sur les textes ; OUI sauf surnom ; SOIGNER chez l'infirmière ; B sur un menu inattendu |
| `HealSkill`, `TrainSkill` | `skills/field.py` | Centre Pokémon le plus proche ; allers-retours dans l'herbe (ou une grotte) jusqu'au niveau visé |
| `TeachMoveSkill`, `FieldMoveSkill`, `FieldItemSkill`, `BuySkill`, `MedicineSkill`, `OptionsSkill` | `skills/menus.py` | apprendre une CS ou une CT (oubli de celle qui manquera le moins contre l'ensemble des types, jamais d'une CS), utiliser Coupe/Surf/Force/Vol depuis le menu Équipe, monter à vélo et utiliser un Repousse, vendre et acheter par lots, soigner avec le sac hors combat, régler les options du jeu |
| `TrashCanSkill` | `skills/puzzles.py` | énigme des poubelles de Carmin, résolue « en joueur informé » (table `GymTrashCans` de pokered, jamais les index cachés en RAM) |

Les menus sont lus à l'écran (`skills/menu_reader.py` : curseur ▶, options alignées,
texte décodé par la charmap pokered), jamais pilotés par des séquences aveugles.

### Stratégie — `pokeblue/orchestrator/strategy.py`

Règles, dans l'ordre, réévaluées à chaque point de décision :

1. options du jeu (texte rapide, sans animations de combat, style SET), puis, équipe vide,
   le starter ;
2. dans les salles de la Ligue (sans retour) → Rappel ou soin du sac entre deux combats ;
   ailleurs, PV d'un combattant sous 50 %, Pokémon K.O. ou moins de 3 PP offensifs →
   infirmière la plus proche **à qui l'on peut parler** (seuil relevé à 90 % juste avant
   un combat de jalon si elle est à moins de 60 cases) ;
3. CS dans le sac + badge, ou CT utile à un combattant (`TMS`) → l'apprendre ; réserve de soins
   entamée → boutique la plus proche qui en vend (`data/items/marts.asm`), en vendant ce
   que l'agent n'utilise jamais ; avant la Ligue : 3 Rappels et jusqu'à 20 Guérisons ;
   6 Repousses si un vendeur est à moins de 40 cases ; CS que personne ne peut apprendre
   (Vol, ou Coupe avec Carapuce) → capturer un porteur dans l'herbe la plus proche ;
4. niveau maximal sous le niveau conseillé du jalon (`required_level`) → entraînement
   dans l'herbe ou la grotte où ce niveau sera atteint le plus vite : trajet (Vol compris),
   expérience moyenne d'une rencontre, soins ; jamais là où les sauvages sont trop forts.
   Avant la Ligue, les Super Bonbons passent d'abord ;
5. sinon → objectif du jalon : champ `approach` / `steps` de `progression.yaml` (case
   de déclenchement d'un script relevée dans `scripts/*.asm`, objet à aborder, skill
   dédié), ou par défaut parler au dresseur ciblé, ou entrer dans la carte cible.

Un adversaire de jalon dont le type domine toute l'équipe (Ondine pour Salamèche, Érika
pour Carapuce) est remis à plus tard tant qu'un autre jalon est ouvert ; à défaut, on
s'entraîne 5 niveaux au-dessus du niveau conseillé. Chaque défaite devant un jalon relève
ce niveau de 2 (10 au plus, hors Ligue). Au-delà du niveau 40, un niveau coûte plus cher
qu'une défaite : la règle ne s'applique plus.

Le starter se choisit avec `strategy.starter` ; l'évaluation joue les trois à tour de rôle
(`starters` dans `configs/eval/baseline.yaml`).

L'équipe tient en quatre ou cinq Pokémon, reçus ou capturés sur le trajet, dont deux
seulement combattent. Le starter ; un oiseau (Roucool ou Piafabec, Route 16) pour Vol, et
avec Carapuce un porteur de Coupe (Chétiflor, Route 6) ;
Lokhlass (offert à Sylphe SARL), qui ne sert qu'à Surf et Force ; Électhor (Centrale,
niveau 50), pris avec la Master Ball du président de Sylphe et qui apprend la CT24 de
Major Bob. Avec le starter seul, 4 parties sur 6 restaient bloquées devant Auguste.

### Aides au trajet — `NavigationSkill._travel_aid`

- **Vol** : à l'entrée d'une carte extérieure, le chemin restant est comparé à celui qui
  part de chaque ville visitée (cases d'atterrissage de `special_warps.asm`) ; Vol est
  demandé si l'on gagne au moins 70 cases.
- **Vélo** : au moins 24 cases à faire sur des cartes où il est permis. À vélo, le jeu
  avance d'une case en 8 frames : un appui de 16 frames (`up2`…) en parcourt deux dans une
  action. Il n'est donné qu'en ligne droite, loin des portes et des objets. L'élève, lui,
  garde ses 9 actions : ces boutons y sont lus comme la direction simple.
- **Repousse** : seulement quand l'équipe a le niveau voulu, si l'on attend au moins 0,8
  rencontre sur les 200 prochaines cases et si les sauvages sont plus faibles que le
  premier Pokémon (condition du jeu).

### Orchestrateur — `pokeblue/orchestrator/core.py`

Ordre de priorité à chaque pas : combat → transition (on attend) → capacité de terrain
demandée → décision (si point de décision) → dialogue non géré par le skill → skill
actif. Tout `FAILURE`/`TIMEOUT` est journalisé avec un savestate. Après 3 échecs
consécutifs du même objectif, une marche aléatoire de 24 pas est intercalée ; après 12
échecs consécutifs, ou 20 000 actions sans nouveau jalon, le run s'arrête (`stuck`,
`stalled`) : l'orchestrateur ne reste jamais bloqué indéfiniment.

## Évaluation

```bash
pokeblue eval --runs 9 --workers 9          # configs/eval/baseline.yaml : 3 parties par starter
pokeblue run --start-state <savestate d'échec>   # rejouer un échec
```

Chaque run part de `states/PokemonBlue.gb.state` (nouvelle partie à Bourg Palette) et
attend 0 à 600 frames tirées de sa graine : le générateur aléatoire du jeu avance à
chaque frame, donc rencontres, dégâts et coups critiques diffèrent d'un run à l'autre.
Une action dure 24 frames (0,4 s de jeu).

### Résultats (2026-12-27, 18 runs, graines 900 à 917, six parties par starter)

**18 parties sur 18 battent le Champion** depuis la nouvelle partie, sans intervention :
44 960 actions en médiane (40 720 à 50 990), soit environ 5 h de jeu, et 25 minutes de
calcul. La version précédente (graines 500 à 508) demandait 52 720 actions : 15 % de moins.

| starter | Champion battu | actions : médiane (min–max) | avant | équipe K.O. par partie |
|---|---|---|---|---|
| Bulbizarre | 6/6 | 45 901 (43 311–50 991) | 52 721 | 6 (3–8) |
| Salamèche | 6/6 | 45 876 (42 351–49 311) | 49 231 | 6 (4–8) |
| Carapuce | 6/6 | 44 916 (40 721–46 851) | 55 491 | 3,5 (2–6) |

| jalon | actions : médiane (min–max) | avant |
|---|---|---|
| beat_brock — Badge Roche | 5 510 (2 770–14 480) | 6 700 |
| beat_misty — Badge Cascade | 12 820 (8 200–20 830) | 15 290 |
| beat_lt_surge — Badge Foudre | 17 840 (14 360–26 820) | 20 540 |
| beat_erika — Badge Prisme | 22 670 (19 490–30 290) | 26 340 |
| beat_koga — Badge Âme | 29 760 (24 870–36 740) | 34 240 |
| beat_sabrina — Badge Marais | 34 850 (30 620–40 980) | 39 870 |
| beat_blaine — Badge Volcan | 36 950 (32 350–42 780) | 41 610 |
| beat_viridian_giovanni — Badge Terre | 37 900 (33 280–43 860) | 42 500 |
| beat_lance | 43 400 (37 480–50 210) | 51 080 |
| beat_champion | 44 960 (40 720–50 990) | 52 720 |

Les graines 500 à 508 ont servi aux réglages. Deux séries de contrôle (600 et 700) ont
ensuite fait 8 sur 9 chacune, et leurs deux blocages sont corrigés : l'attaque à oublier
était choisie pour le Pokémon au combat au lieu de celui qui apprenait, et un objet
facultatif devenu inaccessible était cherché sans fin. Les graines 900 à 917 n'avaient
jamais servi.

### Astuces reprises des speedrunners

Chacune a été vérifiée dans pokered, puis les principales mesurées avec et sans.

| astuce | effet mesuré |
|---|---|
| Pierre au niveau 9 (Carapuce) ou 10 (Bulbizarre) au lieu de 14 | jusqu'au badge, 4 parties : 6 390 → 2 840 et 8 075 → 6 335 |
| Ligue au niveau 53 au lieu de 56 | de Giovanni au Champion, 9 parties : 8 831 → 5 851 |
| Ultimapoing et Plaquage pour Salamèche | de Pierre au Major Bob, 3 parties : −20 % |
| Poképoupée contre l'Ossatueur, sans Scope Sylphe | tout le Repaire Rocket évité |
| Poubelles de Carmin selon le vrai tirage du jeu | environ une chance sur deux par essai au lieu d'une sur seize |
| Séisme, Blizzard, Super Bonbons, taux de critique | non mesurés séparément |

Écarté : le texte instantané (6 % sur les combats, annulé à chaque menu), et Salamèche plus
faible devant Pierre (une partie sur quatre restait bloquée).

Références : [routes des speedrunners](https://pokemon-speedrunning.github.io/speedrun-routes/),
[TAS de Bleu](https://tasvideos.org/6656S).

### Où la baseline perd encore du temps

Plus aucun arrêt sur cette série, mais environ 16 échecs rattrapés par partie :

- **Couloirs étroits avec PNJ ou dresseurs** (Route 24 surtout) : « aucun chemin » tant que
  le passage est occupé. Rattrapé par la patience de replanification.
- **Combats de dresseurs** : environ 35 % des actions, presque toutes des messages, des
  barres de PV et des attaques à coups multiples que le jeu impose.
- **Défaites contre un type défavorable** : Ondine pour Salamèche, Érika pour Carapuce, et
  le Champion pour les trois.
- **Simplification connue** : la Grotte est traversée sans Flash.

### Comparer les versions

`docs/diagrams/teacher_history.json` garde le résumé de chaque version évaluée ;
`python scripts/plot_teacher_history.py --add <report.json> --name … --date …` en ajoute une
et redessine la courbe du README.

### Bugs de données révélés par la baseline (corrigés)

- `UNDERGROUND_PATH_ROUTE_7` recevait les warps de son double inutilisé
  `UndergroundPathRoute7Copy` : le générateur prend maintenant le header que
  `MapHeaderPointers` associe à chaque carte (test de non-régression ajouté).
- Après une défaite, le rival de l'Océane reste affiché devant la porte du capitaine :
  la porte était vue comme bloquée. Une étape `steps` renvoie sur la case qui relance
  le combat.
