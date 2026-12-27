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
| `BattleSkill` | `skills/battle.py` | attaque = multiplicateur de type Gen 1 × puissance × STAB × précision × rapport de stats, PP et Entrave pris en compte ; soin avant le coup qui mettrait K.O. (plus gros coup déjà reçu de cet adversaire), avec l'objet le moins fort qui suffit ; changement si un remplaçant est nettement mieux placé ; Ball sur l'espèce visée par l'objectif ; fuite des combats sauvages inutiles ou mal engagés ; nouvelle attaque apprise si elle bat la plus faible |
| `DialogSkill` / `dialog_button` | `skills/dialog.py` | A sur les textes ; OUI sauf surnom ; SOIGNER chez l'infirmière ; B sur un menu inattendu |
| `HealSkill`, `TrainSkill` | `skills/field.py` | Centre Pokémon le plus proche ; allers-retours dans l'herbe (ou une grotte) jusqu'au niveau visé |
| `TeachMoveSkill`, `FieldMoveSkill`, `FieldItemSkill`, `BuySkill`, `MedicineSkill`, `OptionsSkill` | `skills/menus.py` | apprendre une CS ou une CT (oubli de l'attaque la moins utile, jamais d'une CS), utiliser Coupe/Surf/Force/Vol depuis le menu Équipe, monter à vélo et utiliser un Repousse, vendre et acheter par lots, soigner avec le sac hors combat, régler les options du jeu |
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
3. CS dans le sac + badge, ou Tonnerre pour Électhor → l'apprendre ; réserve de soins
   entamée → boutique la plus proche qui en vend (`data/items/marts.asm`), en vendant ce
   que l'agent n'utilise jamais ; avant la Ligue : 3 Rappels et jusqu'à 20 Guérisons ;
   6 Repousses si un vendeur est à moins de 40 cases ; CS que personne ne peut apprendre
   (Vol, ou Coupe avec Carapuce) → capturer un porteur dans l'herbe la plus proche ;
4. niveau maximal sous le niveau conseillé du jalon (`required_level`) → entraînement
   dans l'herbe ou la grotte où ce niveau sera atteint le plus vite : trajet (Vol compris),
   expérience moyenne d'une rencontre, soins ; jamais là où les sauvages sont trop forts ;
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

### Résultats (2026-12-27, 9 runs, graines 500 à 508, trois parties par starter)

**9 parties sur 9 battent le Champion** depuis la nouvelle partie, sans intervention :
52 720 actions en médiane (45 400 à 56 350), soit environ 6 h de jeu, et 11 minutes de
calcul pour les 9 parties en parallèle. La version précédente, à pied et avec Bulbizarre
seul, demandait 71 875 actions (10 parties sur 10) : 27 % de moins.

| starter | Champion battu | actions : médiane (min–max) | équipe K.O. par partie |
|---|---|---|---|
| Bulbizarre | 3/3 | 52 721 (52 191–56 351) | 5 (3–7) |
| Salamèche | 3/3 | 49 231 (45 401–51 951) | 9 (8–9) |
| Carapuce | 3/3 | 55 491 (53 501–56 141) | 8 (6–11) |

| jalon | actions : médiane (min–max) | avant (à pied) |
|---|---|---|
| beat_brock — Badge Roche | 6 700 (5 210–11 370) | 8 415 |
| beat_misty — Badge Cascade | 15 290 (10 810–20 300) | 16 330 |
| beat_lt_surge — Badge Foudre | 20 540 (17 730–23 410) | 26 465 |
| beat_erika — Badge Prisme | 26 340 (22 720–28 590) | 33 195 |
| beat_koga — Badge Âme | 34 240 (30 190–37 130) | 44 085 |
| beat_sabrina — Badge Marais | 39 870 (34 790–43 410) | 52 820 |
| beat_blaine — Badge Volcan | 41 610 (36 610–45 540) | 56 625 |
| beat_viridian_giovanni — Badge Terre | 42 500 (37 520–46 350) | 58 630 |
| beat_lance | 51 080 (44 310–53 800) | 69 245 |
| beat_champion | 52 720 (45 400–56 350) | 71 875 |

L'équipe entière tombe K.O. 8 fois par partie en médiane, contre 3,5 avant : le professeur
s'entraîne moins et retente plus. À la Ligue, elle compte quatre Pokémon (cinq avec
Carapuce), dont deux combattent : le starter (niveau 58 à 65) et Électhor (53 à 57).

La série d'avant (graines 400 à 408) a fait 8 sur 9. Carapuce y était mort du poison pile
à la frontière de deux cartes, et le professeur attendait sans fin devant le message :
corrigé, avec un garde-fou général (B après 100 actions sans bouton). Les graines 500 à 508
n'avaient jamais servi.

### Où la baseline perd encore du temps

Plus aucun arrêt sur cette série, mais environ 14 échecs rattrapés par partie :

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
