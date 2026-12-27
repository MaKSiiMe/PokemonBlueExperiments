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
| `NavigationSkill` | `skills/navigation.py` | plus court chemin sur les grilles de la Phase 2 (warps, connexions, corniches, PNJ en direct), replanification, contournement d'un PNJ qui bloque, sortie d'un warp sur lequel on vient d'arriver, aborder un objet (y compris par-dessus un comptoir), demande de Coupe/Surf/Force ; portes à Carte Magnétique ou à quiz, rochers poussés jusqu'à leur interrupteur, barrières du Manoir, trous |
| `BattleSkill` | `skills/battle.py` | attaque = multiplicateur de type Gen 1 × puissance × STAB × précision × rapport de stats, PP et Entrave pris en compte ; soin avant le coup qui mettrait K.O. (plus gros coup déjà reçu de cet adversaire), avec l'objet le moins fort qui suffit ; changement si un remplaçant est nettement mieux placé ; Ball sur l'espèce visée par l'objectif ; fuite des combats sauvages inutiles ou mal engagés ; nouvelle attaque apprise si elle bat la plus faible |
| `DialogSkill` / `dialog_button` | `skills/dialog.py` | A sur les textes ; OUI sauf surnom ; SOIGNER chez l'infirmière ; B sur un menu inattendu |
| `HealSkill`, `TrainSkill` | `skills/field.py` | Centre Pokémon le plus proche ; allers-retours dans l'herbe (ou une grotte) jusqu'au niveau visé |
| `TeachMoveSkill`, `FieldMoveSkill`, `BuySkill`, `MedicineSkill` | `skills/menus.py` | apprendre une CS ou une CT (oubli de l'attaque la moins utile, jamais d'une CS), utiliser Coupe/Surf/Force depuis le menu Équipe, vendre et acheter, soigner avec le sac hors combat |
| `TrashCanSkill` | `skills/puzzles.py` | énigme des poubelles de Carmin, résolue « en joueur informé » (table `GymTrashCans` de pokered, jamais les index cachés en RAM) |

Les menus sont lus à l'écran (`skills/menu_reader.py` : curseur ▶, options alignées,
texte décodé par la charmap pokered), jamais pilotés par des séquences aveugles.

### Stratégie — `pokeblue/orchestrator/strategy.py`

Règles, dans l'ordre, réévaluées à chaque point de décision :

1. équipe vide → jalon courant (le starter) ;
2. dans les salles de la Ligue (sans retour) → Rappel ou soin du sac entre deux combats ;
   ailleurs, PV d'un combattant sous 50 %, Pokémon K.O. ou moins de 3 PP offensifs →
   infirmière la plus proche **à qui l'on peut parler** (seuil relevé à 90 % juste avant
   un combat de jalon si elle est à moins de 60 cases) ;
3. CS dans le sac + badge, ou Tonnerre pour Électhor → l'apprendre ; réserve de soins
   entamée → boutique la plus proche qui en vend (`data/items/marts.asm`), en vendant ce
   que l'agent n'utilise jamais ; avant la Ligue : 3 Rappels et jusqu'à 20 Guérisons ;
4. niveau maximal sous le niveau conseillé du jalon (`required_level`) → entraînement
   dans l'herbe atteignable la plus proche dont les sauvages ne sont pas trop forts, ou
   dans une grotte si l'herbe est derrière une barrière refermée ;
5. sinon → objectif du jalon : champ `approach` / `steps` de `progression.yaml` (case
   de déclenchement d'un script relevée dans `scripts/*.asm`, objet à aborder, skill
   dédié), ou par défaut parler au dresseur ciblé, ou entrer dans la carte cible.

Le choix du starter (Bulbizarre, efficace contre Pierre et Ondine et capable d'apprendre
Coupe) est une décision de la baseline, écrite dans `progression.yaml`.

L'équipe tient en trois Pokémon, tous reçus ou capturés sur le trajet : le starter ;
Lokhlass (offert à Sylphe SARL), qui ne sert qu'à Surf et Force ; Électhor (Centrale,
niveau 50), pris avec la Master Ball du président de Sylphe et qui apprend la CT24 de
Major Bob. Avec le starter seul, 4 parties sur 6 restaient bloquées devant Auguste.

### Orchestrateur — `pokeblue/orchestrator/core.py`

Ordre de priorité à chaque pas : combat → transition (on attend) → capacité de terrain
demandée → décision (si point de décision) → dialogue non géré par le skill → skill
actif. Tout `FAILURE`/`TIMEOUT` est journalisé avec un savestate. Après 3 échecs
consécutifs du même objectif, une marche aléatoire de 24 pas est intercalée ; après 12
échecs consécutifs, ou 20 000 actions sans nouveau jalon, le run s'arrête (`stuck`,
`stalled`) : l'orchestrateur ne reste jamais bloqué indéfiniment.

## Évaluation

```bash
pokeblue eval --runs 8 --workers 8          # configs/eval/baseline.yaml
pokeblue run --start-state <savestate d'échec>   # rejouer un échec
```

Chaque run part de `states/PokemonBlue.gb.state` (nouvelle partie à Bourg Palette) et
attend 0 à 600 frames tirées de sa graine : le générateur aléatoire du jeu avance à
chaque frame, donc rencontres, dégâts et coups critiques diffèrent d'un run à l'autre.
Une action dure 24 frames (0,4 s de jeu).

### Résultats (2026-12-27, 10 runs, graines 300 à 309, starter Bulbizarre)

**10 parties sur 10 battent le Champion** depuis la nouvelle partie, sans intervention :
71 900 actions en médiane (65 610 à 76 330), soit environ 8 h de jeu, et 16 minutes de
calcul pour les 10 parties en parallèle.

| jalon | runs | actions : médiane (min–max) |
|---|---|---|
| beat_brock — Badge Roche | 100 % | 8 415 (7 460–10 240) |
| beat_misty — Badge Cascade | 100 % | 16 330 (14 300–22 830) |
| beat_lt_surge — Badge Foudre | 100 % | 26 465 (21 270–32 850) |
| beat_erika — Badge Prisme | 100 % | 33 195 (29 230–38 760) |
| beat_koga — Badge Âme | 100 % | 44 085 (39 880–48 610) |
| catch_zapdos | 100 % | 51 595 (46 500–55 720) |
| beat_sabrina — Badge Marais | 100 % | 52 820 (47 720–56 950) |
| beat_blaine — Badge Volcan | 100 % | 56 625 (51 050–63 480) |
| beat_viridian_giovanni — Badge Terre | 100 % | 58 630 (53 110–65 620) |
| beat_lorelei | 100 % | 66 425 (62 560–72 160) |
| beat_champion | 100 % | 71 875 (65 610–76 330) |

Équipe entièrement K.O. (retour au Centre) : 3,5 fois par partie en médiane (1 à 8).
À la Ligue, l'équipe compte toujours trois Pokémon : Florizarre niveau 58 à 62, Électhor
55 à 58, et Lokhlass resté au niveau 15.

Ces dix parties sont neuves : la mise au point s'est faite sur d'autres graines (200 à
209, où 7 parties sur 10 se bloquaient sur trois défauts depuis corrigés).

### Où la baseline casse

Plus aucun arrêt, mais du temps perdu (environ 15 échecs rattrapés par partie) :

- **Couloirs étroits avec PNJ mobiles** (Forêt de Jade, case (1,18) ; Route 24) :
  « aucun chemin » tant que le PNJ bloque. Rattrapé par la patience de replanification,
  puis par la marche aléatoire.
- **Achats à l'unité** : 20 Guérisons au Plateau Indigo dépassent le budget du skill de
  1 500 actions dans 6 achats ; l'achat reprend ensuite.
- **Trajets à pied** : ni vélo, ni Vol, ni Repousse. Après Électhor, la navigation prend
  plus de 40 % des actions.
- **Options du jeu par défaut** : texte moyen et animations de combat, alors que les
  combats font la moitié des actions.
- **Simplifications connues** : la Grotte est traversée sans Flash ; seul Bulbizarre a été
  évalué jusqu'au Champion.

### Bugs de données révélés par la baseline (corrigés)

- `UNDERGROUND_PATH_ROUTE_7` recevait les warps de son double inutilisé
  `UndergroundPathRoute7Copy` : le générateur prend maintenant le header que
  `MapHeaderPointers` associe à chaque carte (test de non-régression ajouté).
- Après une défaite, le rival de l'Océane reste affiché devant la porte du capitaine :
  la porte était vue comme bloquée. Une étape `steps` renvoie sur la case qui relance
  le combat.
