# camera-archive

Archive horodatee pour une camera de quartier. Indexe des fichiers video deja
enregistres, retrouve le moment precis d'un incident et exporte le clip original
autour de ce moment.

Tout reste sur la machine: aucun envoi sur Internet, aucun compte, aucune base de
visages. L'outil ne nomme personne et ne stocke aucune empreinte faciale.

## Ce que fait le programme

- lit n'importe quel format que FFmpeg sait decoder (mp4, mkv, avi, ts...),
  y compris les gros fichiers, et reprend l'indexation apres une interruption;
- analyse quelques images par seconde sur une image reduite, jamais sur du 1080p
  plein;
- detecte les personnes avec YOLOv8n (ONNX Runtime, CPU) et ecrit dans SQLite:
  heure a la seconde, camera, boite, vignette, duree du passage;
- cherche par date et par heure, et affiche une frise par camera;
- exporte le clip original autour d'un passage, en copie de flux, avec une fiche
  horodatee a cote du fichier.

## Installation

Deux facons, au choix.

**L'installateur.** Lancer `camera-archive-installateur.exe`, choisir le dossier,
terminer. Il pose l'application, les deux modeles, FFmpeg et le moteur d'analyse
dans `%LOCALAPPDATA%\Archive camera`, cree un raccourci sur le bureau et dans le
menu Demarrer, et un desinstallateur. Aucun droit administrateur demande.

**Le zip.** Dezipper `camera-archive-windows.zip` ou vous voulez. Tout est dedans.

Dans les deux cas: pas de Python, pas de runtime a installer, pas de compte.

## L'interface

Double-cliquez sur l'application: elle s'ouvre en francais, sans ligne de
commande. Cinq ecrans:

- **Archive**: ouvrir des videos, lancer l'indexation, suivre la progression
  image par image et le nombre de passages trouves;
- **Recherche**: une date, une plage horaire, la liste des passages avec leur
  vignette, et un bouton pour exporter le clip autour du moment choisi. Le
  fichier sort avec l'heure et la camera dans son nom, par exemple
  `2026-12-30_18-04-31_cam-quartier.mp4`;
- **Groupes**: les passages qui se ressemblent, avec deux boutons par groupe:
  valider, ou dire "pas la meme personne" pour ecarter un passage;
- **Reglages**: dossier de l'archive, seuil de regroupement, images par seconde;
- **Diagnostic**: un bouton qui dit ce qui manque (FFmpeg, modeles, moteur
  d'analyse, base) en francais, sans jargon. Le meme bouton est en haut de
  chaque ecran.

Regles d'affichage tenues: rythme de 8 et 4 pixels, deux graisses au maximum,
contraste d'au moins 4,5 pour 1, animations de 80 ms, aucune barre de defilement
horizontale a 390 pixels de large, actions principales toujours visibles.

## Utilisation

Indexer un fichier video, en donnant l'heure reelle de la premiere image:

```powershell
.\camera-archive.exe index D:\videos\cam1-2026-12-30.mp4 --start "2026-12-30 18:00:00" --camera entree
```

Sans `--start`, l'heure de modification du fichier sert d'heure de depart.

Retrouver ce qui s'est passe entre 18h et 19h:

```powershell
.\camera-archive.exe search --from "2026-12-30 18:00" --to "2026-12-30 19:00"
```

Voir la journee heure par heure:

```powershell
.\camera-archive.exe timeline --day 2026-12-30
```

Exporter le clip autour du passage 12 (3 secondes de marge de chaque cote):

```powershell
.\camera-archive.exe export --passage 12 --out incident.mp4
```

Mesurer la vitesse reelle sur la machine:

```powershell
.\camera-archive.exe bench D:\videos\cam1.mp4
```

## Les commandes

| Commande | Role |
| --- | --- |
| `index <video>` | analyse une video et remplit l'index |
| `search` | liste les passages d'une plage horaire |
| `timeline` | frise par heure et par camera |
| `export` | copie le clip original autour d'un passage |
| `bench` | mesure images/s et ms par image |
| `verify` | verifie que l'index contient bien des passages |
| `group` | regroupe les passages qui se ressemblent (`--threshold`, `--save`, `--validate`) |
| `doctor` | verifie FFmpeg, les modeles, le moteur d'analyse et la base |
| `gui` | ouvre l'interface (c'est ce qui se passe sans argument) |
| `info` | resume de la base |

Options de `index`: `--db`, `--camera`, `--start`, `--fps` (2 par defaut),
`--width` (320 par defaut), `--conf` (0.35), `--model`, `--thumbs`,
`--limit-seconds`.

## L'index

Une base SQLite, `index.db` par defaut. Trois tables:

- `sources`: un fichier video, sa camera, sa duree, son heure de depart, jusqu'ou
  l'indexation est allee;
- `detections`: chaque personne detectee sur chaque image analysee (instant,
  score, boite normalisee);
- `passages`: un passage de personne, avec debut, fin, duree, meilleure image et
  vignette.

Un passage est un suivi: les detections successives d'une meme personne sont
reliees quand leurs boites se recouvrent d'une image a l'autre.

## Reglages qui comptent

- `--fps` (defaut 3): plus haut, meilleur suivi et plus de calcul. Le suivi
  apparie les detections par recouvrement des boites ET par distance des centres,
  donc une personne qui marche vite n'est plus coupee en plusieurs passages.
- `--width` (defaut 320): largeur de l'image analysee. Le modele actuel impose
  une entree de 640 px, donc l'image est agrandie avant l'inference; c'est le
  cout principal.
- `--conf` (defaut 0.35): seuil de detection. Plus bas, plus de detections et
  plus de faux positifs.

## Regroupement par apparence, sans visage

Chaque passage recoit une signature d'apparence: le recadrage du corps (8 pour
cent de marge) passe dans un modele de re-identification de personnes (OSNet-AIN
x1.0), qui rend 512 valeurs. Deux passages se ressemblent quand le cosinus entre
leurs signatures depasse un seuil.

```powershell
.\camera-archive.exe group --threshold 0.75
.\camera-archive.exe group --threshold 0.75 --save
.\camera-archive.exe group --validate 3
```

Aucun visage n'est utilise et aucune identite n'est enregistree: c'est une
signature d'apparence, pas une reconnaissance faciale.

Le seuil compte beaucoup. Mesure sur une video de test de 49 secondes, 7 passages:

| Seuil | Resultat |
| --- | --- |
| 0,60 | un seul groupe: tout se ressemble, inutilisable |
| 0,70 | 5 groupes, dont un faux regroupement (un homme en chemise blanche avec une femme en haut bleu) |
| 0,75 | 6 groupes, une seule paire regroupee |
| 0,80 | 7 groupes: plus aucun rapprochement |

Le seuil utile depend de la camera, de la lumiere et de la taille des personnes a
l'image. Il se calibre sur ses propres videos, et le resultat se valide a l'oeil:
c'est pour ca que la validation manuelle existe.

## Ce qui n'est pas fait

- pas d'interface graphique: c'est la ligne de commande, volontairement, pour
  mesurer d'abord sur la machine;
- le regroupement par apparence donne des faux positifs: il sert a proposer des
  rapprochements, pas a affirmer une identite;
- pas d'installateur Windows, seulement un zip;
- l'export est une copie de flux: l'heure et la camera sont dans le nom du
  fichier et dans la fiche `.txt` a cote, pas incrustees dans l'image (les
  incruster demanderait un reencodage, donc une perte).

## Compiler

```
cargo build --release
cargo test
```

Le binaire a besoin de `ffmpeg.exe`, `ffprobe.exe` et `onnxruntime.dll` a cote de
lui, ou dans le PATH. Les modeles sont `models/yolov8n.onnx` (detection) et
`models/osnet_ain_x1_0.onnx` (apparence).

Le fichier `.github/workflows/build.yml` compile sur un runner Windows, verifie
que le programme demarre, indexe une vraie video, exporte un clip, et produit le
zip. Rien n'est livre sans que ce workflow soit vert.
