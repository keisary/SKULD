# SKULD — Cadrage v3 : swing 1d multi-marché (avant refonte features / labels / modèles)

Statut : **cadrage en cours** (22/12/2026) — décisions prises par Jovanny + propositions de l'agent
à valider. Ce document précède toute refonte de l'architecture : on fixe **objectif → type de
trading → marchés → panier → horizons → véhicule → coûts → features → labels → modèles →
évaluation**. Rien n'est codé à partir d'ici avant validation des points marqués ⏳.

## 1. Objectif (recentré)

Transformer SKULD en un système de **prévision swing sur barres journalières** capable de
**gagner de l'argent net de coûts réels** sur un compte réel, et non seulement de produire des
scores statistiques.

- **Type de trading** : swing **1d** (horizon de détention 1 à 40 jours ouvrés, entrée/sortie sur
  close ou open).
- **Multi-marché** : FX + indices + métaux/énergie (CFD).
- **Long/short symétrique** (véhicule CFD).
- **3 axes de modélisation** (priorité 1) **relatif cross-sectionnel** + **directionnel** ;
  (priorité 2, socle de sécurité) **volatilité / queue**. Pas de microstructure, pas de tick.

## 2. Marchés et panier (validé par Jovanny le 22/12 : options incluses, actions CFD out)

Broker retenu : **Exness** (compte à définir : Raw Spread vs Standard). Véhicule : **CFD MT5**.
Actions CFD : **exclues** (spreads et financement trop lourds). Vrais futures : **non accessibles**
depuis le Togo → remplacés par les CFD indices.

### Panier proposé — 32 instruments

**FX (12)** : `EURUSD, USDJPY, GBPUSD, AUDUSD, USDCAD, USDCHF, NZDUSD, EURJPY, EURGBP, AUDJPY,
GBPJPY, EURCHF`
**Indices (12)** : `US500, NAS100, US30, GER40, UK100, FRA40, EU50, JP225, HK50, AUS200, CHINA50,
US2000`
**Métaux / énergie (8)** : `XAUUSD, XAGUSD, XPTUSD (platine), USOIL (WTI), UKOIL (Brent), NGAS,
[+2 métaux/énergie si dispo : XPDUSD palladium, et 1 autre — à confirmer]`

→ **32 instruments au total** (12 FX + 12 indices + 8 métaux/énergie).

> ⏳ À confirmer chez Exness avant de figer : symboles exacts disponibles (`XPTUSD`, `XPDUSD`,
> `CHINA50`, `US2000`, `FRA40`, `EU50`, `NGAS`), historique 1d disponible (≥ 10 ans visé),
> **spread réel par instrument** (Raw Spread vs Standard) et **taux de financement overnight**
> (swap) par instrument. Les instruments indisponibles seront retirés ; la liste sera figée avec
> les données de coûts collectées.

Principe : ~30–35 instruments **très liquides**, répartis pour capter des régimes et des thèmes
distincts (classes, blocs régionaux, énergie), pas « beaucoup de tout ».

## 3. Horizons

Décision : **h = 1, 5, 20, 40 jours** (4 semaines max).

⏳ **Horizon principal (le juge)** : recommandation de l'agent = **h = 20 jours** (~1 mois ; la
littérature momentum/trend y vit ; h=1 est trop coûteux en net). À trancher par Jovanny.
Les autres horizons = secondaires (information, pas juge), sans compter comme essais séparés pour
le DSR — une seule décision « horizon principal ».

## 4. Données

- **Prix** : OHLCV 1d Dukascopy (déjà sur disque, mêmes actifs que le panier pour FX / indices /
  métaux / énergie / crypto / bonds) → à recréer le panel du panier (32 instruments).
- **Actions CFD** : hors périmètre.
- **Tick / carnet** : hors périmètre (swing 1d).
- **Coûts réels** (à collecter, Exness) :
  - **spread** par instrument (mesure réelle, pas le spread médian 2016 de SKULD) ;
  - **commission** si compte Raw (par lot / par volume) ;
  - **financement overnight (swap)** × nombre de jours de détention — **poste absent de SKULD
    aujourd'hui**, crucial pour un swing tenu 5–40 jours ;
  - **slippage** : à modéliser (stress +0.5/+1/+2 bps par côté, comme la phase 2).
- **Filtre spread pré-test** : à refaire avec les spreads réels du broker (plafond pré-enregistré).
- **Macro / sentiment** : ersatz plus tard (versions supérieures), pas dans le socle.

## 5. Long/short — modalités (véhicule CFD, Exness)

- CFD = **short symétrique** par construction (pas d'emprunt de titres), marge obligatoire ;
  **financement overnight** dans les deux sens ; possible trésorerie négative sur CFD actions
  (hors périmètre).
- **Traduction des prédictions en trades** : poids signés par instrument (long les mieux classés /
  short les moins bien classés), comme `proj_beta_cls` de SKULD ; exposition dollar-neutre ou
  bêta-neutre à démontrer dans le module portefeuille.
- **Coût par position** : spread/commission à l'entrée + à la sortie + financement × jours.
- Le **short directionnel** est permis (axe directionnel) mais pas d'asymétrie de coût à modéliser
  au-delà du financement.

## 6. Features et labels — à discuter ensuite (canevas)

- **Features** (par actif, 1d, causales, calculées sur le train) : rendements à 1/5/20/40 jours,
  vol réalisée multi-échelle (RV, EWMA), trend/moyennes mobiles, momentum cross-sectionnel,
  z-scores, corrélations au marché, features de classe (vol, bêta, drawdown), saisonnalité ;
  à sélectionner/vérifier (importance, colinéarité, ablation).
- **Labels** : rendements futurs signés à h ; **rangs cross-sectionnels** (ce qui a fait le
  résultat de SKULD) ; éventuellement quantiles / triple-barrière pour les axes vol/queue.
- **⚠️ piège à ne pas répéter** : pas de momentum « return-based » non aligné (fuite de rendement
  futur) ; normalisation train-only ; purge H barres.

## 7. Modèles et architecture — à discuter après features/labels

Pistes ouvertes (décision ultérieure) : modèle **par classe** (FX / indices / matières premières)
vs **modèle global** cross-marché vs combinaison ; familles (GBM / lambdarank pour le rang,
directionnel, vol prévue en socle) ; IA au centre : à définir quelle brique porte l'IA.
**Interdit de redémarrer l'ancienne architecture par défaut** : on repart du cadrage.

## 8. Évaluation (critères pré-enregistrés — à ajuster au swing 1d)

- **Juge unique** : P&L net après coûts réels (spread + commission + financement + slippage),
  sur l'horizon principal, sur le harnais propre hérité (`src/skuld/evalp.py` : grille jours
  ouvrés, périodes disjointes, rendements simples, HAC, benchmark EW, bêta/alpha, Sharpe couvert
  roulant, DSR à N compté, null permutation, stress coûts ×2/×3).
- **Critères de passage** (proposition à valider) : α t_hac > 2 ET Sharpe couvert roulant > 0.5
  ET DSR@N ≥ 0.95 ET folds tous positifs ET tient au stress coûts, hors null permutation ;
  **et** P&L net positif en paper trading / compte réel (preuve d'argent).
- **Capacité** : estimer le capital que le signal supporte (turnover faible en swing → favorable).
- **Essais comptés** : `docs/TRIALS.md` repart de N = 0 pour la refonte (ou conserve l'historique
  en référence).
- **Preuve d'argent** : paper trading 1–3 mois sur comptes démo Exness avant tout euro.

## 9. Points tranchés vs ouverts

| point | état |
|---|---|
| type : swing 1d, multi-marché, long/short CFD | ✅ tranché |
| axes : relatif + directionnel (priorité), vol/queue (socle) | ✅ tranché |
| marchés : FX + indices + métaux/énergie ; actions out | ✅ tranché |
| panier 32 instruments (liste §2) | ✅ validé, ⏳ disponibilité/coûts Exness à vérifier |
| horizons : 1, 5, 20, 40 | ✅ tranché ; ⏳ **horizon principal** (reco h=20) |
| véhicule : CFD MT5 Exness (Raw vs Standard) | ✅ broker ; ⏳ type de compte |
| coûts : spread + commission + financement + slippage | ⏳ collecte réelle Exness |
| features / labels | ⏳ à discuter ensuite |
| architecture / modèles | ⏳ après features/labels |
| critères de passage / N compté / preuve paper | ⏳ à valider |
