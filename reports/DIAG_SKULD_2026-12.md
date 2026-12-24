# SKULD v3 — DIAGNOSTIC APPROFONDI (2026-12-24)

Périmètre : meilleur candidat `A2 panel_tf_torch` **MSE ensemble** (SR 1,015 ; `docs/EXP_V3_PANEL_TF_TORCH.md`)
+ coûts réels et solidité. **Rappel : aucun hold-out scellé sur v3 — les 5 folds OOS 2017-2026 ont déjà
été évalués en walk-forward ; tout ce qui suit est du diagnostic, pas une validation indépendante.**
Scripts : `scripts/audit_a2.py`, `scripts/audit_tf_epochs.py`, `scripts/audit_combo_d1d2.py`,
`scripts/audit_vif.py`, `scripts/exp_v3_panel_tf_torch.py` (re-run). JSON : `reports/audit_a2_metrics.json`,
`reports/audit_tf_epochs.json`, `reports/audit_combo_d1d2.json`, `reports/audit_vif.json`,
`reports/audit_listnet_tau05.json`, `reports/_audit_retrain_mse.json`.
**Reproduction** : ré-entraînement complet 5 folds × 3 seeds GPU → `_audit_retrain_mse.json` : SR 1,015,
t 3,62, α t 3,39, IC 0,0699 — identique au rapport d'origine (1 081,3 s ; 39 s/fold/seed).

---

## 0. Résumé exécutif

| question | réponse chiffrée |
|---|---|
| Coûts de financement (swap) supportés ? | Swap uniforme 1 %/an → SR **0,839** ; 2 % → **0,662** ; 3 % → **0,486** ; 5 % → **0,133**. Grille par classe S1/S2/S3 → **0,767 / 0,633 / 0,437**. Commission 2 bps/face → 0,952. Combo S2 + 1 bp → **0,602**. **Le candidat ne survit pas à un swap réaliste ≳ 2 %/an.** |
| DSR au vrai N ? | **DSR@45 = 0,857** (vs 0,917 affiché à N=22) ; **@248 = 0,663** ; @50 = 0,847. **Gate DSR non passé.** |
| Pourquoi `best_epoch 1–2` ? | Distribution réelle sur 15 fits : **1(×2), 2(×2), 3(×2), 4, 5, 6, 7(×2), 8, 10, 14, 17** — pas 1–2 partout. L'arrêt sur MSE de validation quasi plat (0,0840–0,0850 vs constante 0,0832) est bruité → epochs précoces par hasard. IC val @best 0,049 / IC test @best 0,046 (moyennes). Les folds tardifs (f3–f5, best 4–17) portent le signal (IC val 0,06–0,12). Norme des poids 8,1 → 15,7 ; norme du gradient 0,26 → 0,11. |
| Attribution | **84 % du net vient des indices**, 15 % métaux, ~0,6 % FX. Top : AUS.IDX +0,109, ESP +0,080, XAG +0,073, FRA +0,071, EUS +0,071. Pires : NZD-JPY −0,037, USSC2000 −0,029, USD-JPY −0,024, LIGHT −0,019, GBP-USD −0,016. Régimes : bas 0,566 / mid 0,634 / **haut 1,632**. Sans GAS/XPT/XAG : **SR 0,935** (α t 2,82 ; DSR@45 0,777). |
| Facteurs | corr EW 0,479 (β 0,261, t 4,74) ; S&P 0,531 ; USD −0,299 ; lowvol −0,316 ; trend −0,220 ; gold 0,232 ; mom 0,127 ; meanrev 0,094. |
| Stats | win rate (périodes) 58,6 % ; profit factor 2,21 ; coût moyen **3,21 bps/période** ; turnover 1,406 ; exposition brute 1,000. |
| Sensibilité q (post-hoc) | q=0,10 : SR **1,269** (t 4,86, α t 5,25, DSR@45 0,980) ; 0,15 : 1,015 ; 0,20 : 1,137 ; 0,25 : 1,198. ⚠️ scan post-hoc sur le test → non validé. |
| ListNet vs MSE | τ=0,5 (seed 0) : SR +0,015, IC −0,001. **Mais l'early stopping sur val MSE est inadapté à ListNet** (MSE val 0,24–0,32 vs const 0,083 → arrêt à l'epoch 1 systématique). Le « échec ListNet » est confondu. |

---

## A1 — Coûts réels Exness : ce qui est mesuré, ce qui ne l'est pas

- **Aucune API/quote Exness n'a été branchée** : les swaps et commissions ne sont pas des chiffres
  Exness vérifiés → **scénarios de sensibilité**, pas des coûts réels. (Commissions : les comptes
  standard Exness sont sans commission explicite ; les comptes Raw ont ~3,5 $/lot/face — non vérifié ici.)
- Modèle : chaque période de 20 jours ouvrés (h=20, 128 périodes), ajustement
  `pnl_adj = pnl − (taux_annuel × 20/252) × exposition_brute_classe`. Base hors financement :
  SR 1,015 / ann 5,74 % / vol 5,67 % / maxDD −5,9 %.

| scénario (taux annuel uniforme) | Sharpe | ann. ret |
|---|---:|---:|
| 0 % | 1,015 | 5,74 % |
| 1 % | 0,839 | 4,76 % |
| 2 % | 0,662 | 3,76 % |
| 3 % | 0,486 | 2,76 % |
| 5 % | 0,133 | 0,76 % |

| grille par classe (annuel) | FX | Indices | Métaux/énergie | Sharpe | ann. ret |
|---|---:|---:|---:|---:|---:|
| S1 | 0,5 % | 2 % | 3 % | **0,767** | 4,0 % |
| S2 | 1 % | 3 % | 4 % | **0,633** | 3,0 % |
| S3 | 2 % | 4 % | 6 % | **0,437** | 1,7 % |
| S2 + commission 1 bp/face | 1 % | 3 % | 4 % | **0,602** | 3,4 % |

Commissions seules (turnover 1,406/période) : 0,5 bp → 1,000 ; 1 bp → 0,984 ; 2 bps → 0,952.
**Conclusion** : en brut le candidat est solide ; mais chaque 1 %/an de financement coûte ≈ 0,165 de
Sharpe. Un swap moyen réaliste n'est pas prouvé ici — **NON MESURÉ côté Exness** ; c'est le premier
point à instrumenter en réel (étape 4.2) avant toute conclusion économique.

## A2 — DSR au vrai N

`deflated_sharpe_ratio(pnl, N)` (`skuld/metrics.py`) sur la série nette du MSE ensemble :

| N | DSR |
|---:|---:|
| 22 (rapport d'origine) | 0,917 |
| **45 (essais v3)** | **0,857** |
| 50 (après essais adverses : combo + q-grid + τ) | 0,847 |
| 248 (v3 + phase 2) | **0,663** |
| 15 / 30 / 50 | 0,942 / 0,893 / 0,847 |

→ **le gate DSR ≥ 0,95 n'est pas atteint**, même à N=45.

## A3 — Pourquoi `best_epoch = 1–2` ?

Re-entraînement diagnostic (5 folds × 3 seeds, `audit_tf_epochs.py`) : à chaque époque val MSE,
val IC (Spearman moyen par date vs cible), test IC (vs z_h20), ‖W‖₂ et ‖∇‖₂ (moyenne, avant clipping).

- `best_epoch` par fit : f1/s0 1, f1/s1 2, f1/s2 8, f2/s0 1, f2/s1 3, f2/s2 2, f3/s0 4, f3/s1 5,
  f3/s2 6, f4/s0 7, f4/s1 3, f4/s2 7, f5/s0 17, f5/s1 14, f5/s2 10.
- **MSE de validation ≈ plat au-dessus de la constante** : 0,0842 (ép.1) → 0,0845–0,0854 (ép.2–9) ;
  la constante = 0,0832. Seuls les folds f3–f5 descendent à 0,0824–0,0832 en fin de curso.
  → l'early stopping sélectionne du **bruit d'époque** (règle d'amélioration 1e-6).
- IC val moyen par époque (tous fits) : 0,0145 (ép.1) → 0,0101 (ép.2) → 0,017–0,021 (ép.4–8)
  → 0,027–0,045 (ép.10–13). IC test : 0,018 (ép.1) → 0,048 (ép.5) → 0,043–0,055 (ép.10–15).
  → **les époques 1–2 ne portent presque aucun signal** ; le modèle final tire son Sharpe de f3–f5
  (best epochs 4–17) et de l'ensemble de 3 seeds.
- ‖W‖₂ : 8,09 (ép.1) → 9,3 (ép.8) → 15,7 (ép.25) ; ‖∇‖₂ : 0,26 → 0,11. Le modèle est en régime
  d'entraînement précoce (faible SNR), pas convergé — d'où des epochs « best » erratiques.
- **Conclusion** : le `best_epoch 1–2` du rapport n'est pas un bug isolé ; c'est un
  **critère d'arrêt mal adapté** (MSE de validation ~constante) + un signal faible.
  Le réparer (arrêt sur **IC de validation**, ou plateau glissant) changerait les modèles retenus.
  *Grille lr/dropout/wd 10×, weight_decay 10⁻², cosine, early stop sur val IC : NON EXÉCUTÉE.*

## A4 — Attribution complète du MSE ensemble

### Par classe (net sur 128 périodes, en unités de rendement cumulé)
| classe | brut | coût | net | part du net |
|---|---:|---:|---:|---:|
| index (12) | 0,511 | 0,021 | **0,491** | **84,0 %** |
| metal (7) | 0,102 | 0,012 | 0,090 | 15,4 % |
| fx (12) | 0,013 | 0,009 | 0,004 | 0,6 % |

### Top / bottom actifs (net cumulé)
- Top 5 : AUS.IDX-AUD **+0,1093**, ESP.IDX-EUR +0,0801, XAG-USD +0,0729, FRA.IDX-EUR +0,0712,
  EUS.IDX-EUR +0,0709.
- Bottom 5 : NZD-JPY −0,0367, USSC2000.IDX-USD −0,0288, USD-JPY −0,0243, LIGHT.CMD-USD −0,0192,
  GBP-USD −0,0163.
- Les 3 actifs les plus chers (GAS 32,9 bps, XPT 29,4, XAG 21,9) : testés séparément —
  **sans eux : SR 0,935 (t 3,45, α t 2,82, β 0,253, turnover 1,403, DSR@45 0,777)**, soit −0,08 de
  Sharpe. XAG est même un des meilleurs contributeurs nets (+0,073) malgré son spread.

### Régimes de volatilité (terciles de `cs_mkt_vol_20`, seuils 0,00811 / 0,01021)
| tercile | n | Sharpe | ann. ret | vol |
|---|---:|---:|---:|---:|
| bas | 43 | 0,566 | 2,0 % | 3,6 % |
| mid | 42 | 0,634 | 3,3 % | 5,2 % |
| **haut** | 43 | **1,632** | 11,8 % | 7,3 % |

→ le candidat est un **portefeuille de crise / haute vol** : il gagne quand la vol de marché est haute.

### Facteurs (corrélation, bêta HAC, t) — `pnl` net vs facteurs
| facteur | corr | β | t_β |
|---|---:|---:|---:|
| EW long | 0,479 | 0,261 | 4,74 |
| S&P (USA500) | 0,531 | 0,173 | 4,55 |
| USD (jambe USD) | −0,299 | −0,311 | −1,90 |
| lowvol L/S | −0,316 | −0,150 | −3,38 |
| trend 20/60 L/S | −0,220 | −0,127 | −3,29 |
| gold (XAU) | 0,232 | 0,085 | 2,25 |
| mom 12-1 L/S | 0,127 | 0,063 | 1,69 |
| meanrev 5 L/S | 0,094 | 0,055 | 1,25 |

### Stats trading
- win rate (périodes) **58,6 %** ; profit factor **2,206** ; n 128.
- coût moyen **3,21 bps/période** (max 6,08) ; turnover 1,406 ; exposition brute 1,000 (nette 0).
- **PBO : NON MESURÉ** (séries P&L par essai non stockées) ; **SPA v3 : NON MESURÉ**.

### Sensibilité q (post-hoc, sur le même test)
| q | Sharpe | t_hac | α t | turnover | DSR@45 |
|---:|---:|---:|---:|---:|---:|
| **0,10** | **1,269** | 4,86 | 5,25 | 1,552 | **0,980** |
| 0,15 | 1,015 | 3,62 | 3,39 | 1,406 | 0,857 |
| 0,20 | 1,137 | 3,18 | 2,22 | 1,208 | 0,927 |
| 0,25 | 1,198 | 3,40 | 2,24 | 1,112 | 0,946 |

⚠️ q=0,10 est un choix **post-hoc** (la grille est un scan sur le test) : il ne peut pas être
présenté comme validé ; il faudrait le sélectionner sur validation interne (ou de nouveaux folds).

## A5 — ListNet (−0,346) vs MSE (+1,015) : diagnostic

- Test τ=0,5 (seed 0, même protocole) : **SR +0,015, t 0,04, α t −0,30, IC −0,0012, IC reb +0,0168**.
- **Confondant majeur** : l'early stopping utilise le **MSE de validation sur la cible rang [−0,5 ; 0,5]**
  alors que les sorties ListNet ont une échelle libre → val MSE **0,24–0,32** contre constante 0,083,
  jamais améliorée → arrêt à l'**epoch 1** sur les 5 folds (avec τ=0,1 comme avec τ=0,5).
  Les deux runs ListNet sont donc des modèles d'1 époque, non convergés.
- Distribution des scores : `mean_pred_std` ListNet 0,240 (seeds 0/1/2) vs MSE 0,031/0,033/0,045 ;
  ensemble 0,243 vs 0,216. Aucune date à score constant dans les deux cas.
- **Non exécuté** : τ ∈ {0,5 ; 1,0} avec early stopping sur loss ListNet ou IC ; loss d'IC
  différentielle (corrélation de Pearson cross-section) ; loss d'utilité nette différentiable
  intégrant `c_i |Δw_i|`.
- Lecture honnête : **on ne peut pas conclure que ListNet est mauvais** — le protocole d'arrêt ne lui
  laisse qu'une époque.

## B — Combinaisons et colinéarité

### B2a — D1 (103 features) + D2 (label riskadj5) — LightGBM, mse lr 0.02 n 100 (`audit_combo_d1d2.json`)
| essai | SR | t_hac | α t | IC (t) | DSR@46 | folds | null p |
|---|---:|---:|---:|---:|---:|---|---:|
| audit/combo_d1d2_riskadj5 | 0,525 | 1,85 | 1,22 | 0,0686 (2,23) | 0,275 | 0,55/0,76/−0,67/2,05/0,27 | 0,020 |

→ **les effets ne s'additionnent pas** : D2 seul 0,710 > combo 0,525 ≈ D1 seul 0,533. Le label
riskadj5 est le plus fort facteur ; lui ajouter les 49 features cross-asset ne l'améliore pas.
(1 essai compté → N 46.)

### B2b / B2c — NON EXÉCUTÉS
- Features D1 dans le Transformer PyTorch (ensemble 5 seeds) : **NON FAIT**.
- Ensemble hybride (rangs Transformer + specialists_pooled 0,760) : **NON FAIT** (prédictions
  spécialisées à régénérer). CatBoost/XGBoost : **non installés**.

### B3 — Colinéarité / VIF (54 features v3, panel 2017+, n=77 762 ; `audit_vif.json`)
- **Colinéarités exactes (VIF ≈ 10¹²)** : `ret_20 = cs_ret20_rel + cs_mkt_ret_20` ; et les
  chandeliers `body_frac` / `upper_wick` / `lower_wick` (combinaisons linéaires exactes).
- **21 features avec VIF > 10** (31 > 5) : ret_20, body_frac, upper_wick, lower_wick, cs_mkt_ret_20,
  cs_ret20_rel, parkinson_20, garman_klass_20, atr_14_pct, cs_atr_14_pct, rv_20, cs_parkinson_20,
  cs_rv_20, rv_60, cs_rv_60, rv_10, cs_vol_rel, ret_60, cs_rv_10, drawdown_20, cs_ret60_rel.
- Paires les plus corrélées : garman_klass_20 ↔ parkinson_20 **0,997** ; cs_atr_14_pct ↔ cs_parkinson_20
  0,984 ; cs_atr_14_pct ↔ cs_rv_60 0,964 ; cs_parkinson_20 ↔ cs_rv_20 0,964 ; cs_atr_14_pct ↔ cs_rv_20 0,955 ;
  **5 paires |corr| > 0,95 et 19 > 0,90**.
- **SHAP** : déjà présent pour D1 (103 features, `reports/exp_v3_diag_d1.json`, `importance_shap_top40`) ;
  SHAP spécifique au modèle 54 features : **NON RECALCULÉ ici**.

## C — Enrichissement des données : proposé, non exécuté

- **NON FAIT** dans cette passe : téléchargement VIX complet (FRED `VIXCLS`), courbes de taux (US 2Y/10Y,
  DE, JP, UK), crédit HY/IG, COT CFTC aligné à la date de publication (mercredi → parution vendredi),
  univers élargi. Le stockage est débloqué mais aucune série n'a été ingérée.
- **Protocole proposé (réserve future / paper trading)** :
  1. À partir de la date T0 (premier jour après ce rapport), geler un **hold-out prospectif** : ne
     jamais l'utiliser pour un choix ; le lire une seule fois à échéance (12 mois).
  2. Paper trading sur les 31 CFD (Exness demo) avec les poids exacts du candidat (q, invvol, h=20),
     journal des exécutions et des swaps réels → coûts mesurés, pas modélisés.
  3. Critères pré-enregistrés : net > 0 sur 12 mois, Sharpe couvert roulant > 0,5, écart réalisé/simulé
     documenté, DSR recalculé au N courant.
  4. Toute variante (q, features, seeds) testée avant T0 est comptée dans N ; après T0, aucune
     modification du modèle sans nouvelle réserve.

## Registre des essais ajoutés par cet audit
- audit/combo_d1d2_riskadj5 (1) ; q-grid 0,10/0,20/0,25 (3) ; ListNet τ=0,5 seed 0 (1) → **N 45 → 50**.
  Le DSR du candidat au N=50 est **0,847** (voir §A2).

## Limites de ce diagnostic
- Tout est mesuré sur les mêmes folds OOS déjà lus (aucun hold-out scellé) → **surestimation possible**.
- Swaps/commissions Exness : scénarios, pas de données réelles.
- Grille lr/dropout/wd/cosine/early-stop-IC : non exécutée (coût GPU ~2–3 h).
- Loss IC différentielle / utilité nette : non implémentées.
- D1→Transformer, ensemble hybride, CatBoost/XGB, SHAP 54 features, données macro : non exécutés.
- PBO, SPA, attribution par régime au-delà des terciles : non mesurés.
