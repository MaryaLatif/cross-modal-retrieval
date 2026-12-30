# Plan de la vidéo

Durée cible pour le rendu final : 10–15 min.  
Chaque membre apparaît et parle au moins une fois.  
Le code doit **tourner à l’écran** (terminal), pas seulement des slides.

Ce plan suit la structure demandée : problème, données, méthode, résultats, limites.  
Il pourra être allongé plus tard avec CLIP, les ablations et 5 cas d’échec.

---

## 1. Problème (1 min 30)

**À l’écran :** titre, 1 image Flickr + 2–3 légendes, puis une requête texte.

**À dire :**
- On veut de la recherche cross-modale : texte → image, et image → texte.
- Comparer des pixels ne suffit pas : deux photos du même chien peuvent être très différentes.
- Il faut un espace d’embeddings commun, où une image et sa légende sont proches (similarité cosinus).
- Lien cours : embeddings, retrieval, loss contrastive CLIP (séance embeddings / multimodal).

**Qui parle :** membre présentation / motivation.

---

## 2. Données (1 min 30)

**À l’écran :** `scripts/download_data.py`, puis un extrait du split.

**À dire :**
- Dataset actuel : Flickr8k, 8 000 images, 5 légendes chacune.
- Split : 6 000 train / 1 000 val / 1 000 test. Pas de fuite entre splits.
- Pourquoi Flickr8k maintenant : même tâche que Flickr30k, plus léger pour une première baseline.
- Limite déjà annoncée : le projet final vise Flickr30k (split Karpathy).
- Les métriques sont calculées **uniquement sur le test**.

**Qui parle :** membre données.

---

## 3. Méthode (3 min)

**À l’écran :** le code qui tourne.
1. `src/models.py` : `SmallCNN`, `TextEncoder`, `info_nce`
2. `configs/baseline.yaml`
3. Lancement court : `python scripts/train.py --config configs/baseline.yaml`  
   (ou rejouer un log déjà obtenu si le temps manque, puis montrer l’évaluation)

**À dire :**
- Baseline : dual-encoder from scratch. Image = petit CNN. Texte = embedding + GRU. Projection dans un espace de dim 256, vecteurs normalisés.
- Loss InfoNCE : dans un batch, la bonne paire image-légende doit gagner contre les autres paires.
- Deux variantes, un facteur à la fois :
  - `variant_aug` : crop, flip, ColorJitter
  - `variant_resnet18` : ResNet-18 from scratch
- Recherche : similarité cosinus, puis Recall@K dans les deux sens.

**Qui parle :** membre baseline / entraînement.

---

## 4. Résultats (3 min)

**À l’écran :** `results/experiments.md` et les chiffres du test.

**À dire :**
- Baseline : rsum 83,7 ; i2t R@1 4,5 % ; t2i R@1 4,6 % ; R@10 ≈ 23 %. Au-dessus du hasard, encore loin d’un système utilisable (MedR ≈ 50).
- Augmentation : rsum 83,4. Hypothèse non confirmée. Le t2i reste stable, l’i2t R@1 baisse.
- ResNet-18 : rsum 42,6. Hypothèse rejetée. Overfitting : la loss train baisse, le val plafonne dès l’époque 5.
- Message : un modèle plus gros n’est pas automatiquement meilleur quand il est entraîné from scratch sur peu d’images.

**Qui parle :** membre expériences / métriques.

---

## 5. Limites (2 min)

**À l’écran :** 1–2 exemples de retrieval raté si disponibles, sinon le tableau + les courbes val.

**À dire :**
- From scratch, 128×128, GRU simple, Flickr8k : le modèle capture des associations grossières, pas les détails.
- Pas encore CLIP / OpenCLIP, pas encore FAISS, pas encore 5 cas d’échec documentés.
- Prochaine étape : OpenCLIP zero-shot sur le même protocole, puis fine-tuning léger et ablations.
- Reproductibilité : seed 42, configs YAML, résultats JSON dans `results/`.

**Qui parle :** membre analyse / limites.

---

## 6. Clôture (30 s)

- Ce qui est prêt : baseline, 2 variantes, tableau, analyse.
- Ce qui reste pour le rendu final : CLIP, ablations, échecs, README complet, contributions.
- Chaque membre dit une phrase sur sa partie.

---

## Checklist tournage

- [ ] GPU ou machine capable de relancer au moins l’évaluation à l’écran
- [ ] Terminal lisible, police grande
- [ ] Tableau des résultats visible sans zoom
- [ ] 5 personnes à la caméra
- [ ] Pas de chemins perso ni de `.venv` à l’écran
- [ ] Audio testé avant la prise finale
