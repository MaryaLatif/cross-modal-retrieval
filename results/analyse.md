# Analyse des résultats — amélioration de la baseline

Évaluation sur le **test Flickr8k** (1 000 images, 5 légendes). Le checkpoint de chaque run est choisi sur le **val rsum**. Les trois runs ont tourné sur GPU (`cuda`), seed 42.

Hasard approximatif : R@1 ≈ 0,1 % (1 image parmi 1 000, ou 5 légendes parmi 5 000).

## Tableau

| Run | Ce qui change | Best epoch | i2t R@1 / R@5 / R@10 | t2i R@1 / R@5 / R@10 | rsum test | MedR i2t / t2i |
|---|---|---|---|---|---|---|
| baseline | petit CNN + GRU, sans augmentation | 9 | 4,5 / 13,6 / 23,6 | 4,6 / 14,9 / 22,5 | **83,7** | 54 / 49 |
| variant_aug | même modèle + crop, flip, ColorJitter | 8 | 3,5 / 14,5 / 23,1 | 4,7 / 15,0 / 22,5 | 83,4 | 49,5 / 48 |
| variant_resnet18 | ResNet-18 from scratch, batch 32 | 5 | 1,6 / 6,4 / 10,9 | 1,7 / 8,0 / 14,0 | 42,6 | 111 / 80 |

## Ce qui a marché

**La baseline apprend vraiment un espace joint image-texte.**  
À l’époque 1, le val rsum vaut 26,7. À l’époque 9, il monte à 89,4. Sur le test, R@10 dépasse 22 % dans les deux sens, loin du hasard (~1 %). L’hypothèse de départ est confirmée : un dual-encoder from scratch, entraîné avec InfoNCE, bat le hasard.

**Le protocole est propre.**  
Train / val / test séparés (6 000 / 1 000 / 1 000). Early choix du checkpoint sur la validation. Métriques identiques pour les trois runs : Recall@1/5/10, MRR, median rank, rsum.

**Les deux sens de recherche progressent ensemble.**  
Sur la baseline, i2t et t2i ont des scores proches (R@1 ≈ 4,5 %). Le modèle n’est pas seulement bon dans un sens.

**L’augmentation ne détruit pas le text-to-image.**  
`variant_aug` garde un t2i R@1 de 4,7 %, au même niveau que la baseline. Le top-10 reste aussi stable (R@10 ≈ 22–23 %).

## Ce qui a échoué

**Les scores restent bas pour un système utilisable.**  
Un MedR autour de 50 veut dire que la bonne réponse est souvent vers le 50e rang. R@1 ≈ 4,5 % : dans 95 % des cas, le premier résultat n’est pas la bonne image ou la bonne légende. La baseline est réelle, mais faible.

**L’augmentation n’améliore pas le retrieval.**  
Hypothèse : crop, flip et jitter rendraient l’encodeur plus invariant. Résultat : rsum 83,4 contre 83,7. L’i2t R@1 baisse même (3,5 % contre 4,5 %).  
Pourquoi : à 128×128, un `RandomResizedCrop` peut couper l’objet décrit par la légende. Le petit CNN a déjà peu de capacité ; 12 époques ne suffisent pas à absorber une tâche devenue plus dure (loss train finale 0,91 contre 0,62 pour la baseline). L’invariance n’aide que si le modèle voit encore le bon contenu.

**ResNet-18 from scratch est nettement moins bon.**  
Hypothèse : un backbone plus profond capturerait mieux les objets. Résultat : rsum 42,6, soit −41 points.  
Pourquoi :
- ResNet-18 a beaucoup plus de paramètres, entraînés from scratch sur seulement 6 000 images.
- La loss train continue de baisser jusqu’à 0,42, alors que le val rsum plafonne à l’époque 5 (44,4) puis redescend. C’est de l’overfitting.
- Le batch passe de 64 à 32, donc moins de négatifs dans InfoNCE.
- Les images 128×128 sont petites pour un ResNet prévu pour 224×224.

**Ce n’est pas encore l’amélioration prévue du projet.**  
Le plan final compare cette baseline à CLIP / OpenCLIP. Les deux variantes testées restent dans la famille “from scratch”. Elles montrent les limites de cette famille, pas encore le gain d’un modèle pré-entraîné.

## Pourquoi ces limites apparaissent

1. **Pas de pré-entraînement.** Le CNN et le GRU partent de zéro. Ils doivent apprendre à la fois la vision, la langue, et l’alignement.
2. **Peu de données.** Flickr8k train = 6 000 images. C’est suffisant pour une baseline, trop peu pour un ResNet from scratch.
3. **Résolution 128.** Moins de détails (petits objets, texte dans l’image, relations spatiales).
4. **Texte simple.** Tokenisation par mots, vocabulaire de 4 447 tokens, GRU. Pas de sous-mots, pas de contexte long.
5. **Flickr8k au lieu de Flickr30k.** Choix lié aux contraintes machine. Les scores ne sont pas comparables tels quels à un papier Flickr30k.

## Ce qu’on retient pour la suite

- Garder la baseline petit CNN + GRU comme point de comparaison honnête.
- Ne pas “améliorer” en empilant un gros backbone from scratch.
- La vraie marche suivante est CLIP / OpenCLIP zero-shot, puis éventuellement un fine-tuning léger, sur le même split et les mêmes métriques.
- Pour les ablations : un facteur à la fois (backbone, prompt, gelé vs fine-tuné, index FAISS).
- Pour l’analyse d’échecs : regarder des requêtes où le rang de la bonne réponse est mauvais, pas seulement le top-1 spectaculaire.
