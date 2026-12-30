# Tableau d'expériences — amélioration de la baseline

Jeu de test Flickr8k uniquement (1 000 images, 5 légendes). Métriques en % sauf rsum.
Le checkpoint est choisi sur le **val rsum**, jamais sur le test.

| Run | Hypothèse | Image encoder | Augmentation | Best epoch | i2t R@1 | i2t R@5 | i2t R@10 | t2i R@1 | t2i R@5 | t2i R@10 | rsum |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | Un dual-encoder from scratch (petit CNN + GRU) entraîné avec InfoNCE doit déjà battre le hasard sur Flickr8k, sans atteindre CLIP. | small_cnn | non | 9 | 4.5 | 13.6 | 23.6 | 4.6 | 14.9 | 22.5 | 83.7 |
| variant_aug | Les photos Flickr varient en cadrage, orientation et luminosité. RandomResizedCrop + flip + ColorJitter devraient rendre l'encodeur image plus invariant et augmenter Recall@K, surtout text-to-image. | small_cnn | oui | 8 | 3.5 | 14.5 | 23.1 | 4.7 | 15.0 | 22.5 | 83.4 |
| variant_resnet18 | Un ResNet-18 from scratch capture mieux les objets et la composition qu'un CNN à 4 couches. À données et hyperparamètres identiques, le Recall test devrait monter, au prix d'un entraînement plus lent. | resnet18 | non | 5 | 1.6 | 6.4 | 10.9 | 1.7 | 8.0 | 14.0 | 42.6 |

## Lecture

- **variant_aug** vs baseline : baisse de -0.3 rsum. Hypothèse : Les photos Flickr varient en cadrage, orientation et luminosité. RandomResizedCrop + flip + ColorJitter devraient rendre l'encodeur image plus invariant et augmenter Recall@K, surtout text-to-image.
- **variant_resnet18** vs baseline : baisse de -41.2 rsum. Hypothèse : Un ResNet-18 from scratch capture mieux les objets et la composition qu'un CNN à 4 couches. À données et hyperparamètres identiques, le Recall test devrait monter, au prix d'un entraînement plus lent.
