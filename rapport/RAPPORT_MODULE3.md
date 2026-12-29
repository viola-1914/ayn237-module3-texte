# Module 3 : langage (groupe 3) – rapport des résultats

Projet AllYouNeed 237. Rapport régénéré automatiquement par le banc d'essai (`resultats.json`). Tous les essais sont aussi dans MLflow (paramètres, mesures, fichiers).

## Ce qu'il faut retenir

- Modèle d'empreintes du service : **e5-small** (intfloat/multilingual-e5-small, 384 nombres), latence CPU 27 ms ; requêtes réalistes nDCG@10 0,390.
- Bilingue (avec traduction automatique (Helsinki-NLP/opus-mt-fr-en)) : FR→EN rappel@1 0,894, EN→FR 0,933.
- Requêtes fabriquées à partir des noms : meilleur tfidf-caracteres ; requêtes écrites comme un client (section 3.1 bis) : meilleur tfidf-caracteres. Les requêtes fabriquées avantagent le TF-IDF (biais lexical).
- Classifieur retenu : logistique (F1 macro fiches 0,747, requêtes 0,675).
- Suggestions : prefixe + bigramme retenue ; LSTM gardé à sa meilleure époque de validation (10).

## 1. Données

- Catalogue utilisé : `produits.db` (1305 produits). **Provisoire** : c'est la collecte du groupe 3 ; le catalogue officiel du groupe 1 (1 596 produits, français et anglais) sera lu par le même chargeur dès qu'il sera publié.
- Textes en anglais dans le catalogue : 0 produits. Pour la tâche bilingue : **traduction automatique (Helsinki-NLP/opus-mt-fr-en)**.
- Découpage entraînement / validation / test : {'train': 915, 'test': 199, 'val': 191} ; deux produits au nom identique (« jumeaux ») sont toujours du même côté (92 produits ont un jumeau, 36 déplacés pour respecter cette règle).
- Catégories rangées dans Divers (moins de 5 produits) : Général.

| catégorie | produits |
|---|---|
| Appareillage | 320 |
| Plomberie | 296 |
| Électricité | 185 |
| Sanitaire | 128 |
| Électroménagers | 68 |
| Peinture et enduits | 67 |
| Divers | 56 |
| Étanchéité | 44 |
| Carreaux | 37 |
| Ameublements | 26 |
| Matériaux de construction | 23 |
| Luminaires et lustres | 20 |
| Décoration | 14 |
| Visserie et fixations | 12 |
| Tôles et accessoires | 9 |

### Traduction automatique des noms (en attendant le catalogue du groupe 1)

Modèle `Helsinki-NLP/opus-mt-fr-en` (MarianMT, Transformer encodeur-décodeur entraîné sur les corpus parallèles OPUS), chargé directement avec `AutoModelForSeq2SeqLM` puis `generate` (recherche en faisceau de 4) : la tâche « translation » de `pipeline` n'existe plus dans transformers 5. 1248 noms différents traduits en 15.6 s.
Contrôle par un lexique de 20 termes du métier présents dans les noms : **0,641** des termes ont un équivalent anglais attendu dans la traduction (340 occurrences ; traductions vides : 0 ; identiques au français : 98).

| terme | noms | bien traduits |
|---|---|---|
| ampoule | 18 | 17 |
| cable | 5 | 5 |
| carreau | 14 | 14 |
| ciment | 6 | 6 |
| collier | 13 | 1 |
| congelateur | 7 | 1 |
| coude | 44 | 0 |
| disjoncteur | 36 | 14 |
| douche | 30 | 21 |
| evier | 12 | 10 |
| interrupteur | 27 | 22 |
| lavabo | 16 | 11 |
| lustre | 8 | 8 |
| peinture | 18 | 18 |
| prise | 17 | 14 |
| refrigerateur | 5 | 5 |
| robinet | 13 | 8 |
| tole | 2 | 2 |
| tuyau | 38 | 35 |
| vis | 11 | 6 |

| nom français | traduction |
|---|---|
| Té PVC droit De 110 mm | 110 mm straight PVC head |
| TIGE FILETEE DE DIAMETRE 10 | DIAMETER FIELD 10 |
| REDUCTION PVC 160/125 | PVC REDUCTION 160/125 |
| TE CULOTTE DE 125 | CULOTTE OF 125 |
| TE CULOTTE DE 160 | CULOTTE OF 160 |
| COLLIER ALU DE DIAMETRE 160 | ALU DIAMETER COLLIER 160 |
| COLLIER ALU DE DIAMETRE 125 | ALU DIAMETER COLLIER 125 |
| COUDE PVC DE 160 1/8 | PVC COUD 160 1/8 |
| COUDE PVC DE 160 1/4 | PVC COUD 160 1/4 |
| INTTERUPTEUR DIFFERENTIEL C40 DOMB2 30A Schneider | DIFFERENTIAL INTERUPATOR C40 DOMB2 30A Schneider |

## 2. Protocole

- **Recherche en français** : pour chaque produit, une requête fabriquée à partir de son nom (le premier mot et 1 à 3 autres mots, sans accents une fois sur deux). Le produit, ou un jumeau, doit sortir parmi les k premiers de tout le catalogue. Mesures : rappel@1, @5, @10 et MRR@10 (moyenne de 1/rang).
- **Requêtes bruitées** : les mêmes, avec une faute de frappe et une autre écriture des unités (« 2,5mm² », « 60 X 60 », « 50kgs »). Mesurées sans normalisation, avec la normalisation des unités, puis avec la correction des fautes.
- **Bilingue** : chaque nom français doit retrouver le nom anglais du même produit parmi tous les noms anglais (et l'inverse).
- **Requêtes réalistes** : 86 requêtes écrites à la main à partir des besoins d'un client, pas des noms des fiches (synonymes, besoin sans le nom du produit, termes de métier, anglais, écriture rapide). Chaque requête a une règle qui désigne tous les produits du catalogue qui y répondent ; on mesure la précision@5, le succès@5 et le nDCG@10 (les bons produits en haut de la liste comptent plus). Requêtes écartées faute de produit dans ce catalogue : aucune.
- **Catégorie** : régression logistique sur les empreintes des fiches d'entraînement, force choisie sur la validation, mesurée sur le test : exactitude, F1 macro (chaque catégorie compte autant).
- **Latence** : temps pour encoder une requête seule sur processeur (le service tournera sans GPU).
- Les mesures par catégorie sont dans `resultats.json` et MLflow ; le tableau 3.3 les donne pour le modèle retenu.

## 3. Comparaison des modèles

### 3.1 Tableau général

| modèle | dim. | FR R@1 | FR R@5 | FR MRR | bruitées R@5 | réalistes nDCG@10 | réalistes P@5 | FR→EN R@1 | EN→FR R@1 | catégorie F1 | latence CPU (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tfidf-mots | 4816 | 0,674 | 0,929 | 0,782 | 0,913 | 0,419 | 0,391 | 0,699 | 0,717 | 0,790 | 1 |
| tfidf-caracteres | 17486 | 0,680 | 0,926 | 0,783 | 0,921 | 0,441 | 0,423 | 0,752 | 0,826 | 0,823 | 1 |
| clip-multilingue | 512 | 0,365 | 0,511 | 0,425 | 0,493 | 0,260 | 0,256 | 0,425 | 0,713 | 0,724 | 26 |
| paraphrase-minilm | 384 | 0,442 | 0,640 | 0,526 | 0,647 | 0,297 | 0,295 | 0,693 | 0,735 | 0,638 | 25 |
| paraphrase-mpnet | 768 | 0,481 | 0,710 | 0,577 | 0,683 | 0,331 | 0,302 | 0,746 | 0,799 | 0,713 | 51 |
| labse | 768 | 0,553 | 0,795 | 0,656 | 0,778 | 0,324 | 0,307 | 0,966 | 0,982 | 0,712 | 52 |
| e5-small | 384 | 0,636 | 0,890 | 0,745 | 0,885 | 0,390 | 0,367 | 0,894 | 0,933 | 0,715 | 27 |
| e5-base | 768 | 0,628 | 0,892 | 0,740 | 0,874 | 0,300 | 0,281 | 0,916 | 0,954 | 0,792 | 62 |
| e5-large | 1024 | 0,631 | 0,885 | 0,739 | 0,871 | 0,335 | 0,305 | 0,932 | 0,965 | 0,755 | 208 |

![comparaison](figures/comparaison_modeles.png)

### 3.1 bis Requêtes réalistes : la comparaison honnête

**Le biais des requêtes fabriquées.** Une requête fabriquée reprend des mots du nom du produit cherché : en moyenne **1,00** de ses mots sont dans le nom d'un bon produit, contre **0,32** pour les requêtes réalistes. Le TF-IDF, qui compare des mots, est donc avantagé sur les premières par construction ; les modèles de phrases, eux, sont faits pour rapprocher des textes de même sens écrits avec d'autres mots.

| genre | requêtes | produits pertinents (moyenne) | recouvrement lexical |
|---|---|---|---|
| synonymes | 20 | 21 | 0,49 |
| le besoin | 14 | 41 | 0,02 |
| métier | 14 | 21 | 0,80 |
| anglais | 28 | 18 | 0,07 |
| écrit vite | 10 | 17 | 0,47 |

nDCG@10 par genre (requêtes passées par la normalisation et la correction, comme dans le service) :

| modèle | tous | synonymes | le besoin | métier | anglais | écrit vite | P@5 | succès@5 | mots peu partagés | sans correction |
|---|---|---|---|---|---|---|---|---|---|---|
| tfidf-mots | **0,419** | 0,591 | 0,144 | 0,829 | 0,069 | 0,863 | 0,391 | 0,512 | 0,175 | 0,332 |
| tfidf-caracteres | **0,441** | 0,529 | 0,311 | 0,765 | 0,140 | 0,836 | 0,423 | 0,581 | 0,238 | 0,442 |
| clip-multilingue | **0,260** | 0,267 | 0,067 | 0,266 | 0,286 | 0,438 | 0,256 | 0,442 | 0,179 | 0,266 |
| paraphrase-minilm | **0,297** | 0,318 | 0,092 | 0,378 | 0,260 | 0,530 | 0,295 | 0,547 | 0,192 | 0,299 |
| paraphrase-mpnet | **0,331** | 0,359 | 0,059 | 0,470 | 0,336 | 0,449 | 0,302 | 0,500 | 0,195 | 0,339 |
| labse | **0,324** | 0,295 | 0,150 | 0,452 | 0,240 | 0,680 | 0,307 | 0,570 | 0,220 | 0,313 |
| e5-small | **0,390** | 0,450 | 0,183 | 0,636 | 0,197 | 0,756 | 0,367 | 0,581 | 0,236 | 0,393 |
| e5-base | **0,300** | 0,352 | 0,064 | 0,488 | 0,141 | 0,709 | 0,281 | 0,535 | 0,155 | 0,307 |
| e5-large | **0,335** | 0,341 | 0,185 | 0,531 | 0,192 | 0,661 | 0,305 | 0,581 | 0,211 | 0,328 |

« mots peu partagés » : les requêtes dont moins de la moitié des mots sont dans le nom d'un bon produit.

**Lecture.** Sur les requêtes fabriquées, le meilleur est **tfidf-caracteres** (MRR@10 0,783) ; sur les requêtes réalistes, c'est **tfidf-caracteres** (nDCG@10 0,441).
Meilleur TF-IDF (tfidf-caracteres) contre meilleur modèle de phrases (e5-small) : nDCG@10 0,441 contre 0,390 ; en anglais 0,140 contre 0,197 ; sur les requêtes aux mots peu partagés 0,238 contre 0,236.
Sur les requêtes qui partagent peu de mots, l'écart est faible : ni l'un ni l'autre ne suffit seul, d'où l'intérêt de la fusion (3.5).

Les requêtes réalistes les plus difficiles pour e5-small (à regarder pour améliorer le service) :

| requête | genre | nDCG@10 | P@5 |
|---|---|---|---|
| chasse d'eau | synonymes | 0,000 | 0,000 |
| prise murale | synonymes | 0,000 | 0,000 |
| multiprise | synonymes | 0,000 | 0,000 |
| plafonnier | synonymes | 0,000 | 0,000 |
| pour couper le courant en cas de court-circuit | le besoin | 0,000 | 0,000 |
| réparer une fuite sur la terrasse | le besoin | 0,000 | 0,000 |
| fixer une étagère au mur | le besoin | 0,000 | 0,000 |
| se laver les mains | le besoin | 0,000 | 0,000 |

![requêtes réalistes](figures/requetes_realistes.png)

### 3.2 Ce qu'apporte la normalisation (requêtes bruitées, rappel@5)

| modèle | sans normalisation | unités et dimensions | + correction des fautes |
|---|---|---|---|
| tfidf-mots | 0,703 | 0,749 | 0,913 |
| tfidf-caracteres | 0,911 | 0,923 | 0,921 |
| clip-multilingue | 0,324 | 0,322 | 0,493 |
| paraphrase-minilm | 0,458 | 0,457 | 0,647 |
| paraphrase-mpnet | 0,506 | 0,510 | 0,683 |
| labse | 0,665 | 0,670 | 0,778 |
| e5-small | 0,825 | 0,828 | 0,885 |
| e5-base | 0,785 | 0,787 | 0,874 |
| e5-large | 0,785 | 0,789 | 0,871 |

### 3.3 Résultats par catégorie du modèle retenu (recherche FR, requêtes propres)

| catégorie | requêtes | rappel@1 | rappel@5 | MRR@10 |
|---|---|---|---|---|
| Ameublements | 26 | 0,577 | 0,808 | 0,666 |
| Appareillage | 320 | 0,713 | 0,934 | 0,812 |
| Carreaux | 37 | 0,568 | 0,838 | 0,672 |
| Divers | 56 | 0,911 | 0,929 | 0,919 |
| Décoration ⚠ | 14 | 0,500 | 1,000 | 0,738 |
| Luminaires et lustres | 20 | 0,550 | 0,850 | 0,671 |
| Matériaux de construction | 23 | 0,478 | 0,870 | 0,662 |
| Peinture et enduits | 67 | 0,731 | 0,925 | 0,820 |
| Plomberie | 296 | 0,514 | 0,794 | 0,630 |
| Sanitaire | 128 | 0,578 | 0,883 | 0,720 |
| Tôles et accessoires ⚠ | 9 | 0,889 | 1,000 | 0,944 |
| Visserie et fixations ⚠ | 12 | 0,583 | 1,000 | 0,736 |
| Électricité | 185 | 0,600 | 0,897 | 0,725 |
| Électroménagers | 68 | 0,691 | 0,985 | 0,812 |
| Étanchéité | 44 | 0,864 | 0,977 | 0,904 |

⚠ : moins de 20 requêtes, chiffre fragile.

### 3.4 Le modèle retenu

Règle : meilleur score global (5 tâches, requêtes réalistes comptées double), modèle dense, latence CPU ≤ 150 ms. Score global = moyenne pondérée de la MRR FR (requêtes fabriquées propres), de la MRR sur requêtes bruitées corrigées, du F1 macro de catégorie, du rappel@1 bilingue (si mesuré) et du nDCG@10 des requêtes réalistes (poids 2). Le service doit rendre une empreinte dense de taille fixe (contrat C3, index du groupe 4) : un TF-IDF n'est donc pas candidat, même s'il gagne une mesure.

| modèle | score global | réalistes nDCG@10 | fabriquées MRR@10 | latence CPU (ms) |
|---|---|---|---|---|
| tfidf-caracteres | 0,676 | 0,441 | 0,783 | 1 |
| tfidf-mots | 0,648 | 0,419 | 0,782 | 1 |
| **e5-small** | 0,647 | 0,390 | 0,745 | 27 |
| e5-large | 0,639 | 0,335 | 0,739 | 208 |
| e5-base | 0,632 | 0,300 | 0,740 | 62 |
| labse | 0,605 | 0,324 | 0,656 | 52 |
| paraphrase-mpnet | 0,547 | 0,331 | 0,577 | 51 |
| paraphrase-minilm | 0,498 | 0,297 | 0,526 | 25 |
| clip-multilingue | 0,441 | 0,260 | 0,425 | 26 |

**Retenu : e5-small** (intfloat/multilingual-e5-small, 384 nombres par empreinte).

### 3.5 Bonus : fusion avec le TF-IDF

Fusion par rangs (RRF) de e5-small et de tfidf-caracteres : rappel@5 0,930 (requêtes propres), 0,920 (bruitées corrigées).

Sur les requêtes réalistes (nDCG@10) : fusion 0,444, e5-small seul 0,390, tfidf-caracteres seul 0,441.

Conseil au groupe 4 (index et recherche) : garder l'empreinte dense du service pour le sens (synonymes, anglais) et y ajouter un index lexical (TF-IDF ou BM25) pour les références et les dimensions exactes, fusionnés par rangs (RRF).

## 4. Classifieur de catégorie (texte seul)

Sur les empreintes de e5-small, entraîné sur les fiches et des requêtes fabriquées des produits d'entraînement ; choisi sur la validation ; mesuré sur les produits de test.

| classifieur | fiches : exactitude | fiches : F1 macro | top 3 | requêtes : exactitude | requêtes : F1 macro |
|---|---|---|---|---|---|
| logistique (retenu) | 0,824 | 0,747 | 0,955 | 0,744 | 0,675 |
| mlp | 0,814 | 0,728 | 0,955 | 0,724 | 0,646 |

| catégorie | fiches de test | précision | rappel | F1 |
|---|---|---|---|---|
| Ameublements ⚠ | 4 | 0,800 | 1,000 | 0,889 |
| Appareillage | 52 | 0,907 | 0,750 | 0,821 |
| Carreaux ⚠ | 6 | 1,000 | 1,000 | 1,000 |
| Divers ⚠ | 7 | 0,286 | 0,286 | 0,286 |
| Décoration ⚠ | 2 | 1,000 | 1,000 | 1,000 |
| Luminaires et lustres ⚠ | 3 | 0,750 | 1,000 | 0,857 |
| Matériaux de construction ⚠ | 3 | 1,000 | 0,667 | 0,800 |
| Peinture et enduits | 10 | 0,818 | 0,900 | 0,857 |
| Plomberie | 44 | 0,955 | 0,955 | 0,955 |
| Sanitaire | 19 | 0,750 | 0,947 | 0,837 |
| Tôles et accessoires ⚠ | 1 | 0,000 | 0,000 | 0,000 |
| Visserie et fixations ⚠ | 2 | 1,000 | 0,500 | 0,667 |
| Électricité | 28 | 0,710 | 0,786 | 0,746 |
| Électroménagers | 11 | 0,833 | 0,909 | 0,870 |
| Étanchéité ⚠ | 7 | 0,667 | 0,571 | 0,615 |

⚠ : moins de 10 produits de test : on ne tire pas de conclusion de ce chiffre.

**Lecture des catégories.**
- *Divers* (F1 0,286 sur 7 produits de test) n'est pas une vraie catégorie : c'est un fourre-tout du site (« divers, miscellaneous »), plus les catégories de moins de 5 produits (Général). Ses produits ressemblent à ceux d'autres rayons (un outil, une pièce de plomberie…), donc le classifieur les range ailleurs, et ce n'est pas faux pour un client. Dans le service, une prédiction Divers ou peu sûre est rendue avec les 3 meilleures catégories et leurs probabilités, pour que l'appli ne s'appuie pas sur un seul choix.
- Petites catégories (Ameublements : 4, Carreaux : 6, Divers : 7, Décoration : 2, Luminaires et lustres : 3, Matériaux de construction : 3, Tôles et accessoires : 1, Visserie et fixations : 2, Étanchéité : 7 produits de test) : un seul produit mal classé fait varier le F1 de 0,1 à 0,5 ; ces chiffres ne permettent pas de conclure. Le catalogue du groupe 1 (1 596 produits) et une validation croisée les rendront plus sûrs.
- logistique : F1 macro sur les catégories d'au moins 10 produits de test, Divers exclu (6 catégories) : **0,848** (contre 0,747 sur toutes).
- mlp : F1 macro sur les catégories d'au moins 10 produits de test, Divers exclu (6 catégories) : **0,844** (contre 0,728 sur toutes).
- logistique sur les 86 requêtes réalistes (juste si la catégorie prédite est celle d'un bon produit) : 0,756, dans les 3 premières 0,919 ; par genre : synonymes 0,850, le besoin 0,643, métier 0,857, anglais 0,607, écrit vite 1,000.
- mlp sur les 86 requêtes réalistes (juste si la catégorie prédite est celle d'un bon produit) : 0,733, dans les 3 premières 0,919 ; par genre : synonymes 0,750, le besoin 0,571, métier 0,786, anglais 0,679, écrit vite 1,000.

![confusion.png](figures/confusion.png)

![courbe_mlp.png](figures/courbe_mlp.png)

## 5. Suggestions de fin de requête

Cas de test : 2000 (chaque mot des requêtes de produits de test, après 1, 2 ou 3 lettres). Mots du test absents du vocabulaire d'entraînement : 0,202. LSTM : 2,04 bits par caractère sur le test, entraîné en 16.0 s.

| méthode | exactitude@1 | exactitude@5 | MRR@5 | après 1 lettre | après 3 lettres | ms par suggestion |
|---|---|---|---|---|---|---|
| prefixe | 0,366 | 0,609 | 0,457 | 0,360 | 0,804 | 0.1 |
| prefixe + bigramme (retenue) | 0,541 | 0,702 | 0,602 | 0,563 | 0,809 | 0.1 |
| lstm | 0,516 | 0,679 | 0,580 | 0,557 | 0,785 | 180.4 |
| lstm + vocabulaire | 0,534 | 0,701 | 0,600 | 0,557 | 0,804 | 118.5 |

| tapé | prefixe | prefixe + bigramme | lstm | lstm + vocabulaire |
|---|---|---|---|---|
| « rob » | robinet, robuste, robust | robinet, robuste, robust | robinet, robinets, robette | robinet, robuste, robust |
| « robinet de l » | legrand, lavabo, lame | lavabo, luxe, lux | lavabo, lampe, lourd | lavabo, lampe, lourd |
| « cab » | cable, cables | cable, cables | cable, cabot, cabre | cable, cables |
| « disj » | disjoncteur | disjoncteur | disjoncteur, disjancteur, disjontteur | disjoncteur |
| « peint » | peinture | peinture | peinture, peintile, peinturé | peinture |
| « carreau 6 » | 60, 63, 608 | 60, 6910/6213, 63 | 60, 63, 66 | 60, 63, 64 |
| « tuyau pvc  » |  | era, de, mm | mm, era, 32 | era, de, mm |
| « amp » | ampoule, ampermétrique, amperemetrique | ampoule, ampermétrique, amperemetrique | ampoule, ampoile, ampoure | ampoule, ampermétrique, ampermetrique |

![courbe LSTM](figures/courbe_lstm.png)

**Arrêt anticipé.** La perte de validation est la plus basse à l'époque 10 (2,138 bits par caractère) ; ensuite elle remonte pendant que la perte d'entraînement continue de baisser : le réseau commence à apprendre par cœur les textes d'entraînement. L'entraînement s'arrête après 14 époques (patience de 4) et **ce sont les poids de l'époque 10 qui sont gardés** et mesurés, pas ceux de la dernière.

**Pourquoi la base bigramme gagne.** Exactitude@1 : préfixe + bigramme 0,541, LSTM 0,516, LSTM + vocabulaire 0,534. Le vocabulaire du catalogue est fermé et petit, et presque tous les mots du test existent déjà dans l'entraînement (hors vocabulaire : 0,202) : compter les mots et les paires de mots suffit. Le LSTM sait inventer la fin d'un mot jamais vu, mais il invente aussi des mots faux (« peintile », « cabre ») que la mesure punit, et il a peu de textes pour apprendre (quelques milliers de requêtes). Il est aussi plus de mille fois plus lent (180 ms contre 0.1 ms par suggestion). Le service utilise donc **prefixe + bigramme**. Le LSTM reste utile en reclassement, et deviendrait intéressant avec les vraies requêtes des utilisateurs (fautes, mots nouveaux) : c'est une piste écrite, pas un choix par défaut.

## Comment marchent les modèles

### TF-IDF (la base simple)
Chaque texte devient un vecteur de très grande taille, une case par mot (TF-IDF mots) ou par morceau de
2 à 5 lettres (TF-IDF caractères). La valeur d'une case est grande si le mot est fréquent dans ce texte
mais rare dans le catalogue. Deux textes se ressemblent s'ils partagent des mots rares. Rien n'est appris par
un réseau : c'est un comptage. Les morceaux de lettres résistent mieux aux fautes de frappe (« robinnet »
garde presque tous les morceaux de « robinet ») et rapprochent des mots voisins dans les deux langues
(« câble » / « cable »), mais le TF-IDF ne sait pas que « tap » et « robinet » veulent dire la même chose.

### Les modèles de phrases multilingues (sentence-transformers)
Ce sont des Transformers (BERT, XLM-RoBERTa) déjà entraînés par d'autres sur des millions de paires de phrases.
Le texte est découpé en sous-mots, chaque sous-mot devient un vecteur, les couches d'attention les mélangent
selon le contexte, puis on fait la moyenne des vecteurs (mean pooling) pour obtenir une seule empreinte de
quelques centaines de nombres, ramenée à une norme de 1. L'entraînement de ces modèles est contrastif : on
rapproche les empreintes de deux phrases qui veulent dire la même chose (une question et sa réponse, une phrase
et sa traduction) et on éloigne celles des autres phrases du même lot. C'est pour cela qu'une requête en
français peut retrouver un nom en anglais. Nous ne les ré-entraînons pas : nous les comparons tels quels.
- **paraphrase-multilingual** (MiniLM, mpnet) : un modèle anglais de paraphrases, transmis à 50 langues par
  distillation (le modèle multilingue apprend à imiter les empreintes du modèle anglais sur des traductions).
- **LaBSE** : entraîné sur des paires de traductions dans 109 langues, très bon pour retrouver une traduction,
  moins pour les ressemblances de sens.
- **multilingual-e5** (small, base, large) : entraîné sur des paires requête / passage ; il attend le
  préfixe « query: » devant une requête et « passage: » devant une fiche produit.
- **CLIP multilingue** : le modèle texte déjà utilisé dans l'application, distillé pour parler la langue de
  l'encodeur texte de CLIP (utile pour comparer un texte à une image).

### La régression logistique (classifieur)
Pour chaque catégorie, une somme pondérée des nombres de l'empreinte donne un score ; la fonction softmax
transforme les scores en probabilités. Les poids sont appris en minimisant l'entropie croisée (l'erreur sur
la bonne catégorie), avec une pénalité sur la taille des poids (régularisation, force réglée sur la validation)
et des poids de classe plus forts pour les petites catégories.

### Le perceptron multicouche (classifieur, PyTorch)
Empreinte → couche cachée de 256 neurones (ReLU) → une sortie par catégorie. L'entraînement répète :
1. on prend un lot de 64 exemples (fiches et requêtes fabriquées des produits d'entraînement) ;
2. propagation avant : le réseau calcule ses probabilités ;
3. on mesure l'entropie croisée, pondérée pour que les petites catégories comptent davantage ;
4. rétropropagation : le gradient de l'erreur par rapport à chaque poids ;
5. AdamW déplace chaque poids un peu dans le sens qui réduit l'erreur (taux d'apprentissage 0,001) ;
6. l'abandon (dropout) éteint au hasard 30 % des neurones à chaque pas pour éviter d'apprendre par cœur.
Après chaque époque (un passage sur toutes les données), on mesure le F1 macro sur la validation ;
on garde la meilleure époque et on s'arrête après 15 époques sans progrès (arrêt anticipé).

### Le LSTM par caractères (suggestions)
Le réseau lit la requête une lettre à la fois. Chaque lettre devient un vecteur (embedding de 48 nombres) ;
deux couches LSTM de 256 cellules gardent une mémoire de ce qui a été lu : à chaque lettre, trois « portes »
apprises décident quoi oublier, quoi ajouter et quoi transmettre. Une couche de sortie donne la probabilité
de chaque lettre suivante. Entraînement : sur chaque nom de produit et requête fabriquée, on demande de
prédire la lettre suivante à chaque position (en lui donnant les vraies lettres précédentes) ; l'erreur est
l'entropie croisée, mesurée en bits par caractère (moins il y en a, mieux il prédit). Adam, taux 0,003,
gradients limités à 1 (les LSTM peuvent exploser), arrêt anticipé sur la validation.
Pour suggérer, une recherche en faisceau garde les 10 débuts de mot les plus probables, lettre après lettre,
jusqu'à une espace. Variante « LSTM + vocabulaire » : on prend les mots du catalogue qui commencent comme
ce qui est tapé, et le LSTM les classe par probabilité.

### La recherche par préfixe (base simple des suggestions)
On liste les mots du catalogue qui commencent par ce qui est tapé, du plus fréquent au moins fréquent.
Variante bigramme : on préfère les mots qui suivent souvent le mot précédent (« robinet » → « lavabo »).

## Limites

- Les requêtes **fabriquées** viennent des noms de produits : elles favorisent le TF-IDF (biais lexical, voir 3.1 bis). Le jeu **réaliste** corrige en partie ce biais, mais il est petit et écrit par nous ; de vraies requêtes d'utilisateurs, journalisées par le service puis jugées, donneront la mesure de référence.
- Tant que le catalogue officiel n'est pas là, l'anglais de la tâche bilingue vient d'une **traduction automatique** : les chiffres bilingues mesurent alors la capacité à retrouver cette traduction.
- Le catalogue est provisoire (collecte du groupe 3) ; les chiffres changeront avec celui du groupe 1.
- Petites catégories : quelques produits de test seulement ; leurs chiffres sont signalés et fragiles.
- La latence est mesurée sur le processeur de Kaggle ; elle sera différente sur le serveur du projet.

## Reproduire

- Banc d'essai complet : notebook `kaggle/module3_experiences.ipynb` (GPU), ou `python experiences/lancer_tout.py`.
- Suivi : `mlflow ui --backend-store-uri sqlite:///suivi_mlflow/mlflow.db` dans le dossier des résultats.
- Empreintes du catalogue pour le groupe 4 : `python pipeline/etape_empreintes_textes.py`.
