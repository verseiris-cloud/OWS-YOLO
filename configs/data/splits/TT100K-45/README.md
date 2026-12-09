# TT100K-45 held-out split

TT100K (official `data.zip`, 2016 release), restricted to the 45 classes with at least 100 instances over train + test
(including the `io`, `po`, `wo` "other" classes; annotations of the remaining 176 classes are removed). Class order: `classes45.txt`
(same as `configs/data/TT100K-45.yaml`).

The official `other` split contains only 374 images with any of the 45 classes, so it is not used for validation.
Instead 10 % of the official train images (610 images, random, seed 0) are held out:

| File | Images | MD5 |
|---|---|---|
| `train_ho.txt` | 5,493 | `0493ee7547e21647a84d7da300014a2e` |
| `val_ho.txt` | 610 | `941f176979ef3eee00dc0e3c12fa572e` |

Test = the official test split (3,067 images). `tools/data/convert_tt100k.py` builds the dataset from `data.zip`. Paths are relative to the dataset root (`datasets/TT100K45`, YOLO layout
`images/{train,test}` + `labels/{train,test}`), as read by `configs/data/TT100K-45.yaml`.
