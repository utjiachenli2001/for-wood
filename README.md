# FOR-wood: whorls and stem diameters from single-tree laser scans

Code for the entry of Jiachen Li (The University of Texas at Austin) to the
[FOR-wood Competition](https://www.codabench.org/competitions/18295/). It finds the
heights of the branch whorls and the diameter profile of the stem in single-tree point
clouds from terrestrial scans (Finland, Sweden) and airborne scans (Norway).

The code was written with an AI assistant.

## Method

**Stem frame.** The stem is the part of the cloud that persists over height: slabs of the
cloud are turned into persistence maps, searched for rings, joined by a Viterbi path and
refined to a smooth centre line and radius (`forwood/axis.py`). In the Finnish clouds the
stems stand at slightly different places in the single scans (probably because of wind); the
scans are separated by their order in the file and every scan gets its own centre line
(`forwood/scans.py`). The sparse Norwegian clouds get a straight lower stem that bends to the
tip.

**Whorls.** Every point is expressed by height, azimuth and distance from the bark. Two
kinds of networks read windows of 5.12 m (`forwood/model.py`): *bark* sees the unrolled
bark (height x azimuth, distance shells as channels), *branch* sees radial half-planes and
follows the branches back to the stem. Both end in a dilated one-dimensional network along
the stem and predict the density of whorl labels per centimetre. Augmentation: thinning,
noise, stretching, rotation, mirroring, missing sectors, errors of the centre line
(`forwood/store.py`). The densities are averaged over the networks of one kind and then
over the kinds. The list of heights with the highest expected F1 score is found by dynamic
programming (`forwood/decode.py`). The test trees are read by the 15 networks of the five
folds, the Finnish and Swedish ones also by three networks that were trained on all Finnish
and Swedish trees.

**Label shifts.** Relative to the whorls that are visible in the cloud, the labels of each
Norwegian training tree are shifted by one constant (mean about 8 cm, spread about 6 cm),
which is more than the tolerance of 5 cm. The shifts are estimated by maximum likelihood
from networks that did not see the labels of the tree (`forwood/shift.py`) and removed for
training. For a new tree the shift is unknown; the predicted density is therefore spread
with the distribution of the shifts, in which trees of the same plot count more. This gives
the best expected score, but the lists of the Norwegian trees contain about twice as many
heights as there are whorls. The same comparison finds two Finnish label files (204 and
301) that seem to be wrong by a constant 0.36 m and 0.71 m; they are moved for training in
stage c only, never for scoring.

**Stem diameters.** Terrestrial scans: circles are proposed by RANSAC in slices of the
merged cloud, a path through the best circles is found by dynamic programming
(`forwood/ransac.py`, `forwood/pathtune.py`), and gradient-boosted trees (LightGBM) predict
the remaining difference to the reference from the path, the fitted stem frame and quality
measures (`forwood/stems.py`). Airborne scans: size and shape of the profile come from ridge
regressions on height, fitted diameter, crown width and number of points, followed by a
small correction from the points near the stem.

## Run

Python 3.12 on Linux, one CUDA GPU (training uses about 22 GB of its memory), about 8 GB of disk space
for the work folder.

```bash
pip install -r requirements.txt
# data: https://doi.org/10.5281/zenodo.24083541 (version 2.0), unpacked
D=ST_WhorlDetection_StemEstimation

python 1_prepare.py --data $D --work work                        # 10 min, 4 CPU processes
python 2_train.py   --data $D --work work                        # 1.5 hours on one NVIDIA H200
python 3_predict.py --data $D --work work --out submission.zip   # 2 min
python validate.py  --data $D --work work                        # optional, 8 min, CPU only
```

The times are approximate (added up from single runs).

`2_train.py` trains 18 networks one after the other and then the stem models; when it is
started again, it continues with the first missing network. To reproduce the predictions using the archived weights,
download [forwood_models.zip](https://github.com/utjiachenli2001/for-wood/releases/download/v1.0.0/forwood_models.zip).
Run step 1 with a fresh work directory, then run `unzip forwood_models.zip` here.
This creates `work/nets/`, `work/shift_a.json`, `work/shift_b.json` and `work/stems.pkl`.
Skip step 2 and run step 3. Step 3 also runs without a GPU (`--device cpu`, several hours).

For a faster preview, use `--views 1` in step 3. The submission uses the default four
views. These readings have separate cache names, so switching back to four views
recomputes any missing full predictions. Older test caches without a view count
are ignored. Use a fresh work directory if changing the data, weights or training
settings. Run `python -m unittest test_prediction_cache` for a CPU cache check.

The networks, seeds and settings are listed in `forwood/recipe.py`. A new training run does not
give exactly the same networks: some GPU operations are not deterministic, and the submitted
networks of stage b were trained before two small corrections of this code (the centre line of
the training tree plot3_tree10, and a first estimate of the shifts that is now 1.6 cm larger on
average). Steps 1 and 3 are not affected, and a second training of the stem models gave identical
diameters.

## Validation

Five folds over the 189 training trees. The trees of every stand are spread over the folds,
because 62 of the 64 test trees also come from stands of the training trees. Every tree is
scored by networks and stem models that were trained without its labels. The scorer
(`forwood/scoring.py`) was written from the description on the competition page; it is not
the official program.

Whorls, F1 / Skill (F1 of the comb baseline: FI .399, NO .363, SE .542):

| | FI (131 trees) | NO (33) | SE (25) | Skill |
|---|---|---|---|---|
| *bark*, one network | .846 / .743 | .421 / .091 | .792 / .545 | .460 |
| *branch*, one network, seed 0 | .841 / .735 | .440 / .121 | .807 / .577 | .478 |
| *branch*, one network, seed 1 | .844 / .740 | .458 / .150 | .799 / .561 | .484 |
| **average of the three** | .850 / .750 | .454 / .142 | .823 / .613 | .502 |

Per fold the Skill of the average is .480, .515, .492, .540, .478.

Stem diameter, RMSE in mm: 8.76 (FI 8.53, NO 10.43, SE 4.95); per fold 9.32, 9.57, 8.40, 8.52, 7.87.

How far the score on the test trees can be from this:

- Random sets of the size of the test set (45 FI, 7 NO, 12 SE), drawn from the training trees,
  have a Skill between .460 and .543 and a stem RMSE between 7.3 and 9.6 mm (5 % and 95 %
  quantile).
- With the stands of the test trees the Skill is .478, because the Norwegian plots of the test
  set were harder in training (this rests on five trees). Two test trees come from plots without
  training trees.
- Settings were chosen on the same folds, most of them on the first one. The effect should be
  small (about 0.01), but the numbers are slightly optimistic.
- The final shifts of the Norwegian training trees, one constant per tree, come from networks
  that partly saw the labels of the scored tree.

## Sources

- Data: FOR-wood, version 2.0, https://doi.org/10.5281/zenodo.24083541 (Lundberg, Puliti,
  Pyörälä, de Paula Pires, Mukhopadhyay, Persson, Olofsson, Ideström, Cattaneo, Fischer,
  Astrup). Licence CC BY 4.0 according to Zenodo, CC BY-SA 4.0 according to the competition
  page. The data are not part of this repository.
- Related work on the same problem: S. Puliti, C. Fischer, R. Astrup, *BranchPoseNet:
  Characterizing tree branching with a deep learning-based pose estimation approach*,
  arXiv:2409.14755. No code or weights of it are used.
- No other data and no pretrained weights are used. The clouds of the test trees are used
  for prediction only.

Licence of the code: MIT (see `LICENSE`).
