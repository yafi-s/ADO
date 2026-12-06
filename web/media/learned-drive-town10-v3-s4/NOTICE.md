This CARLA recording was made using a model trained on the Waymo Open Dataset provided by Waymo LLC. It is released under the Waymo Dataset License Agreement for Non-Commercial Use. Downstream use and modification are subject to that agreement, including the non-commercial restrictions in Section 4.

[Waymo Dataset License Agreement for Non-Commercial Use](WAYMO_DATASET_AGREEMENT.txt) | [Official agreement](https://waymo.com/open/terms/)

```bibtex
@misc{waymo_open_dataset,
  title = {Waymo Open Dataset: An autonomous driving dataset},
  website = {\url{https://www.waymo.com/open}},
  year = {2019-2025}
}
```

The recording shows simulated CARLA 1.0 Town10HD (`Town10HD_Opt`) and one simulated 1.5 km free drive with dense traffic and staged hazards. The paths in it were planned by the R10-v2 (`S-v3`, 42.02M-parameter) World-Model Judge network trained on the Waymo Open Motion Dataset, multi-town simulator drives, and counterfactual replay rollouts, paired with multi-town Eyes (`e14-ft` + `l11-multi`). The Waymo source records and the trained model files are stored separately and are not part of this package.
