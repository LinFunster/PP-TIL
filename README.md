## PP-TIL and SPP

This repository contains the official PyTorch implementation of our paper:

[IROS 2024] PP-TIL: Personalized Planning for Autonomous Driving with Instance-based Transfer Imitation Learning [[arxiv](https://arxiv.org/pdf/2407.18569)]

[IEEE TVT 2026] SPP: Safety-Enhanced Personalized Planning for Autonomous Driving [[link](https://ieeexplore.ieee.org/abstract/document/11719014)]

### News
- **[19/11/2026]**: [PSP](https://ieeexplore.ieee.org/abstract/document/11719014) is accepted by IEEE-TVT 2026🎉!

- **[20/08/2024]**: Our code is released!
 
- **[04/08/2024]**: We release the PP-TIL paper on [arxiv](https://arxiv.org/pdf/2407.18569)!

- **[30/06/2024]**: PP-TIL is accepted by IROS 2024🎉!

### Dataset

Download the dataset from Waymo's official website: [[web](https://waymo.com/open/download/)]

Select the dataset folder as follows：

`waymo_open_dataset_motion_v_1_2_0/uncompressed/scenario/training_20s`

We employ serial numbers ranging from 0 to 799 as the training set and those from 800 to 999 as the test set.

### Contact

If you have any questions or suggestions about this repo, please feel free to contact us (linfangze2023@email.szu.edu.cn).

### Citation

If you find PP-TIL or SPP useful in your research or applications, please consider giving us a star 🌟 and citing it by the following BibTeX entry.

```BibTeX
@inproceedings{lin2024pp,
  title={PP-TIL: Personalized Planning for Autonomous Driving with Instance-based Transfer Imitation Learning},
  author={Lin, Fangze and He, Ying and Yu, Fei},
  booktitle={Proceedings of the IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  pages={5136--5143},
  year={2024},
  organization={IEEE}
}

@article{he2026spp,
  title={SPP: Safety-Enhanced Personalized Planning for Autonomous Driving},
  author={He, Ying and Lin, Fangze and Yu, F Richard and Zhou, Guang},
  journal={IEEE Transactions on Vehicular Technology},
  year={2026},
  publisher={IEEE}
}
```

### Acknowledgement

>PP-TIL is based on the following projects: [DIPP](https://github.com/MCZhi/DIPP), [MultiPath++](https://github.com/stepankonev/waymo-motion-prediction-challenge-2022-multipath-plus-plus/tree/main). Many thanks for their excellent contributions to the community.

