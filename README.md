# ScanToFDS

**ScanToFDS** converts indoor XYZRGB point clouds in PLY format into editable Fire Dynamics Simulator (FDS) input files. It generates computational meshes (`MESH`), obstructions (`OBST`), and openings (`HOLE`).

ScanToFDS is now available as its **first beta release**. The preprocessing pipeline can already recognize some indoor structures and objects, and users are welcome to test it with a variety of point clouds and share feedback. The goal is to enable rapid model creation and substantially shorten the overall project cycle.

ScanToFDS can be used alongside **GFDS**, a GPU-accelerated fork of FDS available in the [GFDS2026](https://github.com/mxd45za/GFDS2026) repository. By combining rapid modeling with GPU-accelerated simulation, **ScanToFDS + GFDS** aims to make the workflow from point cloud to simulation results faster and more efficient.

## Requirements

| Feature | Requirements |
| --- | --- |
| Point cloud to FDS | `numpy`, `scipy`, `plyfile`, `PyYAML`, `torch` |
| Simulation | FDS or GFDS to run the exported cases. |

## Usage

```sh
python source/scantofds.py cases/05_lobby/05.ply
```

## Interface Preview

The screenshots below show the browser workbench using Case 15, the equipment room.

### 1. Point Cloud Classification

Follow classification progress and inspect the voxel-sampled point cloud.

![Point cloud classification progress and voxel sample preview](docs/images/point-cloud-classification.png)

### 2. Geometry Review

Inspect reconstructed geometry alongside site photographs and review detected objects.

![Geometry review with site photographs and manual object controls](docs/images/geometry-review.png)

### 3. Point Cloud and Model Comparison

Overlay the point cloud and reconstructed model to check their alignment and review individual components.

![Point cloud and reconstructed model overlay with photo references](docs/images/point-cloud-model-overlay.png)

### 4. Simulation Setup and Export

Configure the mesh, boundaries, materials, outputs, and burners, then export the FDS input file.

![Simulation configuration workbench and FDS export controls](docs/images/simulation-configuration.png)

### 5. Geometry and Thermal Settings

Review heat conduction, pyrolysis, and burn-away options by object category.

![Geometry and thermal settings for heat conduction and pyrolysis](docs/images/thermal-settings.png)

## Model and Code Sources

- **Point cloud recognition** uses the official PointNeXt-S weights for S3DIS Area 5. ScanToFDS adds CPU operators, voxel sampling for PLY data, and mapping of predicted labels back to the original points. [PointNeXt](https://github.com/guochengqian/PointNeXt) · [OpenPoints](https://github.com/guochengqian/openpoints) · [Weight provenance](source/model/next/source.json)
- **Geometry reconstruction and export** are implemented in ScanToFDS.
- **Photo-assisted recognition** is a local extension that uses YOLOE and MobileNetV3. [Ultralytics](https://github.com/ultralytics/ultralytics) · [TorchVision](https://github.com/pytorch/vision)

## Case Sources

The repository includes all 20 sample cases, along with the photographs and camera calibration files for Case 15. Their original data sources are listed below.

| Case | Source |
| --- | --- |
| 01-08 | S3DIS `Area_5`, in this order, `conferenceRoom_1`, `office_1`, `office_9`, `hallway_9`, `lobby_1`, `pantry_1`, `storage_1`, `WC_1`. [S3DIS](https://docs.google.com/forms/d/e/1FAIpQLScDimvNMCGhy_rmBA2gHfDu3naktRm6A8BPwAWWDv-Uhm6Shw/viewform) |
| 09-13 | `40777060`, `40777073`, `40809740`, `40958733`, `40958748`. [Apple ARKitScenes](https://github.com/apple-aiml-research/ARKitScenes) |
| 14-16 | `office`, `pipes`, `kicker`. Case 15 also has site photographs and camera calibration data. [ETH3D](https://www.eth3d.net/datasets) · [Case 15 photographs](https://eth3d.ethz.ch/data/pipes_dslr_undistorted.7z) |
| 17-18 | `043`, `206`. [SceneNN](https://github.com/hkust-vgd/scenenn) |
| 19 | Mechanical and electrical plant room point cloud by René Hellmuth. [Mendeley Data](https://data.mendeley.com/datasets/vfz5pz4n8k/8) · [Landex](https://bim.landexsystems.com/plant-room) |
| 20 | `PumpNoInvalidPoints.e57`, converted to XYZRGB PLY. Copyright 2008, Carnahan-Proctor and Cross, Inc. [E57 Test Data License](https://e57-3d-imgfmt.sourceforge.net/data.html) |

Code developed for ScanToFDS is released under the [MIT License](LICENSE). Third-party components, weights, and data are subject to their respective terms.
