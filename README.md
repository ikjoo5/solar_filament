# Solar Filament Segmentation 2026

![Solar Filament Segmentation Challenge 2026: observe the Sun, trace filament regions, and separate each filament with its own mask.](docs/assets/readme/competition_overview.png)

## What are we looking for?

**Solar filaments** are long strands of relatively cool, dense plasma held above the Sun by magnetic fields. Against the bright solar disk, they look like dark ribbons in **Hα**, a wavelength that reveals hydrogen in the solar atmosphere. Identifying their shapes helps researchers study these changing solar structures. [Learn more at NSO](https://nso.edu/for-public/sun-science/prominence-filaments/).

The [Solar Filament Segmentation Challenge 2026](https://www.kaggle.com/competitions/filament-segmentation-2026) asks a computer to turn a telescope image into **a separate outline for every filament**. This project builds a pipeline that produces a separate pixel mask for each solar filament.

![From a full-disk Hα observation, to a close-up of a dark filament, to its outline highlighted in teal.](docs/assets/readme/filament_intro.jpg)

*Read left to right: find the structure on the Sun → look closer → trace its shape. The teal region is a human reference annotation from the public SWEFil dataset.*

| What goes in | What comes out | What makes it difficult |
|---|---|---|
| A 2048 × 2048 GONG Hα image | A pixel mask for each individual filament | Faint branches, uneven brightness, and nearby dark features |

**A mask marks which pixels belong to an object.** Different mask colors identify different filaments; the colors are labels, not the Sun's observed colors. A good prediction follows the full shape while keeping neighboring filaments separate. The challenge's **Panoptic Quality (PQ)** score measures both shape agreement and object recognition.

![Solar observations and magnified filament regions progressing from image preparation to foreground masks and separately colored filament instances.](docs/assets/readme/detection_process.png)

After brightness correction, YOLO and U-Net analyze the image in parallel. Their predictions are combined to trace each filament and keep neighboring objects separate.

## Model pipeline at a glance

The submitted baseline combines **YOLO26s-seg** with a **ConvNeXt-Tiny encoder and U-Net decoder**. YOLO proposes object masks; U-Net estimates filament probability at each pixel. The two networks process images independently, bringing complementary evidence to instance reconstruction. `best84` identifies the selected U-Net checkpoint.

![GONG Hα images undergo limb correction and tiling, then YOLO26s-seg and ConvNeXt-Tiny U-Net process them in parallel. Their predictions are fused and refined into non-overlapping filament masks for RLE CSV export.](docs/assets/readme/pipeline_overview.png)

The encoder extracts features at multiple spatial resolutions. The decoder combines these features through skip connections to recover fine spatial detail. Its foreground probability map supplies additional candidates and boundary evidence to the ensemble.

Brightness correction reduces the Sun's natural darkening toward the edge. Overlapping crops preserve small details, and predictions from several orientations are brought back to the original image coordinates before fusion.

![The same observation crop shown as input, with YOLO masks, with U-Net masks, and with the combined colored filament instances.](docs/assets/readme/model_predictions.jpg)

*An actual archived prediction example: input → the two models' candidates → combined instances. Each output pixel belongs to at most one filament.*

## Using the surrounding context

A faint dark patch is easier to interpret when we can also see the longer structure around it. The **context-block method** adds this wider view inside the U-Net: parallel dilated convolutions examine several scales, and pooling summarizes the current crop. A learned gate controls how much this information changes the deepest features; skip connections carry fine detail to the decoder.

```mermaid
flowchart LR
    I["Image crop"] --> E["ConvNeXt-Tiny encoder"]
    E --> F["Deepest features"]
    F --> C["Wider context<br/>Multi-scale convolutions<br/>+ crop summary"]
    F --> G["Learned residual gate"]
    C --> G
    G --> D["U-Net decoder"]
    E -->|"Fine-detail skips"| D
    D --> M["Pixel predictions"]
    classDef base fill:#e7f1ff,stroke:#397ac0,color:#143555
    classDef context fill:#fff0d6,stroke:#b56916,color:#33220c
    classDef output fill:#ddf6ef,stroke:#23816c,color:#123e34
    class I,E,F,D base
    class C,G context
    class M output
```

[Explore the model architecture →](docs/MODEL_ARCHITECTURE.md)

## Making more training examples

We make new training pairs in two ways. Both use the same full-disk GONG background from Learmonth, observed on 18 June 2020 at 23:59:30 UTC. We chose it because a Prairie View observing log reported no disk filaments earlier that day. Each inserted outline supplies its own instance mask. [Original GONG frame](https://gong2.nso.edu/HA/hag/202006/20200618/20200618235930Lh.jpg)

1. **Copy a filament from GONG.** We crop an annotated filament together with its grayscale pixels, rotate and resize the pair, and blend the cutout into a new disk location. The filament carries its observed internal texture with it. The resulting 462 images contain 3,427 labeled instances in total. Ten images show the background alone.
2. **Borrow a shape from CHASE.** A connected region in a CHASE filament mask supplies the outline. To give it a GONG appearance, we use 2,993 filament profiles measured in GONG training images. The renderer picks a profile consistent with the insertion site's brightness, distance from disk center, and object area. It darkens the existing texture more strongly near the filament core and more gently toward its edge. Three separate shapes per frame yielded 616 composites and 1,848 instance masks.

![Four steps of shape-based synthesis: background, donor shapes, rendered dark filaments, and colored instance labels.](docs/assets/readme/synthesis_demo.jpg)

*The four panels show a procedural solar disk, donor outlines from CHASE, the dark filaments rendered inside those outlines, and the resulting instance labels. [Figure inputs and reproduction](docs/assets/readme/README.md).*

Both methods generate examples for training. At inference, the pipeline takes a GONG image as its only input. [Synthesis methods, sources, and code](docs/SYNTHETIC_DATA_METHODS.md) · [CHASE-shape training recipe](docs/CHASE_SHAPE_T4_TRAINING.md)

## Evaluation

**Panoptic Quality (PQ)** evaluates both the accuracy of filament shapes and the detection of individual filaments. Higher scores indicate better performance.

$$
\mathrm{PQ} =
\frac{
\displaystyle\sum_{(p,g)\in\mathrm{TP}}\mathrm{IoU}(p,g)
}{
|\mathrm{TP}|+\frac{1}{2}|\mathrm{FP}|+\frac{1}{2}|\mathrm{FN}|
}
$$

**IoU** measures the overlapping area divided by the union of two masks. A prediction matches a reference mask when **IoU > 0.5**.

- **TP:** correctly matched filaments
- **FP:** false detections
- **FN:** missed filaments

The fixed development set contains 91 GONG images with 708 reference instances across 101 annotator–image pairs. We used this set to select checkpoints and decoding settings.

| Method on the fixed development set | PQ ↑ |
|---|---:|
| ConvNeXt-Tiny U-Net with 20% GONG copy-paste sampling (epoch 84, threshold 0.50) | 0.429419 |
| U-Net with 50% CHASE-shape sampling (epoch 82, threshold 0.50) | 0.431117 |
| Same CHASE-shape U-Net at its selected threshold of 0.35 | 0.431339 |
| U-Net + context block | 0.4332 |
| U-Net with GONG / SWEFil / CHASE-shape training | 0.4109 |
| Mixed-data U-Net + 4-view TTA | 0.4207 |
| YOLO26s-seg + U-Net, original ensemble rerun (multi-threshold fusion) | 0.4719 |
| **YOLO26s-seg + U-Net, original GONG + GONG copy-paste + CHASE shapes (threshold 0.50)** | **0.4819** |

At the common U-Net threshold of 0.50 and minimum area of 300 pixels, the CHASE-shape run produced **6.65% fewer false positives** and **3.04% more misses** than the GONG copy-paste run. Mean IoU for matched filaments was nearly unchanged. The ensemble gained **0.0100 PQ** in the reported comparison. Its training and decoding settings also differed, which limits how much of that gain can be attributed to synthesis alone.

Early YOLO runs used their own internal evaluation. Adding GONG cutouts raised PQ from **0.39 to 0.43**, recorded to two decimal places. In a separate experiment on the fixed 91 images, continuing both GONG-trained branches on CHASE observations alone reduced PQ from **0.471930 to 0.106709** under the original fusion settings.

The frozen competition baseline recorded **0.472593** on development data when selected and **0.39** on the Kaggle public leaderboard. [Competition results](docs/TECHNICAL_GUIDE.md#recorded-results)

## Explore the project

| I want to… | Start here |
|---|---|
| Follow preprocessing, mask fusion, and submission generation | [Pipeline walkthrough](docs/CURRENT_PIPELINE.md) |
| Understand U-Net and the context method | [Model architecture](docs/MODEL_ARCHITECTURE.md) |
| Build GONG cutouts or render CHASE shapes on a GONG disk | [Synthetic training data](docs/SYNTHETIC_DATA_METHODS.md) |
| Explore training with GONG, SWEFil, and synthetic examples | [Mixed-data training](docs/SWEFIL_RETRAINING_PLAN.md) |
| Check image credits and reproduce the figures | [Figure sources](docs/assets/readme/README.md) |

### References

- [U-Net](https://arxiv.org/abs/1505.04597) · [ConvNeXt](https://arxiv.org/abs/2201.03545) · [Panoptic Quality](https://arxiv.org/abs/1801.00868)
- Solar observations: **GONG / NSO**. Public introductory image and annotation: **SWEFil, Antonio Reche and Consuelo Cid, CC BY 4.0**. Full credits are in the [figure guide](docs/assets/readme/README.md).
