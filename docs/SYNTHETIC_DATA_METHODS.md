# Synthetic training images for GONG filament segmentation

*Borrowing Shapes Across Instruments: Synthetic Training Images for Solar Filament Instance Segmentation* studies two ways to produce a grayscale solar image and an instance mask for each inserted filament. The GONG generator transfers a measured intensity patch together with its outline. The CHASE generator transfers an outline and uses measurements from GONG to determine how dark it should appear at its new location.

## The shared solar background

Both archives use the GONG H-alpha frame from Learmonth taken on **18 June 2020 at 23:59:30 UTC** (6562.8 Å). The original experiment used the filename `clean_solar.jpg`. The Prairie View observing log reported no disk filaments earlier that day, and the later Learmonth exposure was treated as empty for labeling. Its date falls outside the 707 competition observations. A faint structure present in the background would recur across composites. [GONG source frame](https://gong2.nso.edu/HA/hag/202006/20200618/20200618235930Lh.jpg) · [Prairie View observing log](https://www.pvamu.edu/pvso/solar-observations-2020/?date=20200618)

## GONG copy-paste

The generator crops each donor's grayscale pixels and binary mask from an annotated GONG training frame. It draws the object count for a positive image from the donor records, rotates the cutouts by up to 25°, scales them by 0.85–1.20, and optionally reflects them horizontally. Each new mask must fit within a 900-pixel disk and may overlap earlier masks by up to 10% of its own area.

For blending, the generator scales the cutout intensity by 0.90–1.10 and softens its edge with a 5 × 5 Gaussian filter. The transformed binary mask supplies the annotation. The fixed archive contains **462 images and 3,427 instance annotations**, including ten background-only images. To reproduce the original targets, round the synthetic polygon coordinates and rasterize with OpenCV's `fillPoly`. The 924 donor annotation records represent 616 distinct training frames. All 91 fixed development frames are outside this physical donor pool. [GONG copy-paste generator](../notebooks/SolarFilament_GONG_CopyPaste_v2.ipynb)

## CHASE outlines rendered on GONG

1. **Select the shape.** The donor pool comprises 695 CHASE observations from 2024–2025. An eight-connected component from an automatic AHAS binary mask supplies the outline. Such a component can join neighboring filaments or capture a fragment. The generator samples an observation first, selects a component with a preference for areas seen in GONG, and applies a quarter-turn rotation, optional reflection, and scaling by 0.8–1.25. [AHAS release](https://doi.org/10.5281/zenodo.21582245)
2. **Measure how GONG filaments darken their surroundings.** For each accepted GONG training object, a robust plane fitted to a ring around its mask estimates the local background intensity $\widehat B$. Pixels marked as foreground by any annotator are excluded from the ring. The measured log decrement $\log[(\widehat B+1)/(I+1)]$ describes the darkening across the object. At insertion time, the renderer samples from the 12 nearest of **2,993 accepted profiles**, using local brightness, distance from disk center, and object area.
3. **Render and label the instance.** The sampled profile sets the core darkening, the edge-to-core ratio, and the variation within the mask. Distance from the edge and smoothly varying noise determine the local attenuation $\tau(x)$. For each labeled pixel with background intensity $B$, the renderer computes $(B+1)\exp[-\tau(x)]-1$, rounds to 8-bit grayscale, and checks that at least 90% of the mask darkened by one grayscale level or more. Pixels outside inserted masks retain their original values before the shared limb correction.

Three separated placements per frame yield **616 composites and 1,848 instance masks** on the shared background. Each inserted outline supplies its exact mask in run-length encoding. CHASE supplies the training geometry. Inference runs on GONG observations. [CHASE renderer](../tools/chase_shape_synthesis.py) · [Training recipe and development results](CHASE_SHAPE_T4_TRAINING.md)
