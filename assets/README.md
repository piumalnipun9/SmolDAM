# Demo assets

`demo.mp4` (36 s) and `demo_preview.jpg` show seven held-out street images from the
[Mapillary Vistas](https://www.mapillary.com/dataset/vistas) dataset: YOLOE-26x's prompt-free class names on the left, SmolDAM
(`H_dam_v3`) captions with confidences on the right, on the same SAM 2.1 masks. The images are validation images that no model
was trained on, picked from 150 that were scanned, to show signs with readable text; one misread (AutoZone) is included on purpose.

The frames contain Mapillary Vistas images, which are licensed under CC BY-NC-SA 4.0 (attribution: Mapillary and its
contributors; non-commercial; share alike). These two files are shared under the same licence.

Rebuild with `scripts/make_demo_video.py` (`scan`, then `render`).
