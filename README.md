# LaserCal

LaserCal is a standalone Python desktop application for calibrating an image from a bright-red laser-projected cross and measuring real-world distances on the same flat surface. It uses PySide6 for the interface, OpenCV for image rendering and detection, and NumPy for all calibration math.

LaserCal lives entirely in this folder and does not modify the existing CSI GMeasure or GarmentIQ applications. Its calculation core has no Qt or OpenCV dependency so it can be reused later in CSI GMeasure.

## Features

- Load an image containing a bright-red laser cross (PNG, JPEG, BMP, TIFF).
- Automatically detect the two visible line segments, their endpoints and intersection on image load — no calibration point clicking required in the normal workflow.
- Independently edit the real end-to-end length of each reference line in centimetres. Both default to **65.000 cm**; any positive length is accepted.
- Manual fallback: switch to **Edit Points Manually** or retry with **Detect Cross** if detection is uncertain or wrong.
- Affine calibration that uses both reference lines and their orientations, with no assumption that the intersection is a midpoint.
- Validation errors for bad points, degenerate or parallel lines, non-intersecting selections, and invalid lengths.
- Detailed calibration diagnostics: detection confidence, intersection, split percentages, pixel angle, px/cm ratios, affine matrix, condition number and warnings.
- Measurement mode: click two points to measure the distance in centimetres and millimetres.
- Multiple measurements with undo, delete selected, clear all, and pending-point cancel with `Esc` or Delete.
- Mouse-wheel zoom anchored under the cursor, middle-button drag panning, and Fit View.
- Calibration and measurement overlays are colour-coded on the image and in the exported image.
- Save/load calibration as JSON; export an annotated image and a measurement CSV.

## Requirements

- Python 3.10 or newer (developed and tested on Python 3.11)
- PySide6 6.7 or newer
- NumPy 1.24 or newer
- OpenCV (`opencv-python`) 4.8 or newer

Runtime dependencies are listed in `requirements.txt`. Test dependencies are in `requirements-dev.txt`.

## Install and run

From the `LaserCal` directory:

```powershell
python -m pip install -r requirements.txt
python run_lasercal.py
```

or:

```powershell
python -m lasercal
```

On Windows, `py -3` can be used in place of `python` if needed. To use a dedicated environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run_lasercal.py
```

## Using LaserCal

### 1. Load an image

Use **Open Image** (or `Ctrl+O`). The image is displayed at fit-to-window scale. Loading a new image clears any previous calibration and measurements, resets reference lengths to 65.000 cm, and immediately attempts automatic cross detection.

### 2. Calibration mode

Calibration is the default tab. When a bright-red laser cross with visible endpoints is present:

1. LaserCal automatically detects both line segments and their four endpoints.
2. The affine calibration is calculated immediately using the default 65.000 cm lengths.
3. Enter or confirm the actual end-to-end length of **REF1** and **REF2** using the two editable spin boxes. Changing either length immediately recalculates the calibration and any existing measurements.
4. The detected lines are shown as red (**REF1**) and green (**REF2**) overlays with labels so you can verify the assignment and endpoints. **REF1** is the line that is shallower in the image; **REF2** is the steeper line. Endpoints are ordered left-to-right for REF1 and top-to-bottom for REF2.

In automatic mode, clicking the image in the Calibration tab does not modify the detected points. The diagnostic panel shows the detection confidence and any warnings. If confidence is limited, verify the overlay or use manual editing.

If automatic detection fails (for example, a non-red cross, red clutter, weak contrast, or lines without visible endpoints), the Calibration panel explains why and enables **Manual Mode** automatically. You can then:

- click the four endpoints in order: REF1 start, REF1 end, REF2 start, REF2 end;
- use **Undo Point** to remove the last point or **Reset Calibration** to clear all points;
- press **Detect Cross** at any time to retry automatic detection.

To adjust an automatic result that was detected but is slightly wrong, click **Edit Points Manually**, then use **Undo Point** or **Reset Calibration** to replace the points. Pressing **Detect Cross** after a successful detection replaces the calibration and clears existing measurements. A failed redetect keeps the current valid calibration and measurements unchanged.

The calibration is valid only when:

- All four points are finite and inside the image.
- Each line has two distinct endpoints.
- The lines are not parallel or nearly parallel.
- The infinite lines intersect strictly between the selected endpoints of both lines (a proper cross; the intersection may be anywhere between the endpoints and need not be a midpoint). Automatic detection also requires the intersection to be inset from the endpoints and rejects near-parallel lines.
- Both lengths are positive and the resulting affine matrix is finite and not numerically degenerate.

When the calibration is invalid, the reason is shown in the Calibration panel and no measurements are allowed. Use **Undo Point**, **Reset Calibration**, or **Detect Cross** to recover. Resetting or undoing a completed calibration clears existing measurements.

### Automatic detection requirements

The detector is tuned for the confirmed use case: **both reference lines are bright red**, they form a proper cross, and **their endpoints are visibly terminated inside the image** (not running off the frame). It works with rotated, sheared, anisotropically scaled and perspective-tilted crosses, JPEG compression, small gaps/occlusions, and moderate red clutter. It rejects single lines, parallel lines, blobs, near-parallel intersections, very short marks, and filled red shapes. For best results:

- use bright, continuous red lines with clearly visible ends;
- avoid strong ambient glare that washes the lines out to white;
- avoid large red backgrounds or red objects collinear with the laser lines;
- if possible, keep the whole cross inside the frame with the intersection comfortably away from both ends.

If detection is uncertain, LaserCal displays a warning and always keeps manual endpoint selection available.

### 3. Measurement mode

Switch to the **Measurement** tab after a valid calibration. Click any two points on the image. The distance is shown immediately:

- on the image label (cyan, for example `M1: 12.34 cm / 123.4 mm`)
- in the Measurement list
- in the status bar

Continue clicking pairs to add more measurements. Controls:

- **Undo**: removes the last measurement, or cancels a pending first point.
- **Delete Selected**: removes the row selected in the list (also `Delete`).
- **Clear All**: removes every measurement.
- `Esc`: cancels a pending first point.

Each measurement endpoint is stored in original image pixels. If reference lengths are later edited and the calibration stays valid, measurements are recalculated automatically with the new calibration.

### 4. Saving and exporting

- **Save Calibration** (`Ctrl+S`) writes a JSON calibration file.
- **Load Calibration** (`Ctrl+L`) restores reference points, lengths and the affine matrix. The current image dimensions must match the dimensions stored in the file.
- **Export Annotated Image** (`Ctrl+E`) writes a PNG/JPEG at the full original image resolution with the calibration and measurement overlays burned in.
- **Export CSV** (`Ctrl+Shift+E`) writes all measurements with original-pixel endpoints and distances in cm and mm.

## Mouse and keyboard reference

| Action | Control |
| --- | --- |
| Detect the laser cross | **Detect Cross** (also runs automatically on image load) |
| Switch to manual point selection | **Edit Points Manually** |
| Add a calibration point | Left click on image in manual mode |
| Add a measurement point | Left click on image in Measurement mode |
| Zoom in/out around cursor | Mouse wheel |
| Pan | Middle-button drag |
| Fit image to window | `F` or **Fit View** |
| Cancel pending measurement | `Esc` |
| Delete selected measurement | `Delete` (when a list row is selected) |
| Open image | `Ctrl+O` |
| Save calibration | `Ctrl+S` |
| Load calibration | `Ctrl+L` |
| Export annotated image | `Ctrl+E` |
| Export CSV | `Ctrl+Shift+E` |

## Colour coding

| Element | Colour |
| --- | --- |
| Reference line 1 overlay and its endpoints/label (REF1) | Red |
| Reference line 2 overlay and its endpoints/label (REF2) | Green |
| Cross intersection marker | Yellow ring |
| Completed measurements | Cyan |
| Pending measurement first point | Amber |

The source image's two laser lines are both bright red in the normal use case; red and green overlay colours are applied by LaserCal to distinguish REF1 from REF2.

## Calibration math

Let the two reference lines (automatically detected or manually selected) be:

- Line 1: pixel endpoints `A1 = (x1, y1)`, `A2 = (x2, y2)`, real length `L1` cm
- Line 2: pixel endpoints `B1 = (x3, y3)`, `B2 = (x4, y4)`, real length `L2` cm

Define pixel-space direction vectors `u1 = A2 - A1` and `u2 = B2 - B1`. The intersection parameters are found from:

```text
t1 = cross(B1 - A1, u2) / cross(u1, u2)
t2 = cross(B1 - A1, u1) / cross(u1, u2)
```

The intersection is `A1 + t1 * u1` (equivalently `B1 + t2 * u2`). `t1` and `t2` must both lie strictly between 0 and 1. They are reported as split percentages, so the intersection is never assumed to be the midpoint of either line.

The laser cross is assumed to be physically perpendicular. In a local world coordinate system in centimetres, anchored at `A1`, line 1 runs along +X from `(0, 0)` to `(L1, 0)` and line 2 lies along +Y with length `L2`. The linear part of the pixel-to-centimetre mapping is:

```text
T = [[L1, 0], [0, L2]] @ inverse([u1  u2])
```

where `u1` and `u2` are the columns of the 2x2 matrix. The full homogeneous matrix is:

```text
H = [[ T00  T01  -(T @ A1)_x ]
     [ T10  T11  -(T @ A1)_y ]
     [  0    0          1     ]]
```

This maps:

- `A1` to `(0, 0)`
- `A2` to `(L1, 0)`
- `B2 - B1` to `(0, L2)`

For any two image points `P` and `Q`, the measured real-world distance is:

```text
distance_cm = || T @ (Q - P) ||
distance_mm = 10 * distance_cm
```

This is a genuine two-axis affine calibration. It does **not** average the two pixel-per-centimetre ratios. For example, if a 60 cm horizontal reference spans 300 px (5 px/cm) and a 60 cm vertical reference spans 900 px (15 px/cm), averaging ratios would predict 10 px/cm everywhere and give wrong distances. The affine mapping preserves 5 px/cm along the horizontal direction and 15 px/cm along the vertical direction, and correctly handles rotated, sheared and non-uniformly scaled images.

### Diagnostics

The Calibration panel reports:

- Detection source and confidence (automatic detection, manual selection, or loaded calibration)
- Calculated intersection pixel coordinates
- Split percentages for both reference lines (evidence that the midpoint is not assumed)
- Each line's pixel length and px/cm ratio
- The angle between the reference lines in the image (the affine mapping forces them to 90 degrees in world coordinates)
- The affine condition number
- The full 3x3 pixel-to-centimetre matrix

A high condition number or low detection confidence triggers a warning. An extremely degenerate matrix is rejected.

## Accuracy and limitations

Please read this before relying on measurements:

1. **Affine, not perspective.** Two intersecting reference lines and their lengths determine an affine mapping (6 degrees of freedom). They do not determine a full projective homography (8 degrees of freedom). If the camera is significantly tilted relative to the measurement plane, parallel lines can converge in the image (perspective distortion), and measurements away from the calibration cross may be inaccurate. LaserCal corrects directional scaling, skew/shear and in-plane rotation; it does **not** remove perspective distortion across the surface.
2. **Same plane assumption.** The laser cross and every measured object must lie on the same physical flat plane. Objects above or below that plane will not measure correctly.
3. **Perpendicular reference assumption.** The two laser reference lines are assumed to be physically perpendicular. If they are not, distances will be distorted.
4. **Intersection location.** A standard cross is expected, with the intersection lying between the selected endpoints of both lines. The intersection location along each line is computed independently and does not need to be the midpoint.
5. **Detection accuracy and failure.** Automatic detection depends on bright red lines that stand out from the background. Red backgrounds, collinear red patterns, severe glare/overexposure, motion blur, occlusion, or lines running off the image frame can cause a wrong detection or a detection failure. Always inspect the colour-coded overlay before trusting a calibration, especially when a low-confidence warning is shown. Detection failure falls back to manual endpoint selection.
6. **Endpoint accuracy.** Calibration accuracy is limited by endpoint accuracy. Automatic detection locates the visible ends of the red laser segments; for manual selection, zoom in before clicking endpoints. The condition number indicates how strongly small endpoint errors may be amplified.
7. **Image-specific calibration.** A saved calibration is valid only for the same image geometry (camera position, zoom, resolution). Loading requires matching image dimensions.
8. **Validate with a ruler.** For critical work, check a known object at several positions and orientations on the plane.

## File formats

### Calibration JSON

```json
{
  "application": "LaserCal",
  "schema_version": 1,
  "image": { "width": 1200, "height": 900, "filename": "photo.jpg" },
  "reference_lines": {
    "line1": { "start_px": [x1, y1], "end_px": [x2, y2], "length_cm": 65.0 },
    "line2": { "start_px": [x3, y3], "end_px": [x4, y4], "length_cm": 65.0 }
  },
  "affine_px_to_cm": [[...], [...], [0, 0, 1]],
  "diagnostics": { "...": "..." }
}
```

On load, LaserCal recomputes the affine matrix from the reference points and lengths and rejects files whose stored matrix is inconsistent or whose points are invalid.

### Measurements CSV

UTF-8 with BOM, one row per measurement:

```text
measurement_id,start_x_px,start_y_px,end_x_px,end_y_px,distance_cm,distance_mm
1,100.000,300.000,800.000,300.000,65.0000,650.0000
```

## Integration with CSI GMeasure

The calculation logic is isolated in `lasercal/core.py` (NumPy and standard library only):

```python
from lasercal.core import calibrate_cross, pixel_to_world, measure_distance

model = calibrate_cross(
    line1_start=(x1, y1),
    line1_end=(x2, y2),
    line2_start=(x3, y3),
    line2_end=(x4, y4),
    length1_cm=65.0,
    length2_cm=65.0,
    image_size=(width, height),
)

result = model.measure(start_px, end_px)
print(result.distance_cm, result.distance_mm)
```

`model.affine_matrix` is a 3x3 homogeneous pixel-to-cm transform. `pixel_to_world(...)` supports batches of points. `lasercal/io.py` and `lasercal/annotation.py` provide image/JSON/CSV/annotation helpers. Automatic detection lives in `lasercal/detection.py` (OpenCV + NumPy, no Qt) and returns endpoints, confidence and warnings; `lasercal/window.py` and `lasercal/graphics.py` contain only UI code.

A minimal reuse example when an OpenCV BGR image is already available:

```python
from lasercal.detection import detect_laser_cross
from lasercal.core import calibrate_cross

detected = detect_laser_cross(image_bgr)
model = calibrate_cross(
    detected.line1.start,
    detected.line1.end,
    detected.line2.start,
    detected.line2.end,
    length1_cm=65.0,
    length2_cm=65.0,
    image_size=(image_bgr.shape[1], image_bgr.shape[0]),
)
```

## Tests

Run the full suite from the `LaserCal` directory:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The UI tests use Qt's offscreen platform automatically. If needed on Linux without a display, set `QT_QPA_PLATFORM=offscreen`.

The suite includes numerical validation using synthetic images with known dimensions:

- A synthetic planar scene is generated by applying a known affine world-to-pixel transform (rotation, independent X/Y scaling and shear) to a perpendicular laser cross with known lengths of 65 cm and 55 cm, an off-centre intersection, and known 20 cm / 28.284 cm / 5 cm test segments.
- Both synthetic laser lines are rendered bright red with visible endpoints. The image is loaded and calibrated automatically without point clicks; detected endpoints, intersection and resulting known distances are checked against ground truth.
- Additional tests cover anisotropic calibration versus averaged ratios, non-midpoint splits, independent reference lengths, extreme positive lengths, validation failures, JSON round-trips and tampering, dimension mismatch rejection, Unicode image paths, CSV output, annotated image output, zoom/pan original-coordinate mapping, manual click workflows, undo/delete/clear, save/load/export dialogs and error paths.
- Detector tests cover rotated/sheared images, JPEG compression and noise, red/non-red clutter, short line gaps, large downscaled images, and rejection of blank images, single lines, parallel lines, corner-only intersections, filled red shapes, circle/rectangle outlines, tiny marks and near-parallel crosses.
- UI tests cover automatic calibration on load, ignored calibration clicks in automatic mode, manual fallback after failed detection, the Edit Points Manually workflow, redetect success/failure state handling, low-confidence warnings, and all existing measurement/export paths.

Current result: **70 passed**.

## Testing report

The recorded measurement testing report is available at [`docs/LaserCal_Measurement_Testing.pdf`](docs/LaserCal_Measurement_Testing.pdf).

## Project structure

```text
LaserCal/
  run_lasercal.py          Launcher
  requirements.txt
  requirements-dev.txt
  README.md
  lasercal/
    core.py                Pure NumPy calibration, validation and measurement
    detection.py           Automatic bright-red laser-cross detector (OpenCV/NumPy)
    io.py                  Image loading/saving, calibration JSON, CSV
    annotation.py          OpenCV annotated image rendering
    theme.py               Shared colours
    graphics.py            ImageView, overlay graphics items
    window.py              Main PySide6 window and actions
    __main__.py            python -m lasercal entry point
  docs/
    LaserCal_Measurement_Testing.pdf
  tests/
    conftest.py
    helpers.py             Synthetic affine scene generator
    test_core.py
    test_detection.py      Automatic laser-cross detector tests
    test_io.py
    test_ui.py
```
