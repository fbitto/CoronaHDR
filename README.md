# CoronaHDR

CoronaHDR is a desktop application for creating linear HDR masters from bracketed total-solar-eclipse photographs. It supports scientific and aesthetic stacking, optional persistent hot-pixel detection, and an image preview with stretch, crop and quick AEL-based corona filters.

**Author:** Francisco Bitto. CoronaHDR was developed using [Agentic Eclipse Library (AEL)](https://github.com/PeterWar/Agentic-Eclipse-Library) by Pere Guerra Serra.

> **Recommended workflow:** For eclipse calibration, stacking and coronal filtering, use [Agentic Eclipse Library](https://github.com/PeterWar/Agentic-Eclipse-Library). It provides a broader agent-guided workflow. CoronaHDR is an alternative desktop stacking tool and its AEL filter preview is a quick approximation. For further visual processing of a linear master, try Francisco Bitto’s [Eclipse Image Processor](https://github.com/fbitto/Eclipse-Image-Processor).

![CoronaHDR workspace showing an eclipse image, preview adjustments and crop controls](docs/images/main-workspace.png)

## Desktop downloads

Download the Windows x64 portable EXE or the Apple Silicon DMG from [GitHub Releases](https://github.com/fbitto/CoronaHDR/releases). Both include Python and the application dependencies. Compare the download with SHA256SUMS.txt before use. The Windows launcher is unsigned. The macOS app has an ad hoc signature and has not been notarized by Apple. Your operating system may block it.

On macOS 14 or newer, open the disk image and drag CoronaHDR to Applications. Use the source installation below if your security policy requires it. On Windows, launch the EXE from a local drive with room for temporary extraction.

## Requirements and installation

- Target platforms are Windows x64 and macOS 14 or newer on Apple Silicon. Intel Macs and Linux are outside the target matrix.
- Python **3.14.8**, [uv](https://docs.astral.sh/uv/getting-started/installation/) and enough free disk space. Temporary processing can require tens or hundreds of GB; an external drive is recommended.
- Automatic folder processing supports one Canon CR2/CR3 or Nikon NEF/NRW acquisition. A file extension alone does not guarantee successful calibration or alignment.

Clone the repository, open a terminal in its folder, and run:

```bash
uv sync --locked --python 3.14.8
uv run coronahdr
```

For a Windows build, install uv 0.13.15 or newer and the .NET Framework 4.x x64 compiler. Run these commands from PowerShell in the repository with an empty build destination.

~~~powershell
.\build-windows.ps1 -OutputDirectory dist\release
uv run --locked python build-portable.py dist\release
~~~

Distribute the whole dist\release\CoronaHDR folder or the self-extracting dist\release\CoronaHDR.exe. The latter needs space in the Windows temporary directory for the extracted runtime. Windows copies legacy job results into the destination, so allow space for a second copy.

The release workflow also prepares a Windows ZIP. When available, extract the whole archive once and launch `CoronaHDR/CoronaHDR.exe` from the extracted folder for faster repeated startup. Keep the adjacent runtime directory intact. Use a fresh directory when upgrading.

If you do not already have Python 3.14.8, follow the [uv Python installation instructions](https://docs.astral.sh/uv/guides/install-python/). For command-line help, run `uv run coronahdr --help`.

## Outer-corona preview

Enable **AEL corona filters**, check the geometry, then select **Outer corona**. At Fit or 50%, switch it on and off with the strength slider unchanged. The slider scales all enabled layers together. Native 100% and 200% views remain unfiltered. The enhancement is off by default and affects only the filtered preview and nonlinear export.

CoronaHDR compares smoothed log brightness at the same reference radius, looking 10° and 20° in both directions. The added contrast fades in between two and three reference radii. It fades out where a comparison lacks sufficient coverage. The reference center and radius may come from the lunar fit, so review them carefully. Broad sky gradients, calibration residuals and dark flanks beside bright structures can become more visible. This is a display aid for broad structure and cannot establish the presence of faint streamers.

## Checking an aesthetic stack

In the desktop app, use **More → Inspect exposure seams** and choose the aesthetic result folder. For a job with two outputs, choose its aesthetic subfolder. The inspection needs the retained per-frame weights. An exported TIFF alone cannot show exposure changes.

Toggle **Orange overlay** to compare changing frame contributions with the green channel. Brighter orange means a larger change to the right or below. **Actual pixels** shows the native resolution. **Peak share change** and **Peak limb brightness change** jump to the two measurements independently. The second button appears when supported neighbors exist in the reference limb band.

Run these checks on an aesthetic result folder containing `report.json`, `master.fits`, the aggregate FITS masks and each `frame_NNN/weight.fits`. They print JSON and leave the images unchanged.

```bash
uv run coronahdr audit RESULT
uv run coronahdr audit RESULT --cache PREPARATION_WORK
```

The clipping counts split unresolved saturation by overlap with any transformed lunar mask. These are subsets of unsupported pixels. The seam check measures the fraction of frame shares redistributed between neighboring supported pixels. A value of 1 means complete turnover. Inspect the reported zero-based location in the linear master before concluding there is a visible seam.

When the reference frame has a fitted lunar disk, `seams.limb` compares supported neighbors within 12 pixels outside that disk. It reports the 99th percentiles of frame share turnover and absolute green-channel brightness differences in linear master units. Compare runs with matching geometry and intensity scales. Real gradients and noise can raise the brightness statistic even when frame shares change smoothly.

For detail checks, point `--cache` at the retained directory containing `prepared_000` and its siblings. The check pairs frames of equal exposure, omits unmatched frames, and compares disjoint groups using green-channel Gaussian differences at 1–2 and 3–6 pixels. It reports median sector correlations at three lunar radii. Null means insufficient usable sectors. The groups share calibration, transforms and empirical fits. A weak correlation cannot distinguish blur from poor signal.

To experiment with gradual exposure changes, add `--share-entry` to `uv run coronahdr aesthetic SOURCE --geometry-review REVIEW.json --output NEW_RESULT`. This CLI-only option divides each taper interval among eligible frames in proportion to their untapered reliability. Exported frame weights become normalized shares and aggregate weight is approximately one wherever supported. Compare against the default with identical geometry, frame selection and margin. The experiment needs additional disk space and processing time. It does not fill gaps or alter scientific processing.

For a localized experiment, use `--adaptive-limb` instead of `--share-entry`. This requires a fitted reference disk. Within 12 pixels on either side of the fitted limb, the algorithm raises normalized shares to the power 0.6, renormalizes them to the original total weight and blends back to standard weighting with a smooth cubic taper. It leaves unsupported samples excluded. The exponent and width were selected on one Nikon sequence. Lower gradients can also indicate lost real contrast. Inspect the result before using it.

With `--cache`, the audit also reports `detail.outer_radial` at 2.85 and 4.65 lunar radii. For each usable sector it measures agreement along 73-pixel radial segments, removes broad angular trends and compares the aligned profiles with two profiles offset by 24 pixels in either direction along the arc. Compare the paired sector scores and the number above control. Weak agreement does not establish whether faint streamers were blurred. The control is descriptive and has no significance threshold.

## Quick start

1. Select **New stack…** and choose the original **Lights** folder. Add matching bias, dark, flat and dark-flat folders if available.
2. Choose a **temporary files folder** with ample space. The default may be an operating-system temporary location; choose a persistent external folder if you want to resume or inspect the job later. Final outputs default to `HDR_output` beside the Lights folder.
3. Choose a base name, FITS and/or TIFF, and **Scientific**, **Aesthetic** or **Both**. Optional persistent hot-pixel detection is available for supported Bayer RAW inputs.
4. Select an alignment method, start processing, and review frame selections and any prompts. Conservative alignment is shift-only. The AEL-style visual option estimates rotation for aesthetic processing and is experimental; it does not correct lens distortion or establish scientific alignment.
5. Open the result folder for the linear master, settings JSON and job log. Reports, masks and preparation files remain in temporary storage. Use **More → Clean up temporary data** to review old app jobs before deleting their temporary data.
6. Use **Open HDR…** to inspect a completed FITS or TIFF. The right-hand sections adjust the preview; **Save stretched image…** creates a separate nonlinear image. **Crop → Save cropped HDR…** creates a separate linear master when the necessary geometry metadata is present.

The status bar identifies the current step. Its progress bar counts the current activity where possible; it is not an overall time estimate. **Show log** reveals recent messages; **View log** opens the complete log.

## Scientific and aesthetic outputs

**Scientific** stacking applies strict relative-radiometry checks and excludes incompatible samples. Its values are relative camera response, not absolute calibrated radiance. **Aesthetic** stacking uses empirical brightness/background matching and smooth blending for visual use; those adjustments can change large-scale brightness and color. **Both** produces separate masters.

New folder jobs prepare and register frames before integrating each requested master once. In conservative aesthetic mode, **Recoverable** frames failed strict radiometry but have two consistent registration paths and passed separate brightness matching checks. The review shows their worst-channel median and regional errors on held-out blocks. These use provisional limits of 15% overall and 20% in each quadrant. Recovered frames are unchecked by default. Inspect faint detail, gradients and colour against a run without them. Scientific mode always uses the strict selection. Older saved preparations without the candidate transforms need a fresh run for this option.

After processing, choose **More > Inspect lunar coverage** to view the most recent result while its temporary masks are available. Cyan indicates some lunar masking with valid observations, blue indicates gaps inside the combined lunar masks, and orange indicates gaps outside them. The overlay uses a sampled preview. The full-resolution counts are in the log and report. Both mode displays the aesthetic overlay.

Persistent hot-pixel detection is optional and does not require calibration frames. It looks for recurring isolated detector-fixed outliers in repeated exposure tiers and requires measured image displacement. Scientific mode masks confirmed defects; aesthetic mode can interpolate eligible samples. This is not a substitute for dark, bias or flat calibration, and undetected defects may remain. Missing calibration, changing sky conditions, registration errors and lunar motion can all limit a result; inspect the warnings, frame selection and masks.

## Preview and export

The preview adjustments do not alter a linear master. The **AEL CORONA FILTERS** checkbox combines NRGF, edge-aware WOW and ACHF for quick inspection. New jobs save filter coverage and lunar geometry in the settings JSON, bound to the final image by its hash; keep that JSON with the master. If the original information is unavailable, the app offers an approximate preview after you review the estimated lunar edge and motion margin. The margin defaults to zero when unknown; increase it if needed to protect against lunar motion. Finite pixels are then treated as usable, but their geometric coverage is unverified. Fit and 50% use an approximate filtered preview. At 100% and 200%, the preview shows unfiltered native detail; drag to pan at 50%, 100% and 200%. A nonlinear export applies enabled filters at full resolution. Missing pixels remain identified in a separate validity mask; the app asks before interpolating small eligible gaps.

A saved settings JSON can refill the folder dialog for review; it does not start processing automatically. Existing output files are never intentionally overwritten.

## Credits and license

CoronaHDR is licensed under the [MIT License](LICENSE). The AEL filter implementation includes code by Pere Guerra Serra under the [AEL MIT notice](src/coronahdr/_ael_filters/LICENSE); the AEL registration implementation also retains its copyright and permission notice in the source. Preview color neutralization draws on Eclipse Image Processor and eclipsetools; their notices are in [third-party licenses](docs/third-party/).

Research and inspiration include [eclipsetools](https://github.com/naavis/eclipsetools), [EclipseForgeHDR](https://github.com/naugustin77/EclipseForgeHDR), [Umbra](https://github.com/LudoRey/umbra), [Gava’s thesis](https://matheo.uliege.be/handle/2268.2/4511) and the [Cloudy Nights eclipse-processing discussion](https://www.cloudynights.com/forums/topic/888126-solar-eclipse-image-processing-achf-fnrgf/). Inspiration does not imply that code from each project was incorporated or that its authors validated CoronaHDR.

Direct dependencies include NumPy, SciPy, scikit-image, Astropy, tifffile, rawpy/LibRaw, OpenCV and PySide6/Qt. They and their dependencies have their own licenses. The app’s **More → About CoronaHDR** window lists the available package-license information and project links.
